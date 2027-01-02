#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ReFuzzer-style deterministic repair feedback for invalid fuzz drivers.

Reference: Shree, Even-Mendoza, Radzik, "ReFuzzer: Feedback-Driven Approach to
Enhance Validity of LLM-Generated Test Programs", ASE 2025 (arXiv:2508.03603).
ReFuzzer closes a feedback loop around the generator: compiler errors, linker
errors and sanitizer warnings from an invalid program are captured, grouped
and fed back so the next attempt fixes the reported defects instead of
re-generating blindly.

This module is the deterministic, offline half of that loop for
OSS-Fuzz-Gen's fixer prompt. Given the ``errors`` list a semantic/build stage
already collected, it:

* extracts compiler/linker/sanitizer diagnostics (GCC/Clang ``file:line:col:
  error:`` lines, linker ``undefined reference`` lines, libFuzzer/sanitizer
  headers);
* de-duplicates near-identical messages (addresses, paths and whitespace are
  normalised) and counts occurrences, so a 200-line log collapses to a handful
  of root diagnostics;
* classifies each diagnostic into a small, stable error category and attaches
  a short, concrete repair instruction;
* renders a compact ``<repair_feedback>`` block suitable for the fixer
  prompt's ``instruction`` slot.

It never calls a model and never invents a fix: an unrecognised log line is
still surfaced as an ``other`` hint rather than dropped. Integration is opt-in
via ``OFG_REPAIR_FEEDBACK=1`` in :mod:`agent.one_prompt_enhancer`; default
prompts are unchanged.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Iterable, Optional

#: Environment gate for the one-prompt-enhancer integration; off by default.
REPAIR_FEEDBACK_ENV = 'OFG_REPAIR_FEEDBACK'

# GCC / Clang diagnostic lines: "path:12:3: error: message"
_CLANG_DIAG_RE = re.compile(
    r'^(?P<file>[^:\n]+?):(?P<line>\d+):(?:(?P<col>\d+):)?\s*'
    r'(?P<severity>fatal error|error|warning|note):\s*(?P<message>.+?)\s*$')
# Diagnostics without a file:line prefix (linker, libFuzzer, sanitizer).
_BARE_DIAG_RE = re.compile(
    r'^(?:(?P<severity>fatal error|error|warning):\s*)?(?P<message>.+?)\s*$')
_PID_PREFIX_RE = re.compile(r'^==\d+==\s*')

# Ordered (category, pattern, guidance). The first matching category wins, so
# more specific root causes are listed before the syntax catch-all.
_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ('build_config_error',
     re.compile(r'CMake Error|Could NOT find [A-Za-z0-9_+.-]+|'
                r'could not find a package configuration file|'
                r'configuration incomplete|ninja: build stopped|'
                r'make(?:\[\d+\])?: \*\*\* .*Error \d+|configure: error:|'
                r'not found in the pkg-config search path|'
                r'No package .* found|command not found', re.I),
     'Build script/config failure rather than a C/C++ error: fix the library '
     'or package name in the build configuration, or reuse the project\'s '
     'existing build flags; do not stub out the dependency.'),
    ('missing_include',
     re.compile(r"file not found|no such file or directory", re.I),
     'Fix the include path/name and only include headers that exist in the '
     'project or its build dependencies.'),
    ('link_error',
     re.compile(r'undefined reference to|cannot find -l|ld returned|'
                r'unresolved external', re.I),
     'Link error: verify the function name, declare extern "C" for C APIs, '
     'and only call libraries the build actually links.'),
    ('missing_declaration',
     re.compile(r'was not declared in this scope|undeclared identifier|'
                r'implicit declaration of function|unknown type name|'
                r'does not name a type|is not a member of', re.I),
     'Check the #includes and namespace for the symbol and copy the real '
     'declaration from the project headers instead of inventing types/APIs.'),
    ('signature_mismatch',
     re.compile(r'no matching function for call|too (?:few|many) arguments|'
                r'incompatible (?:pointer )?types|cannot convert|'
                r'no member named|has no member|candidate .* not viable|'
                r'invalid operands', re.I),
     'Compare the call with the real function declaration/overload and fix '
     'the argument count and types.'),
    ('type_error',
     re.compile(r'invalid conversion from|assigning to .* from|cast from|'
                r'cannot initialize', re.I),
     'Adjust the conversion/cast to the exact types the API expects.'),
    ('syntax_error',
     re.compile(r"expected ';'|expected .* before|stray '|expected identifier|"
                r"expected '\)'|unterminated", re.I),
     'Fix the syntax around the reported line (missing semicolon or '
     'unbalanced braces/parentheses).'),
    ('warning_as_error',
     re.compile(r'\[-Werror[^\]]*\]|error: .*\[-W', re.I),
     'A compiler warning is fatal under -Werror; remove unused variables and '
     'avoid implicit conversions.'),
    ('sanitizer_runtime',
     re.compile(r'AddressSanitizer|MemorySanitizer|ThreadSanitizer|'
                r'UndefinedBehaviorSanitizer|runtime error:', re.I),
     'Sanitizer finding raised while running the driver: verify allocation '
     'sizes, bounds and object lifetimes before blaming the library.'),
    ('resource_limit',
     re.compile(r'out-of-memory|timeout after|slow-unit|killed', re.I),
     'Bound allocations and loop iterations with the fuzzer Size argument.'),
)


@dataclass(frozen=True)
class RepairHint:
  """One de-duplicated diagnostic with its category and repair guidance."""
  category: str
  message: str
  guidance: str
  occurrences: int = 1
  severity: str = 'error'
  file: str = ''
  line: int = 0

  def render(self) -> str:
    location = f' ({self.file}:{self.line})' if self.file and self.line else (
        f' (line {self.line})' if self.line else '')
    prefix = f'[{self.category}]'
    if self.occurrences > 1:
      prefix += f' x{self.occurrences}'
    return f'- {prefix} {self.message}{location} => {self.guidance}'


@dataclass(frozen=True)
class RepairFeedback:
  """Aggregated, classified diagnostics from one failed attempt."""
  hints: tuple[RepairHint, ...] = ()
  total_errors: int = 0
  total_warnings: int = 0
  unique_diagnostics: int = 0
  raw_nonempty: int = 0
  omitted_hints: int = 0

  def categories(self) -> tuple[str, ...]:
    seen: list[str] = []
    for hint in self.hints:
      if hint.category not in seen:
        seen.append(hint.category)
    return tuple(seen)

  def render(self, max_hints: Optional[int] = None) -> str:
    if not self.hints:
      return ''
    hints = self.hints if max_hints is None else self.hints[:max_hints]
    lines = [
        '<repair_feedback>',
        f'Deterministic diagnostic summary: {self.total_errors} error(s), '
        f'{self.total_warnings} warning(s), {self.unique_diagnostics} unique '
        'diagnostic(s) after de-duplication. Address these root causes in '
        'the next revision:',
    ]
    lines.extend(hint.render() for hint in hints)
    omitted = (len(self.hints) - len(hints)) + self.omitted_hints
    if omitted > 0:
      lines.append(f'- (+{omitted} more unique diagnostic(s) omitted)')
    lines.append('</repair_feedback>')
    return '\n'.join(lines)


def _normalise_message(message: str) -> str:
  """Normalise volatile tokens so repeated diagnostics collapse into one."""
  text = message.strip()
  text = re.sub(r'0x[0-9a-fA-F]+', '0xADDR', text)
  text = re.sub(r"'(?:/|[A-Za-z]:\\\\)[^']*'", "'<path>'", text)
  text = re.sub(r'\s+', ' ', text)
  return text.lower().rstrip('.')


def _classify(message: str) -> tuple[str, str]:
  for category, pattern, guidance in _CATEGORY_RULES:
    if pattern.search(message):
      return category, guidance
  return ('other',
          'Inspect the raw diagnostic above and fix the reported issue.')


def _parse_line(raw_line: str) -> Optional[tuple[str, str, str, int, str]]:
  """Return (severity, message, file, line, category_hint) for a log line."""
  line = raw_line.rstrip()
  if not line.strip():
    return None
  line = _PID_PREFIX_RE.sub('', line.strip())
  match = _CLANG_DIAG_RE.match(line)
  if match:
    severity = match.group('severity')
    if severity == 'note':
      return None
    message = match.group('message').strip()
    return (severity, message, match.group('file').strip(),
            int(match.group('line')), '')
  bare = _BARE_DIAG_RE.match(line)
  if not bare:
    return None
  severity = bare.group('severity') or 'error'
  message = bare.group('message').strip()
  if not message:
    return None
  # Ignore noisy prose lines from libFuzzer progress output.
  if message.startswith(('INFO:', 'INFO ', '#')):
    return None
  return (severity, message, '', 0, '')


def analyze_errors(errors: Iterable[str],
                   max_hints: int = 8) -> RepairFeedback:
  """Parse, de-duplicate and classify build/semantic error text.

  Args:
    errors: iterable of raw error strings; each entry may contain multiple
      lines (as collected by OSS-Fuzz-Gen's semantic/build stages).
    max_hints: maximum number of aggregated hints kept (highest occurrence
      first).

  Returns:
    A :class:`RepairFeedback`. Empty or whitespace-only input yields an empty
    feedback whose :meth:`render` returns ``''``.
  """
  aggregated: dict[tuple[str, str], dict] = {}
  total_errors = 0
  total_warnings = 0
  unique: set[str] = set()
  nonempty = 0
  for entry in errors or ():
    if not isinstance(entry, str):
      continue
    for raw_line in entry.splitlines():
      if not raw_line.strip():
        continue
      nonempty += 1
      parsed = _parse_line(raw_line)
      if parsed is None:
        continue
      severity, message, file_name, line_no, _ = parsed
      category, guidance = _classify(message)
      key = (category, _normalise_message(message))
      unique.add(f'{category}:{_normalise_message(message)}')
      if severity == 'warning':
        total_warnings += 1
      else:
        total_errors += 1
      bucket = aggregated.get(key)
      if bucket is None:
        aggregated[key] = {
            'category': category,
            'message': message,
            'guidance': guidance,
            'occurrences': 1,
            'severity': severity,
            'file': file_name,
            'line': line_no,
        }
      else:
        bucket['occurrences'] += 1

  if not aggregated:
    return RepairFeedback(hints=(), total_errors=0, total_warnings=0,
                          unique_diagnostics=0, raw_nonempty=nonempty)

  buckets = sorted(
      aggregated.values(),
      key=lambda item: (-item['occurrences'], item['category'],
                        item['message']))
  limit = max(1, int(max_hints))
  hints = tuple(
      RepairHint(category=item['category'],
                 message=item['message'][:240],
                 guidance=item['guidance'],
                 occurrences=item['occurrences'],
                 severity=item['severity'],
                 file=item['file'],
                 line=item['line'])
      for item in buckets[:limit])
  return RepairFeedback(hints=hints, total_errors=total_errors,
                        total_warnings=total_warnings,
                        unique_diagnostics=len(unique),
                        raw_nonempty=nonempty,
                        omitted_hints=max(0, len(unique) - len(hints)))


def repair_feedback_enabled() -> bool:
  """True when ``OFG_REPAIR_FEEDBACK=1`` opts into repair-feedback hints."""
  return os.environ.get(REPAIR_FEEDBACK_ENV) == '1'


def maybe_repair_context(errors: Iterable[str],
                         max_hints: int = 8) -> str:
  """Env-gated helper for the fixer prompt: '' unless the flag is enabled."""
  if not repair_feedback_enabled():
    return ''
  return analyze_errors(errors, max_hints=max_hints).render()