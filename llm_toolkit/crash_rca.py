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
"""Arash-style token-efficient crash evidence for fuzz-driver RCA.

Reference: Xie et al., "ARASH: Token-Efficient LLM-Assisted Crash Root Cause
Analysis in Fuzz Driver Generation", ACM TOSEM 2026 (doi:10.1145/3811034).
Arash couples two ideas that fit OSS-Fuzz-Gen's crash analysis path:

* **Fuzz Driver-Oriented Checker (FDOC)** — look for the two dominant classes
  of API misuse in an LLM-written driver: *property-related* (freeing or
  writing through the fuzzer-owned input buffer, double free, use-after-free)
  and *extent-related* (fixed-size buffer overrun, unchecked allocation,
  fuzzer-sized copy into a fixed buffer) crashes. Correlating these findings
  with the crash trace helps separate driver-induced crashes from real library
  bugs.
* **Parameter-Guided Code Slicing (PGCS)** — instead of pasting the whole
  driver (or whole stack-frame functions) into the prompt, trace backwards
  from the crash sink and keep only statements that define or transform the
  identifiers involved at the sink. That is where most of Arash's 25-47% token
  reduction comes from.

This module is the deterministic, offline half of that: it never calls a model
and never decides "true bug vs false crash" on its own. It parses a sanitizer
report, drops duplicate/instrumentation stack frames, slices the driver with a
line-level def-use backward pass, runs a small set of high-confidence driver
checks, and renders a compact evidence block. Anything it does not recognise
is left untouched, so unknown crash formats keep today's behaviour.

Integration is opt-in from :mod:`agent.crash_analyzer` via
``OFG_ARASH_RCA=1``; the default prompt path is unchanged.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Iterable, Optional

# ---------------------------------------------------------------------------
# Crash report parsing
# ---------------------------------------------------------------------------

_SANITIZER_HEADER_RE = re.compile(
    r'\b(?:ERROR|WARNING):\s*'
    r'(AddressSanitizer|LeakSanitizer|MemorySanitizer|ThreadSanitizer|'
    r'UndefinedBehaviorSanitizer|HWAddressSanitizer):\s*'
    r'([A-Za-z0-9_\-]+)')
_UBSAN_RUNTIME_RE = re.compile(r'runtime error:\s*(.+)')
_UBSAN_LOC_RE = re.compile(r'([^\s:]+\.(?:c|cc|cpp|cxx|h|hpp)):(\d+)(?::\d+)?')
_ACCESS_RE = re.compile(r'\b(READ|WRITE) of size (\d+)')
_FRAME_RE = re.compile(r'^\s*#(\d+)\s+0x[0-9a-fA-F]+\s+in\s+([^\s(]+)\s*(.*)$')
_FRAME_LOC_RE = re.compile(r'(/[^\s:]+):(\d+)(?::\d+)?')
_FRAME_MODULE_RE = re.compile(r'\(([^+)]+?)(?:\+0x[0-9a-fA-F]+)?\)')
_SECTION_STOP_RE = re.compile(
    r'^\s*(allocated by thread|freed by thread|previously allocated by|'
    r'Shadow bytes|Memory was|HWAddressSanitizer|SUMMARY:)', re.IGNORECASE)
_SANITIZER_FRAME_PREFIXES = (
    '__asan_', '__ubsan_', '__msan_', '__tsan_', '__hwasan_',
    '__sanitizer_', '__interceptor_', '__libc_')
_SANITIZER_MODULES = (
    'libasan', 'libubsan', 'libmsan', 'libtsan', 'libhwasan', 'libsanitizer')


@dataclass(frozen=True)
class CrashFrame:
  """One (deduplicated) stack frame from a sanitizer report."""
  index: int
  function: str
  file: str = ''
  line: int = 0
  module: str = ''

  def render(self) -> str:
    location = f'{self.file}:{self.line}' if self.file else (
        self.module or '<unknown>')
    return f'#{self.index} {self.function} {location}'


@dataclass(frozen=True)
class CrashReport:
  """Compact, deterministic view of a sanitizer crash report."""
  symptom: str = ''
  access: str = ''
  frames: tuple[CrashFrame, ...] = ()
  summary: str = ''
  raw_chars: int = 0

  def top_frames(self, limit: int = 6) -> tuple[CrashFrame, ...]:
    return self.frames[:max(0, int(limit))]

  def render(self, max_frames: int = 6) -> str:
    """Render the compact crash block; '' when nothing was recognised."""
    if not self.symptom and not self.frames:
      return ''
    lines = []
    header = self.symptom or 'crash'
    if self.access:
      header = f'{header} ({self.access})'
    lines.append(f'Crash symptom: {header}')
    top = self.top_frames(max_frames)
    if top:
      lines.append('Top stack frames (deduped, sanitizer internals removed):')
      lines.extend(f'  {frame.render()}' for frame in top)
      hidden = len(self.frames) - len(top)
      if hidden > 0:
        lines.append(f'  (+{hidden} more frames omitted)')
    if self.summary:
      lines.append(f'Summary: {self.summary}')
    return '\n'.join(lines)


def _is_sanitizer_frame(function: str, module: str) -> bool:
  bare_module = module.rsplit('/', 1)[-1] if module else ''
  if bare_module.startswith(_SANITIZER_MODULES):
    return True
  return function.startswith(_SANITIZER_FRAME_PREFIXES)


def parse_crash_report(text: str) -> CrashReport:
  """Parse a sanitizer crash log into a compact :class:`CrashReport`.

  Handles AddressSanitizer/LeakSanitizer/MemorySanitizer/ThreadSanitizer/
  UndefinedBehaviorSanitizer headers, READ/WRITE access lines, numbered stack
  frames, and the SUMMARY line. Duplicate frames (same function/file/line),
  repeated recursion of the same function (kept at most twice), and sanitizer
  runtime frames are dropped. Unrecognised input yields an empty report.
  """
  text = text or ''
  if not text.strip():
    return CrashReport(raw_chars=len(text))

  symptom = ''
  header_match = _SANITIZER_HEADER_RE.search(text)
  if header_match:
    symptom = f'{header_match.group(1)}: {header_match.group(2)}'
  else:
    ubsan_match = _UBSAN_RUNTIME_RE.search(text)
    if ubsan_match:
      detail = ubsan_match.group(1).strip()
      # Trim trailing sanitizer metadata (e.g. ", object size 4").
      symptom = f'UndefinedBehaviorSanitizer: {detail[:160]}'

  access = ''
  access_match = _ACCESS_RE.search(text)
  if access_match:
    access = f'{access_match.group(1)} of size {access_match.group(2)}'

  summary = ''
  frames: list[CrashFrame] = []
  seen: set[tuple[str, str, int]] = set()
  recursion_count: dict[str, int] = {}
  for raw_line in text.splitlines():
    line = raw_line.rstrip()
    if line.strip().startswith('SUMMARY:'):
      summary = line.strip()
      # The SUMMARY line marks the end of the main crash section.
      break
    if _SECTION_STOP_RE.match(line):
      break
    match = _FRAME_RE.match(line)
    if not match:
      continue
    index = int(match.group(1))
    function = match.group(2)
    tail = match.group(3) or ''

    file_path = ''
    line_no = 0
    loc_match = _FRAME_LOC_RE.search(tail)
    if loc_match:
      file_path = loc_match.group(1)
      line_no = int(loc_match.group(2))
    module = ''
    module_match = _FRAME_MODULE_RE.search(tail)
    if module_match and not file_path:
      module = module_match.group(1)

    if _is_sanitizer_frame(function, module):
      continue
    key = (function, file_path, line_no)
    if key in seen:
      continue
    if recursion_count.get(function, 0) >= 2:
      continue
    seen.add(key)
    recursion_count[function] = recursion_count.get(function, 0) + 1
    frames.append(CrashFrame(index=index, function=function, file=file_path,
                             line=line_no, module=module))

  # UBSan reports have no ASan-style stack; synthesise a frame from the
  # file:line prefix when present so the caller still gets a crash location.
  if not frames and symptom.startswith('UndefinedBehaviorSanitizer'):
    loc_match = _UBSAN_LOC_RE.search(text)
    if loc_match:
      frames.append(CrashFrame(index=0, function='<ubsan>',
                               file=loc_match.group(1),
                               line=int(loc_match.group(2))))

  return CrashReport(symptom=symptom, access=access, frames=tuple(frames),
                     summary=summary, raw_chars=len(text))


# ---------------------------------------------------------------------------
# Parameter-Guided Code Slicing (PGCS-lite)
# ---------------------------------------------------------------------------

_IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
_ASSIGN_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*=(?!=)')
_DECL_RE = re.compile(
    r'\b(?:const\s+)?(?:unsigned\s+|signed\s+)?'
    r'(?:char|short|int|long|float|double|bool|void|auto|size_t|ssize_t|'
    r'u?int(?:8|16|32|64)_t|std::[A-Za-z_]\w*|[A-Za-z_]\w*_t|struct\s+\w+)\s*'
    r'(?:const\s*)?[\*&]*\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*(?:=|;|,|\))')
_ADDR_TAKEN_RE = re.compile(r'&\s*([A-Za-z_][A-Za-z0-9_]*)')

_IDENT_KEYWORDS = frozenset("""
auto break case char const continue default do double else enum extern float
for goto if inline int long register restrict return short signed sizeof static
struct switch typedef union unsigned void volatile while class namespace
template typename public private protected virtual override nullptr nullptr_t
true false NULL nullptr std string vector map set size_t ssize_t int8_t
int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t bool
""".split())


def _identifiers(line: str) -> set[str]:
  """Identifiers on a source line, excluding C/C++ keywords and literals."""
  stripped = line.split('//', 1)[0]
  return {token for token in _IDENT_RE.findall(stripped)
          if token not in _IDENT_KEYWORDS}


def _defined_identifiers(line: str) -> set[str]:
  """Identifiers a line may define or mutate (assignments, decls, &var)."""
  stripped = line.split('//', 1)[0]
  defined = set(_ASSIGN_RE.findall(stripped))
  defined.update(_DECL_RE.findall(stripped))
  defined.update(_ADDR_TAKEN_RE.findall(stripped))
  return {name for name in defined if name not in _IDENT_KEYWORDS}


def _paren_balance(line: str) -> int:
  return line.count('(') - line.count(')')


@dataclass(frozen=True)
class SlicedSource:
  """Result of slicing a driver around its crash sink."""
  text: str
  kept_lines: tuple[int, ...] = ()
  original_lines: int = 0
  original_chars: int = 0
  sliced: bool = False

  @property
  def saved_chars(self) -> int:
    return max(0, self.original_chars - len(self.text))

  def reduction(self) -> float:
    if not self.original_chars:
      return 0.0
    return 1.0 - (len(self.text) / self.original_chars)


def _expand_statement(lines: list[str], index: int) -> set[int]:
  """Keep continuation lines so a multi-line statement is not torn apart."""
  kept = {index}
  balance = _paren_balance(lines[index])
  cursor = index
  while (balance > 0 or lines[cursor].rstrip().endswith('\\')) and (
      cursor + 1 < len(lines)):
    cursor += 1
    kept.add(cursor)
    balance += _paren_balance(lines[cursor])
  return kept


def slice_driver_source(source: str,
                        sink_line: Optional[int] = None,
                        max_lines: int = 60,
                        min_lines: int = 12,
                        extra_keep_lines: Iterable[int] = ()) -> SlicedSource:
  """Backward def-use slice of a fuzz driver around ``sink_line``.

  ``sink_line`` is the 1-based driver line where the crash was observed (from
  the stack frame for ``LLVMFuzzerTestOneInput``). The slice keeps that
  statement, preprocessor lines, the entry-function signature, any
  ``extra_keep_lines`` (e.g. lines flagged by :func:`check_driver`), and every
  earlier statement that defines an identifier transitively needed by the sink
  block. Short drivers, missing/invalid sink lines, and slices that save less
  than 15% of the characters are returned unchanged with ``sliced=False``.
  """
  text = source or ''
  original_chars = len(text)
  lines = text.splitlines()
  original_lines = len(lines)
  unchanged = SlicedSource(text=text, kept_lines=tuple(range(1,
                                                             original_lines + 1)),
                           original_lines=original_lines,
                           original_chars=original_chars, sliced=False)
  if not text.strip() or original_lines <= min_lines:
    return unchanged
  if sink_line is None or not (1 <= int(sink_line) <= original_lines):
    return unchanged

  sink_idx = int(sink_line) - 1
  essential: set[int] = set(_expand_statement(lines, sink_idx))
  for offset in range(len(lines)):
    stripped = lines[offset].lstrip()
    if stripped.startswith('#') or (
        'LLVMFuzzerTestOneInput' in lines[offset] and
        '(' in lines[offset]):
      essential.add(offset)
  for raw_line in extra_keep_lines:
    try:
      idx = int(raw_line) - 1
    except (TypeError, ValueError):
      continue
    if 0 <= idx < original_lines:
      essential.update(_expand_statement(lines, idx))

  seeds: set[str] = set()
  for idx in essential:
    seeds |= _identifiers(lines[idx])

  body: set[int] = set()
  for idx in range(sink_idx, -1, -1):
    if idx in essential or idx in body:
      continue
    line = lines[idx]
    if not line.strip():
      continue
    defined = _defined_identifiers(line)
    if not defined & seeds:
      continue
    expanded = _expand_statement(lines, idx)
    body.update(expanded)
    for exp_idx in expanded:
      seeds |= _identifiers(lines[exp_idx])

  selected = essential | body
  max_lines = max(1, int(max_lines))
  if len(selected) > max_lines:
    anchors = sorted(essential)[:max_lines]
    budget = max_lines - len(anchors)
    extras = sorted(body - essential,
                    key=lambda idx: (abs(idx - sink_idx), idx))
    selected = set(anchors) | set(extras[:max(0, budget)])

  ordered = sorted(selected)
  rendered: list[str] = []
  previous = -1
  for idx in ordered:
    if idx - previous > 1:
      omitted = idx - previous - 1
      rendered.append(f'// ...({omitted} omitted)...')
    rendered.append(lines[idx])
    previous = idx
  if previous < original_lines - 1:
    rendered.append(f'// ...({original_lines - 1 - previous} omitted)...')
  header = f'// [arash-rca] slice {len(ordered)}/{original_lines} lines'
  sliced_text = header + '\n' + '\n'.join(rendered) + '\n'

  if len(sliced_text) >= 0.85 * original_chars:
    return unchanged
  return SlicedSource(text=sliced_text,
                      kept_lines=tuple(idx + 1 for idx in ordered),
                      original_lines=original_lines,
                      original_chars=original_chars, sliced=True)


# ---------------------------------------------------------------------------
# Fuzz Driver-Oriented Checks (FDOC-lite)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DriverFinding:
  """One high-confidence API-misuse signal found in the driver source."""
  rule_id: str
  line: int
  message: str

  def render(self) -> str:
    return f'- [{self.rule_id}] line {self.line}: {self.message}'


_TYPE_BYTES = {
    'char': 1,
    'signed char': 1,
    'unsigned char': 1,
    'uint8_t': 1,
    'int8_t': 1,
    'short': 2,
    'uint16_t': 2,
    'int16_t': 2,
    'int': 4,
    'unsigned int': 4,
    'uint32_t': 4,
    'int32_t': 4,
    'long': 8,
    'long long': 8,
    'uint64_t': 8,
    'int64_t': 8,
}
_FIXED_BUFFER_RE = re.compile(
    r'\b((?:unsigned\s+|signed\s+)?(?:char|short|int|long(?:\s+long)?|'
    r'u?int(?:8|16|32|64)_t))\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]')
_ALLOC_RE = re.compile(
    r'\b([A-Za-z_]\w*)\s*=\s*(?:\([^)]*\)\s*)?'
    r'(?:malloc|calloc|realloc|aligned_alloc|strdup)\s*\(')
_DEREF_RES = (
    re.compile(r'\*\s*([A-Za-z_]\w*)\b'),
    re.compile(r'\b([A-Za-z_]\w*)\s*->'),
    re.compile(r'\b([A-Za-z_]\w*)\s*\['),
)
_COPY_CALL_RE = re.compile(
    r'\b(memcpy|memmove|memset|strncpy|strcpy)\s*\(\s*([A-Za-z_]\w*)\s*,\s*'
    r'([^,]+?)\s*,\s*([^;]+)\)')
_INDEX_RE = re.compile(r'\b([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]')
_UNBOUNDED_COPY_RE = re.compile(
    r'\b(strcpy|strcat|sprintf|vsprintf|gets)\s*\(\s*([A-Za-z_]\w*)\b')
_ENTRY_SIGNATURE_RE = re.compile(
    r'LLVMFuzzerTestOneInput\s*\(([^)]*)\)')


def _strip_comment(line: str) -> str:
  return line.split('//', 1)[0]


def _entry_parameters(function_name: str, source: str) -> tuple[str, ...]:
  match = _ENTRY_SIGNATURE_RE.search(source)
  if not match:
    return ()
  params: list[str] = []
  for part in match.group(1).split(','):
    tokens = [token for token in _IDENT_RE.findall(part)
              if token not in _IDENT_KEYWORDS]
    if tokens:
      params.append(tokens[-1])
  return tuple(params)


def check_driver(source: str) -> tuple[DriverFinding, ...]:
  """Run deterministic, high-confidence driver API-misuse checks.

  Rules (all syntactic, conservative, and explainable):

  * ``ARASH-PRCC-01`` fuzzer input buffer is freed (ownership violation).
  * ``ARASH-PRCC-02`` fuzzer input buffer is written (writability violation).
  * ``ARASH-PRCC-03`` same pointer freed twice without reassignment.
  * ``ARASH-PRCC-04`` pointer dereferenced after free without reassignment.
  * ``ARASH-ERCC-01`` constant-length copy / index overflows a fixed buffer.
  * ``ARASH-ERCC-02`` allocation dereferenced without a NULL check.
  * ``ARASH-ERCC-03`` fuzzer-sized copy into a fixed buffer with no visible
    bound check.
  * ``ARASH-ERCC-04`` fuzzer input buffer indexed at ``Size`` (one past the
    last valid element).
  * ``ARASH-ERCC-05`` fuzzer input indexed at ``Size - k`` with no visible
    ``Size`` guard (underflows to a huge index when ``Size == 0``).
  * ``ARASH-ERCC-06`` unbounded string copy (``strcpy``/``strcat``/``sprintf``/
    ``vsprintf``/``gets``) into a fixed buffer.

  A driver that does none of these yields an empty tuple.
  """
  source = source or ''
  if not source.strip():
    return ()
  lines = source.splitlines()
  code = [_strip_comment(line) for line in lines]
  params = _entry_parameters('LLVMFuzzerTestOneInput', source)
  findings: list[DriverFinding] = []

  buffers: dict[str, tuple[int, int]] = {}  # name -> (elem_count, bytes)
  for line in code:
    for match in _FIXED_BUFFER_RE.finditer(line):
      type_name = ' '.join(match.group(1).split())
      name = match.group(2)
      count = int(match.group(3))
      buffers[name] = (count, count * _TYPE_BYTES.get(type_name, 1))

  # --- property-related checks on the fuzzer input buffer ---
  for param in params:
    escaped = re.escape(param)
    free_re = re.compile(rf'\bfree\s*\(\s*{escaped}\s*\)|'
                         rf'\bdelete(?:\s*\[\s*\])?\s+{escaped}\b')
    write_res = (
        re.compile(rf'\b{escaped}\s*\[[^\]]*\]\s*'
                   r'(?:[+\-*/%&|^]?=|\+\+|--)'),
        re.compile(rf'\*\s*{escaped}\s*=(?!=)'),
        re.compile(rf'\b(?:memcpy|memmove|memset|strcpy|strncpy|sprintf|'
                   rf'snprintf)\s*\(\s*{escaped}\s*,'),
        re.compile(rf'const_cast\s*<[^>]*>\s*\(\s*{escaped}\s*\)'),
    )
    for idx, line in enumerate(code):
      if not line.strip():
        continue
      lineno = idx + 1
      if free_re.search(line):
        findings.append(DriverFinding(
            'ARASH-PRCC-01', lineno,
            f'fuzzer-owned input buffer `{param}` is freed; the driver does '
            'not own this allocation'))
      if any(write.search(line) for write in write_res):
        findings.append(DriverFinding(
            'ARASH-PRCC-02', lineno,
            f'fuzzer-owned input buffer `{param}` is written to; the input '
            'buffer is read-only (buffer-writability violation)'))

  # --- read one element past the fuzzer input: Data[Size] ---
  if len(params) >= 2:
    data_param, size_param = params[0], params[1]
    oob_re = re.compile(
        rf'\b{re.escape(data_param)}\s*\[\s*{re.escape(size_param)}'
        rf'\s*(?:\+\s*\d+\s*)?\]')
    for idx, line in enumerate(code):
      if not line.strip():
        continue
      if oob_re.search(line):
        findings.append(DriverFinding(
            'ARASH-ERCC-04', idx + 1,
            f'`{data_param}[{size_param}]` reads past the end of the fuzzer '
            'input buffer (valid indices are 0..Size-1)'))

  # --- underflow: Data[Size - k] with no Size guard ---
  if len(params) >= 2:
    data_param, size_param = params[0], params[1]
    minus_re = re.compile(
        rf'\b{re.escape(data_param)}\s*\[\s*{re.escape(size_param)}'
        rf'\s*-\s*[1-9]\d*\s*\]')
    guard_re = re.compile(
        rf'(?:\bif\s*\(\s*{re.escape(size_param)}\s*\)|'
        rf'\b{re.escape(size_param)}\s*(?:==|!=|<=|>=|<|>)\s*\d+|'
        rf'\b{re.escape(size_param)}\s*\?|'
        rf'!\s*{re.escape(size_param)}\b)')
    for idx, line in enumerate(code):
      if not line.strip() or not minus_re.search(line):
        continue
      guarded = any(guard_re.search(code[j])
                    for j in range(0, idx + 1))
      if not guarded:
        findings.append(DriverFinding(
            'ARASH-ERCC-05', idx + 1,
            f'`{data_param}[{size_param} - k]` is indexed without a '
            f'{size_param} guard; when {size_param} == 0 the index underflows'))

  # --- double free / use-after-free tracking ---
  freed_at: dict[str, int] = {}
  free_re_any = re.compile(r'\bfree\s*\(\s*([A-Za-z_]\w*)\s*\)|'
                           r'\bdelete(?:\s*\[\s*\])?\s+([A-Za-z_]\w*)\b')
  for idx, line in enumerate(code):
    lineno = idx + 1
    stripped = line.strip()
    if not stripped:
      continue
    for match in free_re_any.finditer(line):
      name = match.group(1) or match.group(2)
      if name in freed_at:
        findings.append(DriverFinding(
            'ARASH-PRCC-03', lineno,
            f'`{name}` is freed again (first free at line {freed_at[name]}) '
            'without being reassigned'))
      else:
        freed_at[name] = lineno
    # Reassignment or NULL-ing clears the freed state for that pointer.
    for name in list(freed_at):
      if re.search(rf'(?<!\*)\b{re.escape(name)}\s*=(?!=)', line):
        freed_at.pop(name, None)
    for name, freed_line in list(freed_at.items()):
      if name in params:
        continue  # already reported as PRCC-01
      if re.search(rf'(\*\s*{re.escape(name)}\b|\b{re.escape(name)}\s*(?:->|\[))',
                   line):
        findings.append(DriverFinding(
            'ARASH-PRCC-04', lineno,
            f'`{name}` is dereferenced after free at line {freed_line}'))

  # --- extent-related checks ---
  for idx, line in enumerate(code):
    lineno = idx + 1
    for match in _COPY_CALL_RE.finditer(line):
      func, target, _src, length = match.groups()
      if target not in buffers:
        continue
      elem_count, capacity = buffers[target]
      length = length.strip()
      if length.isdigit() and int(length) > capacity:
        findings.append(DriverFinding(
            'ARASH-ERCC-01', lineno,
            f'{func} writes {length} bytes into `{target}` which holds '
            f'{capacity} bytes ({elem_count} elements)'))
      elif any(re.search(rf'\b{re.escape(param)}\b', length) for param in params):
        if _has_bound_check(code, idx, target, params):
          continue
        findings.append(DriverFinding(
            'ARASH-ERCC-03', lineno,
            f'{func} copies a fuzzer-controlled length into fixed buffer '
            f'`{target}` with no visible bound check'))
    declared_here = {m.group(2) for m in _FIXED_BUFFER_RE.finditer(line)}
    for match in _UNBOUNDED_COPY_RE.finditer(line):
      func, target = match.group(1), match.group(2)
      if target in buffers and target not in declared_here:
        findings.append(DriverFinding(
            'ARASH-ERCC-06', lineno,
            f'{func} writes an unbounded string into fixed buffer `{target}` '
            f'({buffers[target][1]} bytes); its length is not checked'))
    for match in _INDEX_RE.finditer(line):
      name, index = match.group(1), int(match.group(2))
      if name in declared_here:
        continue
      if name in buffers and index >= buffers[name][0]:
        findings.append(DriverFinding(
            'ARASH-ERCC-01', lineno,
            f'index {index} is out of bounds for `{name}` '
            f'(declared with {buffers[name][0]} elements)'))

  for idx, line in enumerate(code):
    for match in _ALLOC_RE.finditer(line):
      name = match.group(1)
      lineno = idx + 1
      deref_line = None
      for offset in range(idx + 1, min(len(code), idx + 40)):
        if any(deref.search(code[offset]) and name in deref.findall(code[offset])
               for deref in _DEREF_RES):
          deref_line = offset
          break
      if deref_line is None:
        continue
      check_window = range(idx + 1, min(len(code), deref_line + 1))
      checked = any(_is_null_check(code[offset], name) for offset in check_window)
      if not checked:
        findings.append(DriverFinding(
            'ARASH-ERCC-02', lineno,
            f'`{name}` from line {lineno} is dereferenced at line '
            f'{deref_line + 1} without a NULL check'))

  # Stable, duplicate-free ordering.
  unique: list[DriverFinding] = []
  seen: set[tuple[str, int]] = set()
  for finding in sorted(findings, key=lambda f: (f.line, f.rule_id)):
    key = (finding.rule_id, finding.line)
    if key in seen:
      continue
    seen.add(key)
    unique.append(finding)
  return tuple(unique)


def _has_bound_check(code: list[str], copy_idx: int, target: str,
                     params: tuple[str, ...]) -> bool:
  """Look for a visible clamp/size check before a fuzzer-sized copy."""
  for idx in range(max(0, copy_idx - 8), copy_idx):
    line = code[idx]
    if f'sizeof({target})' in line.replace(' ', ''):
      return True
    if re.search(r'\b(?:std::)?min\s*\(', line) or 'clamp' in line:
      return True
    for param in params:
      if re.search(rf'\b{re.escape(param)}\b', line) and re.search(
          r'<=|>=|<|>|==', line):
        return True
  return False


def _is_null_check(line: str, name: str) -> bool:
  escaped = re.escape(name)
  patterns = (
      rf'!\s*{escaped}\b',
      rf'\b{escaped}\s*==\s*(?:NULL|nullptr|0)\b',
      rf'\b(?:NULL|nullptr|0)\s*==\s*{escaped}\b',
      rf'\bassert\s*\(\s*{escaped}\s*\)',
  )
  return any(re.search(pattern, line) for pattern in patterns)


# ---------------------------------------------------------------------------
# Prompt compaction entry point
# ---------------------------------------------------------------------------

def compact_prompt_inputs(run_error: str,
                          driver_source: str,
                          driver_line: Optional[int] = None,
                          max_frames: int = 6) -> tuple[str, str]:
  """Return (crash_report_for_prompt, driver_source_for_prompt).

  If the crash report is unrecognised the original ``run_error`` is returned
  verbatim. Driver findings are appended to the crash block when present, and
  the driver slice always keeps the lines those findings point at.
  """
  report = parse_crash_report(run_error)
  findings = check_driver(driver_source)
  sliced = slice_driver_source(driver_source, sink_line=driver_line,
                               extra_keep_lines=[f.line for f in findings])

  rendered = report.render(max_frames=max_frames)
  if not rendered:
    crash_text = run_error
  else:
    crash_text = rendered
    if findings:
      crash_text += ('\nDeterministic driver checks '
                     '(Arash-style FDOC, heuristic):\n' +
                     '\n'.join(finding.render() for finding in findings))
  return crash_text, sliced.text


#: Environment gate for the crash-analyzer integration; off by default.
ARASH_RCA_ENV = 'OFG_ARASH_RCA'


def arash_rca_enabled() -> bool:
  """True when ``OFG_ARASH_RCA=1`` has opted into compact crash evidence."""
  return os.environ.get(ARASH_RCA_ENV) == '1'


def maybe_compact_prompt_inputs(run_error: str,
                                driver_source: str,
                                driver_line: Optional[int] = None,
                                max_frames: int = 6) -> tuple[str, str]:
  """Env-gated wrapper used by ``agent.crash_analyzer``.

  Returns the inputs unchanged unless ``OFG_ARASH_RCA=1`` is set, so default
  prompt construction keeps its existing behaviour.
  """
  if not arash_rca_enabled():
    return run_error, driver_source
  return compact_prompt_inputs(run_error, driver_source,
                               driver_line=driver_line,
                               max_frames=max_frames)