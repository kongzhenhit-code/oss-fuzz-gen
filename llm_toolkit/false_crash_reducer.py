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
"""Deterministic false-crash reduction for LLM-generated fuzz drivers.

LLM-generated fuzz drivers crash for two very different reasons: a genuine bug
in the *project under test*, or a defect in the *generated driver itself* (a
null dereference on an unchecked allocation, an out-of-bounds read because the
driver fed a buffer smaller than the API requires, a use-after-free in the
driver's own teardown, a leak the driver introduced, or an intentional
``abort()``/``assert()`` the driver wrote). The upstream LLM triager
(:mod:`llm_toolkit.crash_triager`) already distinguishes ``DRIVER`` from
``PROJECT``, but it is probabilistic and expensive. This module adds a cheap,
reproducible, *deterministic* first pass — inspired by the FalseCrashReducer
line of work (arXiv:2510.02185) — that recognises the well-known driver-induced
crash signatures before any model is queried.

Design principles
-----------------
* **Never suppress a real project bug.** A signature only fires when the crash
  evidence points at the driver, not the project. Ambiguous evidence yields
  ``UNDETERMINED`` so the LLM triager / crash analyzer still runs. Reducing false
  positives must not introduce false negatives.
* **Explainable.** Every reduction carries the matched rule id and a human
  readable reason, so a SOC/fuzz operator can audit *why* a crash was dismissed.
* **Pure and offline.** No network, no model, no container. It operates on the
  crash text and the driver source already available in ``RunResult``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# Verdicts mirror the upstream TriageResult vocabulary so the two layers compose.
DRIVER = 'DRIVER'
PROJECT = 'PROJECT'
UNDETERMINED = 'UNDETERMINED'


@dataclass(frozen=True)
class ReductionRule:
  """One deterministic driver-induced crash signature."""
  rule_id: str
  # Regex matched against the crash text (sanitizer report / stacktrace).
  crash_pattern: str
  # Optional regex that must ALSO match the driver source to confirm the defect
  # lives in the driver. When None, the crash pattern alone is sufficient.
  driver_pattern: Optional[str] = None
  reason: str = ''
  # Confidence in [0, 1]; high-confidence rules may auto-dismiss, low ones only
  # annotate for the downstream LLM.
  confidence: float = 0.9


# Order matters: more specific rules first. Each pattern is intentionally narrow
# to avoid catching genuine project bugs.
_DEFAULT_RULES: tuple[ReductionRule, ...] = (
    ReductionRule(
        rule_id='driver-null-deref-unchecked-alloc',
        crash_pattern=r'SEGV on unknown address 0x0+|null pointer dereference',
        driver_pattern=r'\b(malloc|calloc|realloc|new)\s*\([^)]*\)\s*;',
        reason='Driver dereferences an allocation without a null check; the '
               'fault is in the generated driver, not the project.',
        confidence=0.85,
    ),
    ReductionRule(
        rule_id='driver-oob-small-buffer',
        crash_pattern=r'heap-buffer-overflow|stack-buffer-overflow',
        driver_pattern=r'\b(uint8_t|char|unsigned char)\s+\w+\[\s*(1|2|4|8|16)\s*\]',
        reason='Driver feeds a fixed tiny buffer to an API that reads more; '
               'out-of-bounds access originates in the driver harness.',
        confidence=0.8,
    ),
    ReductionRule(
        rule_id='driver-use-after-free-teardown',
        crash_pattern=r'heap-use-after-free',
        driver_pattern=r'\bfree\s*\([^)]*\)\s*;[\s\S]{0,200}\bfree\s*\(',
        reason='Driver double-frees or uses memory after its own teardown '
               'free(); the lifetime bug is in the driver.',
        confidence=0.8,
    ),
    ReductionRule(
        rule_id='driver-intentional-abort',
        crash_pattern=r'ABRT|SIGABRT|abort\(\)|assertion.*failed',
        driver_pattern=r'\b(abort|assert|__builtin_trap)\s*\(',
        reason='Driver explicitly aborts/asserts; this is an intentional '
               'driver-side termination, not a project vulnerability.',
        confidence=0.95,
    ),
    ReductionRule(
        rule_id='driver-leak',
        crash_pattern=r'LeakSanitizer|detected memory leaks',
        driver_pattern=r'\b(malloc|calloc|new)\s*\(',
        reason='Leak reported in driver-allocated memory; a driver hygiene '
               'issue rather than a security-relevant project bug.',
        confidence=0.7,
    ),
    ReductionRule(
        rule_id='driver-calls-exit',
        crash_pattern=r'fuzz target exited',
        driver_pattern=r'\b(exit|_exit|quick_exit)\s*\(',
        reason='Generated driver calls exit()/_exit()/quick_exit(), which '
               'terminates the libFuzzer process; this is a driver defect, '
               'not a project crash.',
        confidence=0.9,
    ),
    ReductionRule(
        rule_id='driver-infinite-loop',
        crash_pattern=r'timeout after|slow-unit|timeout:|timed out',
        driver_pattern=r'while\s*\(\s*(?:1|true)\s*\)|for\s*\(\s*;\s*;\s*\)',
        reason='libFuzzer timeout with an unbounded loop (while(1)/for(;;)) in '
               'the driver; likely a driver-side hang. Low confidence so the '
               'LLM triager still checks for a genuine project-side hang.',
        confidence=0.55,
    ),
    ReductionRule(
        rule_id='driver-unbounded-allocation',
        crash_pattern=r'allocation-size-too-big|out-of-memory|'
                      r'requested allocation size .* exceeds',
        driver_pattern=r'\b(malloc|calloc|realloc|new)\s*\(',
        reason='Huge or OOM allocation after a driver-performed allocation; '
               'likely a driver-controlled size with no bound. Low confidence '
               'so the LLM triager still checks for a real project-side '
               'integer overflow.',
        confidence=0.6,
    ),
    ReductionRule(
        rule_id='driver-strlen-unterminated-input',
        crash_pattern=r'(?:heap|stack|global)-buffer-overflow[\s\S]{0,2000}'
                      r'(?:strlen|char_traits<char>::length)|'
                      r'(?:strlen|char_traits<char>::length)[\s\S]{0,2000}'
                      r'(?:heap|stack|global)-buffer-overflow',
        driver_pattern=r'\bstrlen\s*\(\s*(?:\([^)]*\)\s*)?Data\b|'
                       r'\bstd::string\s+[A-Za-z_]\w*\s*\(\s*'
                       r'(?:\([^)]*\)\s*)?Data\s*\)',
        reason='Overflow reported in strlen()/char_traits::length() while the '
               'driver passes the unterminated libFuzzer input buffer Data to '
               'strlen or a single-argument std::string without Size '
               '(ARASH-ERCC-07); the over-read originates in the driver, not '
               'the project.',
        confidence=0.85,
    ),
    ReductionRule(
        rule_id='driver-nul-string-api-unterminated-input',
        crash_pattern=r'(?:heap|stack|global)-buffer-overflow[\s\S]{0,2000}'
                      r'(?:__interceptor_)?(?:strdup|strcmp|strstr|strchr|'
                      r'strrchr|strcpy|strcat|stpcpy)\b|'
                      r'(?:__interceptor_)?(?:strdup|strcmp|strstr|strchr|'
                      r'strrchr|strcpy|strcat|stpcpy)\b[\s\S]{0,2000}'
                      r'(?:heap|stack|global)-buffer-overflow|'
                      r'(?:heap|stack|global)-buffer-overflow[\s\S]{0,2000}'
                      r'char_traits<char>::length|'
                      r'char_traits<char>::length[\s\S]{0,2000}'
                      r'(?:heap|stack|global)-buffer-overflow',
        driver_pattern=r'\bstrdup\s*\(\s*(?:\([^)]*\)\s*)?Data\b|'
                       r'\b(?:strcpy|strcat|stpcpy)\s*\([^,;\n]+,\s*'
                       r'(?:\([^)]*\)\s*)?Data\b|'
                       r'\b(?:strcmp|strstr|strchr|strrchr)\s*\([^;\n]*'
                       r'(?:\([^)]*\)\s*)?Data\b|'
                       r'\bstd::string_view\s+[A-Za-z_]\w*\s*\(\s*'
                       r'(?:\([^)]*\)\s*)?Data\s*\)|'
                       r'\bstd::(?:string|string_view)\s+[A-Za-z_]\w*\s*=\s*'
                       r'(?:\([^)]*\)\s*)?Data\b',
        reason='Overflow reported in a NUL-terminated string API (strdup/'
               'strcmp/strstr/strchr/strrchr/strcpy/strcat/stpcpy/'
               'char_traits::length) while the driver passes the unterminated '
               'libFuzzer input buffer Data to that API or to a single-'
               'argument std::string/std::string_view; the over-read '
               'originates in the driver, not the project (ARASH-ERCC-07).',
        confidence=0.8,
    ),
)


@dataclass
class Reduction:
  """Outcome of reducing one crash."""
  verdict: str  # DRIVER | PROJECT | UNDETERMINED
  rule_id: str = ''
  reason: str = ''
  confidence: float = 0.0
  matched_rules: list[str] = field(default_factory=list)

  @property
  def is_false_crash(self) -> bool:
    return self.verdict == DRIVER

  def to_dict(self) -> dict:
    return {
        'verdict': self.verdict,
        'rule_id': self.rule_id,
        'reason': self.reason,
        'confidence': self.confidence,
        'matched_rules': list(self.matched_rules),
    }


class FalseCrashReducer:
  """Deterministic first-pass filter for driver-induced false crashes."""

  def __init__(self,
               rules: tuple[ReductionRule, ...] = _DEFAULT_RULES,
               auto_dismiss_threshold: float = 0.8) -> None:
    self._rules = rules
    self._auto_dismiss_threshold = auto_dismiss_threshold

  def reduce(self,
             crash_text: str,
             driver_source: str = '',
             triage_hint: str = '') -> Reduction:
    """Classify a crash using deterministic signatures.

    Args:
      crash_text: sanitizer report / stacktrace / run_error text.
      driver_source: the generated fuzz driver source, used to confirm the
        defect lives in the driver.
      triage_hint: optional upstream LLM verdict (DRIVER/PROJECT/'-'). A
        confident PROJECT hint is respected so we never override a real bug.

    Returns:
      A :class:`Reduction`. ``UNDETERMINED`` means "let the LLM decide".
    """
    text = crash_text or ''
    src = driver_source or ''

    # Respect an explicit upstream PROJECT verdict: never dismiss a real bug.
    if triage_hint == PROJECT:
      return Reduction(verdict=PROJECT, reason='Upstream triage marked PROJECT.')

    matched: list[ReductionRule] = []
    for rule in self._rules:
      if not re.search(rule.crash_pattern, text, re.IGNORECASE):
        continue
      if rule.driver_pattern is not None:
        if not src or not re.search(rule.driver_pattern, src):
          continue
      matched.append(rule)

    if not matched:
      # No driver signature. If upstream already said DRIVER, trust it;
      # otherwise leave it to the LLM rather than guessing PROJECT.
      if triage_hint == DRIVER:
        return Reduction(verdict=DRIVER,
                         reason='Upstream triage marked DRIVER.',
                         confidence=0.6)
      return Reduction(verdict=UNDETERMINED,
                       reason='No deterministic driver signature matched.')

    best = max(matched, key=lambda r: r.confidence)
    return Reduction(
        verdict=DRIVER,
        rule_id=best.rule_id,
        reason=best.reason,
        confidence=best.confidence,
        matched_rules=[r.rule_id for r in matched],
    )

  def should_auto_dismiss(self, reduction: Reduction) -> bool:
    """True only for high-confidence driver-induced crashes."""
    return (reduction.verdict == DRIVER and
            reduction.confidence >= self._auto_dismiss_threshold)


def reduce_run_result(run_result,
                      triage_hint: str = '',
                      reducer: Optional[FalseCrashReducer] = None) -> Reduction:
  """Convenience adapter for an :class:`experiment.results.RunResult`-like object.

  Duck-typed so this module stays importable without the heavy experiment
  dependencies; it only reads ``run_error`` and ``fuzz_target_source``.
  """
  reducer = reducer or FalseCrashReducer()
  crash_text = getattr(run_result, 'run_error', '') or ''
  driver_source = getattr(run_result, 'fuzz_target_source', '') or ''
  return reducer.reduce(crash_text, driver_source, triage_hint)
