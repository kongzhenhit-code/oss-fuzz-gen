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
"""Regression guard for recursive self-improvement of fuzz drivers.

Recursive Self-Improvement (RSI) lets an agent edit its own harness/driver and
keep the edits that look better. The failure mode is *degradation*: an edit that
improves the metric the agent is watching quietly breaks something it was not
watching, and the loop ratchets downwards. Two lines of work motivate this
module:

* Regularized RSI (arXiv:2609.24972) reports that self-improvement overfits —
  in-distribution gains can vanish out-of-distribution — and constrains the
  proposer with an annealed edit budget so a single step cannot rewrite
  everything at once.
* Google's GUARD work on self-improving agent harnesses (reported 2026-12) adds
  an explicit anti-degradation check around harness self-modification.

This module is the deterministic, offline half of that idea: before an
improvement is *kept*, re-run a fixed check set and refuse the edit if any
previously passing check now fails. It deliberately does not call a model and
does not decide what "better" means — the caller supplies check results, the
guard only enforces "not worse, and not too big a step".

Design principles
-----------------
* **Zero-regression hard gate.** A check that passed in the baseline must still
  pass. A check that is *missing* from the candidate results counts as a
  regression: silently dropping a check is how degradation hides.
* **Bounded steps.** ``max_edits`` caps how many modifications one accepted step
  may contain; :func:`annealed_edit_budget` shrinks that cap as the loop
  progresses, so late steps are small and auditable.
* **Auditable refusals.** Every decision carries a human-readable reason and the
  exact regressed check ids, so a refusal can be recorded as a *failure*
  experience in the self-improvement memory rather than lost.
* **Pure and offline.** Standard library only; no network, no model, no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle.
  from llm_toolkit.self_improvement_memory import SelfImprovementMemory

_CHECK_ID_RE = re.compile(r'^[A-Za-z0-9_.:/-]+$')


def _pass_rate(results: Mapping[str, bool]) -> float:
  """Fraction of checks passing; an empty check set scores 0.0, not 1.0."""
  if not results:
    return 0.0
  return sum(1 for passed in results.values() if passed) / len(results)


def annealed_edit_budget(trial_index: int,
                         initial_budget: int = 4,
                         floor: int = 1,
                         horizon: int = 10) -> int:
  """Linearly anneal the per-step edit budget (RRSI-style bounded proposer).

  Early trials may make larger edits; later trials are restricted to small,
  reviewable ones. The budget decays linearly from ``initial_budget`` at trial 0
  to ``floor`` at ``horizon`` and never goes below ``floor``.

  Args:
    trial_index: zero-based improvement trial number; negatives are clamped to 0.
    initial_budget: edit allowance for the first trial (>= 1).
    floor: minimum allowance, always >= 1 so the loop can still make progress.
    horizon: number of trials over which to anneal (>= 1).
  """
  initial_budget = max(1, int(initial_budget))
  floor = max(1, min(int(floor), initial_budget))
  horizon = max(1, int(horizon))
  index = max(0, int(trial_index))
  if index >= horizon:
    return floor
  remaining = initial_budget - floor
  return floor + int(round(remaining * (1.0 - index / horizon)))


@dataclass(frozen=True)
class GuardDecision:
  """Outcome of vetting one candidate improvement. Immutable and auditable."""
  adopt: bool
  reason: str
  regressions: tuple[str, ...] = ()
  improvements: tuple[str, ...] = ()
  pass_rate_before: float = 0.0
  pass_rate_after: float = 0.0
  edits_used: int = 0
  edit_budget: int = 0

  def summary(self) -> str:
    """One-line rendering suitable for logs and memory records."""
    verdict = 'adopt' if self.adopt else 'reject'
    return (f'{verdict}: {self.reason} '
            f'(pass_rate {self.pass_rate_before:.3f} -> '
            f'{self.pass_rate_after:.3f}, '
            f'edits {self.edits_used}/{self.edit_budget})')


@dataclass
class RegressionGuard:
  """Refuse self-improvement steps that regress a fixed baseline check set.

  Args:
    baseline: mapping of check id -> whether it passed *before* the edit.
    max_edits: maximum number of modifications one accepted step may contain.
    min_pass_rate_gain: required improvement in overall pass rate. The default
      0.0 accepts neutral edits (no regression); set > 0 to demand progress.
  """
  baseline: dict[str, bool] = field(default_factory=dict)
  max_edits: int = 1
  min_pass_rate_gain: float = 0.0

  def __post_init__(self) -> None:
    self.baseline = {str(k): bool(v) for k, v in dict(self.baseline).items()}
    self.max_edits = max(1, int(self.max_edits))
    self.min_pass_rate_gain = max(0.0, float(self.min_pass_rate_gain))
    for check_id in self.baseline:
      if not _CHECK_ID_RE.match(check_id):
        raise ValueError(f'invalid check id: {check_id!r}')

  def evaluate(self,
               candidate: Mapping[str, bool],
               edits_used: int = 1) -> GuardDecision:
    """Decide whether to keep a candidate edit.

    Args:
      candidate: check id -> whether it passes *after* the edit. Checks absent
        from this mapping are treated as failures (unverified == not passing).
      edits_used: how many discrete modifications the candidate bundles.
    """
    results = {str(k): bool(v) for k, v in dict(candidate).items()}
    edits_used = max(0, int(edits_used))
    # Score over the union so a newly added failing check cannot hide.
    all_ids = sorted(set(self.baseline) | set(results))
    before = {cid: self.baseline.get(cid, False) for cid in all_ids}
    after = {cid: results.get(cid, False) for cid in all_ids}
    rate_before = _pass_rate(before)
    rate_after = _pass_rate(after)

    regressions = tuple(cid for cid in all_ids if before[cid] and not after[cid])
    improvements = tuple(cid for cid in all_ids
                         if not before[cid] and after[cid])

    def decision(adopt: bool, reason: str) -> GuardDecision:
      return GuardDecision(
          adopt=adopt,
          reason=reason,
          regressions=regressions,
          improvements=improvements,
          pass_rate_before=rate_before,
          pass_rate_after=rate_after,
          edits_used=edits_used,
          edit_budget=self.max_edits,
      )

    if edits_used > self.max_edits:
      return decision(
          False,
          f'edit budget exceeded: {edits_used} edits > allowance '
          f'{self.max_edits}; split the change into smaller steps')

    if not self.baseline:
      # Bootstrap: nothing to regress, but do not adopt a candidate that is
      # already failing — that would seed the loop with a broken baseline.
      if results and not all(results.values()):
        failing = sorted(cid for cid, ok in results.items() if not ok)
        return decision(
            False,
            'bootstrap rejected: candidate checks fail with no baseline to '
            f'compare against ({", ".join(failing)})')
      return decision(True, 'bootstrap accepted: no baseline, all checks pass')

    if regressions:
      return decision(
          False,
          'regression detected: previously passing checks now fail or are '
          f'unverified ({", ".join(regressions)})')

    if rate_after + 1e-9 < rate_before + self.min_pass_rate_gain:
      return decision(
          False,
          f'insufficient gain: pass rate {rate_after:.3f} does not reach '
          f'{rate_before + self.min_pass_rate_gain:.3f} required by '
          f'min_pass_rate_gain={self.min_pass_rate_gain}')

    if improvements:
      return decision(
          True,
          f'no regression and {len(improvements)} check(s) newly passing '
          f'({", ".join(improvements)})')
    return decision(True, 'no regression; pass rate held steady')

  # --------------------------- memory bridge ----------------------------

  def record_decision(self,
                      memory: 'SelfImprovementMemory',
                      decision: GuardDecision,
                      modification: str,
                      rationale: str,
                      expected_result: str = '',
                      context: Optional[dict] = None,
                      tags: Optional[list[str]] = None):
    """Record the verdict in the self-improvement memory.

    A refused edit is stored as a ``failure`` experience with the guard's reason
    as the actual result, so the next trial retrieves it and does not retry the
    same degrading change. An adopted edit is stored as ``success``.
    """
    merged_context = dict(context or {})
    merged_context.setdefault('guard_adopted', decision.adopt)
    merged_context.setdefault('guard_pass_rate_before',
                              round(decision.pass_rate_before, 6))
    merged_context.setdefault('guard_pass_rate_after',
                              round(decision.pass_rate_after, 6))
    merged_tags = list(tags or [])
    if 'regression_guard' not in merged_tags:
      merged_tags.append('regression_guard')
    return memory.record_attempt(
        modification=modification,
        rationale=rationale,
        expected_result=expected_result or 'no regression on the baseline check set',
        actual_result=decision.summary(),
        outcome='success' if decision.adopt else 'failure',
        context=merged_context,
        tags=merged_tags,
    )
