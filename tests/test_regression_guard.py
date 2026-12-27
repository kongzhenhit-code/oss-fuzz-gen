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
"""Contract tests for the RSI anti-degradation regression guard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from llm_toolkit.regression_guard import (GuardDecision, RegressionGuard,
                                        annealed_edit_budget)
from llm_toolkit.self_improvement_memory import SelfImprovementMemory


# --------------------------- zero-regression gate ---------------------------


def test_improvement_without_regression_is_adopted():
  guard = RegressionGuard(baseline={'build': True, 'runs': False})
  decision = guard.evaluate({'build': True, 'runs': True})
  assert decision.adopt is True
  assert decision.regressions == ()
  assert decision.improvements == ('runs',)
  assert decision.pass_rate_after > decision.pass_rate_before


def test_regression_is_rejected_and_named():
  guard = RegressionGuard(baseline={'build': True, 'runs': True})
  decision = guard.evaluate({'build': True, 'runs': False})
  assert decision.adopt is False
  assert decision.regressions == ('runs',)
  assert 'regression' in decision.reason


def test_missing_check_counts_as_regression():
  # Dropping a check must not be a way to "pass" the guard.
  guard = RegressionGuard(baseline={'build': True, 'coverage': True})
  decision = guard.evaluate({'build': True})
  assert decision.adopt is False
  assert decision.regressions == ('coverage',)


def test_neutral_edit_is_adopted_by_default():
  guard = RegressionGuard(baseline={'build': True, 'runs': True})
  decision = guard.evaluate({'build': True, 'runs': True})
  assert decision.adopt is True
  assert decision.improvements == ()
  assert decision.pass_rate_after == decision.pass_rate_before


def test_new_failing_check_lowers_rate_and_is_rejected_when_gain_required():
  guard = RegressionGuard(baseline={'build': True}, min_pass_rate_gain=0.0)
  # A brand-new failing check is not a regression of an existing one, so with
  # the default neutral policy it is tolerated...
  assert guard.evaluate({'build': True, 'extra': False}).adopt is True
  # ...but demanding progress rejects it: the union check set is only half
  # passing, which cannot clear the required gain. Baseline checks absent from
  # the candidate count as unverified, so both rates use the same denominator.
  strict = RegressionGuard(baseline={'build': True}, min_pass_rate_gain=0.1)
  decision = strict.evaluate({'build': True, 'extra': False})
  assert decision.adopt is False
  assert decision.pass_rate_after == decision.pass_rate_before == 0.5
  assert 'insufficient gain' in decision.reason


def test_min_pass_rate_gain_requires_real_progress():
  guard = RegressionGuard(baseline={'a': True, 'b': False},
                          min_pass_rate_gain=0.2)
  assert guard.evaluate({'a': True, 'b': False}).adopt is False
  assert guard.evaluate({'a': True, 'b': True}).adopt is True


# ------------------------------- edit budget -------------------------------


def test_edit_budget_enforced():
  guard = RegressionGuard(baseline={'build': True}, max_edits=2)
  decision = guard.evaluate({'build': True}, edits_used=3)
  assert decision.adopt is False
  assert 'budget' in decision.reason
  assert decision.edits_used == 3
  assert decision.edit_budget == 2


def test_edit_budget_boundary_is_inclusive():
  guard = RegressionGuard(baseline={'build': True}, max_edits=2)
  assert guard.evaluate({'build': True}, edits_used=2).adopt is True


def test_budget_checked_before_regression():
  guard = RegressionGuard(baseline={'build': True}, max_edits=1)
  decision = guard.evaluate({'build': False}, edits_used=5)
  assert decision.adopt is False
  assert 'budget' in decision.reason


@pytest.mark.parametrize('trial,expected', [(0, 4), (5, 3), (10, 1), (99, 1)])
def test_annealed_budget_decays_and_clamps(trial, expected):
  assert annealed_edit_budget(trial, initial_budget=4, floor=1,
                              horizon=10) == expected


def test_annealed_budget_never_below_floor_and_handles_bad_input():
  assert annealed_edit_budget(-5, initial_budget=4, floor=2, horizon=10) == 4
  assert annealed_edit_budget(3, initial_budget=0, floor=0, horizon=0) >= 1
  assert annealed_edit_budget(2, initial_budget=2, floor=5, horizon=10) >= 1


def test_annealed_budget_is_monotonic_non_increasing():
  budgets = [annealed_edit_budget(i, initial_budget=8, floor=1, horizon=8)
             for i in range(12)]
  assert budgets == sorted(budgets, reverse=True)


# -------------------------------- bootstrap --------------------------------


def test_bootstrap_accepts_all_passing_candidate():
  guard = RegressionGuard()
  decision = guard.evaluate({'build': True, 'runs': True})
  assert decision.adopt is True
  assert 'bootstrap' in decision.reason


def test_bootstrap_rejects_failing_candidate():
  guard = RegressionGuard()
  decision = guard.evaluate({'build': True, 'runs': False})
  assert decision.adopt is False
  assert 'bootstrap' in decision.reason


def test_empty_baseline_and_empty_candidate_is_neutral():
  assert RegressionGuard().evaluate({}).adopt is True


# ------------------------------ misc contract ------------------------------


def test_invalid_check_id_rejected():
  with pytest.raises(ValueError):
    RegressionGuard(baseline={'bad id with spaces': True})


def test_decision_is_deterministic_and_immutable():
  guard = RegressionGuard(baseline={'b': True, 'a': False})
  first = guard.evaluate({'a': True, 'b': True})
  second = guard.evaluate({'b': True, 'a': True})
  assert first == second
  assert isinstance(first, GuardDecision)
  with pytest.raises(Exception):
    first.adopt = False  # type: ignore[misc]


def test_summary_mentions_verdict_and_rates():
  guard = RegressionGuard(baseline={'build': True})
  text = guard.evaluate({'build': False}).summary()
  assert text.startswith('reject:')
  assert 'pass_rate' in text


# ----------------------------- memory bridge -------------------------------


def test_adopted_decision_recorded_as_success(tmp_path):
  memory = SelfImprovementMemory(path=str(tmp_path / 'sim.jsonl'))
  guard = RegressionGuard(baseline={'build': True, 'runs': False})
  decision = guard.evaluate({'build': True, 'runs': True})
  guard.record_decision(memory, decision, modification='widen seed corpus',
                        rationale='reach the parser branch',
                        context={'project': 'libpng'})
  assert len(memory) == 1
  stored = memory.retrieve('widen seed corpus parser', k=1)[0]
  assert stored.outcome == 'success'
  assert stored.context['project'] == 'libpng'
  assert stored.context['guard_adopted'] is True
  assert 'regression_guard' in stored.tags


def test_rejected_decision_recorded_as_failure_with_reason(tmp_path):
  memory = SelfImprovementMemory(path=str(tmp_path / 'sim.jsonl'))
  guard = RegressionGuard(baseline={'build': True, 'runs': True})
  decision = guard.evaluate({'build': True, 'runs': False})
  guard.record_decision(memory, decision, modification='drop the null check',
                        rationale='simplify the driver')
  stored = memory.retrieve('drop null check driver', k=1)[0]
  assert stored.outcome == 'failure'
  assert 'regression' in stored.actual_result
  assert stored.context['guard_adopted'] is False
  # The next trial can retrieve the refusal and avoid repeating it.
  failures = memory.retrieve('drop null check', k=3, outcome_filter='failure')
  assert len(failures) == 1


def test_memory_bridge_survives_reload(tmp_path):
  path = str(tmp_path / 'sim.jsonl')
  guard = RegressionGuard(baseline={'build': True})
  memory = SelfImprovementMemory(path=path)
  guard.record_decision(memory, guard.evaluate({'build': False}),
                        modification='edit A', rationale='r')
  reloaded = SelfImprovementMemory(path=path)
  assert len(reloaded) == 1
  assert reloaded.success_rate() == 0.0
