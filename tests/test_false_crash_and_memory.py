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
"""Tests for the false-crash reducer and the self-improvement memory."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

# Make the repo root importable (llm_toolkit lives at the root).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_toolkit import false_crash_reducer as fcr
from llm_toolkit import self_improvement_memory as sim


class TestFalseCrashReducer(unittest.TestCase):
  """Deterministic driver-induced crash reduction."""

  def setUp(self):
    self.reducer = fcr.FalseCrashReducer()

  def test_intentional_abort_is_driver(self):
    crash = 'ERROR: AddressSanitizer: ABRT on unknown address\n#0 abort()'
    driver = 'void test() { assert(x > 0); abort(); }'
    result = self.reducer.reduce(crash, driver)
    self.assertEqual(result.verdict, fcr.DRIVER)
    self.assertEqual(result.rule_id, 'driver-intentional-abort')
    self.assertTrue(self.reducer.should_auto_dismiss(result))

  def test_null_deref_with_unchecked_alloc_is_driver(self):
    crash = 'SEGV on unknown address 0x000000000000 (pc ...)'
    driver = 'char* p = malloc(n); p[0] = 1;'
    result = self.reducer.reduce(crash, driver)
    self.assertEqual(result.verdict, fcr.DRIVER)
    self.assertEqual(result.rule_id, 'driver-null-deref-unchecked-alloc')

  def test_null_deref_without_driver_evidence_is_undetermined(self):
    # Same crash text but no driver source confirming the defect: do not guess.
    crash = 'SEGV on unknown address 0x000000000000'
    result = self.reducer.reduce(crash, '')
    self.assertEqual(result.verdict, fcr.UNDETERMINED)

  def test_project_hint_never_dismissed(self):
    crash = 'ERROR: AddressSanitizer: ABRT\nabort()'
    driver = 'abort();'
    result = self.reducer.reduce(crash, driver, triage_hint=fcr.PROJECT)
    self.assertEqual(result.verdict, fcr.PROJECT)
    self.assertFalse(result.is_false_crash)
    self.assertFalse(self.reducer.should_auto_dismiss(result))

  def test_unknown_crash_is_undetermined(self):
    result = self.reducer.reduce('heap-buffer-overflow in project_func', '')
    self.assertEqual(result.verdict, fcr.UNDETERMINED)

  def test_upstream_driver_hint_respected(self):
    result = self.reducer.reduce('some novel crash', '', triage_hint=fcr.DRIVER)
    self.assertEqual(result.verdict, fcr.DRIVER)

  def test_leak_low_confidence_not_auto_dismissed(self):
    crash = 'LeakSanitizer: detected memory leaks'
    driver = 'void* p = malloc(10);'
    result = self.reducer.reduce(crash, driver)
    self.assertEqual(result.verdict, fcr.DRIVER)
    self.assertFalse(self.reducer.should_auto_dismiss(result))

  def test_run_result_adapter_duck_typed(self):
    class FakeRun:
      run_error = 'ERROR: AddressSanitizer: ABRT\nabort()'
      fuzz_target_source = 'abort();'

    result = fcr.reduce_run_result(FakeRun())
    self.assertEqual(result.verdict, fcr.DRIVER)

  def test_to_dict_roundtrip(self):
    result = self.reducer.reduce('ABRT abort()', 'abort();')
    data = result.to_dict()
    self.assertEqual(data['verdict'], fcr.DRIVER)
    self.assertIn('rule_id', data)


class TestSelfImprovementMemory(unittest.TestCase):
  """Structured, retrievable improvement memory."""

  def test_record_and_len(self):
    mem = sim.SelfImprovementMemory()
    mem.record_attempt('add null check', 'malloc may return null',
                       'no SEGV', 'crash gone', outcome='success',
                       context={'project': 'libpng'})
    self.assertEqual(len(mem), 1)
    self.assertAlmostEqual(mem.success_rate(), 1.0)

  def test_retrieve_relevance(self):
    mem = sim.SelfImprovementMemory()
    mem.record_attempt('guard malloc null', 'unchecked allocation',
                       'avoid SEGV', 'fixed null deref', outcome='success',
                       context={'project': 'libpng'}, tags=['null', 'malloc'])
    mem.record_attempt('increase coverage', 'add more seeds',
                       'higher coverage', 'coverage up', outcome='success',
                       context={'project': 'zlib'}, tags=['coverage'])
    hits = mem.retrieve('null pointer malloc crash in libpng', k=1)
    self.assertEqual(len(hits), 1)
    self.assertIn('malloc', hits[0].modification)

  def test_context_filter(self):
    mem = sim.SelfImprovementMemory()
    mem.record_attempt('fix A', 'r', 'e', 'a', context={'project': 'libpng'})
    mem.record_attempt('fix B', 'r', 'e', 'a', context={'project': 'zlib'})
    hits = mem.retrieve('fix', k=5, context_filter={'project': 'zlib'})
    self.assertEqual(len(hits), 1)
    self.assertEqual(hits[0].context['project'], 'zlib')

  def test_outcome_filter(self):
    mem = sim.SelfImprovementMemory()
    mem.record_attempt('good fix', 'r', 'e', 'a', outcome='success')
    mem.record_attempt('bad fix', 'r', 'e', 'a', outcome='failure')
    hits = mem.retrieve('fix', k=5, outcome_filter='failure')
    self.assertEqual(len(hits), 1)
    self.assertEqual(hits[0].outcome, 'failure')

  def test_persistence_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'sim.jsonl')
      mem = sim.SelfImprovementMemory(path=path)
      mem.record_attempt('persisted fix', 'rationale', 'expected', 'actual',
                         outcome='success', context={'project': 'curl'},
                         tags=['heap'])
      reloaded = sim.SelfImprovementMemory(path=path)
      self.assertEqual(len(reloaded), 1)
      hits = reloaded.retrieve('persisted heap fix curl', k=1)
      self.assertEqual(len(hits), 1)
      self.assertEqual(hits[0].modification, 'persisted fix')

  def test_corrupt_line_skipped(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'sim.jsonl')
      with open(path, 'w', encoding='utf-8') as fh:
        fh.write('not-json\n')
        fh.write('{"modification": "ok", "rationale": "r", '
                 '"expected_result": "e", "actual_result": "a"}\n')
      mem = sim.SelfImprovementMemory(path=path)
      self.assertEqual(len(mem), 1)

  def test_render_context_block(self):
    mem = sim.SelfImprovementMemory()
    exp = mem.record_attempt('fix', 'because', 'expect', 'actual',
                             outcome='failure', context={'project': 'x'})
    block = mem.render_context([exp])
    self.assertIn('<self_improvement_memory>', block)
    self.assertIn('outcome=failure', block)
    self.assertIn('modification: fix', block)

  def test_render_empty(self):
    mem = sim.SelfImprovementMemory()
    self.assertEqual(mem.render_context([]), '')

  def test_max_entries_cap(self):
    mem = sim.SelfImprovementMemory(max_entries=3)
    for i in range(10):
      mem.record_attempt(f'fix {i}', 'r', 'e', 'a')
    self.assertEqual(len(mem), 3)

  def test_experience_dict_roundtrip(self):
    exp = sim.Experience('m', 'r', 'e', 'a', context={'k': 'v'},
                         outcome='success', tags=['t'])
    restored = sim.Experience.from_dict(exp.to_dict())
    self.assertEqual(restored.modification, 'm')
    self.assertEqual(restored.context, {'k': 'v'})
    self.assertEqual(restored.tags, ['t'])


if __name__ == '__main__':
  unittest.main()
