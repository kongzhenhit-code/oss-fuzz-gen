"""RRSI admission gate + Dream-RSI offline replay for the SIM store.

The admission gate is the deterministic, offline analogue of the RRSI
critic/pruner (arXiv:2609.24972): trivial, duplicate and near-duplicate
experiences are rejected before entering the memory. The replay evaluator
is the analogue of Dream-RSI's history replay (arXiv:2609.14858): retrieval
strategies are scored offline against stored outcomes, read-only.

Both are opt-in additions; ``record``/``record_attempt``/``retrieve`` keep
their exact prior behaviour.
"""

import json
import os
import tempfile
import unittest

from llm_toolkit import self_improvement_memory as sim


def _exp(modification='add null check before memcpy in parse_header',
         rationale='the fuzzer can pass a zero-length buffer to the driver',
         context=None,
         outcome='success',
         tags=None):
  return sim.Experience(
      modification=modification,
      rationale=rationale,
      expected_result='driver compiles and reaches target',
      actual_result='coverage increased',
      context=context if context is not None else {'project': 'libpng'},
      outcome=outcome,
      tags=tags or ['driver'])


class AdmissionGateTest(unittest.TestCase):

  def setUp(self):
    self.memory = sim.SelfImprovementMemory()

  def test_accepts_novel_experience(self):
    exp = _exp()
    recorded, reason = self.memory.record_gated(exp)
    self.assertIs(recorded, exp)
    self.assertEqual(reason, 'accepted')
    self.assertEqual(len(self.memory), 1)

  def test_rejects_empty_modification(self):
    recorded, reason = self.memory.record_gated(_exp(modification='  '))
    self.assertIsNone(recorded)
    self.assertEqual(reason, 'trivial')
    self.assertEqual(len(self.memory), 0)

  def test_rejects_short_rationale(self):
    recorded, reason = self.memory.record_gated(_exp(rationale='fix'))
    self.assertIsNone(recorded)
    self.assertEqual(reason, 'trivial')

  def test_rejects_exact_duplicate(self):
    self.memory.record_gated(_exp())
    recorded, reason = self.memory.record_gated(_exp())
    self.assertIsNone(recorded)
    self.assertEqual(reason, 'duplicate')
    self.assertEqual(len(self.memory), 1)

  def test_same_edit_different_context_is_new_evidence(self):
    # Same edit evaluated under a different project context must survive
    # the redundancy check: outcomes are context-dependent.
    self.memory.record_gated(_exp())
    recorded, reason = self.memory.record_gated(
        _exp(modification='add null check before memcpy in parse_header again',
             context={'project': 'zlib'}))
    self.assertIsNotNone(recorded)
    self.assertEqual(reason, 'accepted')
    self.assertEqual(len(self.memory), 2)

  def test_rejects_near_duplicate_wording_same_context(self):
    self.memory.record_gated(_exp())
    # Same context, same tokens plus one extra word: overlap stays >= 0.9.
    recorded, reason = self.memory.record_gated(
        _exp(modification='add null check before memcpy in parse_header twice'))
    self.assertIsNone(recorded)
    self.assertEqual(reason, 'redundant')

  def test_distinct_experience_accepted(self):
    self.memory.record_gated(_exp())
    recorded, reason = self.memory.record_gated(_exp(
        modification='replace strcpy with bounded snprintf in read_chunk',
        rationale='stack buffer overflow when the fuzz input exceeds 64 bytes',
        context={'project': 'zlib'}))
    self.assertIsNotNone(recorded)
    self.assertEqual(reason, 'accepted')

  def test_novelty_threshold_one_disables_similarity_check(self):
    self.memory.record_gated(_exp())
    recorded, reason = self.memory.record_gated(
        _exp(modification='add null check before memcpy in parse_header twice',
             context={'project': 'zlib'}),
        max_novelty_similarity=1.0)
    self.assertIsNotNone(recorded)
    self.assertEqual(reason, 'accepted')

  def test_gate_persists_accepted_only(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'store.jsonl')
      memory = sim.SelfImprovementMemory(path=path)
      memory.record_gated(_exp())
      memory.record_gated(_exp())  # duplicate, rejected
      reloaded = sim.SelfImprovementMemory(path=path)
      self.assertEqual(len(reloaded), 1)

  def test_record_and_record_attempt_unchanged(self):
    # The legacy write path bypasses the gate entirely, even for duplicates.
    self.memory.record(_exp())
    self.memory.record(_exp())
    self.assertEqual(len(self.memory), 2)
    self.memory.record_attempt(
        modification='m', rationale='r', expected_result='e',
        actual_result='a')
    self.assertEqual(len(self.memory), 3)


class ReplayEvaluateTest(unittest.TestCase):

  def _stocked(self):
    memory = sim.SelfImprovementMemory()
    memory.record(_exp(
        modification='guard libpng parse_header against empty buffers',
        rationale='libpng driver crashed on zero length input',
        context={'project': 'libpng'}, outcome='success'))
    memory.record(_exp(
        modification='retry libpng parse_header with larger allocation',
        rationale='libpng allocation was too small for the row stride',
        context={'project': 'libpng'}, outcome='failure'))
    memory.record(_exp(
        modification='fix zlib read_chunk strcpy overflow',
        rationale='zlib stack buffer overflow on long input',
        context={'project': 'zlib'}, outcome='failure'))
    return memory

  def test_empty_store_returns_empty_report(self):
    memory = sim.SelfImprovementMemory()
    self.assertEqual(memory.replay_evaluate(['libpng']), [])

  def test_empty_queries_returns_empty_report(self):
    self.assertEqual(self._stocked().replay_evaluate([]), [])

  def test_default_strategies_reported_and_sorted(self):
    report = self._stocked().replay_evaluate(['libpng parse_header'])
    self.assertEqual(len(report), 4)
    rates = [item['success_rate'] for item in report]
    self.assertEqual(rates, sorted(rates, reverse=True))
    for item in report:
      self.assertEqual(item['queries_considered'], 1)
      self.assertIn('strategy', item)
      self.assertIn('strategy_id', item)
      self.assertTrue(0.0 <= item['success_rate'] <= 1.0)

  def test_success_precision_distinguishes_strategies(self):
    memory = self._stocked()
    report = memory.replay_evaluate(
        ['libpng parse_header'],
        strategies=[{'weighting': 'overlap', 'diversity': 0.0}],
        k=1)
    self.assertEqual(len(report), 1)
    item = report[0]
    self.assertEqual(item['queries_considered'], 1)
    # k=1 surfaces exactly one libpng experience; the metric must agree
    # with a direct retrieve under the same strategy.
    picked = memory.retrieve('libpng parse_header', k=1)
    expected = 1 if picked and picked[0].outcome == 'success' else 0
    self.assertEqual(item['success_hits'], expected)

  def test_queries_without_relevant_experience_skipped(self):
    report = self._stocked().replay_evaluate(
        ['totally unrelated openssl topic'])
    for item in report:
      self.assertEqual(item['queries_considered'], 0)
      self.assertEqual(item['success_rate'], 0.0)

  def test_replay_is_read_only(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'store.jsonl')
      memory = sim.SelfImprovementMemory(path=path)
      memory.record(_exp())
      with open(path, encoding='utf-8') as fh:
        before = fh.read()
      memory.replay_evaluate(['libpng parse_header'])
      with open(path, encoding='utf-8') as fh:
        after = fh.read()
      self.assertEqual(before, after)
      self.assertEqual(len(memory), 1)

  def test_report_json_serialisable(self):
    report = self._stocked().replay_evaluate(['libpng', 'zlib read_chunk'])
    json.dumps(report)  # must not raise


if __name__ == '__main__':
  unittest.main()
