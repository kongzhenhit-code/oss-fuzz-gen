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
"""Self-Improvement Memory (SIM) for recursive fuzz-driver improvement.

Recursive Self-Improvement (RSI) research from Google — Dream-RSI
(arXiv:2609.14858), Regularized RSI (arXiv:2609.24972) and the CRSI + SIM line
of work — shows that an agent improves *across* trials only when it carries
forward a structured memory of *why* it changed something, what it *expected*,
what *actually* happened, and in what *context* the change was evaluated.
Without that memory each trial starts cold and repeats the same mistakes.

This module gives oss-fuzz-gen that memory. It records one
:class:`Experience` per improvement attempt (a driver edit, a triage decision,
a coverage fix), persists them to a JSON-lines store, and retrieves the most
relevant prior experiences to inject into the next prompt. The retrieval is a
transparent, dependency-free token-overlap ranker (regularized so a single
shared keyword cannot dominate), keeping the loop reproducible and auditable.

Design principles
-----------------
* **Structured, not a chat log.** Each experience keeps modification rationale,
  expected result, actual result and evaluation context as separate fields, so
  the agent can reason about *outcomes* rather than re-reading prose.
* **Outcome-aware.** Successes and failures are both retained; a failed attempt
  with a clear reason is as valuable as a success (it prunes the search space).
* **Pure and offline.** Standard library only; no model or network needed to
  store or retrieve. The LLM consumes the rendered context, it does not own it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

_TOKEN_RE = re.compile(r'[a-z0-9_]+')
# Common words that carry no retrieval signal.
_STOPWORDS = frozenset({
    'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'on', 'for', 'with', 'is',
    'was', 'it', 'this', 'that', 'as', 'at', 'by', 'be', 'not', 'no', 'do',
    'does', 'did', 'but', 'if', 'then', 'so', 'we', 'our', 'i', 'you', 'they',
})


def _tokens(text: str) -> set[str]:
  return {t for t in _TOKEN_RE.findall((text or '').lower())
          if t not in _STOPWORDS and len(t) > 1}


@dataclass
class Experience:
  """One structured improvement attempt, à la CRSI/SIM."""
  # What was changed and why.
  modification: str
  rationale: str
  # What the agent predicted vs. what actually happened.
  expected_result: str
  actual_result: str
  # Evaluation context: project, target function, sanitizer, trial, etc.
  context: dict = field(default_factory=dict)
  outcome: str = 'unknown'  # success | failure | unknown
  timestamp: float = field(default_factory=time.time)
  tags: list[str] = field(default_factory=list)

  def to_dict(self) -> dict:
    return asdict(self)

  @classmethod
  def from_dict(cls, data: dict) -> 'Experience':
    known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in data.items() if k in known})

  def searchable_text(self) -> str:
    parts = [
        self.modification, self.rationale, self.expected_result,
        self.actual_result, ' '.join(self.tags),
        ' '.join(f'{k} {v}' for k, v in self.context.items()),
    ]
    return ' '.join(parts)


class SelfImprovementMemory:
  """A persistent, retrievable store of improvement experiences."""

  def __init__(self, path: Optional[str] = None, max_entries: int = 1000):
    self._path = path
    self._max_entries = max_entries
    self._entries: list[Experience] = []
    if path and os.path.exists(path):
      self._load()

  # ----------------------------- persistence ----------------------------

  def _load(self) -> None:
    with open(self._path, encoding='utf-8') as fh:
      for line in fh:
        line = line.strip()
        if not line:
          continue
        try:
          self._entries.append(Experience.from_dict(json.loads(line)))
        except (json.JSONDecodeError, TypeError):
          # Skip corrupt lines rather than failing the whole loop.
          continue
    self._entries = self._entries[-self._max_entries:]

  def _flush(self) -> None:
    if not self._path:
      return
    os.makedirs(os.path.dirname(self._path) or '.', exist_ok=True)
    tmp = self._path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
      for exp in self._entries[-self._max_entries:]:
        fh.write(json.dumps(exp.to_dict(), ensure_ascii=False) + '\n')
    os.replace(tmp, self._path)

  # ------------------------------- writing ------------------------------

  def record(self, experience: Experience) -> None:
    self._entries.append(experience)
    if len(self._entries) > self._max_entries:
      self._entries = self._entries[-self._max_entries:]
    self._flush()

  def record_attempt(self,
                     modification: str,
                     rationale: str,
                     expected_result: str,
                     actual_result: str,
                     outcome: str = 'unknown',
                     context: Optional[dict] = None,
                     tags: Optional[list[str]] = None) -> Experience:
    exp = Experience(
        modification=modification,
        rationale=rationale,
        expected_result=expected_result,
        actual_result=actual_result,
        outcome=outcome,
        context=context or {},
        tags=tags or [],
    )
    self.record(exp)
    return exp

  # --------------------- RRSI admission gate (opt-in) --------------------

  def record_gated(self,
                   experience: Experience,
                   max_novelty_similarity: float = 0.9,
                   min_rationale_chars: int = 10) -> tuple[Optional[Experience],
                                                          str]:
    """RRSI-style critic/pruner admission gate (arXiv:2609.24972).

    Regularized RSI prunes proposals that are trivial, redundant or too
    costly before they enter the self-improvement loop. This deterministic,
    offline analogue guards the memory store itself:

    * ``duplicate`` — an experience with the same modification and context
      is already stored (exact match, checked oldest-first);
    * ``trivial`` — modification empty or rationale shorter than
      ``min_rationale_chars`` (no reusable signal);
    * ``redundant`` — regularized token overlap with an existing experience
      at or above ``max_novelty_similarity`` (near-duplicate edit).

    On rejection nothing is written and the reason is returned for audit.
    On admission this behaves exactly like :meth:`record`. Default callers
    keep using :meth:`record` / :meth:`record_attempt` unchanged.
    """
    modification = (experience.modification or '').strip()
    rationale = (experience.rationale or '').strip()
    if not modification or len(rationale) < min_rationale_chars:
      return None, 'trivial'
    for existing in self._entries:
      if (existing.modification == experience.modification
          and existing.context == experience.context):
        return None, 'duplicate'
    if max_novelty_similarity < 1.0:
      tokens = _tokens(experience.searchable_text())
      if tokens:
        for existing in self._entries:
          # The same edit evaluated in a *different* context is new
          # evidence, not redundancy (SIM is outcome- and context-aware).
          if existing.context != experience.context:
            continue
          other = _tokens(existing.searchable_text())
          if not other:
            continue
          import math
          overlap = len(tokens & other) / math.sqrt(len(tokens) * len(other))
          if overlap >= max_novelty_similarity:
            return None, 'redundant'
    self.record(experience)
    return experience, 'accepted'

  # ------------------- Dream-RSI offline replay (opt-in) ------------------

  def replay_evaluate(self,
                      queries: list[str],
                      strategies: Optional[list[dict]] = None,
                      k: int = 3) -> list[dict]:
    """Dream-RSI-style offline replay of retrieval strategies (2609.14858).

    Dream-RSI replays recorded history to evaluate exploration policies
    before deploying them online. This offline, deterministic analogue
    replays the stored experiences as queries and scores each candidate
    retrieval strategy by how often it surfaces a *successful* experience
    within the top-k (precision@k over queries that have any relevant hit).

    Ground truth is relevance-only: an experience is relevant to a query
    when their token sets intersect. Outcome labels are used for scoring,
    never invented. Pure read-only evaluation — nothing is persisted and
    no strategy is switched automatically.
    """
    if not self._entries or not queries:
      return []
    if strategies is None:
      strategies = [
          {'weighting': 'overlap'},
          {'weighting': 'idf'},
          {'weighting': 'bm25'},
          {'weighting': 'bm25', 'diversity': 0.3},
      ]
    cache = self._token_cache()
    report: list[dict] = []
    for strategy in strategies:
      weighting = strategy.get('weighting', 'overlap')
      diversity = float(strategy.get('diversity', 0.0) or 0.0)
      considered = 0
      success_hits = 0
      for query in queries:
        query_tokens = _tokens(query)
        if not query_tokens:
          continue
        relevant = [
            e for e in self._entries
            if query_tokens & (cache.get(id(e)) or set())
        ]
        if not relevant:
          continue
        considered += 1
        picked = self.retrieve(query, k=k, weighting=weighting,
                               diversity=diversity)
        if any(e.outcome == 'success' for e in picked):
          success_hits += 1
      digest = hashlib.sha256(
          json.dumps(strategy, sort_keys=True).encode('utf-8')).hexdigest()[:8]
      report.append({
          'strategy': dict(strategy),
          'strategy_id': digest,
          'queries_considered': considered,
          'success_hits': success_hits,
          'success_rate': (success_hits / considered) if considered else 0.0,
      })
    report.sort(key=lambda item: (-item['success_rate'],
                                  -item['queries_considered'],
                                  item['strategy_id']))
    return report

  # ------------------------------ retrieval -----------------------------

  def _token_cache(self) -> dict[int, set[str]]:
    """Tokenised searchable text for every stored experience."""
    return {id(exp): _tokens(exp.searchable_text()) for exp in self._entries}

  def _idf_map(self,
               token_cache: Optional[dict[int, set[str]]] = None
               ) -> dict[str, float]:
    """Smoothed inverse document frequency for every token in the store.

    ``idf(t) = log(1 + N / (1 + df(t)))`` over the whole memory store, so a
    term present in every experience still contributes log 2 instead of zero.
    """
    import math
    total = len(self._entries)
    cache = token_cache if token_cache is not None else self._token_cache()
    doc_freq: dict[str, int] = {}
    for tokens in cache.values():
      for token in tokens:
        doc_freq[token] = doc_freq.get(token, 0) + 1
    return {
        token: math.log(1.0 + total / (1.0 + df))
        for token, df in doc_freq.items()
    }

  def _score(self,
             query_tokens: set[str],
             exp: Experience,
             weighting: str = 'overlap',
             exp_tokens: Optional[set[str]] = None,
             idf: Optional[dict[str, float]] = None,
             avgdl: Optional[float] = None) -> float:
    if not query_tokens:
      return 0.0
    if exp_tokens is None:
      exp_tokens = _tokens(exp.searchable_text())
    if not exp_tokens:
      return 0.0
    overlap = query_tokens & exp_tokens
    if not overlap:
      return 0.0
    # Regularized overlap (RRSI-style): normalise by the geometric mean of the
    # two token-set sizes so a long experience cannot win by sheer volume, and
    # a single shared keyword cannot dominate a short query.
    import math
    if weighting == 'bm25':
      # BM25-style weighting over token sets: IDF-weighted overlap divided by
      # the standard document-length normalisation (1 - b + b * dl / avgdl),
      # then divided by the query's IDF mass so scores stay comparable across
      # queries. A full match on a shorter-than-average experience scores > 1;
      # an average-length full match scores 1; long experiences are damped.
      weights = idf if idf is not None else self._idf_map()
      b = 0.75
      if avgdl is None or avgdl <= 0:
        lengths = [len(toks) for toks in self._token_cache().values()]
        avgdl = (sum(lengths) / len(lengths)) if lengths else 1.0
      length_norm = (1.0 - b) + b * (len(exp_tokens) / max(1.0, avgdl))
      raw = sum(weights.get(t, 0.0) for t in overlap) / max(1e-12, length_norm)
      query_mass = sum(weights.get(t, 0.0) for t in query_tokens)
      base = raw / max(1e-12, query_mass)
    elif weighting == 'idf':
      # IDF weighting: a token that appears in almost every experience (e.g.
      # "driver", "crash") carries little signal; a rare project/sanitizer
      # term carries a lot. Numerator is the summed IDF of shared tokens,
      # denominator the geometric mean of IDF mass on each side.
      weights = idf if idf is not None else self._idf_map()

      def mass(tokens: set[str]) -> float:
        return sum(weights.get(t, 0.0) for t in tokens)
      num = sum(weights.get(t, 0.0) for t in overlap)
      den = math.sqrt(max(1e-12, mass(query_tokens) * mass(exp_tokens)))
      base = num / den
    else:
      base = len(overlap) / math.sqrt(len(query_tokens) * len(exp_tokens))
    # Mild recency boost: newer experiences get up to +10%.
    age_rank = self._entries.index(exp) / max(1, len(self._entries))
    return base * (1.0 + 0.1 * age_rank)

  def _max_similarity(self, exp_tokens: set[str],
                      selected_tokens: list[set[str]]) -> float:
    """Highest Jaccard token overlap between a candidate and already picked."""
    if not selected_tokens:
      return 0.0
    best = 0.0
    for other in selected_tokens:
      union = exp_tokens | other
      if not union:
        continue
      jaccard = len(exp_tokens & other) / len(union)
      if jaccard > best:
        best = jaccard
    return best

  def retrieve(self,
               query: str,
               k: int = 3,
               context_filter: Optional[dict] = None,
               outcome_filter: Optional[str] = None,
               weighting: str = 'overlap',
               diversity: float = 0.0) -> list[Experience]:
    """Return the k most relevant experiences for a query.

    Args:
      query: free-text description of the current task/crash.
      k: maximum number of experiences to return.
      context_filter: only consider experiences whose context contains all of
        these key/value pairs (e.g. {'project': 'libpng'}).
      outcome_filter: optionally restrict to 'success' or 'failure'.
      weighting: ``'overlap'`` (default, original regularized overlap),
        ``'idf'`` (inverse-document-frequency weighted, down-weights tokens
        that are common across the whole memory store) or ``'bm25'`` (IDF
        overlap with BM25 document-length normalisation, b=0.75).
      diversity: 0.0-1.0. When > 0, results are selected with maximal
        marginal relevance: each pick after the first is penalised by its
        token Jaccard similarity to already selected experiences, so near
        duplicate attempts do not crowd out the top-k (0.0 = pure relevance).
    """
    if weighting not in ('overlap', 'idf', 'bm25'):
      raise ValueError(f'unknown weighting: {weighting!r}')
    diversity = max(0.0, min(1.0, float(diversity or 0.0)))
    query_tokens = _tokens(query)
    candidates = self._entries
    if context_filter:
      candidates = [
          e for e in candidates
          if all(e.context.get(kk) == vv for kk, vv in context_filter.items())
      ]
    if outcome_filter:
      candidates = [e for e in candidates if e.outcome == outcome_filter]
    cache = self._token_cache()
    idf = self._idf_map(cache) if weighting in ('idf', 'bm25') else None
    avgdl = None
    if weighting == 'bm25':
      all_lengths = [len(toks) for toks in cache.values()]
      avgdl = (sum(all_lengths) / len(all_lengths)) if all_lengths else 1.0
    scored = [
        (self._score(query_tokens, e, weighting=weighting,
                     exp_tokens=cache.get(id(e)), idf=idf, avgdl=avgdl), e)
        for e in candidates
    ]
    scored = [(s, e) for s, e in scored if s > 0]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if diversity <= 0.0 or len(scored) <= 1:
      return [e for _, e in scored[:k]]

    # Maximal marginal relevance selection (greedy).
    remaining = list(scored)
    selected: list[Experience] = []
    selected_tokens: list[set[str]] = []
    lam = 1.0 - diversity
    while remaining and len(selected) < k:
      if not selected:
        best_index = 0
      else:
        best_index = 0
        best_value = float('-inf')
        for idx, (score, exp) in enumerate(remaining):
          tokens = cache.get(id(exp)) or _tokens(exp.searchable_text())
          value = lam * score - (1.0 - lam) * self._max_similarity(
              tokens, selected_tokens)
          if value > best_value:
            best_value = value
            best_index = idx
      _, pick = remaining.pop(best_index)
      selected.append(pick)
      selected_tokens.append(cache.get(id(pick)) or _tokens(pick.searchable_text()))
    return selected

  def render_context(self, experiences: list[Experience]) -> str:
    """Render experiences into a prompt-injectable block."""
    if not experiences:
      return ''
    lines = ['<self_improvement_memory>',
             'Prior improvement attempts relevant to this task. Use the '
             'rationale and outcomes to avoid repeating failed approaches and '
             'to reuse what worked.']
    for i, exp in enumerate(experiences, 1):
      lines.append(f'[experience {i}] outcome={exp.outcome}')
      lines.append(f'  modification: {exp.modification}')
      lines.append(f'  rationale: {exp.rationale}')
      lines.append(f'  expected: {exp.expected_result}')
      lines.append(f'  actual: {exp.actual_result}')
      if exp.context:
        ctx = ', '.join(f'{k}={v}' for k, v in exp.context.items())
        lines.append(f'  context: {ctx}')
    lines.append('</self_improvement_memory>')
    return '\n'.join(lines)

  # ------------------------------- stats --------------------------------

  def __len__(self) -> int:
    return len(self._entries)

  def success_rate(self) -> float:
    decided = [e for e in self._entries if e.outcome in ('success', 'failure')]
    if not decided:
      return 0.0
    return sum(1 for e in decided if e.outcome == 'success') / len(decided)
