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
"""Unit tests for llm_toolkit.crash_rca (Arash-style crash evidence)."""

from __future__ import annotations

from llm_toolkit import crash_rca

ASAN_REPORT = """\
=================================================================
==12==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000011 at pc 0x55 bp 0x7f sp 0x7f
WRITE of size 4 at 0x602000000011 thread T0
    #0 0x55 in write_index /src/proj/parser.c:42:5
    #1 0x56 in LLVMFuzzerTestOneInput /src/driver.cc:57:3
    #2 0x57 in fuzzer::Fuzzer::ExecuteCallback /src/llvm/FuzzerLoop.cpp:1:1
    #3 0x58 in __asan_memcpy (/lib/x86_64-linux-gnu/libasan.so.8+0x1)
    #4 0x59 in write_index /src/proj/parser.c:42:5
    #5 0x5a in write_index /src/proj/parser.c:43:5
    #6 0x5b in write_index /src/proj/parser.c:44:5
    #7 0x5c in memcpy (libc.so.6+0x1)
=================================================================
SUMMARY: AddressSanitizer: heap-buffer-overflow /src/proj/parser.c:42 in write_index
"""


def _line_of(source: str, needle: str) -> int:
  for idx, line in enumerate(source.splitlines(), start=1):
    if needle in line:
      return idx
  raise AssertionError(f'{needle!r} not found')


# ---------------------------------------------------------------------------
# Crash report parsing
# ---------------------------------------------------------------------------


def test_parse_asan_report_extracts_symptom_access_and_summary() -> None:
  report = crash_rca.parse_crash_report(ASAN_REPORT)
  assert report.symptom == 'AddressSanitizer: heap-buffer-overflow'
  assert report.access == 'WRITE of size 4'
  assert report.summary.startswith('SUMMARY: AddressSanitizer:')
  assert report.raw_chars == len(ASAN_REPORT)


def test_parse_asan_filters_sanitizer_frames_and_dedupes() -> None:
  report = crash_rca.parse_crash_report(ASAN_REPORT)
  functions = [frame.function for frame in report.frames]
  # __asan_memcpy is sanitizer runtime → dropped.
  assert '__asan_memcpy' not in functions
  # Duplicate (function, file, line) frame #4 → dropped.
  assert sum(1 for f in report.frames
             if (f.function, f.file, f.line) ==
             ('write_index', '/src/proj/parser.c', 42)) == 1
  # Recursion is capped at two frames for the same function.
  assert sum(1 for f in report.frames if f.function == 'write_index') == 2
  # Module-only frame keeps its module.
  memcpy_frame = next(f for f in report.frames if f.function == 'memcpy')
  assert memcpy_frame.file == ''
  assert memcpy_frame.module == 'libc.so.6'
  assert memcpy_frame.index == 7


def test_parse_ubsan_synthesises_location_frame() -> None:
  text = ('/src/proj/parser.c:88:12: runtime error: load of misaligned '
          'address 0x1 for type int, which requires 4 byte alignment\n')
  report = crash_rca.parse_crash_report(text)
  assert report.symptom.startswith('UndefinedBehaviorSanitizer: load of '
                                   'misaligned address')
  assert len(report.frames) == 1
  assert report.frames[0].file == '/src/proj/parser.c'
  assert report.frames[0].line == 88


def test_parse_stops_at_secondary_allocation_section() -> None:
  text = ('ERROR: AddressSanitizer: heap-use-after-free on address 0x1\n'
          '    #0 0x1 in sink /src/a.c:10:2\n'
          'freed by thread T0 here:\n'
          '    #0 0x2 in free /src/alloc.c:5:1\n'
          '    #1 0x3 in LLVMFuzzerTestOneInput /src/driver.cc:20:3\n')
  report = crash_rca.parse_crash_report(text)
  assert [f.function for f in report.frames] == ['sink']


def test_parse_unknown_text_yields_empty_report() -> None:
  report = crash_rca.parse_crash_report('build failed: linker error')
  assert report.symptom == ''
  assert report.frames == ()
  assert report.render() == ''


def test_parse_empty_text_is_safe() -> None:
  assert crash_rca.parse_crash_report('').render() == ''
  assert crash_rca.parse_crash_report(None).frames == ()  # type: ignore[arg-type]


def test_render_reports_omitted_frame_count() -> None:
  rendered = crash_rca.parse_crash_report(ASAN_REPORT).render(max_frames=2)
  assert 'Crash symptom: AddressSanitizer: heap-buffer-overflow '
  assert '(+3 more frames omitted)' in rendered


# ---------------------------------------------------------------------------
# Parameter-guided slicing
# ---------------------------------------------------------------------------

SLICE_DRIVER = """\
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int unused_helper_one(int a) {
  int t = a * 3;
  return t + 1;
}

static int unused_helper_two(int a) {
  int t = a ^ 0x55;
  return t * 2;
}

static int unused_helper_three(int a) {
  int t = a - 9;
  return t % 7;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  int noise = 42;
  char *buf = (char *)malloc(64);
  if (!buf) return 0;
  size_t n = Size > 63 ? 63 : Size;
  memcpy(buf, Data, n);
  int result = noise + unused_helper_one(noise);
  int extra = unused_helper_two(noise) + unused_helper_three(noise);
  free(buf);
  return result + extra;
}
"""


def test_slice_keeps_def_use_closure_and_drops_noise() -> None:
  sink = _line_of(SLICE_DRIVER, 'memcpy(buf, Data, n);')
  sliced = crash_rca.slice_driver_source(SLICE_DRIVER, sink_line=sink)
  assert sliced.sliced is True
  source_lines = SLICE_DRIVER.splitlines()
  kept_text = [source_lines[idx - 1] for idx in sliced.kept_lines]
  joined = '\n'.join(kept_text)
  assert 'memcpy(buf, Data, n);' in joined
  assert 'size_t n = Size > 63 ? 63 : Size;' in joined
  assert 'char *buf = (char *)malloc(64);' in joined
  assert '#include <string.h>' in joined
  assert 'LLVMFuzzerTestOneInput' in joined
  # Unrelated statements are gone.
  assert 'int noise = 42;' not in joined
  assert 'unused_helper_one' not in joined
  assert sliced.reduction() > 0.15
  assert '[arash-rca]' in sliced.text
  assert 'omitted' in sliced.text


def test_slice_requires_valid_sink_line() -> None:
  assert crash_rca.slice_driver_source(SLICE_DRIVER,
                                       sink_line=None).sliced is False
  assert crash_rca.slice_driver_source(SLICE_DRIVER,
                                       sink_line=999).sliced is False
  assert crash_rca.slice_driver_source(SLICE_DRIVER,
                                       sink_line=0).sliced is False


def test_slice_leaves_short_driver_unchanged() -> None:
  short = 'int f() {\n  return 1;\n}\n'
  result = crash_rca.slice_driver_source(short, sink_line=2)
  assert result.sliced is False
  assert result.text == short


def test_slice_respects_max_lines_budget() -> None:
  body = '\n'.join(f'  int v{i} = (int)Data[{i} % Size];' for i in range(40))
  source = ('#include <stdint.h>\n'
            'extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, '
            'size_t Size) {\n' + body + '\n  sink(v0, v39);\n}\n')
  sink = _line_of(source, 'sink(v0, v39);')
  sliced = crash_rca.slice_driver_source(source, sink_line=sink, max_lines=10)
  assert sliced.sliced is True
  assert len(sliced.kept_lines) <= 10
  # The sink statement itself is always kept.
  assert 'sink(v0, v39);' in sliced.text


def test_slice_expands_multiline_statement() -> None:
  source = """\
#include <stdint.h>
#include <string.h>
static int helper_one(int x) { return x + 1; }
static int helper_two(int x) { return x + 2; }
static int helper_three(int x) { return x + 3; }
static int helper_four(int x) { return x + 4; }
static int helper_five(int x) { return x + 5; }
static int helper_six(int x) { return x + 6; }
extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  int noise_one = helper_one(1);
  int noise_two = helper_two(2);
  char buf[64];
  size_t n = Size > 63 ? 63 : Size;
  memcpy(buf,
         Data,
         n);
  int noise_three = helper_three(noise_one + noise_two);
  int noise_four = helper_four(noise_three);
  int noise_five = helper_five(noise_four);
  int noise_six = helper_six(noise_five);
  return noise_six;
}
"""
  sink = _line_of(source, 'memcpy(buf,')
  sliced = crash_rca.slice_driver_source(source, sink_line=sink)
  assert sliced.sliced is True
  assert 'Data,' in sliced.text
  assert 'n);' in sliced.text


def test_slice_honours_extra_keep_lines() -> None:
  extra = _line_of(SLICE_DRIVER, 'int noise = 42;')
  sink = _line_of(SLICE_DRIVER, 'memcpy(buf, Data, n);')
  sliced = crash_rca.slice_driver_source(SLICE_DRIVER, sink_line=sink,
                                         extra_keep_lines=[extra])
  assert extra in sliced.kept_lines
  assert 'int noise = 42;' in sliced.text


def test_slice_falls_back_when_savings_negligible() -> None:
  # Every statement is on the def-use chain to the sink, so keeping the
  # slice header/omission markers would not save anything.
  chain = ['  int v1 = Data[0];'] + [
      f'  int v{i} = v{i - 1} + 1;' for i in range(2, 12)
  ] + ['  sink(v11);']
  source = ('extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, '
            'size_t Size) {\n' + '\n'.join(chain) + '\n}\n')
  sink = _line_of(source, 'sink(v11);')
  result = crash_rca.slice_driver_source(source, sink_line=sink)
  assert result.sliced is False
  assert result.text == source


# ---------------------------------------------------------------------------
# FDOC-lite driver checks
# ---------------------------------------------------------------------------

ENTRY = ('extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, '
         'size_t Size) {\n')


def _rules(source: str) -> list[str]:
  return [finding.rule_id for finding in crash_rca.check_driver(source)]


def test_finding_input_buffer_freed() -> None:
  findings = crash_rca.check_driver(ENTRY + '  free(Data);\n  return 0;\n}\n')
  assert [(f.rule_id, f.line) for f in findings] == [('ARASH-PRCC-01', 2)]


def test_finding_input_buffer_written() -> None:
  source = ENTRY + '  Data[0] = 0;\n  memset(Data, 0, 4);\n  return 0;\n}\n'
  findings = crash_rca.check_driver(source)
  prcc02_lines = [f.line for f in findings if f.rule_id == 'ARASH-PRCC-02']
  assert prcc02_lines == [2, 3]


def test_local_buffer_write_is_not_input_write() -> None:
  source = (ENTRY + '  uint8_t local[8];\n  local[0] = 1;\n  return 0;\n}\n')
  assert 'ARASH-PRCC-02' not in _rules(source)


def test_finding_double_free_and_reassignment_clears_it() -> None:
  double = ENTRY + '  p = malloc(4);\n  free(p);\n  free(p);\n  return 0;\n}\n'
  assert 'ARASH-PRCC-03' in _rules(double)
  reassigned = (ENTRY + '  p = malloc(4);\n  free(p);\n  p = malloc(4);\n  '
                'free(p);\n  return 0;\n}\n')
  assert 'ARASH-PRCC-03' not in _rules(reassigned)


def test_finding_use_after_free_and_null_clears_it() -> None:
  uaf = ENTRY + '  p = malloc(4);\n  free(p);\n  *p = 1;\n  return 0;\n}\n'
  assert 'ARASH-PRCC-04' in _rules(uaf)
  safe = (ENTRY + '  p = malloc(4);\n  free(p);\n  p = NULL;\n  if (p) '
          '*p = 1;\n  return 0;\n}\n')
  assert 'ARASH-PRCC-04' not in _rules(safe)


def test_finding_fixed_buffer_overflow_by_copy_and_index() -> None:
  copy = ENTRY + '  char buf[4];\n  memcpy(buf, src, 16);\n  return 0;\n}\n'
  assert 'ARASH-ERCC-01' in _rules(copy)
  index = ENTRY + '  char buf[4];\n  buf[7] = 0;\n  return 0;\n}\n'
  assert 'ARASH-ERCC-01' in _rules(index)


def test_no_finding_when_copy_matches_capacity() -> None:
  source = ENTRY + '  char buf[16];\n  memcpy(buf, src, 16);\n  return 0;\n}\n'
  assert 'ARASH-ERCC-01' not in _rules(source)


def test_finding_unchecked_allocation() -> None:
  source = ENTRY + '  char *p = malloc(10);\n  p[0] = 1;\n  return 0;\n}\n'
  assert 'ARASH-ERCC-02' in _rules(source)


def test_checked_allocation_is_clean() -> None:
  source = (ENTRY + '  char *p = malloc(10);\n  if (!p) return 0;\n  '
            'p[0] = 1;\n  free(p);\n  return 0;\n}\n')
  assert 'ARASH-ERCC-02' not in _rules(source)


def test_null_check_after_dereference_still_flags() -> None:
  source = (ENTRY + '  char *p = malloc(10);\n  p[0] = 1;\n  if (p == NULL) '
            'return 0;\n  return 0;\n}\n')
  assert 'ARASH-ERCC-02' in _rules(source)


def test_finding_fuzzer_size_copy_without_bound_check() -> None:
  source = ENTRY + '  char buf[16];\n  memcpy(buf, Data, Size);\n  return 0;\n}\n'
  assert 'ARASH-ERCC-03' in _rules(source)


def test_fuzzer_size_copy_with_bound_check_is_clean() -> None:
  source = (ENTRY + '  char buf[16];\n  if (Size > sizeof(buf)) return 0;\n  '
            'memcpy(buf, Data, Size);\n  return 0;\n}\n')
  assert 'ARASH-ERCC-03' not in _rules(source)


def test_clean_driver_has_no_findings() -> None:
  source = """\
extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  if (Size < 4) return 0;
  char buf[16];
  size_t n = Size < sizeof(buf) ? Size : sizeof(buf);
  memcpy(buf, Data, n);
  char *p = malloc(16);
  if (!p) return 0;
  p[0] = buf[0];
  free(p);
  return 0;
}
"""
  assert crash_rca.check_driver(source) == ()


def test_findings_are_sorted_and_unique() -> None:
  source = ENTRY + '  Data[0] = 1;\n  free(Data);\n  return 0;\n}\n'
  findings = crash_rca.check_driver(source)
  assert [f.line for f in findings] == sorted(f.line for f in findings)
  assert len({(f.rule_id, f.line) for f in findings}) == len(findings)


# ---------------------------------------------------------------------------
# Prompt compaction
# ---------------------------------------------------------------------------

COMPACT_DRIVER = """\
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int extra_noise(int a) { return a * 2; }
static int more_noise(int a) { return a + 7; }
static int filler_one(int a) { return a ^ 3; }
static int filler_two(int a) { return a | 9; }
static int filler_three(int a) { return a & 5; }

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  int noise_a = extra_noise(11);
  int noise_b = more_noise(13);
  char *p = malloc(16);
  p[0] = (char)Data[0];
  int noise_c = filler_one(noise_a) + filler_two(noise_b);
  int noise_d = filler_three(noise_c);
  free(p);
  return noise_a + noise_b + noise_c + noise_d;
}
"""


def test_compact_prompt_inputs_reduces_driver_and_reports_findings() -> None:
  sink = _line_of(COMPACT_DRIVER, 'p[0] = (char)Data[0];')
  crash_text, driver_text = crash_rca.compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER, driver_line=sink)
  assert crash_text.startswith('Crash symptom: AddressSanitizer: '
                               'heap-buffer-overflow (WRITE of size 4)')
  assert 'ARASH-ERCC-02' in crash_text
  assert 'Deterministic driver checks' in crash_text
  assert len(driver_text) < len(COMPACT_DRIVER)
  # The flagged line is kept even though it is not needed by the sink.
  assert 'p[0] = (char)Data[0];' in driver_text


def test_compact_prompt_inputs_keeps_unrecognised_crash_verbatim() -> None:
  raw_error = 'build failed: cannot find -lfoo'
  crash_text, _ = crash_rca.compact_prompt_inputs(
      raw_error, COMPACT_DRIVER, driver_line=14)
  assert crash_text == raw_error


def test_compact_prompt_inputs_is_deterministic() -> None:
  sink = _line_of(COMPACT_DRIVER, 'p[0] = (char)Data[0];')
  first = crash_rca.compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER, driver_line=sink)
  second = crash_rca.compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER, driver_line=sink)
  assert first == second


def test_compact_prompt_inputs_without_driver_line_keeps_driver() -> None:
  crash_text, driver_text = crash_rca.compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER, driver_line=None)
  assert driver_text == COMPACT_DRIVER
  assert 'ARASH-ERCC-02' in crash_text

def test_maybe_compact_is_disabled_by_default(monkeypatch) -> None:
  monkeypatch.delenv(crash_rca.ARASH_RCA_ENV, raising=False)
  sink = _line_of(COMPACT_DRIVER, 'p[0] = (char)Data[0];')
  crash_text, driver_text = crash_rca.maybe_compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER, driver_line=sink)
  assert crash_text == ASAN_REPORT
  assert driver_text == COMPACT_DRIVER


def test_maybe_compact_activates_with_env_flag(monkeypatch) -> None:
  monkeypatch.setenv(crash_rca.ARASH_RCA_ENV, '1')
  sink = _line_of(COMPACT_DRIVER, 'p[0] = (char)Data[0];')
  crash_text, driver_text = crash_rca.maybe_compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER, driver_line=sink)
  assert crash_text != ASAN_REPORT
  assert crash_text.startswith('Crash symptom:')
  assert len(driver_text) < len(COMPACT_DRIVER)


def test_maybe_compact_ignores_other_flag_values(monkeypatch) -> None:
  monkeypatch.setenv(crash_rca.ARASH_RCA_ENV, 'true')
  crash_text, driver_text = crash_rca.maybe_compact_prompt_inputs(
      ASAN_REPORT, COMPACT_DRIVER)
  assert crash_text == ASAN_REPORT
  assert driver_text == COMPACT_DRIVER


def test_ercc04_flags_fuzzer_input_read_at_size() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  return Data[Size];\n'
      '}\n')
  assert 'ARASH-ERCC-04' in _rules(source)


def test_ercc04_flags_read_at_size_plus_offset() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  return Data[Size + 1];\n'
      '}\n')
  assert 'ARASH-ERCC-04' in _rules(source)


def test_ercc04_allows_last_valid_element_and_bounded_index() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  if (Size == 0) return 0;\n'
      '  return Data[Size - 1] + Data[0];\n'
      '}\n')
  assert 'ARASH-ERCC-04' not in _rules(source)


def test_ercc05_flags_size_minus_one_without_guard() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  return Data[Size - 1];\n'
      '}\n')
  assert 'ARASH-ERCC-05' in _rules(source)


def test_ercc05_guarded_by_equality_check_is_clean() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  if (Size == 0) return 0;\n'
      '  return Data[Size - 1];\n'
      '}\n')
  assert 'ARASH-ERCC-05' not in _rules(source)


def test_ercc05_guarded_by_truthy_check_is_clean() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  if (Size) return Data[Size - 2];\n'
      '  return 0;\n'
      '}\n')
  assert 'ARASH-ERCC-05' not in _rules(source)


def test_ercc06_flags_strcpy_into_fixed_buffer() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  char buf[16];\n'
      '  strcpy(buf, (const char *)Data);\n'
      '  return buf[0];\n'
      '}\n')
  assert 'ARASH-ERCC-06' in _rules(source)


def test_ercc06_flags_sprintf_into_fixed_buffer() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  char name[8];\n'
      '  sprintf(name, "%s", (const char *)Data);\n'
      '  return name[0];\n'
      '}\n')
  assert 'ARASH-ERCC-06' in _rules(source)


def test_ercc06_ignores_snprintf_and_non_fixed_targets() -> None:
  source = (
      'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
      '  char buf[16];\n'
      '  char *heap = malloc(64);\n'
      '  snprintf(buf, sizeof(buf), "%s", (const char *)Data);\n'
      '  strcpy(heap, (const char *)Data);\n'
      '  return buf[0] + heap[0];\n'
      '}\n')
  assert 'ARASH-ERCC-06' not in _rules(source)
