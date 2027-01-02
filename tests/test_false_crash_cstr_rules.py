"""Tests for the driver-strlen-unterminated-input FalseCrashReducer rule.

Rule correlates an ASan buffer overflow in strlen()/char_traits::length()
with a generated driver that passes the raw libFuzzer input buffer ``Data``
to a NUL-terminated string API (ARASH-ERCC-07).
"""

from __future__ import annotations

from llm_toolkit.false_crash_reducer import (DRIVER, PROJECT, UNDETERMINED,
                                             FalseCrashReducer)

STRTEN_CRASH = """\
==11==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000011
READ of size 1 at 0x602000000011 thread T0
    #0 0x55 in __interceptor_strlen (/lib/libasan.so.8+0x1)
    #1 0x56 in LLVMFuzzerTestOneInput /src/driver.cc:12:10
SUMMARY: AddressSanitizer: heap-buffer-overflow /src/driver.cc:12
"""

CHAR_TRAITS_CRASH = """\
==12==ERROR: AddressSanitizer: stack-buffer-overflow on address 0x7f0000000001
READ of size 1 at 0x7f0000000001 thread T0
    #0 0x55 in std::char_traits<char>::length(char const*) /usr/include/c++/v1/string:1:1
    #1 0x56 in std::string::basic_string(char const*, std::allocator<char> const&)
    #2 0x57 in LLVMFuzzerTestOneInput /src/driver.cc:10:3
SUMMARY: AddressSanitizer: stack-buffer-overflow /src/driver.cc:10
"""

STR_LEN_DRIVER = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  return (int)strlen((const char *)Data);
}
"""

STD_STRING_DRIVER = """\
#include <string>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  std::string s((const char *)Data);
  return (int)s.size();
}
"""

LENGTH_AWARE_DRIVER = """\
#include <string>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  std::string s((const char *)Data, Size);
  return (int)s.size();
}
"""


def test_strlen_on_unterminated_data_is_dismissed() -> None:
  reducer = FalseCrashReducer()
  reduction = reducer.reduce(STRTEN_CRASH, STR_LEN_DRIVER)
  assert reduction.verdict == DRIVER
  assert reduction.rule_id == 'driver-strlen-unterminated-input'
  assert reducer.should_auto_dismiss(reduction) is True


def test_std_string_char_traits_crash_is_dismissed() -> None:
  reduction = FalseCrashReducer().reduce(CHAR_TRAITS_CRASH, STD_STRING_DRIVER)
  assert reduction.verdict == DRIVER
  assert reduction.rule_id == 'driver-strlen-unterminated-input'


def test_length_aware_std_string_is_not_flagged() -> None:
  reduction = FalseCrashReducer().reduce(CHAR_TRAITS_CRASH, LENGTH_AWARE_DRIVER)
  assert reduction.verdict == UNDETERMINED
  assert reduction.rule_id == ''


def test_unrelated_overflow_is_not_flagged() -> None:
  crash = (
      '==13==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1\n'
      'WRITE of size 4 at 0x1 thread T0\n'
      '    #0 0x55 in parse_header /src/proj/parser.c:42:5\n'
      '    #1 0x56 in LLVMFuzzerTestOneInput /src/driver.cc:12:3\n')
  reduction = FalseCrashReducer().reduce(crash, STR_LEN_DRIVER)
  assert reduction.verdict == UNDETERMINED


def test_project_hint_is_never_overridden() -> None:
  reduction = FalseCrashReducer().reduce(STRTEN_CRASH, STR_LEN_DRIVER,
                                         triage_hint=PROJECT)
  assert reduction.verdict == PROJECT
