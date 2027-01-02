"""Tests for driver-nul-string-api-unterminated-input (ERCC-07 expansion).

The rule correlates an ASan buffer overflow in a NUL-terminated string API
(strdup/strcmp/strstr/strchr/strrchr/strcpy/strcat/stpcpy/
char_traits::length) with a driver that passes the unterminated libFuzzer
input buffer ``Data`` to that API (directly or via a single-argument
``std::string_view``).
"""

from __future__ import annotations

from llm_toolkit.false_crash_reducer import (DRIVER, PROJECT, UNDETERMINED,
                                             FalseCrashReducer)


def _crash(symbol: str) -> str:
  return (
      '==21==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1\n'
      f'READ of size 1 at 0x1 thread T0\n'
      f'    #0 0x55 in __interceptor_{symbol} (/lib/libasan.so.8+0x1)\n'
      '    #1 0x56 in LLVMFuzzerTestOneInput /src/driver.c:12:10\n'
      'SUMMARY: AddressSanitizer: heap-buffer-overflow /src/driver.c:12\n')


STRDUP_DRIVER = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  char *copy = strdup((const char *)Data);
  free(copy);
  return 0;
}
"""

STRCPY_DRIVER = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  char buf[256];
  strcpy(buf, (const char *)Data);
  return buf[0];
}
"""

STRCMP_DRIVER = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  return strcmp((const char *)Data, "magic");
}
"""

STRCHR_DRIVER = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  return strchr((const char *)Data, '/') != 0;
}
"""

STRING_VIEW_DRIVER = """\
#include <string_view>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  std::string_view sv((const char *)Data);
  return (int)sv.size();
}
"""

BOUNDED_DRIVER = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  char buf[256];
  strncpy(buf, (const char *)Data, Size < sizeof(buf) ? Size : sizeof(buf));
  return strncmp((const char *)Data, "magic", Size);
}
"""


def test_strdup_on_unterminated_data_is_dismissed() -> None:
  reducer = FalseCrashReducer()
  reduction = reducer.reduce(_crash('strdup'), STRDUP_DRIVER)
  assert reduction.verdict == DRIVER
  assert reduction.rule_id == 'driver-nul-string-api-unterminated-input'
  assert reduction.confidence == 0.8
  assert reducer.should_auto_dismiss(reduction) is True


def test_strcpy_strcmp_strchr_overreads_are_dismissed() -> None:
  reducer = FalseCrashReducer()
  for symbol, driver in (('strcpy', STRCPY_DRIVER),
                         ('strcmp', STRCMP_DRIVER),
                         ('strchr', STRCHR_DRIVER)):
    reduction = reducer.reduce(_crash(symbol), driver)
    assert reduction.verdict == DRIVER, symbol
    assert reduction.rule_id == 'driver-nul-string-api-unterminated-input'
    assert reducer.should_auto_dismiss(reduction) is True


def test_single_arg_string_view_overread_is_dismissed() -> None:
  crash = (
      '==22==ERROR: AddressSanitizer: stack-buffer-overflow on address 0x2\n'
      '    #0 0x55 in std::char_traits<char>::length(char const*) '
      '/usr/include/c++/v1/string:1:1\n'
      '    #1 0x56 in LLVMFuzzerTestOneInput /src/driver.cc:10:3\n')
  reduction = FalseCrashReducer().reduce(crash, STRING_VIEW_DRIVER)
  assert reduction.verdict == DRIVER
  assert reduction.rule_id == 'driver-nul-string-api-unterminated-input'


def test_length_bounded_apis_are_not_flagged() -> None:
  reduction = FalseCrashReducer().reduce(_crash('strcmp'), BOUNDED_DRIVER)
  assert reduction.verdict == UNDETERMINED
  assert reduction.rule_id == ''


def test_string_api_used_on_other_buffer_is_not_flagged() -> None:
  driver = """\
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {
  const char *local = "abcdefg";
  return strcmp(local, "abcdefg");
}
"""
  reduction = FalseCrashReducer().reduce(_crash('strcmp'), driver)
  assert reduction.verdict == UNDETERMINED


def test_project_hint_still_wins() -> None:
  reducer = FalseCrashReducer()
  reduction = reducer.reduce(_crash('strcmp'), STRCMP_DRIVER,
                             triage_hint=PROJECT)
  assert reduction.verdict == PROJECT
  assert reduction.rule_id == ''
