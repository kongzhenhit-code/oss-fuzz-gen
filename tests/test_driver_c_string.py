"""Tests for ARASH-ERCC-07 (fuzzer input misused as NUL-terminated string)."""

from __future__ import annotations

from llm_toolkit import crash_rca
from llm_toolkit.driver_c_string import (RULE_ID, augment_check_driver,
                                         check_c_string_misuse)


def test_strlen_on_fuzzer_input_is_flagged() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  return (int)strlen((const char *)Data);\n'
        '}\n')
    findings = check_c_string_misuse(source)
    assert [f.rule_id for f in findings] == [RULE_ID]
    assert findings[0].line == 2


def test_single_argument_std_string_ctor_is_flagged() -> None:
    source = (
        '#include <string>\n'
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  std::string s((const char *)Data);\n'
        '  return (int)s.size();\n'
        '}\n')
    assert [f.rule_id for f in check_c_string_misuse(source)] == [RULE_ID]


def test_length_aware_std_string_ctor_is_allowed() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  std::string s((const char *)Data, Size);\n'
        '  return (int)s.size();\n'
        '}\n')
    assert check_c_string_misuse(source) == ()


def test_strlen_on_literal_or_comment_is_not_flagged() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  // strlen((const char *)Data);\n'
        '  return (int)strlen("hello");\n'
        '}\n')
    assert check_c_string_misuse(source) == ()


def test_augment_check_driver_merges_and_sorts_findings() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  char buf[16];\n'
        '  return (int)strlen((const char *)Data) + buf[0];\n'
        '  strcpy(buf, (const char *)Data);\n'
        '}\n')
    merged = augment_check_driver(source)
    base = crash_rca.check_driver(source)
    assert set(base).issubset(set(merged))
    rules = [f.rule_id for f in merged]
    assert 'ARASH-ERCC-06' in rules and RULE_ID in rules
    assert merged == tuple(sorted(merged, key=lambda f: (f.line, f.rule_id)))


def test_strdup_and_copy_functions_on_fuzzer_input_are_flagged() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  char *p = strdup((const char *)Data);\n'
        '  char dst[16];\n'
        '  strcpy(dst, (const char *)Data);\n'
        '  if (strcmp((const char *)Data, "x") == 0) return 0;\n'
        '  free(p);\n'
        '  return 0;\n'
        '}\n')
    lines = [f.line for f in check_c_string_misuse(source)]
    assert lines == [2, 4, 5]


def test_string_view_single_arg_and_copy_init_are_flagged() -> None:
    source = (
        '#include <string_view>\n'
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  std::string_view sv((const char *)Data);\n'
        '  std::string copy = (const char *)Data;\n'
        '  return (int)sv.size() + (int)copy.size();\n'
        '}\n')
    assert [f.line for f in check_c_string_misuse(source)] == [3, 4]


def test_length_aware_string_view_is_allowed() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  std::string_view sv((const char *)Data, Size);\n'
        '  return (int)sv.size();\n'
        '}\n')
    assert check_c_string_misuse(source) == ()


def test_length_bounded_apis_are_not_flagged() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  char dst[16];\n'
        '  strncpy(dst, (const char *)Data, Size);\n'
        '  if (strncmp((const char *)Data, "x", Size) == 0) return 0;\n'
        '  return 0;\n'
        '}\n')
    assert check_c_string_misuse(source) == ()


def test_printf_family_percent_s_with_fuzzer_input_is_flagged() -> None:
    source = (
        '#include <stdio.h>\n'
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  printf("%s", (const char *)Data);\n'
        '  fprintf(stderr, "val=%.10s\\n", (const char *)Data);\n'
        '  char buf[64];\n'
        '  snprintf(buf, sizeof(buf), "%d", (int)Size);\n'
        '  return buf[0];\n'
        '}\n')
    assert [f.line for f in check_c_string_misuse(source)] == [3, 4]


def test_puts_and_fputs_on_fuzzer_input_are_flagged() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  puts((const char *)Data);\n'
        '  fputs((const char *)Data, stdout);\n'
        '  return 0;\n'
        '}\n')
    assert [f.line for f in check_c_string_misuse(source)] == [2, 3]


def test_precision_bounded_percent_s_and_escaped_percent_are_allowed() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  printf("%.*s", (int)Size, (const char *)Data);\n'
        '  printf("100%%s done");\n'
        '  return 0;\n'
        '}\n')
    assert check_c_string_misuse(source) == ()


def test_percent_s_on_other_argument_is_not_flagged() -> None:
    source = (
        'int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n'
        '  const char *label = "ok";\n'
        '  printf("%s", label);\n'
        '  return 0;\n'
        '}\n')
    assert check_c_string_misuse(source) == ()
