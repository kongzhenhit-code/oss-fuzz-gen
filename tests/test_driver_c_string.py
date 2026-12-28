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
