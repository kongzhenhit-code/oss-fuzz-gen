"""Tests for llm_toolkit.repair_feedback (ReFuzzer-style feedback)."""

from __future__ import annotations

import pytest
from llm_toolkit import repair_feedback
from llm_toolkit.repair_feedback import (REPAIR_FEEDBACK_ENV, RepairFeedback,
                                         RepairHint, analyze_errors,
                                         maybe_repair_context,
                                         repair_feedback_enabled)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(REPAIR_FEEDBACK_ENV, raising=False)


def test_empty_input_renders_empty() -> None:
    fb = analyze_errors([])
    assert fb.hints == ()
    assert fb.render() == ''
    assert analyze_errors(['', '   ', '\n']).render() == ''


def test_gcc_missing_declaration_is_classified() -> None:
    fb = analyze_errors(
        ["fuzz.c:14:3: error: 'png_structp' was not declared in this scope"])
    assert len(fb.hints) == 1
    hint = fb.hints[0]
    assert hint.category == 'missing_declaration'
    assert hint.file == 'fuzz.c' and hint.line == 14
    assert hint.occurrences == 1
    assert 'include' in hint.guidance.lower()
    assert fb.total_errors == 1


def test_clang_fatal_error_missing_include() -> None:
    fb = analyze_errors(
        ["driver.c:3:10: fatal error: 'openssl/ssl_missing.h' file not found"])
    assert fb.hints[0].category == 'missing_include'
    assert fb.hints[0].severity == 'fatal error'


def test_linker_error_without_file_line() -> None:
    fb = analyze_errors(
        ["/usr/bin/ld: /tmp/a.o: in function `LLVMFuzzerTestOneInput':",
         "fuzz.c:(.text+0x1f): undefined reference to `PNG_Create'",
         "clang: error: linker command failed with exit code 1"])
    assert fb.hints
    cats = [h.category for h in fb.hints]
    assert 'link_error' in cats
    link = [h for h in fb.hints if h.category == 'link_error']
    assert link[0].occurrences >= 1


def test_signature_mismatch() -> None:
    fb = analyze_errors([
        "fuzz.cc:20:5: error: no matching function for call to 'foo(int)'"
    ])
    assert fb.hints[0].category == 'signature_mismatch'


def test_syntax_error_and_type_error() -> None:
    fb = analyze_errors([
        "a.c:10:1: error: expected ';' before '}' token",
        "a.c:22:9: error: invalid conversion from 'int' to 'char*'",
    ])
    by_cat = {h.category for h in fb.hints}
    assert by_cat == {'syntax_error', 'type_error'}


def test_warning_as_error_is_tracked_separately() -> None:
    fb = analyze_errors([
        "a.c:5:7: error: unused variable 'x' [-Werror,-Wunused-variable]",
        "a.c:6:9: warning: unused variable 'y' [-Wunused-variable]",
    ])
    assert fb.total_errors == 1
    assert fb.total_warnings == 1


def test_sanitizer_and_resource_lines() -> None:
    fb = analyze_errors([
        "==123==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602",
        "==123==ERROR: out-of-memory (malloc(12345678901))",
    ])
    cats = {h.category for h in fb.hints}
    assert 'sanitizer_runtime' in cats
    assert 'resource_limit' in cats
    # The libFuzzer pid prefix is stripped before classification/rendering.
    assert all('==123==' not in h.message for h in fb.hints)


def test_dedup_collapses_addresses_and_counts() -> None:
    fb = analyze_errors([
        "==1==ERROR: AddressSanitizer: SEGV on unknown address 0x00000000",
        "==2==ERROR: AddressSanitizer: SEGV on unknown address 0x7f123456",
        "==3==ERROR: AddressSanitizer: SEGV on unknown address 0xdeadbeef",
    ])
    assert fb.unique_diagnostics == 1
    assert len(fb.hints) == 1
    assert fb.hints[0].occurrences == 3
    assert fb.total_errors == 3
    assert 'x3' in fb.render()


def test_dedup_collapses_paths_and_is_order_independent() -> None:
    lines = [
        "/tmp/build1/a.c:3:1: error: stray '#' in program",
        "/tmp/build2/a.c:3:1: error: stray '@' in program",
        "/tmp/build1/a.c:4:1: error: stray '#' in program",
    ]
    fb1 = analyze_errors(lines)
    fb2 = analyze_errors(list(reversed(lines)))
    # Different offending tokens stay distinct; same token across dirs folds.
    assert fb1.unique_diagnostics == 2
    rendered = fb1.render()
    assert 'stray \'#\' in program' in rendered
    assert fb2.unique_diagnostics == fb1.unique_diagnostics


def test_notes_and_progress_lines_are_ignored() -> None:
    fb = analyze_errors([
        "a.c:12:3: note: candidate function not viable",
        "INFO: Instrumenting 3 files",
        "#12\tDONE cov: 10 ft: 20",
        "a.c:13:1: error: expected identifier before '}' token",
    ])
    assert len(fb.hints) == 1
    assert fb.raw_nonempty == 4


def test_unknown_diagnostic_is_kept_as_other() -> None:
    fb = analyze_errors(["error: something completely novel happened"])
    assert len(fb.hints) == 1
    assert fb.hints[0].category == 'other'
    assert 'raw diagnostic' in fb.hints[0].guidance.lower()


def test_max_hints_limits_and_reports_omitted() -> None:
    lines = [
        "a.c:1:1: error: expected ';' before '}' token",
        "a.c:1:1: error: expected ';' before ')' token",
        "a.c:1:1: error: stray '#' in program",
        "a.c:1:1: error: stray '$' in program",
    ]
    fb = analyze_errors(lines, max_hints=2)
    assert len(fb.hints) == 2
    assert fb.unique_diagnostics == 4
    text = fb.render()
    assert '(+2 more unique diagnostic(s) omitted)' in text


def test_highest_occurrence_sorted_first() -> None:
    fb = analyze_errors([
        "a.c:1:1: error: expected ';' before '}' token",
        "a.c:2:1: error: stray '@' in program",
        "a.c:3:1: error: stray '@' in program",
    ])
    assert fb.hints[0].occurrences == 2
    assert fb.hints[0].category == 'syntax_error'


def test_render_is_well_formed_and_deterministic() -> None:
    errors = [
        "fuzz.c:14:3: error: 'png_structp' was not declared in this scope",
        "fuzz.c:20:5: error: expected ';' before '}' token",
    ]
    first = analyze_errors(errors).render()
    second = analyze_errors(errors).render()
    assert first == second
    assert first.startswith('<repair_feedback>\n')
    assert first.endswith('</repair_feedback>')
    assert '2 error(s)' in first
    assert '[missing_declaration]' in first
    assert '=>' in first


def test_non_string_entries_are_ignored() -> None:
    fb = analyze_errors([None, 42, "a.c:1:1: error: stray '#' in program"])  # type: ignore[list-item]
    assert len(fb.hints) == 1


def test_env_gate_is_off_by_default(monkeypatch) -> None:
    errors = ["a.c:1:1: error: stray '#' in program"]
    assert repair_feedback_enabled() is False
    assert maybe_repair_context(errors) == ''
    monkeypatch.setenv(REPAIR_FEEDBACK_ENV, '0')
    assert maybe_repair_context(errors) == ''
    monkeypatch.setenv(REPAIR_FEEDBACK_ENV, 'true')
    assert maybe_repair_context(errors) == ''


def test_env_gate_enabled_returns_render(monkeypatch) -> None:
    monkeypatch.setenv(REPAIR_FEEDBACK_ENV, '1')
    errors = ["a.c:1:1: error: stray '#' in program"]
    assert repair_feedback_enabled() is True
    text = maybe_repair_context(errors)
    assert text == analyze_errors(errors).render()
    assert maybe_repair_context([]) == ''


def test_hint_render_without_location() -> None:
    hint = RepairHint(category='other', message='boom', guidance='fix it')
    assert hint.render() == '- [other] boom => fix it'


def test_feedback_render_empty_when_no_hints() -> None:
    assert RepairFeedback().render() == ''


def test_cmake_error_is_build_config_error() -> None:
    errors = [
        "CMake Error at CMakeLists.txt:10 (find_package):",
        "  Could NOT find ZLIB (missing: ZLIB_LIBRARY ZLIB_INCLUDE_DIR)",
    ]
    fb = analyze_errors(errors)
    assert fb.categories() == ('build_config_error',)


def test_pkg_config_error_is_build_config_error() -> None:
    errors = [
        "Package libfoo was not found in the pkg-config search path.",
        "No package 'libfoo' found",
    ]
    assert analyze_errors(errors).categories() == ('build_config_error',)


def test_make_and_ninja_failures_are_build_config_error() -> None:
    assert analyze_errors(["make: *** [all] Error 2"]).categories() == ('build_config_error',)
    assert analyze_errors(
        ["ninja: build stopped: subcommand failed."]).categories() == ('build_config_error',)


def test_build_config_error_does_not_shadow_missing_include() -> None:
    errors = ["driver.c:1:10: fatal error: zlib.h: No such file or directory"]
    assert analyze_errors(errors).categories() == ('missing_include',)
