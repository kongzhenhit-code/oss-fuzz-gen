"""Tests for the driver-calls-exit and driver-unbounded-allocation rules."""

from __future__ import annotations

from llm_toolkit.false_crash_reducer import (DRIVER, PROJECT, UNDETERMINED,
                                             FalseCrashReducer)


def test_driver_exit_is_auto_dismissed() -> None:
    reducer = FalseCrashReducer()
    crash = "==42== ERROR: libFuzzer: fuzz target exited"
    source = "int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n  exit(1);\n}"
    r = reducer.reduce(crash, source)
    assert r.verdict == DRIVER
    assert r.rule_id == "driver-calls-exit"
    assert "driver-calls-exit" in r.matched_rules
    assert r.confidence >= 0.8
    assert reducer.should_auto_dismiss(r) is True


def test_driver_underscore_exit_detected() -> None:
    r = FalseCrashReducer().reduce(
        "fuzz target exited", "void f() { _exit(0); }")
    assert r.verdict == DRIVER
    assert r.rule_id == "driver-calls-exit"


def test_exit_crash_without_exit_in_driver_is_undetermined() -> None:
    r = FalseCrashReducer().reduce(
        "fuzz target exited",
        "int LLVMFuzzerTestOneInput(const uint8_t *D, size_t S) { return 0; }")
    assert r.verdict == UNDETERMINED


def test_oom_allocation_is_annotated_but_not_auto_dismissed() -> None:
    reducer = FalseCrashReducer()
    crash = "==7== ERROR: libFuzzer: out-of-memory (malloc(18446744073709551615))"
    source = "void *p = malloc(Size); memset(p, 0, Size);"
    r = reducer.reduce(crash, source)
    assert r.verdict == DRIVER
    assert r.rule_id == "driver-unbounded-allocation"
    assert r.confidence == 0.6
    assert reducer.should_auto_dismiss(r) is False


def test_asan_allocation_size_too_big_matches() -> None:
    crash = "ERROR: AddressSanitizer: allocation-size-too-big on address 0x0"
    r = FalseCrashReducer().reduce(crash, "void *p = malloc(n);")
    assert r.verdict == DRIVER
    assert r.rule_id == "driver-unbounded-allocation"


def test_upstream_project_hint_never_overridden() -> None:
    r = FalseCrashReducer().reduce(
        "==42== ERROR: libFuzzer: fuzz target exited", "exit(1);",
        triage_hint=PROJECT)
    assert r.verdict == PROJECT


def test_plain_heap_overflow_without_driver_signature_stays_undetermined() -> None:
    crash = ("==1==ERROR: AddressSanitizer: heap-buffer-overflow on address "
             "0x602000000010 in png_read_row pngrutil.c:412")
    source = "uint8_t buf[128]; png_read_row(ctx, buf, NULL);"
    r = FalseCrashReducer().reduce(crash, source)
    assert r.verdict == UNDETERMINED


def test_to_dict_contains_new_rule_id() -> None:
    r = FalseCrashReducer().reduce("fuzz target exited", "exit(0);")
    d = r.to_dict()
    assert d["rule_id"] == "driver-calls-exit"
    assert d["verdict"] == DRIVER


def test_driver_infinite_loop_timeout_is_annotated_not_dismissed() -> None:
    reducer = FalseCrashReducer()
    crash = "==9== ERROR: libFuzzer: timeout after 25 seconds"
    source = "int LLVMFuzzerTestOneInput(const uint8_t *D, size_t S) {\n  while (1) {}\n}"
    r = reducer.reduce(crash, source)
    assert r.verdict == DRIVER
    assert r.rule_id == "driver-infinite-loop"
    assert r.confidence == 0.55
    assert reducer.should_auto_dismiss(r) is False


def test_timeout_without_driver_loop_stays_undetermined() -> None:
    r = FalseCrashReducer().reduce(
        "==9== ERROR: libFuzzer: timeout after 25 seconds",
        "int LLVMFuzzerTestOneInput(const uint8_t *D, size_t S) { return 0; }")
    assert r.verdict == UNDETERMINED


def test_driver_loop_detected_for_for_semicolon_loop() -> None:
    r = FalseCrashReducer().reduce("slow-unit: 12s", "for (;;) { step(); }")
    assert r.verdict == DRIVER
    assert r.rule_id == "driver-infinite-loop"
