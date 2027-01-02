"""EnhancerTemplateBuilder instruction-slot wiring for repair feedback."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from llm_toolkit import repair_feedback
from llm_toolkit.prompts import TextPrompt


def _import_builder():
    """Import EnhancerTemplateBuilder, stubbing optional heavy deps if absent.

    prompt_builder imports cloud/storage and optional LLM SDK modules at
    module import time; none of them are exercised by prompt formatting, so
    in a minimal test environment we stub only the missing modules.
    """
    try:
        from llm_toolkit.prompt_builder import EnhancerTemplateBuilder
        return EnhancerTemplateBuilder
    except ImportError:
        for name in list(sys.modules):
            if (name in ('llm_toolkit.prompt_builder', 'llm_toolkit.models',
                         'results') or name == 'data_prep' or
                    name.startswith('data_prep.')):
                sys.modules.pop(name, None)

    def _stub(name, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module

    _stub('data_prep', introspector=SimpleNamespace(),
          project_targets=SimpleNamespace())
    _stub('llm_toolkit.models', LLM=object, OpenAILLM=object)
    _stub('results', **{
        k: type(k, (), {}) for k in (
            'AnalysisResult', 'BuildResult', 'CoverageResult',
            'CrashContextResult', 'CrashResult', 'RunResult')
    })
    from llm_toolkit.prompt_builder import EnhancerTemplateBuilder
    return EnhancerTemplateBuilder


EnhancerTemplateBuilder = _import_builder()


class _FileType:
    value = "c"

    def __eq__(self, other):  # never equals FileType.CPP sentinel
        return False

    def __hash__(self):
        return hash(self.value)


class _Model:
    context_window = 100000

    def prompt_type(self):
        return TextPrompt

    def estimate_token_num(self, text):
        return max(1, len(text) // 4)


def _benchmark():
    return SimpleNamespace(
        file_type=_FileType(),
        is_c_target=True,
        is_cpp_target=False,
        function_signature="int LLVMFuzzerTestOneInput(const uint8_t*, size_t)",
        project="libpng",
        needs_extern=False,
    )


def _build_result():
    return SimpleNamespace(
        fuzz_target_source=(
            "int LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size) {\n"
            "  return 0;\n}\n"),
        build_script_source="",
    )


ERRORS = ["fuzz.c:14:3: error: 'png_structp' was not declared in this scope"]


def _build(instruction: str) -> str:
    builder = EnhancerTemplateBuilder(
        _Model(),
        _benchmark(),
        _build_result(),
        error_desc="",
        errors=list(ERRORS),
        instruction=instruction,
    )
    prompt = builder.build(example_pair=[], tool_guides="", project_dir="/src")
    return prompt.gettext()


def test_default_instruction_is_empty_and_prompt_has_no_feedback_block() -> None:
    text = _build("")
    assert "<repair_feedback>" not in text
    assert "<instruction>" not in text
    assert "Below is the error to fix:" in text


def test_instruction_renders_into_fixer_prompt() -> None:
    instruction = (
        "<repair_feedback>\n"
        "- [missing_declaration] 'png_structp' was not declared in this scope"
        " => Check the #includes for the symbol.\n"
        "</repair_feedback>")
    text = _build(instruction)
    assert "<instruction>" in text
    assert instruction in text
    assert (text.index("Below is the error to fix:") <
            text.index(instruction) < text.index("Fix code:"))


def test_env_gated_maybe_context_flows_into_builder(monkeypatch) -> None:
    monkeypatch.delenv(repair_feedback.REPAIR_FEEDBACK_ENV, raising=False)
    assert repair_feedback.maybe_repair_context(ERRORS) == ""
    monkeypatch.setenv(repair_feedback.REPAIR_FEEDBACK_ENV, "1")
    ctx = repair_feedback.maybe_repair_context(ERRORS)
    assert ctx.startswith("<repair_feedback>")
    text = _build(ctx)
    assert "missing_declaration" in text
    assert "[missing_declaration]" in text
    assert "png_structp" in text


def test_builder_keeps_default_behaviour_when_instruction_omitted() -> None:
    builder = EnhancerTemplateBuilder(_Model(), _benchmark(), _build_result(),
                                      "", list(ERRORS))
    assert builder.instruction == ""
    prompt = builder.build(example_pair=[])
    assert "<instruction>" not in prompt.gettext()
