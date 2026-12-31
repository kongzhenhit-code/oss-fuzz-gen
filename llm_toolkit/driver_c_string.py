"""Supplemental driver check: fuzzer input used as a NUL-terminated C string.

LibFuzzer calls ``LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size)``
where ``Data`` is an arbitrary byte buffer and is **not** NUL-terminated.
LLM-generated drivers occasionally drop ``Size`` and treat ``Data`` as a C
string: ``strlen((const char *)Data)`` or a single-argument
``std::string((const char *)Data)``. The same NUL-terminated assumption is
made by ``strdup``, ``strcpy``/``strcat``/``stpcpy`` sources,
``strcmp``/``strstr``/``strchr``/``strrchr``, single-argument
``std::string_view`` construction and copy-initialisation from ``Data``. The
resulting read can run past the end of the buffer and produce a driver-side
(false) heap-buffer-overflow.

This module adds rule ``ARASH-ERCC-07`` for that pattern and exposes
:func:`augment_check_driver`, which returns the base
:func:`llm_toolkit.crash_rca.check_driver` findings plus the new rule in the
same deterministic ``(line, rule_id)`` order. It is purely syntactic and
conservative: length-aware forms such as ``std::string((const char *)Data,
Size)`` are not flagged.
"""

from __future__ import annotations

import re

from llm_toolkit import crash_rca

RULE_ID = 'ARASH-ERCC-07'


def check_c_string_misuse(source: str) -> tuple[crash_rca.DriverFinding, ...]:
  """Return ARASH-ERCC-07 findings for fuzzer input misused as a C string."""
  source = source or ''
  if not source.strip():
    return ()
  params = crash_rca._entry_parameters('LLVMFuzzerTestOneInput', source)
  if not params:
    return ()
  data_param = params[0]
  escaped_data = re.escape(data_param)
  code = [crash_rca._strip_comment(line) for line in source.splitlines()]
  # C string APIs that scan until a NUL byte: first-argument reads, the
  # source argument of copies, and either argument of comparisons/searches.
  nul_api_re = re.compile(
      rf'\b(?:strlen|strdup)\s*\(\s*(?:\([^)]*\)\s*)?{escaped_data}\b'
      rf'|\b(?:strcpy|strcat|stpcpy)\s*\([^,;]+,\s*'
      rf'(?:\([^)]*\)\s*)?{escaped_data}\b'
      rf'|\b(?:strcmp|strstr|strchr|strrchr)\s*\([^;]*'
      rf'(?:\([^)]*\)\s*)?{escaped_data}\b')
  std_string_call_re = re.compile(
      r'\bstd::(?:string|string_view)\s+[A-Za-z_]\w*\s*\(([^;]*)\)')
  std_string_init_re = re.compile(
      rf'\bstd::(?:string|string_view)\s+[A-Za-z_]\w*\s*=\s*'
      rf'(?:\([^)]*\)\s*)?{escaped_data}\b')
  findings: list[crash_rca.DriverFinding] = []
  for idx, line in enumerate(code):
    if not line.strip():
      continue
    flagged = bool(nul_api_re.search(line) or std_string_init_re.search(line))
    if not flagged:
      for match in std_string_call_re.finditer(line):
        args = match.group(1)
        if re.search(rf'\b{escaped_data}\b', args) and ',' not in args:
          flagged = True
          break
    if flagged:
      findings.append(crash_rca.DriverFinding(
          RULE_ID, idx + 1,
          f'fuzzer input `{data_param}` is used as a NUL-terminated C '
          'string without its length; libFuzzer buffers are not '
          'NUL-terminated and the read can run past the buffer'))
  return tuple(sorted(findings, key=lambda f: (f.line, f.rule_id)))


def augment_check_driver(source: str) -> tuple[crash_rca.DriverFinding, ...]:
  """Base driver checks plus the ARASH-ERCC-07 C-string misuse check."""
  base = list(crash_rca.check_driver(source))
  seen = {(f.rule_id, f.line) for f in base}
  extra = [f for f in check_c_string_misuse(source)
           if (f.rule_id, f.line) not in seen]
  merged = base + extra
  merged.sort(key=lambda f: (f.line, f.rule_id))
  return tuple(merged)
