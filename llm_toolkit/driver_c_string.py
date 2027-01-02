"""Supplemental driver check: fuzzer input used as a NUL-terminated C string.

LibFuzzer calls ``LLVMFuzzerTestOneInput(const uint8_t *Data, size_t Size)``
where ``Data`` is an arbitrary byte buffer and is **not** NUL-terminated.
LLM-generated drivers occasionally drop ``Size`` and treat ``Data`` as a C
string: ``strlen((const char *)Data)`` or a single-argument
``std::string((const char *)Data)``. The same NUL-terminated assumption is
made by ``strdup``, ``strcpy``/``strcat``/``stpcpy`` sources,
``strcmp``/``strstr``/``strchr``/``strrchr``, single-argument
``std::string_view`` construction and copy-initialisation from ``Data``.
The same over-read happens when ``Data`` is printed as a C string: ``puts``/
``fputs`` on ``Data`` or a ``printf``-family format that consumes an argument
containing ``Data`` with ``%s`` (without an explicit ``.*`` precision). The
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


_PRINTF_FMT_INDEX = {
    'printf': 0,
    'fprintf': 1,
    'sprintf': 1,
    'snprintf': 2,
    'syslog': 1,
}
_PUTS_FUNCS = ('puts', 'fputs')
_PRINTF_CALL_RE = re.compile(
    r'\b(printf|fprintf|sprintf|snprintf|syslog|puts|fputs)\s*\(')
_UNBOUNDED_PERCENT_S_RE = re.compile(r'%[-+ #0]*\d*(?:\.\d+)?s')


def _split_call_args(text: str, start: int) -> list[str] | None:
  """Split top-level arguments of a call starting right after ``(``."""
  args: list[str] = []
  depth = 0
  quote: str | None = None
  escaped = False
  current: list[str] = []
  for ch in text[start:]:
    if quote is not None:
      current.append(ch)
      if escaped:
        escaped = False
      elif ch == '\\':
        escaped = True
      elif ch == quote:
        quote = None
      continue
    if ch in ('"', "'"):
      quote = ch
      current.append(ch)
      continue
    if ch == '(':
      depth += 1
    elif ch == ')':
      if depth == 0:
        args.append(''.join(current).strip())
        return args
      depth -= 1
    elif ch == ',' and depth == 0:
      args.append(''.join(current).strip())
      current = []
      continue
    current.append(ch)
  return None


def _formats_data_as_c_string(line: str, data_param: str) -> bool:
  """True when ``line`` prints ``data_param`` as a NUL-terminated string."""
  escaped_data = re.escape(data_param)
  for match in _PRINTF_CALL_RE.finditer(line):
    func = match.group(1)
    args = _split_call_args(line, match.end())
    if not args:
      continue
    if func in _PUTS_FUNCS:
      if re.search(rf'\b{escaped_data}\b', args[0]):
        return True
      continue
    fmt_index = _PRINTF_FMT_INDEX[func]
    if len(args) <= fmt_index:
      continue
    fmt = args[fmt_index]
    if not _UNBOUNDED_PERCENT_S_RE.search(fmt.replace('%%', '')):
      continue
    for arg in args[fmt_index + 1:]:
      if re.search(rf'\b{escaped_data}\b', arg):
        return True
  return False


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
    flagged = bool(nul_api_re.search(line) or std_string_init_re.search(line)
                   or _formats_data_as_c_string(line, data_param))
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
