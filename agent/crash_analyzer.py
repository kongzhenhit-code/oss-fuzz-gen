# Copyright 2025 Google LLC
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
"""An LLM agent to analyze and provide insight of a fuzz target's runtime crash.
Use it as a usual module locally, or as script in cloud builds.
"""
import argparse
import os
import subprocess as sp
from typing import Optional

import logger
from agent.base_agent import BaseAgent
from experiment import evaluator as evaluator_lib
from experiment import oss_fuzz_checkout
from experiment.workdir import WorkDirs
from llm_toolkit import crash_rca
from llm_toolkit import false_crash_reducer
from llm_toolkit import prompt_builder
from llm_toolkit import self_improvement_memory
from llm_toolkit.models import LLM
from llm_toolkit.prompts import Prompt
from results import AnalysisResult, CrashResult, Result, RunResult
from tool.base_tool import BaseTool
from tool.container_tool import ProjectContainerTool
from tool.gdb_tool import GDBTool

MAX_ROUND = 100


class CrashAnalyzer(BaseAgent):
  """The Agent to analyze a runtime crash and provide insight to fuzz target."""

  def __init__(self,
               trial: int,
               llm: LLM,
               args: argparse.Namespace,
               tools: Optional[list[BaseTool]] = None,
               name: str = '',
               artifact_path: str = '') -> None:
    super().__init__(trial, llm, args, tools, name)
    self.artifact_path = artifact_path

  def _initial_prompt(self, results: list[Result]) -> Prompt:
    """Constructs initial prompt of the agent."""
    last_result = results[-1]

    if isinstance(last_result, RunResult):
      # Optional Arash-style compaction (OFG_ARASH_RCA=1): tighter crash
      # report + parameter-guided driver slice. No-op when the flag is unset.
      crash_info = last_result.run_error
      driver_code = last_result.fuzz_target_source
      crash_func = last_result.crash_func or {}
      driver_line = (crash_func.get('LLVMFuzzerTestOneInput')
                     if isinstance(crash_func, dict) else None)
      crash_info, driver_code = crash_rca.maybe_compact_prompt_inputs(
          crash_info, driver_code, driver_line=driver_line)
      crash_analyzer_prompt_builder = \
        prompt_builder.CrashAnalyzerTemplateBuilder(
          model=self.llm,
          benchmark=last_result.benchmark)
      prompt = crash_analyzer_prompt_builder.build_crash_analyzer_prompt(
          last_result.benchmark, driver_code, crash_info,
          last_result.crash_func)
      return prompt

    logger.error("Expected a RunResult object in results list",
                 trial=self.trial)
    return prompt_builder.CrashAnalyzerTemplateBuilder(self.llm).build([])

  def _format_gdb_execution_result(
      self,
      gdb_command: str,
      process: sp.CompletedProcess,
      previous_prompt: Optional[Prompt] = None) -> str:
    """Formats a prompt based on gdb execution result."""
    if previous_prompt:
      previous_prompt_text = previous_prompt.get()
    else:
      previous_prompt_text = ''

    raw_lines = process.stdout.strip().splitlines()
    if raw_lines and raw_lines[-1].strip().startswith("(gdb)"):
      raw_lines.pop()
    if raw_lines:
      raw_lines[0] = f'(gdb) {raw_lines[0].strip()}'
    processed_stdout = '\n'.join(raw_lines)

    stdout = self.llm.truncate_prompt(processed_stdout,
                                      previous_prompt_text).strip()
    stderr = self.llm.truncate_prompt(process.stderr,
                                      stdout + previous_prompt_text).strip()
    return (f'<gdb command>\n{gdb_command.strip()}\n</gdb command>\n'
            f'<gdb output>\n{stdout}\n</gdb output>\n'
            f'<stderr>\n{stderr}\n</stderr>\n')

  def _container_handle_gdb_command(self, response: str, tool: GDBTool,
                                    prompt: Prompt) -> Prompt:
    """Handles the command from LLM with gdb tool."""
    prompt_text = ''
    for command in self._parse_tags(response, 'gdb'):
      process = tool.execute_in_screen(command)
      prompt_text += self._format_gdb_execution_result(
          command, process, previous_prompt=prompt) + '\n'
      prompt.append(prompt_text)
    return prompt

  def _container_handle_conclusion(self, cur_round: int, response: str,
                                   crash_result: CrashResult) -> None:
    """Parses LLM conclusion, analysis and suggestion."""
    logger.info('----- ROUND %02d Received conclusion -----',
                cur_round,
                trial=self.trial)

    conclusion = self._parse_tag(response, 'conclusion')
    if conclusion == 'False':
      crash_result.true_bug = False
    elif conclusion == 'True':
      crash_result.true_bug = True
    else:
      logger.error('***** Failed to match conclusion in %02d rounds *****',
                   cur_round,
                   trial=self.trial)

    crash_result.insight = self._parse_tag(response, 'analysis and suggestion')
    if not crash_result.insight:
      logger.error('Round %02d No analysis and suggestion in conclusion: %s',
                   cur_round,
                   response,
                   trial=self.trial)

  def _container_tool_reaction(self, cur_round: int, response: str,
                               crash_result: CrashResult) -> Optional[Prompt]:
    """Validates LLM conclusion or executes its command."""
    extra_note = ''
    # If there's a conclusion tag and a tool usage tag, then there's an error
    prompt = prompt_builder.CrashAnalyzerTemplateBuilder(self.llm,
                                                         None).build([])
    if self._parse_tag(response, 'gdb output') or self._parse_tag(
        response, 'gdb command'):
      extra_note = 'NOTE: It seems you have hallucinated interaction with the GDB tool. ' \
      'You MUST restart the GDB interaction again and erase the previous interaction from your memory.'
      self.gdb_tool_used = False
      return self._container_handle_invalid_tool_usage(
          [self.gdb_tool, self.bash_tool], cur_round, response, prompt,
          extra_note)
    if self._parse_tag(response, 'conclusion') and (self._parse_tag(
        response, 'gdb') or self._parse_tag(response, 'bash')):
      extra_note = 'NOTE: You cannot provide both tool commands and conclusion in the same response.'
      return self._container_handle_invalid_tool_usage(
          [self.gdb_tool, self.bash_tool], cur_round, response, prompt,
          extra_note)

    if self._parse_tag(response, 'conclusion'):
      if not self.gdb_tool_used:
        extra_note = 'NOTE: You MUST use the provided GDB tool to analyze the crash before providing a conclusion.'
        return self._container_handle_invalid_tool_usage(
            [self.gdb_tool, self.bash_tool], cur_round, response, prompt,
            extra_note)
      return self._container_handle_conclusion(cur_round, response,
                                               crash_result)
    if self._parse_tag(response, 'gdb'):
      self.gdb_tool_used = True
      return self._container_handle_gdb_command(response, self.gdb_tool, prompt)
    if self._parse_tag(response, 'bash'):
      return self._container_handle_bash_command(response, self.bash_tool,
                                                 prompt)
    # Finally handle invalid responses.
    return self._container_handle_invalid_tool_usage(
        [self.gdb_tool, self.bash_tool], cur_round, response, prompt)

  def _maybe_reduce_false_crash(self, last_result: RunResult,
                                crash_result: CrashResult) -> bool:
    """Optional deterministic false-crash pre-pass (FalseCrashReducer).

    Enabled only when ``OFG_FALSE_CRASH_REDUCTION=1``. When a high-confidence
    driver-induced signature matches, the crash is marked as a false positive
    and the expensive GDB loop can be skipped. Default behaviour is unchanged.
    Returns True if the crash was deterministically dismissed.
    """
    if os.environ.get('OFG_FALSE_CRASH_REDUCTION') != '1':
      return False
    reducer = false_crash_reducer.FalseCrashReducer()
    reduction = false_crash_reducer.reduce_run_result(last_result, reducer=reducer)
    if reducer.should_auto_dismiss(reduction):
      crash_result.true_bug = False
      crash_result.insight = (
          f'[FalseCrashReducer:{reduction.rule_id}] {reduction.reason}')
      logger.info('Deterministic false-crash reduction: %s',
                  reduction.rule_id,
                  trial=self.trial)
      return True
    return False

  def _maybe_inject_memory(self, prompt: Prompt, benchmark) -> None:
    """Optional RSI Self-Improvement Memory injection.

    Enabled only when ``OFG_SIM_PATH`` points at a JSON-lines memory store.
    Relevant prior improvement experiences are prepended to the prompt so the
    agent reuses what worked and avoids repeating failed approaches.
    """
    path = os.environ.get('OFG_SIM_PATH')
    if not path:
      return
    try:
      memory = self_improvement_memory.SelfImprovementMemory(path=path)
      query = f'{benchmark.project} {benchmark.function_signature}'
      # Optional retrieval tuning: OFG_SIM_WEIGHTING=idf|bm25 turns on IDF
      # or BM25 length-normalised weighting, OFG_SIM_DIVERSITY=0.3 adds MMR
      # de-duplication. Both default to the original overlap ranking.
      requested_weighting = os.environ.get(
          'OFG_SIM_WEIGHTING', '').strip().lower()
      weighting = (requested_weighting
                   if requested_weighting in ('idf', 'bm25') else 'overlap')
      try:
        diversity = float(os.environ.get('OFG_SIM_DIVERSITY', '0') or 0)
      except ValueError:
        diversity = 0.0
      experiences = memory.retrieve(
          query, k=3, context_filter={'project': benchmark.project},
          weighting=weighting, diversity=diversity)
      block = memory.render_context(experiences)
      if block:
        prompt.append(block)
    except (OSError, ValueError) as exc:
      logger.warning('SIM injection skipped: %s', exc, trial=self.trial)

  def _maybe_record_memory(self, benchmark, crash_result: CrashResult) -> None:
    """Optional RSI Self-Improvement Memory recording of this trial's outcome."""
    path = os.environ.get('OFG_SIM_PATH')
    if not path:
      return
    try:
      memory = self_improvement_memory.SelfImprovementMemory(path=path)
      experience = self_improvement_memory.Experience(
          modification=f'crash analysis trial {self.trial}',
          rationale=crash_result.insight or 'no insight',
          expected_result='identify whether the crash is a true project bug',
          actual_result=('true bug' if crash_result.true_bug else 'false crash'),
          outcome='success' if crash_result.true_bug else 'failure',
          context={'project': benchmark.project,
                   'function': benchmark.function_signature},
          tags=['crash', 'triage'])
      # Optional RRSI-style admission gate (arXiv:2609.24972): only when
      # OFG_SIM_GATE=1 are duplicate / trivial / near-duplicate experiences
      # pruned before entering the store. Default path is unchanged.
      if os.environ.get('OFG_SIM_GATE', '').strip() == '1':
        _, reason = memory.record_gated(experience)
        if reason != 'accepted':
          logger.info('SIM admission gate rejected experience: %s',
                      reason, trial=self.trial)
      else:
        memory.record(experience)
    except (OSError, ValueError) as exc:
      logger.warning('SIM recording skipped: %s', exc, trial=self.trial)

  def execute(self, result_history: list[Result]) -> AnalysisResult:
    """Executes the agent based on previous run result."""
    WorkDirs(self.args.work_dirs.base, keep=True)
    last_result = result_history[-1]
    benchmark = last_result.benchmark
    logger.info('Executing Crash Analyzer', trial=self.trial)
    assert isinstance(last_result, RunResult)

    # Optional deterministic false-crash pre-pass: a high-confidence
    # driver-induced crash is dismissed without spinning up GDB containers.
    early_crash_result = CrashResult(benchmark=benchmark,
                                     trial=last_result.trial,
                                     work_dirs=last_result.work_dirs,
                                     author=self,
                                     chat_history={self.name: ''},
                                     stacktrace=last_result.run_error)
    if self._maybe_reduce_false_crash(last_result, early_crash_result):
      self._maybe_record_memory(benchmark, early_crash_result)
      return AnalysisResult(
          author=self,
          run_result=last_result,
          crash_result=early_crash_result,
          chat_history={self.name: early_crash_result.to_dict()})

    if not os.path.exists(last_result.artifact_path):
      logger.error('Artifact path %s does not exist',
                   last_result.artifact_path,
                   trial=self.trial)

    # TODO(dongge): Move these to oss_fuzz_checkout.
    generated_target_name = os.path.basename(benchmark.target_path)
    sample_id = os.path.splitext(generated_target_name)[0]
    generated_oss_fuzz_project = (
        f'{benchmark.id}-{sample_id}-gdb-{self.trial:02d}')
    generated_oss_fuzz_project = oss_fuzz_checkout.rectify_docker_tag(
        generated_oss_fuzz_project)

    # TODO(dongge): Write to OSS-Fuzz project dir files directly.
    fuzz_target_path = os.path.join(last_result.work_dirs.fuzz_targets,
                                    f'{self.trial:02d}.fuzz_target')
    with open(fuzz_target_path, 'w') as ft_file:
      ft_file.write(last_result.fuzz_target_source)
    if last_result.build_script_source:
      build_script_path = os.path.join(last_result.work_dirs.fuzz_targets,
                                       f'{self.trial:02d}.build_script')
      with open(build_script_path, 'w') as ft_file:
        ft_file.write(last_result.build_script_source)
    else:
      build_script_path = ''

    evaluator_lib.Evaluator.create_ossfuzz_project_with_gdb(
        benchmark, generated_oss_fuzz_project, fuzz_target_path, last_result,
        build_script_path, last_result.artifact_path)

    self.gdb_tool = GDBTool(benchmark,
                            result=last_result,
                            name='gdb',
                            project_name=generated_oss_fuzz_project)
    #TODO(dongge): Use a dedicated debugger image, which has the binary and
    #source code.
    self.gdb_tool.execute(
        'apt update && '
        'apt install -y software-properties-common && '
        'add-apt-repository -y ppa:ubuntu-toolchain-r/test && '
        'apt update && '
        'apt install -y gdb screen')
    self.gdb_tool.execute('export CFLAGS="$CFLAGS -g -O0"')
    self.gdb_tool.execute('export CXXFLAGS="$CXXFLAGS -g -O0"')
    self.gdb_tool.execute('compile > /dev/null')
    # Launch GDB and load fuzz target binary
    self.gdb_tool.execute(f'screen -dmS gdb_session -L '
                          f'-Logfile /tmp/gdb_log.txt '
                          f'gdb /out/{last_result.benchmark.target_name}')
    # Define variable to keep track of gdb tool usage
    self.gdb_tool_used = False
    self.bash_tool = ProjectContainerTool(
        benchmark, name='check', project_name=generated_oss_fuzz_project)
    self.bash_tool.compile(extra_commands=' && rm -rf /out/* > /dev/null')
    prompt = self._initial_prompt(result_history)
    prompt.add_problem(self.gdb_tool.tutorial())
    prompt.add_problem(self.bash_tool.tutorial())
    self._maybe_inject_memory(prompt, benchmark)
    crash_result = CrashResult(benchmark=benchmark,
                               trial=last_result.trial,
                               work_dirs=last_result.work_dirs,
                               author=self,
                               chat_history={self.name: ''},
                               stacktrace=last_result.run_error)
    cur_round = 1
    try:
      client = self.llm.get_chat_client(model=self.llm.get_model())
      while prompt and cur_round < MAX_ROUND:
        response = self.chat_llm(cur_round=cur_round,
                                 client=client,
                                 prompt=prompt,
                                 trial=self.trial)
        prompt = self._container_tool_reaction(cur_round, response,
                                               crash_result)
        cur_round += 1
        self._sleep_random_duration(trial=self.trial)
    finally:
      # Cleanup: stop the container
      logger.debug('Stopping the crash analyze containers: %s, %s',
                   self.gdb_tool.container_id,
                   self.bash_tool.container_id,
                   trial=self.trial)
      self.gdb_tool.terminate()
      self.bash_tool.terminate()

    self._maybe_record_memory(benchmark, crash_result)
    analysis_result = AnalysisResult(
        author=self,
        run_result=last_result,
        crash_result=crash_result,
        chat_history={self.name: crash_result.to_dict()})
    return analysis_result
