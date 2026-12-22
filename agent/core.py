"""
计量经济学自主 Agent 核心引擎与 Baseline 对比运行器
"""
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any
from openai import OpenAI

from config import (
    ModelConfig,
    MAX_AGENT_STEPS,
    TEMPERATURE,
    estimate_cost_cny,
)
from .prompts import AGENT_SYSTEM_PROMPT, BASELINE_SYSTEM_PROMPT
from .tools import TOOLS_SCHEMA, dispatch_tool


@dataclass
class AgentRunResult:
    """单次任务执行的结构化结果（用于评分与作业报告导出）"""
    model_label: str
    task_id: str
    final_answer: str
    steps_used: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_cny: float
    elapsed_seconds: float
    executed_codes: List[str] = field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""


class EconometricsAgent:
    """具备数据探查、Python 沙盒执行、报错自修复与计量防坑核查的自主 Agent"""

    def __init__(self, model_config: ModelConfig, max_steps: int = MAX_AGENT_STEPS):
        if not model_config.is_configured:
            raise ValueError(
                f"模型 {model_config.name} 未配置有效 API Key，请在 .env 文件中填写。"
            )
        self.cfg = model_config
        self.max_steps = max_steps
        self.client = OpenAI(api_key=model_config.api_key, base_url=model_config.base_url)

    def run(self, task_prompt: str, task_id: str = "ad-hoc") -> AgentRunResult:
        t0 = time.time()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": task_prompt},
        ]

        total_prompt_tokens = 0
        total_completion_tokens = 0
        executed_codes: List[str] = []
        tool_trace: List[Dict[str, Any]] = []
        final_answer = ""
        steps_used = 0
        err_msg = ""

        try:
            for step in range(1, self.max_steps + 1):
                steps_used = step
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=TEMPERATURE,
                )

                if resp.usage:
                    total_prompt_tokens += resp.usage.prompt_tokens or 0
                    total_completion_tokens += resp.usage.completion_tokens or 0

                msg = resp.choices[0].message
                assistant_dict: Dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                }

                if msg.tool_calls:
                    assistant_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                    messages.append(assistant_dict)

                    for tc in msg.tool_calls:
                        t_name = tc.function.name
                        t_args = tc.function.arguments
                        if t_name == "execute_python":
                            executed_codes.append(t_args)
                        obs = dispatch_tool(t_name, t_args)
                        tool_trace.append({
                            "step": step,
                            "tool": t_name,
                            "args_preview": t_args[:300],
                            "obs_preview": obs[:500],
                        })
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": obs,
                        })
                else:
                    final_answer = msg.content or ""
                    messages.append(assistant_dict)
                    break
            else:
                # 达到最大步数限制时，强制要求模型总结当前已得到的结果
                messages.append({
                    "role": "user",
                    "content": "已达到最大工具调用步数，请立即基于目前已有输出总结最终答案，严格按指定格式汇报核心数值与结论。",
                })
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=TEMPERATURE,
                )
                if resp.usage:
                    total_prompt_tokens += resp.usage.prompt_tokens or 0
                    total_completion_tokens += resp.usage.completion_tokens or 0
                final_answer = resp.choices[0].message.content or ""
        except Exception as e:
            err_msg = str(e)
            final_answer = f"[运行异常] {err_msg}"

        elapsed = round(time.time() - t0, 2)
        cost = round(estimate_cost_cny(self.cfg.model, total_prompt_tokens, total_completion_tokens), 6)

        return AgentRunResult(
            model_label=self.cfg.name,
            task_id=task_id,
            final_answer=final_answer,
            steps_used=steps_used,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            estimated_cost_cny=cost,
            elapsed_seconds=elapsed,
            executed_codes=executed_codes,
            tool_trace=tool_trace,
            error=err_msg,
        )


class BaselineRunner:
    """对比基准 AI 运行器：直接调用通用大模型回答题目（不含本项目的防坑工具链与自修复循环）"""

    def __init__(self, model_config: ModelConfig):
        if not model_config.is_configured:
            raise ValueError(
                f"对比模型 {model_config.name} 未配置有效 API Key，请在 .env 文件中填写。"
            )
        self.cfg = model_config
        self.client = OpenAI(api_key=model_config.api_key, base_url=model_config.base_url)

    def run(self, task_prompt: str, task_id: str = "ad-hoc") -> AgentRunResult:
        t0 = time.time()
        prompt_tokens = 0
        completion_tokens = 0
        final_answer = ""
        err_msg = ""

        try:
            resp = self.client.chat.completions.create(
                model=self.cfg.model,
                messages=[
                    {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
                    {"role": "user", "content": task_prompt},
                ],
                temperature=TEMPERATURE,
            )
            if resp.usage:
                prompt_tokens = resp.usage.prompt_tokens or 0
                completion_tokens = resp.usage.completion_tokens or 0
            final_answer = resp.choices[0].message.content or ""
        except Exception as e:
            err_msg = str(e)
            final_answer = f"[运行异常] {err_msg}"

        elapsed = round(time.time() - t0, 2)
        cost = round(estimate_cost_cny(self.cfg.model, prompt_tokens, completion_tokens), 6)

        return AgentRunResult(
            model_label=self.cfg.name,
            task_id=task_id,
            final_answer=final_answer,
            steps_used=1,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_cny=cost,
            elapsed_seconds=elapsed,
            error=err_msg,
        )
