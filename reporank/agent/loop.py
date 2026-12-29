"""ReAct Agent：模型每一步决定调用哪个工具，看到结果后再决定下一步。

和 W8 的 Workflow 相比，流程不再写死：先搜什么、看哪个文件、看几次、改不改，都由模型决定。
代价是步数和 token 不确定，所以有三道限制：

  步数上限      每个实例最多 max_steps 轮模型调用；最后一轮提示它提交或放弃
  观察长度上限  单次工具输出截断到 MAX_OBS_CHARS（见 tools.py）
  空转上限      模型连续几轮只说话不调用工具，就结束

结束方式记在 stop_reason 里：finish / give_up / max_steps / no_tool_call。
到达步数上限时，已经通过校验的修改照样提交。

W10 起可以开启上下文管理（context="mask"，见 context.py）：发给模型之前，
把较早的长工具输出换成一行占位。原始历史不变，完整对话照样落盘。
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

from ..llm.client import LLMClient
from . import prompts
from .context import MaskConfig, mask_observations
from .tools import TOOLS, RepoEnv


@dataclass
class AgentConfig:
    max_steps: int = 20
    max_idle_turns: int = 2         # 连续几轮不调用工具就结束
    max_issue_chars: int = 6000
    max_tokens: int = 4096          # 每轮模型输出上限（含推理）
    context: str = "full"           # full：每步发完整历史（W9）；mask：观察遮蔽（W10）
    mask: MaskConfig = field(default_factory=MaskConfig)


@dataclass
class StepLog:
    step: int
    tool: str
    args: dict
    result_chars: int
    result_head: str


@dataclass
class AgentResult:
    instance_id: str
    patch: str = ""
    stop_reason: str = ""
    steps: int = 0
    gave_up: bool = False
    summary: str = ""
    viewed_files: list[str] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    tool_counts: dict[str, int] = field(default_factory=dict)
    log: list[StepLog] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0
    masked: int = 0                 # 最后一步发送时被遮蔽的工具输出条数
    sent_chars: int = 0             # 各步发给模型的消息总字符数（输入规模的代理量，不依赖计费口径）
    repeat_views: int = 0           # 参数完全相同的 view_file 重复调用次数：遮蔽的副作用

    def to_dict(self) -> dict:
        d = asdict(self)
        d["log"] = [asdict(s) for s in self.log]
        return d


def _args_for_log(args: dict) -> dict:
    """日志里不存大段修改内容，只存长度。"""
    return {k: (v if not isinstance(v, str) or len(v) <= 200 else f"<{len(v)} chars>") for k, v in args.items()}


class ReActAgent:
    def __init__(self, llm: LLMClient, cfg: AgentConfig | None = None) -> None:
        self.llm = llm
        self.cfg = cfg or AgentConfig()

    def run(self, *, instance_id: str, repo: str, issue: str, candidates: list[str], env: RepoEnv,
            transcript: list | None = None) -> AgentResult:
        """candidates 是已经渲染好的候选行（"1. path — defines: ..."）。

        transcript 不为 None 时，把完整对话写进去，便于事后查看。
        """
        cfg = self.cfg
        res = AgentResult(instance_id)
        t0 = time.time()
        u0 = dict(self.llm.usage)
        messages: list[dict] = [
            {"role": "system", "content": prompts.SYSTEM},
            {"role": "user", "content": prompts.first_message(repo, issue, candidates, cfg.max_steps,
                                                              cfg.max_issue_chars)},
        ]
        counts: Counter = Counter()
        idle = 0

        for step in range(1, cfg.max_steps + 1):
            res.steps = step
            sent = messages
            if cfg.context == "mask":
                sent, res.masked = mask_observations(messages, cfg.mask)
            res.sent_chars += sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or []))
                                  for m in sent)
            turn = self.llm.chat_tools(sent, TOOLS, stage=f"agent:{step}", max_tokens=cfg.max_tokens)
            messages.append({"role": "assistant", "content": turn.text,
                             "tool_calls": [c.__dict__ for c in turn.tool_calls]})

            if not turn.tool_calls:
                idle += 1
                if idle > cfg.max_idle_turns:
                    res.stop_reason = "no_tool_call"
                    break
                messages.append({"role": "user", "content": prompts.nudge(cfg.max_steps - step)})
                continue
            idle = 0

            for call in turn.tool_calls:
                if env.done:  # 同一轮里 finish 之后的调用不再执行
                    break
                try:
                    args = json.loads(call.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                    out = env.call(call.name, args)
                except ValueError as e:
                    args, out = {}, f"Invalid JSON arguments: {e}"
                counts[call.name] += 1
                res.log.append(StepLog(step, call.name, _args_for_log(args), len(out), out[:160]))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": out})

            if env.done:
                res.stop_reason = "give_up" if env.gave_up else "finish"
                break
            if step == cfg.max_steps - 1:
                messages.append({"role": "user", "content": prompts.LAST_STEP})
        else:
            res.stop_reason = "max_steps"

        res.gave_up = env.gave_up
        res.summary = env.summary
        res.patch = "" if env.gave_up else env.patch()
        res.viewed_files = list(env.viewed)
        res.edited_files = sorted(env.working)
        res.tool_counts = dict(counts)
        seen: Counter = Counter(json.dumps(s.args, sort_keys=True) for s in res.log if s.tool == "view_file")
        res.repeat_views = sum(c - 1 for c in seen.values())
        res.usage = {k: self.llm.usage[k] - u0.get(k, 0) for k in self.llm.usage}
        res.seconds = round(time.time() - t0, 2)
        if transcript is not None:
            transcript.extend(messages)
        return res
