"""Agent 的上下文管理（W10）：观察遮蔽（observation masking）。

W9 的 Agent 每一步都把完整历史重发一遍，输入 token 随步数近似平方增长：
中位数 3.5 万，最多 16 万，前 5 条实例占总量的 32%。

做法参考 Lindenbauer et al., 2025（The Complexity Trap, JetBrains Research）：在 SWE-agent 上，
把较早的工具输出替换成一行占位，成本约减半，解决率与 LLM 摘要相当。它不需要额外的 LLM 调用，
也不会像摘要那样引入新的错误。

规则：
  只遮蔽工具输出（role=tool），模型自己的话和工具调用参数全部保留，所以模型始终知道
  自己做过什么、看过哪里
  最近 keep_last 条工具输出原样保留
  短于 min_chars 的输出不遮蔽：find_definition 和 grep 的结果通常很短，信息密度高
  edit_file 的输出永不遮蔽：里面是累计 diff，是模型当前修改的唯一记录

遮蔽只影响发给模型的消息，不改原始历史。完整对话照样落盘，便于事后对照。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

NEVER_MASK = frozenset({"edit_file"})


@dataclass(frozen=True)
class MaskConfig:
    keep_last: int = 3
    min_chars: int = 600


def _call_index(messages: list[dict]) -> dict[str, tuple[str, dict]]:
    """tool_call_id -> (工具名, 参数)。"""
    idx: dict[str, tuple[str, dict]] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            try:
                args = json.loads(c.get("arguments") or "{}")
            except ValueError:
                args = {}
            idx[c["id"]] = (c["name"], args if isinstance(args, dict) else {})
    return idx


def placeholder(name: str, args: dict, chars: int) -> str:
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "edits")
    if len(shown) > 120:
        shown = shown[:120] + "..."
    return (f"[Output of {name}({shown}) omitted to save context ({chars} characters). "
            "Call the tool again if you need it.]")


def mask_observations(messages: list[dict], cfg: MaskConfig) -> tuple[list[dict], int]:
    """返回 (要发给模型的消息, 被遮蔽的工具输出条数)。不修改传入的列表。"""
    tool_pos = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    keep = set(tool_pos[-cfg.keep_last:]) if cfg.keep_last > 0 else set()
    calls = _call_index(messages)

    out: list[dict] = []
    n = 0
    for i, m in enumerate(messages):
        if m.get("role") != "tool" or i in keep:
            out.append(m)
            continue
        name, args = calls.get(m["tool_call_id"], ("unknown", {}))
        content = m["content"]
        if name in NEVER_MASK or len(content) < cfg.min_chars:
            out.append(m)
            continue
        out.append({**m, "content": placeholder(name, args, len(content))})
        n += 1
    return out, n
