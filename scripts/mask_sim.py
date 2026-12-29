"""离线模拟：同一条轨迹在不同遮蔽窗口下，发给模型的输入有多大（W10 诊断）。

用法：
  python scripts/mask_sim.py results/agent_full

拿完整历史那次运行的对话（transcripts.jsonl），假设 Agent 的行为完全不变，
重算每一步发送的内容在遮蔽之后有多长。得到的是遮蔽在「机械上」能省多少，
是一个上限：真实运行里，模型看不到旧输出后会多看、多走几步，把一部分节省吃回去。

真实节省 = 机械节省 − 行为变化的代价。两者分开，才知道失败出在哪一边。

大小按字符计，加上每次调用都要发的系统提示和工具定义。字符与 token 大致成正比，
所以比例可以直接看作 token 的比例。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reporank.agent.context import MaskConfig, mask_observations  # noqa: E402
from reporank.agent.tools import TOOLS  # noqa: E402

TOOLS_CHARS = len(json.dumps(TOOLS))  # 每次调用都要带上的工具定义


def size(msgs: list[dict]) -> int:
    return TOOLS_CHARS + sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or []))
                             for m in msgs)


def per_call_prefixes(messages: list[dict]) -> list[list[dict]]:
    """第 i 次模型调用发出的消息 = 第 i 条 assistant 消息之前的全部历史。"""
    return [messages[:i] for i, m in enumerate(messages) if m["role"] == "assistant"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="完整历史模式的运行目录")
    ap.add_argument("--windows", default="1,2,3,5,8,10")
    ap.add_argument("--min-chars", type=int, default=600)
    args = ap.parse_args()
    windows = [int(x) for x in args.windows.split(",")]

    rows = [json.loads(l) for l in open(Path(args.run) / "transcripts.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["messages"]]
    full_tot = 0
    sim_tot = {k: 0 for k in windows}
    per_inst: dict[int, list[float]] = {k: [] for k in windows}
    steps = []
    for r in rows:
        calls = per_call_prefixes(r["messages"])
        steps.append(len(calls))
        f = sum(size(c) for c in calls)
        full_tot += f
        for k in windows:
            cfg = MaskConfig(keep_last=k, min_chars=args.min_chars)
            s = sum(size(mask_observations(c, cfg)[0]) for c in calls)
            sim_tot[k] += s
            per_inst[k].append(1 - s / f if f else 0.0)

    print(f"实例 {len(rows)}   平均步数 {statistics.mean(steps):.1f}   中位数 {statistics.median(steps):.0f}")
    print(f"假设 Agent 行为不变，遮蔽能省下的输入（min_chars={args.min_chars}）：\n")
    print("  保留最近 N 条   总输入减少   单条实例减少的中位数   有节省的实例")
    for k in windows:
        red = 1 - sim_tot[k] / full_tot
        xs = per_inst[k]
        hit = sum(1 for x in xs if x > 0.001)
        print(f"  {k:>8}       {red:>8.0%}        {statistics.median(xs):>8.0%}            {hit:>3}/{len(xs)}")

    # 按步数分组：节省集中在哪类轨迹上
    k0 = 3 if 3 in windows else windows[0]
    cfg = MaskConfig(keep_last=k0, min_chars=args.min_chars)
    buckets = {"<=6 步": [0, 0], "7-12 步": [0, 0], ">=13 步": [0, 0]}
    for r in rows:
        calls = per_call_prefixes(r["messages"])
        n = len(calls)
        b = "<=6 步" if n <= 6 else ("7-12 步" if n <= 12 else ">=13 步")
        buckets[b][0] += sum(size(c) for c in calls)
        buckets[b][1] += sum(size(mask_observations(c, cfg)[0]) for c in calls)
    print(f"\n按轨迹长度分组（保留最近 {k0} 条）：")
    for b, (f, s) in buckets.items():
        if f:
            print(f"  {b:<8} 占完整历史输入的 {f / full_tot:>4.0%}   遮蔽后减少 {1 - s / f:>4.0%}")


if __name__ == "__main__":
    main()
