"""对比 Agent（W9）和 Workflow（W8）在同一批实例上的结果。

用法：
  python scripts/agent_report.py results/<agent run> --workflow results/wf_sol_dev50_top20

只比较两边都有的实例。判断规则在跑实验之前定好（见 README W9）：
  规则 1  改对文件：逐条比较，净增加 >= 3 条
  规则 2  改错文件的补丁减少 >= 3 个，且改对文件的净变化不低于 -2
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load(run: Path) -> dict[str, dict]:
    rows = [json.loads(l) for l in open(run / "per_instance.jsonl", encoding="utf-8")]
    return {r["instance_id"]: r for r in rows if "error" not in r}


def how_found(row: dict, gold: set[str]) -> str:
    """agent 第一次看到 gold 文件之前用的是哪个工具。"""
    prev = "初始候选"
    for s in row.get("log", []):
        if s["tool"] == "view_file" and s["args"].get("path", "").lstrip("./") in gold:
            return prev
        if s["tool"] in ("search_code", "find_definition", "grep"):
            prev = s["tool"]
    return "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("--workflow", required=True)
    args = ap.parse_args()

    A, W = load(Path(args.agent)), load(Path(args.workflow))
    ids = [i for i in A if i in W]
    n = len(ids)
    if not n:
        print("两边没有共同的实例。")
        return

    def count(rows, key):
        return sum(1 for r in rows if r.get(key))

    a_rows, w_rows = [A[i] for i in ids], [W[i] for i in ids]
    a_wrong = [i for i in ids if A[i]["has_patch"] and not A[i]["file_hit"]]
    w_wrong = [i for i in ids if W[i]["has_patch"] and not W[i]["file_hit"]]

    print(f"共同实例 {n}\n")
    print("                Workflow   Agent")
    table = [("产出补丁", count(w_rows, "has_patch"), count(a_rows, "has_patch")),
             ("改对文件", count(w_rows, "file_hit"), count(a_rows, "file_hit")),
             ("改对位置", count(w_rows, "line_hit"), count(a_rows, "line_hit")),
             ("改错文件的补丁", len(w_wrong), len(a_wrong)),
             ("放弃", "-", count(a_rows, "gave_up"))]
    for label, w, a in table:
        pad = " " * (14 - 2 * len(label))   # 中文字符占两格
        print(f"  {label}{pad}{w:>8}{a:>8}")
    print()

    rescue = [i for i in ids if A[i]["file_hit"] and not W[i]["file_hit"]]
    damage = [i for i in ids if W[i]["file_hit"] and not A[i]["file_hit"]]
    print(f"改对文件：救回 {len(rescue)}，误伤 {len(damage)}，净 {len(rescue) - len(damage):+d}")
    for i in rescue:
        g = set(A[i]["gold_files"])
        src = "在初始候选里" if A[i].get("retrieval_hit") else "不在初始候选里"
        print(f"  救回 {i:<32} gold {src}，发现途径: {how_found(A[i], g)}")
    for i in damage:
        a = A[i]
        print(f"  误伤 {i:<32} 结束: {a['stop_reason']:<12} 看过 gold: {'是' if a['seen_gold'] else '否'}  "
              f"补丁改了: {', '.join(a['pred_files']) or '无'}")
    print()

    print(f"Agent 改错文件的补丁 {len(a_wrong)} 个")
    for i in a_wrong:
        a = A[i]
        print(f"  {i:<32} 看过 gold: {'是' if a['seen_gold'] else '否'}  改了: {', '.join(a['pred_files'])}")
    fixed = [i for i in w_wrong if i not in a_wrong]
    print(f"  W8 的错误补丁里，agent 没再犯的: {len(fixed)}/{len(w_wrong)}")
    print()

    gave = [i for i in ids if A[i]["gave_up"]]
    cost = [i for i in gave if W[i]["file_hit"]]
    print(f"Agent 放弃 {len(gave)} 条，其中 W8 改对了文件的 {len(cost)} 条（放弃的代价）")
    for i in gave:
        print(f"  {i:<32} W8 改对文件: {'是' if W[i]['file_hit'] else '否'}  "
              f"看过 gold: {'是' if A[i]['seen_gold'] else '否'}  理由: {A[i]['summary'][:80]}")
    print()

    stops = Counter(A[i]["stop_reason"] for i in ids)
    tools: Counter = Counter()
    for i in ids:
        tools.update(A[i]["tool_counts"])
    steps = [A[i]["steps"] for i in ids]
    print(f"过程   结束方式 {dict(stops)}   平均步数 {sum(steps) / n:.1f}   最多 {max(steps)}")
    print(f"       工具调用 {dict(tools.most_common())}")

    def tok(rows):
        return sum(r.get("usage", {}).get("prompt_tokens", 0) for r in rows), \
               sum(r.get("usage", {}).get("completion_tokens", 0) for r in rows)
    wi, wo = tok(w_rows)
    ai, ao = tok(a_rows)
    print(f"用量   Workflow {wi} 输入 + {wo} 输出   Agent {ai} 输入 + {ao} 输出（不含缓存命中）")
    print()

    net = len(rescue) - len(damage)
    r1 = net >= 3
    r2 = (len(w_wrong) - len(a_wrong)) >= 3 and net >= -2
    print("事先定好的判断规则")
    print(f"  规则 1  改对文件净增加 >= 3          净 {net:+d}  -> {'满足' if r1 else '不满足'}")
    print(f"  规则 2  错误补丁减少 >= 3 且净变化 >= -2  减少 {len(w_wrong) - len(a_wrong)}，净 {net:+d}"
          f"  -> {'满足' if r2 else '不满足'}")
    if n < 50:
        print(f"  （只有 {n} 条实例，规则按 50 条设计，这里仅供参考）")


if __name__ == "__main__":
    main()
