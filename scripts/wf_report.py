"""把一次 workflow 运行的结果按"在哪一步丢的"拆开。

用法：
  python scripts/wf_report.py results/wf_sol_dev50

每个实例归到它第一次丢掉 gold 的那一步：
  A 检索漏检        gold 不在检索前 N 名里，LLM 没机会看到
  B 选文件漏选      gold 在检索结果里，但 LLM 没选
  C 补丁改错文件    选中了 gold，但补丁没改它（或没产出补丁）
  D 位置不对        改对了文件，改动位置和 gold 不重合
  E 文件和位置都对

另外两项：
  选文件的救回 / 误伤：LLM 第 1 个文件和检索 Top-1 相比，救回几个、改错几个
  模型点名了没看到的 gold：A/B 类实例里，模型的回答中提到了 gold 文件
  （严格：完整路径或点分模块名；宽松：文件名，或去掉 .py 后作为单词出现）
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

BUCKETS = [
    ("A", "检索漏检"),
    ("B", "选文件漏选"),
    ("C", "补丁改错文件 / 无补丁"),
    ("D", "文件对、位置不对"),
    ("E", "文件和位置都对"),
]


def bucket(r: dict) -> str:
    if not r.get("retrieval_hit"):
        return "A"
    if not r.get("select_hit"):
        return "B"
    if not r.get("file_hit"):
        return "C"
    if not r.get("line_hit"):
        return "D"
    return "E"


def mentions(text: str, gold: str) -> tuple[bool, bool]:
    """(严格提到, 宽松提到)。"""
    p = gold[:-3] if gold.endswith(".py") else gold
    base = Path(gold).name
    stem = Path(gold).stem
    # 只认完整路径和点分模块名。单独的文件名（utils.py、creation.py）在仓库里常有同名文件，
    # 模型谈论自己选的同名文件也会被误算，所以只算宽松
    strict = gold in text or p.replace("/", ".") in text
    if stem == "__init__":  # __init__.py 太常见，宽松匹配用上一级目录名
        stem = Path(gold).parent.name
    loose = strict or base in text or re.search(rf"\b{re.escape(stem)}\b", text) is not None
    return strict, loose


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    run = Path(args.run)

    rows = [json.loads(l) for l in open(run / "per_instance.jsonl", encoding="utf-8")]
    rows = [r for r in rows if "error" not in r]
    said: dict[str, list[str]] = defaultdict(list)
    for l in open(run / "traces.jsonl", encoding="utf-8"):
        d = json.loads(l)
        said[d["instance_id"]].append(d.get("response", ""))
    n = len(rows)

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[bucket(r)].append(r)

    print(f"实例 {n}\n")
    print("按丢失位置拆分（每个实例只算第一次丢的地方）")
    for b, name in BUCKETS:
        g = groups.get(b, [])
        print(f"  {b} {name:<20} {len(g):>3}  ({len(g) / n:.0%})")
        for r in g:
            if b != "E":
                extra = ""
                if b in "AB":
                    sel = ", ".join(r.get("selected_files") or []) or "-"
                    extra = f"  选了: {sel}"
                elif b == "C":
                    pf = ", ".join(r.get("pred_files") or []) or "无补丁"
                    extra = f"  补丁改了: {pf}"
                print(f"      {r['instance_id']:<32} gold: {', '.join(r['gold_files'])}{extra}")
    print()

    rt = sum(1 for r in rows if r.get("retrieval_top1_hit"))
    st = sum(1 for r in rows if r.get("select_top1_hit"))
    rescue = [r["instance_id"] for r in rows if r.get("select_top1_hit") and not r.get("retrieval_top1_hit")]
    damage = [r["instance_id"] for r in rows if r.get("retrieval_top1_hit") and not r.get("select_top1_hit")]
    rh = sum(1 for r in rows if r.get("retrieval_hit"))
    sh = sum(1 for r in rows if r.get("select_hit"))
    print("LLM 选文件 vs 检索")
    print(f"  Top-1 命中     检索 {rt}/{n}   LLM {st}/{n}   救回 {len(rescue)}  误伤 {len(damage)}")
    print(f"  候选里有 gold  检索前 N 名 {rh}/{n}   LLM 选中的文件 {sh}/{n}   (选文件阶段的上限是 {rh})")
    if damage:
        print(f"  误伤: {', '.join(damage)}")
    print()

    patched = [r for r in rows if r.get("has_patch")]
    right = [r for r in patched if r.get("file_hit")]
    print("补丁")
    print(f"  产出补丁 {len(patched)}/{n}，其中改对文件 {len(right)}（准确率 {len(right) / max(1, len(patched)):.0%}）")
    wrong = [r["instance_id"] for r in patched if not r.get("file_hit")]
    if wrong:
        print(f"  改错文件却照样输出了补丁: {len(wrong)} 个")
    print()

    print("模型点名了没看到的 gold 文件（A/B 类）")
    hits = 0
    for r in groups.get("A", []) + groups.get("B", []):
        text = "\n".join(said.get(r["instance_id"], []))
        res = [mentions(text, g) for g in r["gold_files"]]
        strict = any(s for s, _ in res)
        loose = any(lo for _, lo in res)
        hits += strict
        tag = "严格" if strict else ("宽松" if loose else "-")
        print(f"  {r['instance_id']:<32} {tag}")
    ab = len(groups.get("A", [])) + len(groups.get("B", []))
    print(f"  严格提到 {hits}/{ab}")


if __name__ == "__main__":
    main()
