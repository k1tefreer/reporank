"""W7 门控诊断：基础排序「没把握」的时候才让图先验介入。

W7 的融合实验显示，图先验在每组配置下都能救回 5~6 条排错的实例，
但同时会把本来排对的实例挤下第一名，两者相抵，净效果接近零。
如果事先知道哪些查询排错了、只在这些查询上用图先验，就只有救回、没有误伤。

「事先判断检索结果靠不靠谱」在信息检索里叫查询性能预测（QPP）。
这里用最简单的预测量：基础排序第 1 名与第 2 名的相对分数差

    margin = (s1 - s2) / s1

差距大说明有把握，差距小说明没把握。

为什么不用重跑融合实验：门控按查询整体决定，一条查询要么用基础排序、
要么用图先验排序。两种排序在每条实例上的 R@1 / MRR 已经存在 results/
里，只要再算出每条查询的 margin，任意阈值下的门控结果都能精确算出来。

事先定好的规则：
  1. margin 预测基础排序 Top-1 是否正确的 AUC < 0.65：门控不可用，W7 收尾
  2. 否则正式结果只看一条预先定好的规则：margin 低于中位数（最没把握的一半）
     才用图先验。其他阈值只作参考，不用来挑最优 —— 避免在同一批数据上挑阈值

用法：
  python scripts/qpp_diag.py --data data/swebench_lite.jsonl --limit 50 --emb-model bge-small
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

AUC_THRESHOLD = 0.65
PREREGISTERED_FRACTION = 0.5

DEFAULT_PRIOR_RUNS = [
    "w7_graph-global-w0.5",
    "w7_graph-global-w1",
    "w7_graph-ppr-w0.5",
    "w7_graph-ppr-w1",
]


# --------------------------------------------------------------------------
# 纯函数（有单元测试）
# --------------------------------------------------------------------------

def relative_margin(scores: list[float]) -> float:
    """第 1、2 名的相对分数差。不足两个候选时视为完全有把握。"""
    if len(scores) < 2 or scores[0] <= 0:
        return 1.0
    return max(0.0, (scores[0] - scores[1]) / scores[0])


def binary_auc(values: list[float], labels: list[bool]) -> float:
    """values 越大越倾向 label=True 的 AUC（打平记 0.5）。"""
    pos = [v for v, y in zip(values, labels) if y]
    neg = [v for v, y in zip(values, labels) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def simulate_gate(
    margins: dict[str, float],
    base: dict[str, tuple[float, float]],
    prior: dict[str, tuple[float, float]],
    fraction: float,
) -> tuple[float, float, int]:
    """margin 最低的 fraction 比例查询改用先验排序，其余保持基础排序。

    base / prior：instance_id -> (R@1, RR)。返回 (R@1, MRR, 被门控的查询数)。
    同分时按 instance_id 排序，保证结果可复现。
    """
    ids = sorted(margins, key=lambda i: (margins[i], i))
    n_gate = round(len(ids) * fraction)
    gated = set(ids[:n_gate])
    r1 = [prior[i][0] if i in gated else base[i][0] for i in ids]
    rr = [prior[i][1] if i in gated else base[i][1] for i in ids]
    return mean(r1), mean(rr), n_gate


def oracle_gate(
    base: dict[str, tuple[float, float]],
    prior: dict[str, tuple[float, float]],
) -> tuple[float, float]:
    """完美门控的上限：只在基础排序 Top-1 错了的查询上用先验。"""
    ids = list(base)
    r1 = [base[i][0] if base[i][0] == 1 else prior[i][0] for i in ids]
    rr = [base[i][1] if base[i][0] == 1 else prior[i][1] for i in ids]
    return mean(r1), mean(rr)


def load_run(run: str, results_dir: str = "results") -> dict[str, tuple[float, float]]:
    out = {}
    with open(Path(results_dir) / run / "per_instance.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["instance_id"]] = (float(r["recall"]["1"]), float(r["rr"]))
    return out


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--emb-model", default="bge-small")
    ap.add_argument("--base-run", default="w5_rrf-k10-w1:2")
    ap.add_argument("--prior-runs", nargs="+", default=DEFAULT_PRIOR_RUNS)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/w7_qpp.json")
    args = ap.parse_args()

    from reporank.data import repo as repo_mod
    from reporank.data.swebench import load_jsonl
    from reporank.index.embedder import Embedder
    from reporank.retrieval.fusion import HybridRetriever

    base_run = load_run(args.base_run, args.results)
    priors = {r: load_run(r, args.results) for r in args.prior_runs}

    emb = Embedder(args.emb_model)
    margins: dict[str, float] = {}
    correct: dict[str, bool] = {}
    mismatch = 0
    t0 = time.time()

    instances = load_jsonl(args.data)[: args.limit]
    for i, ins in enumerate(instances, 1):
        gold = set(ins.gold_files)
        if not gold or ins.instance_id not in base_run:
            continue
        snap = repo_mod.export_snapshot(ins.repo, ins.base_commit)
        docs = repo_mod.build_corpus(snap, chunking="ast")
        base = HybridRetriever(method="rrf", rrf_k=10, dense_weight=2.0, embedder=emb)
        base.index(docs)
        hits = base.search(ins.query, top_k=20)

        margins[ins.instance_id] = relative_margin([h.score for h in hits])
        correct[ins.instance_id] = bool(hits) and hits[0].path in gold
        # 健全性检查：这里算出的 Top-1 对错必须和已有的基础结果一致
        if correct[ins.instance_id] != (base_run[ins.instance_id][0] == 1):
            mismatch += 1

        if i % 10 == 0:
            print(f"  {i}/{len(instances)}  ({time.time() - t0:.0f}s)")

    ids = sorted(margins)
    n_correct = sum(correct[i] for i in ids)
    auc = binary_auc([margins[i] for i in ids], [correct[i] for i in ids])

    print()
    print(f"实例 {len(ids)}   基础排序 Top-1 正确 {n_correct}   错误 {len(ids) - n_correct}")
    print(f"健全性检查：与 {args.base_run} 的 Top-1 对错不一致 {mismatch} 条（应为 0）")
    print()
    pos = [margins[i] for i in ids if correct[i]]
    neg = [margins[i] for i in ids if not correct[i]]
    print("第 1、2 名相对分数差（margin）：")
    print(f"  Top-1 正确的查询   平均 {mean(pos):.3f}" if pos else "")
    print(f"  Top-1 错误的查询   平均 {mean(neg):.3f}" if neg else "")
    print(f"  预测 Top-1 是否正确的 AUC：{auc:.3f}（规则：< {AUC_THRESHOLD} 则门控不可用）")
    print()

    b_r1 = mean(base_run[i][0] for i in ids)
    b_mrr = mean(base_run[i][1] for i in ids)
    fractions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    table = {}
    for run, pri in priors.items():
        rows = []
        for q in fractions:
            r1, mrr, n_gate = simulate_gate(margins, base_run, pri, q)
            rows.append({"fraction": q, "gated": n_gate, "r1": r1, "mrr": mrr})
        o_r1, o_mrr = oracle_gate({i: base_run[i] for i in ids}, pri)
        table[run] = {"curve": rows, "oracle": {"r1": o_r1, "mrr": o_mrr}}

    print(f"门控模拟（基线 R@1 {b_r1:.3f} / MRR {b_mrr:.3f}；"
          f"★ = 事先定好的正式规则：最没把握的 {PREREGISTERED_FRACTION:.0%}）")
    for run, t in table.items():
        print(f"\n  {run}")
        print(f"    {'门控比例':>8}{'门控数':>6}{'R@1':>8}{'MRR':>8}")
        for row in t["curve"]:
            mark = " ★" if row["fraction"] == PREREGISTERED_FRACTION else ""
            print(f"    {row['fraction']:>9.0%}{row['gated']:>7}{row['r1']:>9.3f}{row['mrr']:>8.3f}{mark}")
        print(f"    {'完美门控':>7}{'':>7}{t['oracle']['r1']:>9.3f}{t['oracle']['mrr']:>8.3f}")

    print()
    # 写成 not (>=)：AUC 为 nan（全对或全错，算不出）时也判为不可用
    if not auc >= AUC_THRESHOLD:
        print(f"判断：margin 的 AUC {auc:.3f} 未达到 {AUC_THRESHOLD}，预测不了基础排序对不对，"
              "门控不可用。按事先规则 W7 收尾。")
    else:
        print(f"判断：margin 的 AUC {auc:.3f} ≥ {AUC_THRESHOLD}，看 ★ 行是否超过基线"
              "（R@1 多救回至少 3 条才算有效）。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "auc": auc, "n": len(ids), "n_correct": n_correct, "mismatch": mismatch,
        "base": {"r1": b_r1, "mrr": b_mrr},
        "gating": table,
        "per_instance": {i: {"margin": margins[i], "correct": correct[i]} for i in ids},
    }, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()