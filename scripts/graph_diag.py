"""W7 诊断：代码结构里到底有没有排序信号。

在调融合参数之前先回答一个问题：正确文件在结构上是否和其他候选
不一样？如果不一样，图先验才有用；如果一样，后面的融合实验不用跑。
这是吸取 W6 的做法：先测信号，再调参。

只看「可救回」的实例：gold 在 rrf-best 的 Top-20 里，但不在第 1 名。
这正是 W5 留下的 42pt 排序差距所在。

对每个这样的实例，把 gold 和同列表里的其他候选两两比较：

  相邻率   候选是否与前 3 名种子在图上直接相邻（种子本身不算）
  先验 AUC gold 的先验分数高于其他候选的概率（打平记 0.5）
           0.5 = 没有信号；越接近 1 越好；低于 0.5 说明信号反向

AUC 测的正是 GraphPriorRetriever 用来调序的分数，所以它直接预示融合能不能有效。

AUC 还拆成两部分：
  对前面   gold 对比排在它前面的候选 —— 这才决定 R@1 能不能上升
  对后面   gold 对比排在它后面的候选 —— 决定 gold 会不会被挤下去
整体 AUC 高、但「对前面」接近 0.5，说明先验只能区分正确文件和弱候选，
分不出它和头部的强竞争者：能改善 R@5/R@10，改善不了 R@1。

用法：
  python scripts/graph_diag.py --data data/swebench_lite.jsonl --limit 50 --emb-model bge-small
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reporank.data import repo as repo_mod
from reporank.data.swebench import load_jsonl
from reporank.graph.depgraph import build_graph, pagerank
from reporank.retrieval.graph_prior import global_prior, ppr_prior

# 事先定好的判断规则：两种先验的 AUC 都不超过这个值，就认为结构信号不足，
# W7 只跑一组确认实验，不做参数扫描
AUC_THRESHOLD = 0.55


def pairwise_auc(
    prior: dict[str, float],
    gold: set[str],
    head: list[str],
    others: list[str] | None = None,
) -> tuple[float, int]:
    """gold 先验高于其他候选的比例（打平记 0.5）。返回 (分子, 比较次数)。

    others 指定参与比较的候选，默认是 head 里所有非 gold 文件。
    """
    golds = [f for f in head if f in gold]
    if others is None:
        others = [f for f in head if f not in gold]
    wins, n = 0.0, 0
    for g in golds:
        for o in others:
            n += 1
            if prior[g] > prior[o]:
                wins += 1
            elif prior[g] == prior[o]:
                wins += 0.5
    return wins, n


def adjacency(graph, head: list[str], gold: set[str], n_seeds: int = 3):
    """rank 2..depth 的候选里，gold 与其他候选各有多少与前 n_seeds 名相邻。"""
    seed_nbrs = {s: graph.neighbors(s, "both") for s in head[:n_seeds]}
    g_adj = g_tot = o_adj = o_tot = 0
    for f in head[1:]:
        # 与「除自己以外」的任一种子相邻
        adj = any(f in nb for s, nb in seed_nbrs.items() if s != f)
        if f in gold:
            g_tot += 1; g_adj += adj
        else:
            o_tot += 1; o_adj += adj
    return g_adj, g_tot, o_adj, o_tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--emb-model", default="bge-small")
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results/w7_diag.json")
    args = ap.parse_args()

    from reporank.index.embedder import Embedder
    from reporank.retrieval.fusion import HybridRetriever

    emb = Embedder(args.emb_model)
    instances = load_jsonl(args.data)[: args.limit]

    tot = {"instances": 0, "in_top": 0, "rescuable": 0,
           "g_adj": 0, "g_tot": 0, "o_adj": 0, "o_tot": 0,
           "auc_global": [0.0, 0], "auc_ppr": [0.0, 0],
           "above_global": [0.0, 0], "above_ppr": [0.0, 0],
           "below_global": [0.0, 0], "below_ppr": [0.0, 0],
           "files": 0, "import_edges": 0, "ref_edges": 0}
    per = []
    t0 = time.time()

    for i, ins in enumerate(instances, 1):
        gold = set(ins.gold_files)
        if not gold:
            continue
        snap = repo_mod.export_snapshot(ins.repo, ins.base_commit)
        docs = repo_mod.build_corpus(snap, chunking="ast")

        base = HybridRetriever(method="rrf", rrf_k=10, dense_weight=2.0, embedder=emb)
        base.index(docs)
        ranked = base.search_files(ins.query, top_k=args.depth)
        head = ranked[: args.depth]

        graph = build_graph(docs)
        tot["instances"] += 1
        for k in ("files", "import_edges", "ref_edges"):
            tot[k] += graph.stats[k]

        gold_rank = next((r for r, f in enumerate(head, 1) if f in gold), None)
        row = {"instance_id": ins.instance_id, "gold_rank": gold_rank}
        if gold_rank is not None:
            tot["in_top"] += 1
        if gold_rank is not None and gold_rank > 1:
            tot["rescuable"] += 1
            g_adj, g_tot, o_adj, o_tot = adjacency(graph, head, gold)
            for k, v in zip(("g_adj", "g_tot", "o_adj", "o_tot"), (g_adj, g_tot, o_adj, o_tot)):
                tot[k] += v

            gpr = pagerank(graph, direction="out")
            above = [f for f in head[: gold_rank - 1] if f not in gold]
            below = [f for f in head[gold_rank:] if f not in gold]
            for short, pri in (
                ("global", global_prior(gpr, head)),
                ("ppr", ppr_prior(graph, ranked, depth=args.depth, seeds=args.seeds)),
            ):
                for part, subset in (("auc", None), ("above", above), ("below", below)):
                    w, n = pairwise_auc(pri, gold, head, others=subset)
                    tot[f"{part}_{short}"][0] += w
                    tot[f"{part}_{short}"][1] += n
                    row[f"{part}_{short}"] = w / n if n else None
            row["gold_adjacent_to_top3"] = bool(g_adj)
        per.append(row)

        if i % 10 == 0:
            print(f"  {i}/{len(instances)}  ({time.time() - t0:.0f}s)")

    n = max(tot["instances"], 1)
    g_rate = tot["g_adj"] / tot["g_tot"] if tot["g_tot"] else 0.0
    o_rate = tot["o_adj"] / tot["o_tot"] if tot["o_tot"] else 0.0
    def ratio(key):
        w, n = tot[key]
        return w / n if n else float("nan")

    auc_g, auc_p = ratio("auc_global"), ratio("auc_ppr")

    print()
    print(f"实例 {tot['instances']}   gold 在 Top-{args.depth}: {tot['in_top']}   "
          f"可救回（第 2..{args.depth} 名）: {tot['rescuable']}")
    print(f"平均每个快照：{tot['files']/n:.0f} 个文件，"
          f"import 边 {tot['import_edges']/n:.0f}，引用边 {tot['ref_edges']/n:.0f}")
    print()
    print("与前 3 名候选在图上相邻的比例（只看可救回实例的第 2..20 名）：")
    print(f"  gold      {tot['g_adj']}/{tot['g_tot']} = {g_rate:.1%}")
    print(f"  其他候选  {tot['o_adj']}/{tot['o_tot']} = {o_rate:.1%}")
    if o_rate > 0:
        print(f"  lift      {g_rate / o_rate:.2f}x")
    print()
    print("先验 AUC（gold 先验高于同列表其他候选的概率，0.5 = 没有信号）：")
    print(f"  {'':16}{'对全部':>8}{'对前面':>8}{'对后面':>8}")
    for label, short in (("全局 PageRank", "global"), ("个性化 PageRank", "ppr")):
        print(f"  {label:14}{ratio('auc_' + short):>9.3f}"
              f"{ratio('above_' + short):>9.3f}{ratio('below_' + short):>9.3f}")
    print(f"  比较次数：对前面 {tot['above_global'][1]} 对，对后面 {tot['below_global'][1]} 对")
    print()
    if max(auc_g, auc_p) <= AUC_THRESHOLD:
        print(f"判断：两种先验 AUC 都不超过 {AUC_THRESHOLD}，结构信号不足。"
              "按事先规则只跑一组确认实验，不做参数扫描。")
    else:
        best = "ppr" if auc_p >= auc_g else "global"
        print(f"判断：{best} 先验有信号（AUC > {AUC_THRESHOLD}），值得做融合参数扫描。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "summary": {
            "instances": tot["instances"], "in_top": tot["in_top"], "rescuable": tot["rescuable"],
            "gold_adj_rate": g_rate, "other_adj_rate": o_rate,
            "auc_global": auc_g, "auc_ppr": auc_p,
            "above_global": ratio("above_global"), "above_ppr": ratio("above_ppr"),
            "below_global": ratio("below_global"), "below_ppr": ratio("below_ppr"),
        },
        "per_instance": per,
    }, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()