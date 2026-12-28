"""评测入口。

用法：
  # 1. 先在离线 fixture 上跑通管道
  python scripts/make_fixture.py
  python scripts/run_eval.py --data fixtures/sample_instances.jsonl \
      --local-corpus fixtures/mini_repo --retriever bm25

  # 2. 消融：关掉代码分词器，看差多少
  python scripts/run_eval.py --data fixtures/sample_instances.jsonl \
      --local-corpus fixtures/mini_repo --retriever bm25-naive

  # 3. 换真实数据（需要能访问 HF 和 GitHub）
  python scripts/prepare_data.py --out data/swebench_lite.jsonl
  python scripts/run_eval.py --data data/swebench_lite.jsonl --retriever bm25 --limit 50

  # 4. W5 融合
  python scripts/run_eval.py --data data/swebench_lite.jsonl \
      --retriever rrf-best --chunking ast --emb-model bge-small --limit 50

  # 5. W6 重排
  python scripts/run_eval.py --data data/swebench_lite.jsonl \
      --retriever rerank-q200-d10 --chunking ast --emb-model bge-small --limit 50

  # 6. W7 图先验（先跑 scripts/graph_diag.py 确认有信号）
  python scripts/run_eval.py --data data/swebench_lite.jsonl \
      --retriever graph-ppr-w1 --chunking ast --emb-model bge-small --limit 50
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reporank.data import repo as repo_mod
from reporank.data.swebench import Instance, load_jsonl
from reporank.eval.metrics import format_report
from reporank.eval.runner import run_eval, save_results
from reporank.retrieval.bm25 import BM25Retriever
from reporank.retrieval.dense import DenseRetriever, PrefilteredDenseRetriever
from reporank.retrieval.fusion import HybridRetriever
from reporank.retrieval.graph_prior import GraphPriorRetriever
from reporank.retrieval.rerank import CrossEncoderScorer, RerankRetriever

# --------------------------------------------------------------------------
# 模型共享。retriever_fn() 每条实例调用一次，若每次都 new 一个模型，
# 权重会被重复加载 N 次（实测 50 条实例多花 10 分钟以上）。
# --------------------------------------------------------------------------

EMB_MODEL = "minilm"   # 由 --emb-model 覆盖
CE_MODEL = "ce-mini"   # 由 --ce-model 覆盖

_EMBEDDER = None
_SCORER = None


def _emb():
    """共享的 Bi-Encoder（稠密检索用）。"""
    global _EMBEDDER
    if _EMBEDDER is None:
        from reporank.index.embedder import Embedder

        _EMBEDDER = Embedder(EMB_MODEL)
    return _EMBEDDER


def _ce():
    """共享的 Cross-Encoder（重排用）。"""
    global _SCORER
    if _SCORER is None:
        _SCORER = CrossEncoderScorer(CE_MODEL)
    return _SCORER


def _rrf_best():
    """W5 最优融合配置，同时作为 W6 重排的基础检索器。"""
    return HybridRetriever(method="rrf", rrf_k=10, dense_weight=2.0, embedder=_emb())


def _rr(**kw):
    """W6 重排的简写：基础检索器固定为 rrf-best。"""
    return RerankRetriever(_rrf_best(), scorer=_ce(), **kw)


def _gp(**kw):
    """W7 图先验的简写：基础检索器固定为 rrf-best，只在 Top-20 内调序。"""
    return GraphPriorRetriever(_rrf_best(), **kw)


# --------------------------------------------------------------------------
# 检索器注册表。每加一种方法在这里加一行即可，评测脚本其他部分不用动。
# --------------------------------------------------------------------------

RETRIEVERS = {
    # ---- W1-W2: BM25 基线与消融 ----
    "bm25": lambda: BM25Retriever(),
    "bm25-naive": lambda: BM25Retriever(naive_tokenizer=True),
    "bm25-nopath": lambda: BM25Retriever(path_boost=0),
    "bm25-pathx1": lambda: BM25Retriever(path_boost=1),
    "bm25-pathx6": lambda: BM25Retriever(path_boost=6),
    "bm25-pathx10": lambda: BM25Retriever(path_boost=10),
    "bm25-b0.3": lambda: BM25Retriever(b=0.3),
    "bm25-b0.5": lambda: BM25Retriever(b=0.5),
    "bm25-b0.9": lambda: BM25Retriever(b=0.9),
    "bm25-k1.2": lambda: BM25Retriever(k1=1.2),
    "bm25-k2.0": lambda: BM25Retriever(k1=2.0),

    # ---- W3.5: 调优后的稀疏基线 ----
    "bm25-tuned": lambda: BM25Retriever(k1=1.2, b=0.75, path_boost=10),
    "bm25-tuned-b05": lambda: BM25Retriever(k1=1.2, b=0.5, path_boost=10),

    # ---- W3: chunk -> file 的分数聚合方式对照 ----
    "bm25-sum": lambda: BM25Retriever(agg="sum"),
    "bm25-topksum": lambda: BM25Retriever(agg="topk_sum"),

    # ---- W4: 稠密检索 ----
    "dense": lambda: DenseRetriever(embedder=_emb()),
    "dense-topksum": lambda: DenseRetriever(embedder=_emb(), agg="topk_sum"),
    "prefilter100": lambda: PrefilteredDenseRetriever(prefilter_files=100, embedder=_emb()),
    "prefilter200": lambda: PrefilteredDenseRetriever(prefilter_files=200, embedder=_emb()),
    "prefilter500": lambda: PrefilteredDenseRetriever(prefilter_files=500, embedder=_emb()),

    # ---- W5: 融合 ----
    # 单路模式是健全性检查，应复现各自单独跑的数字
    "hybrid-bm25only": lambda: HybridRetriever(method="bm25_only", embedder=_emb()),
    "hybrid-denseonly": lambda: HybridRetriever(method="dense_only", embedder=_emb()),
    # RRF：k 控制头部名次的权重差距
    "rrf": lambda: HybridRetriever(method="rrf", embedder=_emb()),
    "rrf-k10": lambda: HybridRetriever(method="rrf", rrf_k=10, embedder=_emb()),
    "rrf-k30": lambda: HybridRetriever(method="rrf", rrf_k=30, embedder=_emb()),
    "rrf-k100": lambda: HybridRetriever(method="rrf", rrf_k=100, embedder=_emb()),
    # 加权 RRF：BM25 的 Top-1 更准，稠密的整体召回更强
    "rrf-w2:1": lambda: HybridRetriever(method="rrf", bm25_weight=2.0, embedder=_emb()),
    "rrf-w1:2": lambda: HybridRetriever(method="rrf", dense_weight=2.0, embedder=_emb()),
    "rrf-w1:3": lambda: HybridRetriever(method="rrf", dense_weight=3.0, embedder=_emb()),
    # k 与权重的组合（两个维度都单独有效，验证能否叠加）
    "rrf-k10-w1:2": lambda: HybridRetriever(method="rrf", rrf_k=10, dense_weight=2.0, embedder=_emb()),
    "rrf-k10-w1:3": lambda: HybridRetriever(method="rrf", rrf_k=10, dense_weight=3.0, embedder=_emb()),
    "rrf-k5-w1:2": lambda: HybridRetriever(method="rrf", rrf_k=5, dense_weight=2.0, embedder=_emb()),
    "rrf-k30-w1:2": lambda: HybridRetriever(method="rrf", rrf_k=30, dense_weight=2.0, embedder=_emb()),
    # 分数融合对照：RRF 丢弃分数大小，这组检验那个取舍值不值
    "score-minmax": lambda: HybridRetriever(method="score", norm="minmax", embedder=_emb()),
    "score-zscore": lambda: HybridRetriever(method="score", norm="zscore", embedder=_emb()),
    # W5 最终配置（后续所有实验以此为融合基线）
    "rrf-best": lambda: _rrf_best(),

    # ---- W6: Cross-Encoder 重排 ----
    # depth 决定前向次数（成本），也决定 R@depth 之后的指标不再变化（能力边界）
    "rerank-d10": lambda: _rr(depth=10),
    "rerank-d20": lambda: _rr(depth=20),
    "rerank-d30": lambda: _rr(depth=30),
    "rerank-d50": lambda: _rr(depth=50),
    # blend 保留部分基线名次信号，防止重排器完全推翻已经很强的基线
    "rerank-blend0.3": lambda: _rr(depth=20, blend=0.3),
    "rerank-blend0.5": lambda: _rr(depth=20, blend=0.5),
    # 文件内送进模型的 chunk 数
    "rerank-c1": lambda: _rr(depth=20, chunks_per_file=1),
    "rerank-c5": lambda: _rr(depth=20, chunks_per_file=5),
    # 诊断：ms-marco 训练于短查询（~6 词），issue 全文严重超出分布
    "rerank-q200": lambda: _rr(depth=20, max_query_chars=200),
    "rerank-q500": lambda: _rr(depth=20, max_query_chars=500),
    "rerank-q200-d10": lambda: _rr(depth=10, max_query_chars=200),
    # 最终轮：CE 是否携带互补信号。事先定的判断规则——
    # 无配置在 R@1 与 MRR 上同时超过 rrf-best，则 W6 记为负面结果
    "rerank-q200-d10-b0.3": lambda: _rr(depth=10, max_query_chars=200, blend=0.3),
    "rerank-q200-d10-b0.5": lambda: _rr(depth=10, max_query_chars=200, blend=0.5),
    "rerank-q200-d10-b0.7": lambda: _rr(depth=10, max_query_chars=200, blend=0.7),

    # ---- W7: 代码依赖图先验 ----
    # 只在 rrf-best 的 Top-20 内调序，R@20 必须保持 0.920（不变量）
    # 全局 PageRank：与查询无关的文件重要性
    "graph-global-w0.5": lambda: _gp(mode="global", weight=0.5),
    "graph-global-w1": lambda: _gp(mode="global", weight=1.0),
    # 个性化 PageRank：与头部候选的结构接近度（图上的相关反馈）
    "graph-ppr-w0.5": lambda: _gp(mode="ppr", weight=0.5),
    "graph-ppr-w1": lambda: _gp(mode="ppr", weight=1.0),
    "graph-ppr-w2": lambda: _gp(mode="ppr", weight=2.0),
    # 消融：只用 import 边，去掉按唯一定义推断的引用边
    "graph-ppr-noref-w1": lambda: _gp(mode="ppr", weight=1.0, ref_edges=False),
}

# 需要嵌入模型的检索器前缀，用于日志标注
_NEEDS_EMB = ("dense", "prefilter", "rrf", "score", "hybrid", "rerank", "graph")
# 需要 Cross-Encoder 的前缀
_NEEDS_CE = ("rerank",)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="instances JSONL")
    ap.add_argument("--retriever", default="bm25", choices=sorted(RETRIEVERS))
    ap.add_argument("--local-corpus", help="用本地目录当语料（跳过 git clone）")
    ap.add_argument(
        "--chunking",
        default="file",
        choices=["file", "window", "ast"],
        help="切分策略: file=整文件(W2基线) window=固定行窗口(对照) ast=函数级",
    )
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    ap.add_argument("--exclude-tests", action="store_true")
    ap.add_argument(
        "--emb-model",
        default="minilm",
        help="嵌入模型: minilm(22M) / bge-small(33M) / qwen3-0.6b(600M) 或任意 HF 模型名",
    )
    ap.add_argument(
        "--ce-model",
        default="ce-mini",
        help="重排模型: ce-tiny(4M) / ce-mini(22M,默认) / ce-base(33M) 或任意 HF 模型名",
    )
    ap.add_argument("--out", default="results")
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    global EMB_MODEL, CE_MODEL
    EMB_MODEL = args.emb_model
    CE_MODEL = args.ce_model

    instances = load_jsonl(args.data)
    if args.limit:
        instances = instances[: args.limit]

    if args.local_corpus:
        root = Path(args.local_corpus)
        cached = repo_mod.build_corpus(
            root, exclude_tests=args.exclude_tests, chunking=args.chunking
        )

        def corpus_fn(_: Instance):
            return cached
    else:
        def corpus_fn(ins: Instance):
            snap = repo_mod.export_snapshot(ins.repo, ins.base_commit)
            return repo_mod.build_corpus(
                snap, exclude_tests=args.exclude_tests, chunking=args.chunking
            )

    tag = f"{args.retriever} [chunking={args.chunking}]"
    if args.retriever.startswith(_NEEDS_EMB):
        tag += f" [emb={args.emb_model}]"
    if args.retriever.startswith(_NEEDS_CE):
        tag += f" [ce={args.ce_model}]"
    print(f"running {tag} on {len(instances)} instances ...")

    agg, scores = run_eval(
        instances,
        corpus_fn,
        RETRIEVERS[args.retriever],
        top_k=args.top_k,
    )

    print()
    print(format_report(agg))
    print()
    print(f"skipped: {agg['skipped']}   gold_not_in_corpus: {agg['gold_not_in_corpus']}")

    # 重排很贵，缓存命中率直接反映重复实验的成本
    if args.retriever.startswith(_NEEDS_CE) and _SCORER is not None:
        st = _SCORER.cache_stats
        print(f"cross-encoder cache: {st['hit']} hit / {st['miss']} miss "
              f"({st['hit_rate']:.1%} hit rate)")

    run_name = args.run_name or f"{args.retriever}_{args.chunking}_{datetime.now():%m%d_%H%M}"
    out = save_results(
        args.out,
        run_name,
        config=vars(args),
        agg=agg,
        scores=scores,
    )
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
