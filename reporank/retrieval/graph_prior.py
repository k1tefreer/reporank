"""图先验重排：用代码结构调整基础检索的排序。

和 W6 的 Cross-Encoder 一样，它只在基础检索器（rrf-best）的前 `depth`
个候选内换序，不引入新文件。因此 R@depth 必须等于基线 —— 这是检验
实现正确性的不变量。

两种先验：

  global  全局 PageRank（沿依赖方向）。与查询无关的「文件重要性」。
          假设：被大量依赖的核心文件更常出 bug、更常被修。

  ppr     个性化 PageRank。以基础检索的前 `seeds` 个候选为种子，
          在无向图上做随机游走，算出每个候选与「其他」种子的结构接近度，
          按种子名次加权。假设：正确文件在结构上与高分候选相邻。
          这是相关反馈（Rocchio / PRF）的图上版本：头部结果被当作
          伪相关文档，沿结构关系把分数传给邻居。

ppr 只统计来自其他种子的支持度，不含自己给自己的部分，
否则等于把基础排名又加了一遍，属于重复计票（见 ppr_prior）。

先验与基础排名用 RRF 融合（W5 已验证 RRF 优于分数融合）。
没有结构支持的候选在先验排名里保持基础顺序，所以它们之间的相对
次序不变，被移动的只有获得结构支持的文件。
"""

from __future__ import annotations

from ..graph.depgraph import DepGraph, build_graph, pagerank
from .base import Document, Hit, Retriever
from .fusion import rrf_fuse


def global_prior(global_pr: dict[str, float], head: list[str]) -> dict[str, float]:
    """全局 PageRank 先验：直接取文件的全局重要性。"""
    return {f: global_pr.get(f, 0.0) for f in head}


def ppr_prior(
    graph: DepGraph,
    ranked: list[str],
    *,
    depth: int = 20,
    seeds: int = 5,
    damping: float = 0.85,
    rrf_k: int = 10,
    direction: str = "both",
) -> dict[str, float]:
    """个性化 PageRank 先验：一个候选与「其他」头部候选的结构接近度。

    每个种子单独跑一次单源 PPR，候选 f 的支持度只累加来自 f 以外种子的分数，
    按种子名次加权（与 RRF 同形的 1/(k+rank)）：

        support(f) = Σ_{s ∈ seeds, s ≠ f} w_s · PPR_s(f) / Σ w_s

    不能用「一次多源 PPR 再减去重启项」：没有出边的节点，其分数会按重启
    分布送回种子，孤立的种子因此拿到大量「自己给自己」的支持，等于把基础
    排名又算一遍。单源分解从定义上排除了这种自我支持。
    """
    head = ranked[:depth]
    seed_w = {f: 1.0 / (rrf_k + i + 1) for i, f in enumerate(ranked[:seeds])}
    total = sum(seed_w.values()) or 1.0
    support = {f: 0.0 for f in head}
    for s, w in seed_w.items():
        pr = pagerank(graph, damping=damping, personalization={s: 1.0}, direction=direction)
        for f in head:
            if f != s:
                support[f] += w * pr.get(f, 0.0) / total
    return support


class GraphPriorRetriever(Retriever):
    def __init__(
        self,
        base: Retriever,
        *,
        mode: str = "ppr",
        weight: float = 1.0,
        depth: int = 20,
        seeds: int = 5,
        damping: float = 0.85,
        rrf_k: int = 10,
        direction: str | None = None,
        ref_edges: bool = True,
        use_cache: bool = True,
    ) -> None:
        if mode not in ("global", "ppr"):
            raise ValueError(f"unknown mode: {mode}")
        self.base = base
        self.mode = mode
        self.weight = weight
        self.depth = depth
        self.seeds = seeds
        self.damping = damping
        self.rrf_k = rrf_k
        # 全局 PR 默认沿依赖方向（分数流向被依赖的核心文件），
        # PPR 默认无向（只关心是否相邻）
        self.direction = direction or ("out" if mode == "global" else "both")
        self.ref_edges = ref_edges
        self.use_cache = use_cache

        self.name = f"graph-{mode}-w{weight:g}"
        if not ref_edges:
            self.name += "-noref"
        self.graph: DepGraph | None = None
        self._global_pr: dict[str, float] = {}

    def index(self, docs: list[Document]) -> None:
        self.base.index(docs)
        self.graph = build_graph(docs, ref_edges=self.ref_edges, use_cache=self.use_cache)
        if self.mode == "global":
            self._global_pr = pagerank(self.graph, damping=self.damping, direction=self.direction)

    def prior(self, ranked: list[str]) -> dict[str, float]:
        """候选文件的先验分数。ranked 是基础检索的排序结果。"""
        if self.mode == "global":
            return global_prior(self._global_pr, ranked[: self.depth])
        return ppr_prior(
            self.graph,
            ranked,
            depth=self.depth,
            seeds=self.seeds,
            damping=self.damping,
            rrf_k=self.rrf_k,
            direction=self.direction,
        )

    def search(self, query: str, top_k: int = 30) -> list[Hit]:
        ranked = self.base.search_files(query, top_k=max(top_k, self.depth))
        if not ranked:
            return []
        head, tail = ranked[: self.depth], ranked[self.depth :]

        if self.weight <= 0 or self.graph is None:
            fused_order = head
            scores = {f: -float(i) for i, f in enumerate(head)}
        else:
            pri = self.prior(ranked)
            # 稳定排序：先验相同（多数为 0）的候选保持基础顺序
            prior_order = sorted(head, key=lambda f: -pri[f])
            fused = rrf_fuse([head, prior_order], [1.0, self.weight], k=self.rrf_k)
            fused_order = [f for f, _ in fused]
            scores = dict(fused)

        out = [Hit(f, f, float(scores[f])) for f in fused_order]
        floor = min(scores.values()) - 1.0 if scores else 0.0
        out += [Hit(f, f, floor - j) for j, f in enumerate(tail)]
        return out[:top_k]

    def search_files(self, query: str, top_k: int = 30) -> list[str]:
        return [h.path for h in self.search(query, top_k=top_k)]
