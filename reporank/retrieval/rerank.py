"""Cross-Encoder 重排。

W5 结束时召回已达组合方法的理论上限（R@20 = 0.920 = Oracle），
但 R@1 只有 0.500。42pt 的差距全是排序问题：正确文件已在候选里，
只是没排到前面。重排层的全部任务就是缩小这个差距。

Bi-Encoder vs Cross-Encoder：
  Bi-Encoder (W4)   query 与 doc 分别编码成向量，doc 向量可离线预计算，
                    检索时只需一次矩阵乘法。快，但两者之间没有交互。
  Cross-Encoder     query 与 doc 拼接后过完整 attention，能建模细粒度
                    的词级对应关系。准，但每个候选都要跑一次前向，
                    无法预计算 —— 因此只能用于重排，不能用于初检。

成本结构决定了它必须放在级联的最后一级：
  BM25 粗筛 (全语料)
    -> 稠密精排 (Top-200 文件)
      -> RRF 融合
        -> Cross-Encoder 重排 (Top-N 文件，本模块)

两级降本措施：
  1. 重排深度可调。深度 N 决定前向次数，也决定 R@N 之后的指标不再变化
  2. 文件内 chunk 用廉价的词项重叠先筛一遍，只把最可能相关的几个
     chunk 交给 Cross-Encoder —— 一个小型级联嵌在大级联里面
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from ..index.tokenizer import tokenize, tokenize_query
from .base import Document, Hit, Retriever

CACHE_DIR = Path(os.environ.get("REPORANK_CACHE", Path.home() / ".cache" / "reporank"))
CE_CACHE = CACHE_DIR / "rerank"

# 默认用 MS MARCO 上训练的轻量 Cross-Encoder。
# W4 已确认本机跑不动 600M 级模型，重排每个候选都要前向一次，
# 对模型规模更敏感，因此默认值比嵌入模型还保守。
DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

KNOWN_MODELS = {
    "ce-tiny": "cross-encoder/ms-marco-TinyBERT-L-2-v2",   # 4M
    "ce-mini": "cross-encoder/ms-marco-MiniLM-L-6-v2",     # 22M
    "ce-base": "cross-encoder/ms-marco-MiniLM-L-12-v2",    # 33M
}


def resolve_model(name: str) -> str:
    return KNOWN_MODELS.get(name, name)


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _hash(model: str, query: str, doc: str) -> str:
    h = hashlib.sha1()
    for part in (model, query, doc):
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()


class CrossEncoderScorer:
    """(query, doc) 对的相关性打分器，带磁盘缓存。

    score_fn 可注入，便于测试时替换成确定性假模型 —— 否则单元测试
    要下载模型权重。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
        use_cache: bool = True,
        score_fn=None,
    ) -> None:
        self.model_name = resolve_model(model_name)
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_cache = use_cache
        self._score_fn = score_fn
        self._model = None
        self._mem: dict[str, float] = {}
        self._stats = {"hit": 0, "miss": 0}

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device or pick_device(),
                max_length=self.max_length,
            )
        return self._model

    def _score_raw(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if self._score_fn is not None:
            return np.asarray(self._score_fn(pairs), dtype=np.float32)
        return np.asarray(
            self._load().predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            ),
            dtype=np.float32,
        )

    def _cache_path(self, key: str) -> Path:
        return CE_CACHE / key[:2] / f"{key}.npy"

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        """给一批文档打分。命中缓存的跳过前向。"""
        if not docs:
            return np.zeros(0, dtype=np.float32)

        keys = [_hash(self.model_name, query, d) for d in docs]
        out: list[float | None] = []
        todo_idx: list[int] = []
        todo_pairs: list[tuple[str, str]] = []

        for i, (k, d) in enumerate(zip(keys, docs)):
            v = self._mem.get(k)
            if v is None and self.use_cache:
                p = self._cache_path(k)
                if p.exists():
                    try:
                        v = float(np.load(p))
                        self._mem[k] = v
                    except (OSError, ValueError):
                        v = None
            if v is None:
                out.append(None)
                todo_idx.append(i)
                todo_pairs.append((query, d))
                self._stats["miss"] += 1
            else:
                out.append(v)
                self._stats["hit"] += 1

        if todo_pairs:
            fresh = self._score_raw(todo_pairs)
            for j, i in enumerate(todo_idx):
                val = float(fresh[j])
                self._mem[keys[i]] = val
                out[i] = val
                if self.use_cache:
                    p = self._cache_path(keys[i])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(".tmp.npy")
                    np.save(tmp, np.float32(val))
                    tmp.replace(p)

        return np.asarray(out, dtype=np.float32)

    @property
    def cache_stats(self) -> dict:
        total = self._stats["hit"] + self._stats["miss"]
        return {**self._stats, "hit_rate": self._stats["hit"] / total if total else 0.0}


class RerankRetriever(Retriever):
    """在任意基础检索器之上套一层 Cross-Encoder 重排。

    重要边界：重排只能在基础检索器返回的前 `depth` 个候选内重新排序。
    R@k 对于 k >= depth 的部分必然与基线完全相同 —— 这是机制决定的，
    不是实现缺陷。因此评测时 R@depth 之后的指标应当持平，
    真正会变化的是 R@1 / R@5 / MRR。
    """

    def __init__(
        self,
        base: Retriever,
        *,
        scorer: CrossEncoderScorer | None = None,
        model_name: str = DEFAULT_MODEL,
        depth: int = 20,
        chunks_per_file: int = 3,
        max_doc_chars: int = 4000,
        max_query_chars: int = 2000,
        blend: float = 0.0,
    ) -> None:
        self.base = base
        self.scorer = scorer or CrossEncoderScorer(model_name)
        self.depth = depth
        self.chunks_per_file = chunks_per_file
        self.max_doc_chars = max_doc_chars
        self.max_query_chars = max_query_chars
        # blend > 0 时保留一部分基线名次信号，防止重排器完全推翻
        # 一个已经很强的基线。blend=0 表示完全信任重排器。
        self.blend = blend

        short = self.scorer.model_name.split("/")[-1]
        self.name = f"rerank[{short}]d{depth}"
        if blend > 0:
            self.name += f"-blend{blend:g}"
        self._by_path: dict[str, list[Document]] = {}

    def index(self, docs: list[Document]) -> None:
        self.base.index(docs)
        self._by_path = {}
        for d in docs:
            self._by_path.setdefault(d.path, []).append(d)

    def _pick_chunks(self, query: str, path: str) -> list[str]:
        """文件内的廉价预选。

        一个文件可能有几十个 chunk，全部送进 Cross-Encoder 代价太高。
        这里先用词项重叠（纯字典操作，几乎零成本）选出最可能相关的
        几个，再交给昂贵的模型。这是嵌在大级联里的小级联。
        """
        chunks = self._by_path.get(path, [])
        if not chunks:
            return []
        if len(chunks) <= self.chunks_per_file:
            return [c.content[: self.max_doc_chars] for c in chunks]

        q = set(tokenize_query(query))
        scored = []
        for c in chunks:
            overlap = len(q & set(tokenize(c.content[: self.max_doc_chars])))
            scored.append((overlap, c))
        scored.sort(key=lambda t: -t[0])
        return [c.content[: self.max_doc_chars] for _, c in scored[: self.chunks_per_file]]

    def search(self, query: str, top_k: int = 30) -> list[Hit]:
        base_files = self.base.search_files(query, top_k=max(top_k, self.depth))
        if not base_files:
            return []

        head, tail = base_files[: self.depth], base_files[self.depth :]
        # 截断只作用于送进 Cross-Encoder 的查询。
        # W6 诊断发现 ms-marco 训练于短查询（~6 词），issue 全文严重超出分布。
        q_ce = query[: self.max_query_chars]

        # 一次性把所有候选 chunk 打包成一批，让模型内部做 batching
        pairs_doc: list[str] = []
        owner: list[int] = []
        for i, path in enumerate(head):
            # 预选用完整 query：词项越多，挑 chunk 越准。
            # 若这里也用截断后的 q_ce，「截断 query 的收益」就混入了
            # 「chunk 预选改变」的效应，无法干净归因到 CE 输入长度。
            for text in self._pick_chunks(query, path):
                pairs_doc.append(text)
                owner.append(i)

        if not pairs_doc:
            return [Hit(p, p, -float(i)) for i, p in enumerate(base_files[:top_k])]

        scores = self.scorer.score(q_ce, pairs_doc)

        # 文件分 = 其 chunk 的最高分（与 W3 验证过的 max 聚合一致）
        best = np.full(len(head), -np.inf, dtype=np.float32)
        for s, i in zip(scores, owner):
            if s > best[i]:
                best[i] = s

        if self.blend > 0:
            # 基线名次转成 [0,1] 的分数后按 blend 混入
            n = len(head)
            prior = np.array([(n - i) / n for i in range(n)], dtype=np.float32)
            rng = best.max() - best.min()
            norm = (best - best.min()) / rng if rng > 1e-9 else np.zeros_like(best)
            best = (1 - self.blend) * norm + self.blend * prior

        order = np.argsort(-best)
        out = [Hit(head[i], head[i], float(best[i])) for i in order]

        # depth 之后的候选保持基线顺序，排在重排结果之后
        floor = float(best.min()) - 1.0 if len(best) else 0.0
        out += [Hit(p, p, floor - j) for j, p in enumerate(tail)]
        return out[:top_k]

    def search_files(self, query: str, top_k: int = 30) -> list[str]:
        return [h.path for h in self.search(query, top_k=top_k)]

    