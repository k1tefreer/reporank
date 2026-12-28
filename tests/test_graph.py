"""W7：依赖图、PageRank 与图先验重排。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pytest

from reporank.graph.depgraph import (
    DepGraph,
    build_graph,
    module_names,
    pagerank,
    parse_chunk,
    resolve_import,
)
from reporank.retrieval.base import Document, Hit, Retriever
from reporank.retrieval.graph_prior import GraphPriorRetriever, ppr_prior


def D(path, content, suffix=""):
    return Document(f"{path}{suffix}", path, content)


# ---------------------------------------------------------------- 模块名与解析

class TestModuleNames:
    def test_plain(self):
        assert module_names("a/b/c.py") == ["a.b.c"]

    def test_package_init(self):
        assert module_names("a/b/__init__.py") == ["a.b"]

    def test_src_layout_registers_both(self):
        assert module_names("src/pkg/m.py") == ["src.pkg.m", "pkg.m"]

    def test_non_python(self):
        assert module_names("README.md") == []


class TestResolveImport:
    M = {"pkg": "pkg/__init__.py", "pkg.a": "pkg/a.py", "pkg.sub": "pkg/sub/__init__.py",
         "pkg.sub.b": "pkg/sub/b.py"}

    def test_from_import_submodule(self):
        assert resolve_import("x.py", "pkg", 0, ["a"], self.M) == ["pkg/a.py"]

    def test_from_import_symbol_falls_back_to_package(self):
        assert resolve_import("x.py", "pkg", 0, ["SomeClass"], self.M) == ["pkg/__init__.py"]

    def test_plain_import_dotted(self):
        assert resolve_import("x.py", "pkg.sub.b", 0, [], self.M) == ["pkg/sub/b.py"]

    def test_plain_import_walks_up_to_parent(self):
        assert resolve_import("x.py", "pkg.sub.missing", 0, [], self.M) == ["pkg/sub/__init__.py"]

    def test_relative_level1(self):
        assert resolve_import("pkg/sub/b.py", "", 1, ["b"], self.M) == ["pkg/sub/b.py"]

    def test_relative_level2(self):
        assert resolve_import("pkg/sub/b.py", "", 2, ["a"], self.M) == ["pkg/a.py"]

    def test_relative_from_init(self):
        # pkg/__init__.py 里的 `from .a import x`：包是 pkg 本身
        assert resolve_import("pkg/__init__.py", "a", 1, ["x"], self.M) == ["pkg/a.py"]

    def test_external_library_ignored(self):
        assert resolve_import("x.py", "numpy", 0, ["array"], self.M) == []


class TestParseChunk:
    def test_strips_header_and_dedents_method_chunk(self):
        text = "# file: pkg/a.py\n# symbol: A.run\n    def run(self):\n        return helper()\n"
        f = parse_chunk(text)
        assert f.parsed and "run" in f.defs and "helper" in f.refs

    def test_bodyless_class_head_is_rescued(self):
        # AST 切分会产生只剩一行 class 语句的类头 chunk
        f = parse_chunk("# file: a.py\n# symbol: C\nclass C(base.Model):")
        assert f.parsed and "C" in f.defs and "Model" in f.refs

    def test_regex_fallback_keeps_imports(self):
        f = parse_chunk("from pkg.a import (x,\n  y)\nthis is not python ((")
        assert not f.parsed
        assert any(m == "pkg.a" for m, _, _ in f.imports)


# ---------------------------------------------------------------- 构图

REPO = [
    D("pkg/__init__.py", ""),
    D("pkg/core.py", "class Engine:\n    pass\n\ndef unique_helper():\n    pass\n"),
    D("pkg/views.py", "from pkg.core import Engine\n\ndef render():\n    return unique_helper()\n"),
    D("pkg/admin.py", "from .core import Engine\n"),
    D("pkg/one.py", "def save():\n    pass\n"),
    D("pkg/two.py", "def save():\n    pass\n"),
    D("pkg/caller.py", "def go(x):\n    return x.save()\n"),
]


class TestBuildGraph:
    def g(self, **kw):
        return build_graph(REPO, use_cache=False, **kw)

    def test_import_edges(self):
        e = self.g().edges
        assert e["pkg/views.py"]["pkg/core.py"] == 1.0
        assert e["pkg/admin.py"]["pkg/core.py"] == 1.0

    def test_unique_reference_creates_edge(self):
        # views.py 已经 import 了 core.py，import 边优先，权重保持 1.0
        assert self.g().edges["pkg/views.py"]["pkg/core.py"] == 1.0

    def test_ambiguous_name_creates_no_edge(self):
        # save 在两个文件里都有定义，引用边会被丢弃
        assert "pkg/caller.py" not in self.g().edges

    def test_ref_edges_switch(self):
        assert self.g(ref_edges=False).stats["ref_edges"] == 0

    def test_chunked_corpus_gives_same_graph(self):
        from reporank.index.chunker import chunk_by_ast
        chunked = [c for d in REPO for c in chunk_by_ast(d.path, d.content)]
        a, b = self.g(), build_graph(chunked, use_cache=False)
        assert a.edges == b.edges

    def test_cache_roundtrip(self, tmp_path, monkeypatch):
        import reporank.graph.depgraph as G
        monkeypatch.setattr(G, "GRAPH_CACHE", tmp_path / "g")
        g1 = G.build_graph(REPO)
        g2 = G.build_graph(REPO)
        assert g1.edges == g2.edges and g1.nodes == g2.nodes


# ---------------------------------------------------------------- PageRank

def star():
    # 四个叶子都依赖 hub
    return DepGraph(["hub", "a", "b", "c", "d"], {x: {"hub": 1.0} for x in "abcd"})


class TestPageRank:
    def test_sums_to_one(self):
        assert sum(pagerank(star()).values()) == pytest.approx(1.0)

    def test_hub_ranks_first_along_dependencies(self):
        pr = pagerank(star(), direction="out")
        assert max(pr, key=pr.get) == "hub"

    def test_reverse_direction_flips(self):
        pr = pagerank(star(), direction="in")
        assert pr["hub"] < pr["a"]

    def test_personalization_concentrates_mass(self):
        g = DepGraph(["a", "b", "c", "d"], {"a": {"b": 1.0}, "c": {"d": 1.0}})
        pr = pagerank(g, personalization={"a": 1.0}, direction="both")
        assert pr["b"] > pr["d"]   # b 与种子 a 相邻，d 不相邻

    def test_empty_graph(self):
        assert pagerank(DepGraph([], {})) == {}


# ---------------------------------------------------------------- 图先验重排

class FakeBase(Retriever):
    name = "fake-base"

    def __init__(self, order):
        self.order = order

    def index(self, docs):
        pass

    def search(self, query, top_k=30):
        return [Hit(p, p, -float(i)) for i, p in enumerate(self.order[:top_k])]

    def search_files(self, query, top_k=30):
        return self.order[:top_k]


# top1 与 neighbor 相邻；其余候选彼此不相连
GRAPH_DOCS = [
    D("top1.py", "from neighbor import X\n"),
    D("neighbor.py", "class X:\n    pass\n"),
] + [D(f"f{i}.py", "") for i in range(8)]
ORDER = ["top1.py"] + [f"f{i}.py" for i in range(8)] + ["neighbor.py"]


class TestGraphPrior:
    def make(self, **kw):
        r = GraphPriorRetriever(FakeBase(ORDER), use_cache=False, **kw)
        r.index(GRAPH_DOCS)
        return r

    def test_ppr_promotes_structural_neighbor(self):
        out = self.make(mode="ppr", weight=1.0, depth=10, seeds=1).search_files("q", 10)
        assert out.index("neighbor.py") < ORDER.index("neighbor.py")

    def test_zero_weight_is_identity(self):
        assert self.make(mode="ppr", weight=0.0, depth=10).search_files("q", 10) == ORDER

    def test_reorders_only_within_depth(self):
        """不变量：Top-depth 的集合不变，depth 之后保持基础顺序。"""
        out = self.make(mode="ppr", weight=1.0, depth=5, seeds=1).search_files("q", 10)
        assert set(out[:5]) == set(ORDER[:5])
        assert out[5:] == ORDER[5:]

    def test_unsupported_candidates_keep_relative_order(self):
        out = self.make(mode="ppr", weight=1.0, depth=10, seeds=1).search_files("q", 10)
        rest = [f for f in out if f.startswith("f")]
        assert rest == [f"f{i}.py" for i in range(8)]

    def test_ppr_prior_has_no_self_support(self):
        """孤立的种子不能因为 PageRank 的悬挂节点回流而给自己打分。"""
        g = build_graph(GRAPH_DOCS, use_cache=False)
        iso = ["f0.py"] + [f for f in ORDER if f != "f0.py"]
        assert ppr_prior(g, iso, depth=10, seeds=3)["f0.py"] == pytest.approx(0.0, abs=1e-12)

    def test_ppr_prior_rewards_neighbor_of_seed(self):
        g = build_graph(GRAPH_DOCS, use_cache=False)
        pri = ppr_prior(g, ORDER, depth=10, seeds=1)
        assert pri["neighbor.py"] > 0
        assert all(pri[f"f{i}.py"] == 0 for i in range(8))

    def test_global_mode_runs(self):
        out = self.make(mode="global", weight=1.0, depth=10).search_files("q", 10)
        assert set(out) == set(ORDER)

    def test_unknown_mode(self):
        with pytest.raises(ValueError):
            GraphPriorRetriever(FakeBase(ORDER), mode="nope")


# ---------------------------------------------------------------- 诊断指标

class TestDiagMetrics:
    def test_pairwise_auc(self):
        from graph_diag import pairwise_auc
        head = ["g.py", "a.py", "b.py"]
        w, n = pairwise_auc({"g.py": 1.0, "a.py": 0.0, "b.py": 1.0}, {"g.py"}, head)
        assert (w, n) == (1.5, 2)   # 赢一次，平一次

    def test_pairwise_auc_subset(self):
        from graph_diag import pairwise_auc
        head = ["a.py", "g.py", "b.py"]           # a 排在 gold 前面，b 在后面
        pri = {"a.py": 2.0, "g.py": 1.0, "b.py": 0.0}
        assert pairwise_auc(pri, {"g.py"}, head, others=["a.py"]) == (0.0, 1)
        assert pairwise_auc(pri, {"g.py"}, head, others=["b.py"]) == (1.0, 1)

    def test_adjacency_counts(self):
        from graph_diag import adjacency
        g = DepGraph(["s.py", "g.py", "o.py"], {"g.py": {"s.py": 1.0}})
        assert adjacency(g, ["s.py", "g.py", "o.py"], {"g.py"}, n_seeds=1) == (1, 1, 0, 1)