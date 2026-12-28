"""代码依赖图与 PageRank。

W7 的目标仍是 W5 留下的 42pt 排序差距（R@1 0.500 vs R@20 0.920）。
W6 证明「文本相关性」这条路走不通：通用 Cross-Encoder 从未见过
issue → 源码的配对。W7 换一个信号源：代码的结构。

文件级依赖图，两种边：

  import 边   a.py 里 `from pkg.b import x` → a.py -> pkg/b.py
              精确可解析，权重 1.0

  引用边      a.py 用到了名字 X，而 X 在整个仓库里只在 c.py 定义 → a.py -> c.py
              权重 0.5。真正的调用图需要类型推断，Python 的动态特性下做不到
              精确。这里只保留「全仓库唯一定义」的名字：`save`、`filter`
              这类到处都有的方法名会被自动丢弃，用精度换覆盖

边的方向是「依赖」：a -> b 表示 a 依赖 b。

图从检索语料（Document 列表）直接构建，不需要原始仓库目录。
整文件和 AST 切分两种语料都能用：每个 chunk 独立解析，
方法 chunk 带缩进，先 dedent 再交给 ast。
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("REPORANK_CACHE", Path.home() / ".cache" / "reporank"))
GRAPH_CACHE = CACHE_DIR / "graph"

IMPORT_WEIGHT = 1.0
REF_WEIGHT = 0.5

# chunker.py 给每个 chunk 加的上下文头，解析前去掉
_HEADER = re.compile(r"^# (?:file|symbol): .*$", re.M)
# ast 解析失败时的退路：只抽 import
_IMPORT_RE = re.compile(r"^\s*(?:from\s+(\.*)([\w.]*)\s+import\s+(.+)|import\s+([\w., ]+))", re.M)

_BUILTINS = frozenset(dir(builtins))


# --------------------------------------------------------------------------
# 模块名与路径
# --------------------------------------------------------------------------

def module_names(path: str) -> list[str]:
    """一个 .py 文件可被 import 的模块名。

    >>> module_names("django/db/models/query.py")
    ['django.db.models.query']
    >>> module_names("django/db/__init__.py")
    ['django.db']
    >>> module_names("src/_pytest/nodes.py")
    ['src._pytest.nodes', '_pytest.nodes']

    src/ 与 lib/ 布局的仓库，包在 src/ 下面但 import 时不带 src 前缀，
    所以两种名字都登记。
    """
    if not path.endswith(".py"):
        return []
    parts = path[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []
    names = [".".join(parts)]
    if parts[0] in ("src", "lib") and len(parts) > 1:
        names.append(".".join(parts[1:]))
    return names


def _package_parts(path: str) -> list[str]:
    """文件所在的包（按路径）。pkg/__init__.py 与 pkg/mod.py 的包都是 pkg。"""
    return path[:-3].split("/")[:-1]


def resolve_import(
    src: str,
    module: str,
    level: int,
    names: list[str],
    mod2file: dict[str, str],
) -> list[str]:
    """把一条 import 语句解析成仓库内的文件。外部库返回空列表。

    `from a.b import c` 的 c 可能是子模块（a/b/c.py），也可能是
    a/b/__init__.py 里的名字：先试子模块，试不到再落到包本身。
    """
    if level > 0:
        pkg = _package_parts(src)
        up = level - 1
        if up > len(pkg):
            return []
        pkg = pkg[: len(pkg) - up]
        base = ".".join(pkg + ([module] if module else []))
    else:
        base = module

    out: list[str] = []
    unresolved = False
    for nm in names:
        if nm == "*":
            unresolved = True
            continue
        f = mod2file.get(f"{base}.{nm}" if base else nm)
        if f:
            out.append(f)
        else:
            unresolved = True

    if base and (not names or unresolved):
        # `import a.b.c` 找不到时逐级退到父包，仍属于仓库内部依赖
        parts = base.split(".")
        while parts:
            f = mod2file.get(".".join(parts))
            if f:
                out.append(f)
                break
            if names:  # from-import 只认完整的 base，不往上退
                break
            parts = parts[:-1]
    return out


# --------------------------------------------------------------------------
# 单个 chunk 的解析
# --------------------------------------------------------------------------

@dataclass
class ChunkFacts:
    imports: list[tuple[str, int, list[str]]] = field(default_factory=list)
    defs: set[str] = field(default_factory=set)
    refs: set[str] = field(default_factory=set)
    parsed: bool = True


def parse_chunk(text: str) -> ChunkFacts:
    body = textwrap.dedent(_HEADER.sub("", text))
    tree = None
    # 第二次尝试补一个类体：AST 切分会把「只有方法、没有 docstring 的类」
    # 切出一个只剩 `class X(Base):` 的类头 chunk，语法不完整，但基类引用有用
    for candidate in (body, body.rstrip() + "\n    pass\n"):
        try:
            tree = ast.parse(candidate)
            break
        except (SyntaxError, ValueError, RecursionError):
            continue
    if tree is None:
        facts = ChunkFacts(parsed=False)
        for m in _IMPORT_RE.finditer(body):
            if m.group(4):
                for name in m.group(4).split(","):
                    name = name.strip().split(" ")[0]
                    if name:
                        facts.imports.append((name, 0, []))
            else:
                names = [
                    n.strip().split(" ")[0]
                    for n in m.group(3).strip("()\\ ").split(",")
                    if n.strip() and n.strip() not in "()"
                ]
                facts.imports.append((m.group(2), len(m.group(1)), names))
        return facts

    facts = ChunkFacts()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                facts.imports.append((a.name, 0, []))
        elif isinstance(node, ast.ImportFrom):
            facts.imports.append((node.module or "", node.level, [a.name for a in node.names]))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            facts.defs.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            facts.refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            facts.refs.add(node.attr)
    return facts


# --------------------------------------------------------------------------
# 构图
# --------------------------------------------------------------------------

@dataclass
class DepGraph:
    nodes: list[str]
    edges: dict[str, dict[str, float]]  # src -> {dst: weight}，src 依赖 dst
    stats: dict = field(default_factory=dict)

    def neighbors(self, node: str, direction: str = "both") -> set[str]:
        out: set[str] = set()
        if direction in ("out", "both"):
            out |= set(self.edges.get(node, {}))
        if direction in ("in", "both"):
            out |= {s for s, dsts in self.edges.items() if node in dsts}
        return out


def _cache_key(docs, ref_edges: bool, max_def_files: int, min_name_len: int) -> str:
    h = hashlib.sha1()
    h.update(f"v1|{ref_edges}|{max_def_files}|{min_name_len}".encode())
    for d in sorted(docs, key=lambda d: d.doc_id):
        h.update(d.doc_id.encode("utf-8", "ignore"))
        h.update(str(len(d.content)).encode())
    return h.hexdigest()


def build_graph(
    docs,
    *,
    ref_edges: bool = True,
    max_def_files: int = 1,
    min_name_len: int = 4,
    use_cache: bool = True,
) -> DepGraph:
    """从检索语料构建文件级依赖图。

    ref_edges      是否加引用边（消融开关）
    max_def_files  一个名字最多在几个文件里定义仍算「可解析」。1 = 只认唯一定义
    min_name_len   太短的名字（i、x、db）歧义大，不参与引用边
    """
    key = _cache_key(docs, ref_edges, max_def_files, min_name_len)
    cache_path = GRAPH_CACHE / key[:2] / f"{key}.json"
    if use_cache and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text())
            return DepGraph(raw["nodes"], raw["edges"], raw["stats"])
        except (OSError, ValueError, KeyError):
            pass

    files = sorted({d.path for d in docs})
    mod2file: dict[str, str] = {}
    for p in files:
        for m in module_names(p):
            mod2file.setdefault(m, p)

    imports: dict[str, list] = defaultdict(list)
    defs: dict[str, set[str]] = defaultdict(set)
    refs: dict[str, set[str]] = defaultdict(set)
    parse_fail = 0
    for d in docs:
        if not d.path.endswith(".py"):
            continue
        f = parse_chunk(d.content)
        parse_fail += not f.parsed
        imports[d.path].extend(f.imports)
        for name in f.defs:
            defs[name].add(d.path)
        refs[d.path] |= f.refs

    edges: dict[str, dict[str, float]] = defaultdict(dict)
    n_import = 0
    for src, imps in imports.items():
        for module, level, names in imps:
            for dst in resolve_import(src, module, level, names, mod2file):
                if dst != src and dst not in edges[src]:
                    edges[src][dst] = IMPORT_WEIGHT
                    n_import += 1

    n_ref = 0
    if ref_edges:
        for src, names in refs.items():
            for nm in names:
                if len(nm) < min_name_len or nm in _BUILTINS or nm.startswith("__"):
                    continue
                owners = defs.get(nm)
                if not owners or len(owners) > max_def_files or src in owners:
                    continue
                for dst in owners:
                    if dst not in edges[src]:
                        edges[src][dst] = REF_WEIGHT
                        n_ref += 1

    graph = DepGraph(
        nodes=files,
        edges={k: v for k, v in edges.items() if v},
        stats={
            "files": len(files),
            "import_edges": n_import,
            "ref_edges": n_ref,
            "chunks": len(docs),
            "parse_fail": parse_fail,
        },
    )
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"nodes": graph.nodes, "edges": graph.edges, "stats": graph.stats}))
        tmp.replace(cache_path)
    return graph


# --------------------------------------------------------------------------
# PageRank
# --------------------------------------------------------------------------

def pagerank(
    graph: DepGraph,
    *,
    damping: float = 0.85,
    personalization: dict[str, float] | None = None,
    direction: str = "out",
    iters: int = 100,
    tol: float = 1e-10,
) -> dict[str, float]:
    """幂迭代 PageRank，支持个性化（随机游走重启到种子节点）。

    direction
      out   沿依赖方向游走：分数流向「被依赖」的文件。全局 PR 用这个——
            被很多文件 import 的核心模块分数高
      in    逆依赖方向：分数流向依赖它的文件
      both  当成无向图。个性化 PR 用这个——只关心结构上是否相邻，
            不关心谁依赖谁

    悬挂节点（没有出边）的分数按重启分布重新分配，保证总和为 1。
    """
    nodes = graph.nodes
    n = len(nodes)
    if n == 0:
        return {}
    idx = {p: i for i, p in enumerate(nodes)}

    src_l: list[int] = []
    dst_l: list[int] = []
    w_l: list[float] = []
    for s, dsts in graph.edges.items():
        if s not in idx:
            continue
        for d, w in dsts.items():
            if d not in idx:
                continue
            if direction in ("out", "both"):
                src_l.append(idx[s]); dst_l.append(idx[d]); w_l.append(w)
            if direction in ("in", "both"):
                src_l.append(idx[d]); dst_l.append(idx[s]); w_l.append(w)

    src = np.asarray(src_l, dtype=np.int64)
    dst = np.asarray(dst_l, dtype=np.int64)
    w = np.asarray(w_l, dtype=np.float64)
    out_w = np.bincount(src, weights=w, minlength=n) if len(src) else np.zeros(n)
    w_norm = w / out_w[src] if len(src) else w
    dangling = out_w == 0

    if personalization:
        p = np.zeros(n)
        for k, v in personalization.items():
            if k in idx and v > 0:
                p[idx[k]] += v
        p = p / p.sum() if p.sum() > 0 else np.full(n, 1.0 / n)
    else:
        p = np.full(n, 1.0 / n)

    r = p.copy()
    for _ in range(iters):
        new = (1 - damping) * p + damping * r[dangling].sum() * p
        if len(src):
            new += damping * np.bincount(dst, weights=r[src] * w_norm, minlength=n)
        if np.abs(new - r).sum() < tol:
            r = new
            break
        r = new
    return {nodes[i]: float(r[i]) for i in range(n)}
