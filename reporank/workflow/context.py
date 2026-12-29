"""给 LLM 看的代码上下文：文件大纲与代码摘录。

大纲复用 W3 的 AST 切分器：每个函数、方法、类头一行，带行号范围。
W3 里切分对 BM25 是负面结果，但在这里正好派上用场 —— LLM 定位时
需要先看到「文件里有什么」，再决定读哪一段，而不是一上来读完整个大文件。

摘录不带行号：SEARCH 块必须逐字复制原文，带行号的上下文容易让 LLM
把行号也抄进 SEARCH，导致匹配失败。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..index.chunker import chunk_by_ast
from ..index.tokenizer import tokenize

MODULE = "<module>"
MODULE_HEAD_LINES = 80  # 定位到 <module> 时，展示文件开头这么多行（import 与常量通常在这里）


@dataclass(frozen=True)
class Symbol:
    qualname: str
    start: int
    end: int


def outline(path: str, text: str) -> list[Symbol]:
    """文件里的类、函数、方法，以及模块级代码，按起始行排序。"""
    syms: list[Symbol] = []
    for d in chunk_by_ast(path, text):
        if d.meta:
            syms.append(Symbol(d.meta["qualname"], d.meta["start_line"], d.meta["end_line"]))
    if not syms:  # 解析失败时 chunk_by_ast 回退为整文件
        n = max(1, text.count("\n") + 1)
        syms = [Symbol(MODULE, 1, n)]
    return sorted(syms, key=lambda s: (s.start, s.qualname))


def symbol_span(sym: Symbol) -> tuple[int, int]:
    """定位到某个符号时要展示的行范围。

    <module> 的行是文件里所有不属于函数和类的零散行，起止行可能横跨整个文件，
    所以只展示文件开头。
    """
    if sym.qualname == MODULE:
        return 1, min(sym.end, MODULE_HEAD_LINES)
    return sym.start, sym.end


def render_outline(path: str, syms: list[Symbol]) -> str:
    lines = [f"### {path}"]
    for s in syms:
        if s.qualname == MODULE:
            lines.append(f"L{s.start}-{s.end}  {MODULE}  (imports and module-level code)")
        else:
            lines.append(f"L{s.start}-{s.end}  {'  ' * s.qualname.count('.')}{s.qualname}")
    return "\n".join(lines)


def top_level_names(syms: list[Symbol], cap: int = 15) -> list[str]:
    names = [s.qualname for s in syms if s.qualname != MODULE and "." not in s.qualname]
    return names[:cap] + (["..."] if len(names) > cap else [])


def lexical_rank(issue: str, path: str, syms: list[Symbol], text: str) -> list[tuple[float, Symbol]]:
    """按与 issue 的词项重叠给符号排序。定位阶段 LLM 输出不可用时的退路。"""
    q = set(tokenize(issue))
    lines = text.splitlines()
    out = []
    for s in syms:
        if s.qualname == MODULE:
            continue
        body = "\n".join(lines[s.start - 1 : s.end])
        out.append((len(q & set(tokenize(s.qualname + " " + body))), s))
    out.sort(key=lambda t: -t[0])
    return out


def excerpt(text: str, spans: list[tuple[int, int]], context: int = 15, max_lines: int = 600) -> str:
    """按行范围摘录代码，前后各扩 context 行，重叠的范围合并，被省略的部分用 ... 标出。"""
    lines = text.splitlines()
    n = len(lines)
    if not spans or n == 0:
        return ""
    ivs = sorted((max(1, lo - context), min(n, hi + context)) for lo, hi in spans)
    merged: list[list[int]] = []
    for lo, hi in ivs:
        if merged and lo <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    out: list[str] = []
    used = 0
    if merged[0][0] > 1:
        out.append("...")
    for i, (lo, hi) in enumerate(merged):
        if i > 0:
            out.append("...")
        take = min(hi - lo + 1, max_lines - used)
        if take <= 0:
            out.append("... (truncated)")
            return "\n".join(out) + "\n"
        out.extend(lines[lo - 1 : lo - 1 + take])
        used += take
        if take < hi - lo + 1:
            out.append("... (truncated)")
            return "\n".join(out) + "\n"
    if merged[-1][1] < n:
        out.append("...")
    return "\n".join(out) + "\n"
