"""补丁级指标：不运行测试，衡量改的位置对不对。

真正判断补丁是否修好了 bug，要在装好依赖的环境里跑仓库的测试（W12）。
W8 先用不需要执行代码的指标：

  has_patch   流水线是否产出了一个合法补丁（能应用、改完能被 ast 解析）
  file_hit    补丁改到的文件里，至少有一个是 gold 改过的文件
  file_exact  补丁改到的文件集合与 gold 完全相同
  line_hit    在同一个文件里，补丁改动的行与 gold 改动的行相距不超过 window 行

这些是必要条件而非充分条件：改对了位置不代表改对了逻辑。但改错了位置，
补丁一定修不好 bug —— 所以它们能可靠地暴露定位阶段的问题。

「改动的行」统一用原文件（改前）的行号：删除或修改的行记它自己的行号，
纯新增的行记它插入位置前后的两行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)")
_MINUS = re.compile(r"^--- (?:a/)?(\S+)")
_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


def touched_lines(patch: str) -> dict[str, set[int]]:
    """patch 在每个文件原始版本里改动的行号。"""
    out: dict[str, set[int]] = {}
    path: str | None = None
    old_line = 0
    in_hunk = False
    after_minus = False

    for line in patch.splitlines():
        m = _FILE.match(line)
        if m:
            path, in_hunk = m.group(1), False
            out.setdefault(path, set())
            continue
        if line.startswith("--- "):
            if path is None:
                mm = _MINUS.match(line)
                if mm and mm.group(1) != "/dev/null":
                    path = mm.group(1)
                    out.setdefault(path, set())
            in_hunk = False
            continue
        if line.startswith("+++ "):
            continue
        m = _HUNK.match(line)
        if m:
            old_line, in_hunk, after_minus = int(m.group(1)), True, False
            continue
        if not in_hunk or path is None:
            continue
        if line.startswith("-"):
            out[path].add(old_line)
            old_line += 1
            after_minus = True
        elif line.startswith("+"):
            # 紧跟在删除后面的 + 是替换，删除的行已经记过了；只有纯新增才记插入点前后两行
            if not after_minus:
                out[path].update({max(old_line - 1, 1), old_line})
        elif line.startswith("\\"):
            continue
        else:
            old_line += 1
            after_minus = False
    return {p: s for p, s in out.items() if s}


def _near(a: set[int], b: set[int], window: int) -> bool:
    return any(abs(x - y) <= window for x in a for y in b)


@dataclass
class PatchScore:
    has_patch: bool
    pred_files: list[str] = field(default_factory=list)
    gold_files: list[str] = field(default_factory=list)
    file_hit: bool = False
    file_exact: bool = False
    line_hit: bool = False


def score_patch(pred: str, gold: str, window: int = 3) -> PatchScore:
    p, g = touched_lines(pred), touched_lines(gold)
    s = PatchScore(has_patch=bool(p), pred_files=sorted(p), gold_files=sorted(g))
    if not p:
        return s
    common = set(p) & set(g)
    s.file_hit = bool(common)
    s.file_exact = set(p) == set(g)
    s.line_hit = any(_near(p[f], g[f], window) for f in common)
    return s


def spans_hit(spans: dict[str, list[tuple[int, int]]], gold: str, window: int = 3) -> bool:
    """定位阶段选中的代码范围是否覆盖了 gold 改动的行（容差 window 行）。"""
    g = touched_lines(gold)
    for f, ranges in spans.items():
        for lo, hi in ranges:
            if any(lo - window <= x <= hi + window for x in g.get(f, ())):
                return True
    return False
