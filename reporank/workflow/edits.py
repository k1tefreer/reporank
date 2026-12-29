"""SEARCH/REPLACE 修改块：解析、应用、校验、生成 diff。

为什么不让 LLM 直接写 unified diff：diff 要求精确的行号和上下文行数，
LLM 经常写错，导致补丁打不上。让它只写「找到这段原文，换成这段」，
diff 由这里的代码根据改前改后的文件算出来，格式就一定正确。

修改块格式：

    ### path/to/file.py
    <<<<<<< SEARCH
    原文（逐字复制，含缩进）
    =======
    替换后的内容
    >>>>>>> REPLACE

应用规则：
  - SEARCH 必须在文件里恰好出现一次。出现 0 次或多次都报错，错误信息会
    反馈给 LLM 让它重写，所以错误信息要写得具体、可操作
  - 精确匹配失败时，再试一次「忽略行尾空白」的匹配：LLM 常常漏掉或多出
    行尾空格，这种差异不该让整次修复失败
  - 所有修改块都作用在原始文件上，按顺序依次应用；重试时重新从原文开始，
    不会在上一次的半成品上叠加
  - 改完的文件必须能被 ast 解析，否则报错
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field

SEARCH_MARK = "<<<<<<< SEARCH"
DIVIDER = "======="
REPLACE_MARK = ">>>>>>> REPLACE"
_PATH_LINE = re.compile(r"^#{2,4}\s+`?([\w./\-]+\.py)`?\s*$")


@dataclass
class EditBlock:
    path: str
    search: str
    replace: str


@dataclass
class ApplyResult:
    new_files: dict[str, str] = field(default_factory=dict)  # 只含被修改的文件
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and bool(self.new_files)


# --------------------------------------------------------------------------
# 解析
# --------------------------------------------------------------------------

def parse_edit_blocks(text: str) -> tuple[list[EditBlock], list[str]]:
    """从 LLM 输出里解析修改块。返回 (修改块, 格式错误)。"""
    blocks: list[EditBlock] = []
    errors: list[str] = []
    path: str | None = None
    state = "outside"
    search: list[str] = []
    replace: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if state == "outside":
            m = _PATH_LINE.match(stripped)
            if m:
                path = m.group(1)
            elif stripped == SEARCH_MARK:
                if path is None:
                    errors.append("A SEARCH block appears before any '### path/to/file.py' line.")
                state, search, replace = "search", [], []
        elif state == "search":
            if stripped == DIVIDER:
                state = "replace"
            else:
                search.append(line)
        elif state == "replace":
            if stripped == REPLACE_MARK:
                if path is not None:
                    blocks.append(EditBlock(path, _join(search), _join(replace)))
                state = "outside"
            else:
                replace.append(line)

    if state != "outside":
        errors.append(f"An edit block is not closed with '{REPLACE_MARK}'.")
    return blocks, errors


def _join(lines: list[str]) -> str:
    return "".join(l + "\n" for l in lines)


# --------------------------------------------------------------------------
# 应用
# --------------------------------------------------------------------------

def _line_aligned_matches(text: str, search: str) -> list[int]:
    """search 在 text 里所有从行首开始的出现位置。"""
    out, i = [], text.find(search)
    while i != -1:
        if i == 0 or text[i - 1] == "\n":
            out.append(i)
        i = text.find(search, i + 1)
    return out


def _replace_once(content: str, search: str, replace: str) -> tuple[str | None, str | None]:
    """在 content 里把 search 替换成 replace。返回 (新内容, 错误)。"""
    if not search.strip():
        return None, "SEARCH is empty. Copy the exact lines you want to change into SEARCH."

    # 文件末尾没有换行时，带换行的 search 匹配不上最后一行：先补一个，最后再去掉
    added = not content.endswith("\n")
    padded = content + "\n" if added else content

    def finish(out: str) -> str:
        return out[:-1] if added and out.endswith("\n") else out

    # 只认从行首开始的匹配。普通子串匹配会从一行中间开始：SEARCH 是 `x = 1`
    # 时会匹配到 `max = 1` 的后半段，把它改成 `max = 2`
    starts = _line_aligned_matches(padded, search)
    n = len(starts)
    if n == 1:
        i = starts[0]
        return finish(padded[:i] + replace + padded[i + len(search):]), None
    if n > 1:
        return None, (f"SEARCH matches {n} places. Include more surrounding lines "
                      "so that it matches exactly one place.")

    # 忽略行尾空白再试一次
    src_lines = padded.splitlines(keepends=True)
    pat = [l.rstrip() for l in search.splitlines()]
    hits = [
        i for i in range(len(src_lines) - len(pat) + 1)
        if [l.rstrip() for l in src_lines[i : i + len(pat)]] == pat
    ]
    if len(hits) == 1:
        i = hits[0]
        return finish("".join(src_lines[:i]) + replace + "".join(src_lines[i + len(pat):])), None
    if len(hits) > 1:
        return None, (f"SEARCH matches {len(hits)} places. Include more surrounding lines "
                      "so that it matches exactly one place.")

    first = next((l for l in search.splitlines() if l.strip()), "")
    close = difflib.get_close_matches(first, [l.rstrip("\n") for l in src_lines], n=1, cutoff=0.6)
    hint = f" The closest line in the file is: {close[0]!r}" if close else ""
    return None, ("SEARCH was not found in the file. It must be copied exactly from the "
                  f"current code, including indentation.{hint}")


def apply_edits(
    blocks: list[EditBlock],
    files: dict[str, str],
    allowed: set[str] | None = None,
) -> ApplyResult:
    """把修改块依次应用到原始文件上，并校验结果。

    files    path -> 原始内容
    allowed  允许修改的文件；None 表示 files 里的都可以
    """
    res = ApplyResult()
    if not blocks:
        res.errors.append("No SEARCH/REPLACE blocks were found in your answer.")
        return res

    allowed = set(files) if allowed is None else allowed
    current: dict[str, str] = {}
    for i, b in enumerate(blocks, 1):
        if b.path not in allowed or b.path not in files:
            res.errors.append(f"Block {i}: '{b.path}' is not one of the files you were shown. "
                              f"Edit only: {', '.join(sorted(allowed))}.")
            continue
        base = current.get(b.path, files[b.path])
        new, err = _replace_once(base, b.search, b.replace)
        if err:
            res.errors.append(f"Block {i} ({b.path}): {err}")
        else:
            current[b.path] = new

    if res.errors:
        return res

    for path, new in current.items():
        if new == files[path]:
            res.errors.append(f"{path}: the edits leave the file unchanged.")
            continue
        try:
            ast.parse(new)
        except SyntaxError as e:
            res.errors.append(f"{path}: the edited file has a syntax error at line {e.lineno}: {e.msg}.")
            continue
        res.new_files[path] = new
    return res


# --------------------------------------------------------------------------
# diff
# --------------------------------------------------------------------------

def make_diff(path: str, old: str, new: str, context: int = 3) -> str:
    """生成可以被 `git apply` 接受的 diff。"""
    a = old.splitlines(keepends=True)
    b = new.splitlines(keepends=True)
    body = list(difflib.unified_diff(a, b, f"a/{path}", f"b/{path}", n=context))
    if not body:
        return ""
    out = [f"diff --git a/{path} b/{path}\n"]
    for line in body:
        if line.endswith("\n"):
            out.append(line)
        else:
            # 文件最后一行没有换行
            out.append(line + "\n\\ No newline at end of file\n")
    return "".join(out)


def make_patch(old_files: dict[str, str], new_files: dict[str, str]) -> str:
    return "".join(make_diff(p, old_files[p], new_files[p]) for p in sorted(new_files))
