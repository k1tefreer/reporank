"""Agent 的工具和它操作的仓库环境。

工具的设计直接来自 W8 的失败分析：

  search_code      W8 只检索一次；检索漏检占文件层面损失的大头，agent 可以换个查询再搜
  find_definition  issue 常常点名类或函数（astropy-14182 的 RST.__init__），按名字查定义
                   比文本检索准得多。不设最短名字长度：RST 只有 3 个字母
  grep             报错信息、检查编号（django-11630 的 models.E028）这类字符串，
                   词项检索和向量检索都不擅长
  view_file        看大纲或某几行。行号只用来定位，修改时 SEARCH 必须照抄代码本身
  edit_file        SEARCH/REPLACE，复用 W8 的行对齐匹配和 ast 校验。只能改看过的文件：
                   W8 里模型凭记忆编造 SEARCH 的情况，都发生在没看过的文件上
  finish / give_up W8 没有「不改」这个选项，7 个改错文件的补丁都是硬写出来的

所有工具都返回字符串，出错时返回说明而不是抛异常：错误信息本身就是给模型的观察。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..retrieval.base import Document
from ..workflow.context import MODULE, outline, render_outline, top_level_names
from ..workflow.edits import apply_edits, make_diff, make_patch, parse_edit_blocks

MAX_VIEW_LINES = 200        # 一次 view_file 最多给多少行
OUTLINE_THRESHOLD = 150     # 超过这么多行的文件，不给行范围时只给大纲
MAX_GREP_HITS = 30
MAX_DEFS = 20
MAX_OBS_CHARS = 8000        # 单次工具输出的上限，防止一次观察撑爆上下文

# view_file 输出的行号格式。模型偶尔会把行号一起抄进 SEARCH，edit_file 会先剥掉
_LINE_PREFIX = re.compile(r"^\s*\d+\s?\| ?")


TOOLS: list[dict] = [
    {
        "name": "search_code",
        "description": "Search the repository with a natural-language or keyword query. Returns the most "
                       "relevant source files and the top-level names each one defines. Use a different "
                       "query than the issue text when the initial candidates look wrong.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for."},
            "k": {"type": "integer", "description": "Number of files to return (default 10, max 20)."},
        }, "required": ["query"]},
    },
    {
        "name": "find_definition",
        "description": "Find where a class, function or method is defined. Accepts a plain name (`RST`), "
                       "a method name (`__init__` is too common to be useful), or a qualified name "
                       "(`RST.__init__`).",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"},
        }, "required": ["name"]},
    },
    {
        "name": "grep",
        "description": "Search all source files for an exact string, such as an error message, a check id "
                       "or an identifier. Case-sensitive. Returns matching lines as path:line: text.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Literal text to search for."},
            "path_prefix": {"type": "string", "description": "Only search files under this directory."},
        }, "required": ["pattern"]},
    },
    {
        "name": "view_file",
        "description": f"Show a file. Without a line range, long files (over {OUTLINE_THRESHOLD} lines) "
                       "return an outline of classes and functions with their line ranges; then call again "
                       f"with start_line and end_line (at most {MAX_VIEW_LINES} lines). Lines are prefixed "
                       "with line numbers for reference only.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        }, "required": ["path"]},
    },
    {
        "name": "edit_file",
        "description": "Edit files you have viewed, using one or more SEARCH/REPLACE blocks:\n"
                       "### path/to/file.py\n<<<<<<< SEARCH\nexact existing lines\n=======\nnew lines\n"
                       ">>>>>>> REPLACE\n"
                       "SEARCH must be copied exactly from the current file, including indentation, "
                       "WITHOUT the line-number prefix, and must match exactly one place. Edits accumulate.",
        "parameters": {"type": "object", "properties": {
            "edits": {"type": "string"},
        }, "required": ["edits"]},
    },
    {
        "name": "finish",
        "description": "Submit your edits as the fix. Call this once the edits resolve the issue.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "One or two sentences on what you changed and why."},
        }, "required": ["summary"]},
    },
    {
        "name": "give_up",
        "description": "Stop without submitting a fix. Use this if you could not find the code that must "
                       "change. Submitting an edit to unrelated code is worse than submitting nothing.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string"},
        }, "required": ["reason"]},
    },
]

TOOL_NAMES = {t["name"] for t in TOOLS}


@dataclass
class Definition:
    path: str
    qualname: str
    start: int
    end: int


@dataclass
class RepoEnv:
    """一个实例的仓库：只读的原始文件 + agent 的修改副本。"""

    paths: list[str]                                 # 仓库里的源码文件（检索语料里的文件）
    read: Callable[[str], str | None]                # 读原始文件，路径不合法时返回 None
    search: Callable[[str, int], list[str]]          # 检索：查询 -> 文件排序
    definitions: dict[str, list[Definition]] = field(default_factory=dict)

    original: dict[str, str] = field(default_factory=dict)   # 读过的文件的原始内容
    working: dict[str, str] = field(default_factory=dict)    # 改过的文件的当前内容
    viewed: list[str] = field(default_factory=list)          # 看过的文件，按首次查看的顺序
    done: bool = False
    gave_up: bool = False
    summary: str = ""

    # ------------------------------------------------------------------ 构建

    @classmethod
    def from_docs(cls, docs: list[Document], read: Callable[[str], str | None],
                  search: Callable[[str, int], list[str]]) -> "RepoEnv":
        """用检索语料（AST 切分）建定义索引，不需要再解析一遍仓库。"""
        paths = sorted({d.path for d in docs})
        defs: dict[str, list[Definition]] = {}
        for d in docs:
            if not d.meta or d.meta.get("qualname") in (None, MODULE):
                continue
            q = d.meta["qualname"]
            item = Definition(d.path, q, d.meta["start_line"], d.meta["end_line"])
            keys = {q, q.rsplit(".", 1)[-1]}
            for k in keys:
                defs.setdefault(k, []).append(item)
        return cls(paths=paths, read=read, search=search, definitions=defs)

    # ------------------------------------------------------------------ 文件

    def _text(self, path: str) -> str | None:
        """文件当前内容：改过的用修改副本，没改过的读原始文件。"""
        if path in self.working:
            return self.working[path]
        if path not in self.original:
            t = self.read(path)
            if t is None:
                return None
            self.original[path] = t
        return self.original[path]

    def patch(self) -> str:
        return make_patch(self.original, self.working) if self.working else ""

    # ------------------------------------------------------------------ 分发

    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, f"tool_{name}", None)
        if name not in TOOL_NAMES or fn is None:
            return f"Unknown tool '{name}'. Available: {', '.join(sorted(TOOL_NAMES))}."
        try:
            out = fn(**args)
        except TypeError as e:  # 参数名或个数不对
            return f"Bad arguments for {name}: {e}"
        if len(out) > MAX_OBS_CHARS:
            out = out[:MAX_OBS_CHARS] + f"\n... (output truncated at {MAX_OBS_CHARS} characters)"
        return out

    # ------------------------------------------------------------------ 工具

    def _describe(self, path: str) -> str:
        text = self._text(path)
        names = top_level_names(outline(path, text), 10) if text is not None else []
        return f"{path}" + (f"  — defines: {', '.join(names)}" if names else "")

    def tool_search_code(self, query: str, k: int = 10) -> str:
        k = max(1, min(int(k), 20))
        files = self.search(query, k)
        if not files:
            return "No results."
        return "\n".join(f"{i}. {self._describe(p)}" for i, p in enumerate(files, 1))

    def tool_find_definition(self, name: str) -> str:
        name = name.strip()
        hits = self.definitions.get(name, [])
        if not hits and "." in name:  # 带模块前缀的写法，例如 rst.RST
            hits = self.definitions.get(name.rsplit(".", 1)[-1], [])
        if not hits:
            return f"No definition named '{name}' found. Try grep for the name."
        lines = [f"{d.path}:{d.start}-{d.end}  {d.qualname}" for d in hits[:MAX_DEFS]]
        if len(hits) > MAX_DEFS:
            lines.append(f"... {len(hits) - MAX_DEFS} more. Use a qualified name such as Class.method.")
        return "\n".join(lines)

    def tool_grep(self, pattern: str, path_prefix: str = "") -> str:
        if not pattern:
            return "Empty pattern."
        hits: list[str] = []
        total = 0
        for p in self.paths:
            if path_prefix and not p.startswith(path_prefix.rstrip("/") + "/") and p != path_prefix:
                continue
            text = self._text(p)
            if text is None or pattern not in text:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if pattern in line:
                    total += 1
                    if len(hits) < MAX_GREP_HITS:
                        hits.append(f"{p}:{i}: {line.strip()[:200]}")
        if not hits:
            return f"No matches for {pattern!r}."
        more = f"\n... {total - len(hits)} more matches." if total > len(hits) else ""
        return "\n".join(hits) + more

    def tool_view_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        path = path.strip().lstrip("./")
        text = self._text(path)
        if text is None:
            return f"File not found: {path}"
        if path not in self.viewed:
            self.viewed.append(path)
        lines = text.splitlines()
        n = len(lines)
        if start_line is None and end_line is None:
            if n > OUTLINE_THRESHOLD:
                return (f"{path} has {n} lines. Outline:\n{render_outline(path, outline(path, text))}\n\n"
                        "Call view_file again with start_line and end_line to read code.")
            start_line, end_line = 1, n
        lo = max(1, int(start_line or 1))
        hi = min(n, int(end_line or lo + MAX_VIEW_LINES - 1))
        if hi - lo + 1 > MAX_VIEW_LINES:
            hi = lo + MAX_VIEW_LINES - 1
        if lo > n:
            return f"{path} has only {n} lines."
        body = "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(lo, hi + 1))
        tail = f"\n(showing lines {lo}-{hi} of {n})" if (lo > 1 or hi < n) else ""
        return f"{path}\n{body}{tail}"

    def tool_edit_file(self, edits: str) -> str:
        blocks, fmt_errors = parse_edit_blocks(edits)
        if fmt_errors and not blocks:
            return "Could not parse edits: " + "; ".join(fmt_errors)
        for b in blocks:
            # 模型照抄了 view_file 的行号：每一行都带前缀时整体剥掉
            for attr in ("search", "replace"):
                ls = getattr(b, attr).splitlines()
                if ls and all(_LINE_PREFIX.match(l) for l in ls if l.strip()):
                    setattr(b, attr, "\n".join(_LINE_PREFIX.sub("", l, count=1) for l in ls))
        not_viewed = sorted({b.path for b in blocks if b.path not in self.viewed})
        if not_viewed:
            return (f"You have not viewed {', '.join(not_viewed)}. View the code with view_file before "
                    "editing, and copy SEARCH from it.")
        current = {p: self._text(p) for p in {b.path for b in blocks}}
        if any(v is None for v in current.values()):
            return "One of the files does not exist."
        res = apply_edits(blocks, current)
        if res.errors:
            return "Edit rejected, nothing was changed:\n" + "\n".join(res.errors)
        self.working.update(res.new_files)
        diff = "".join(make_diff(p, self.original[p], self.working[p]) for p in sorted(res.new_files))
        return "Edit applied. Cumulative diff of the edited files:\n" + diff

    def tool_finish(self, summary: str = "") -> str:
        self.done = True
        self.summary = summary
        if not self.working:
            return "Finished without any edits."
        return "Submitted."

    def tool_give_up(self, reason: str = "") -> str:
        self.done = True
        self.gave_up = True
        self.summary = reason
        return "Stopped without submitting a fix."
