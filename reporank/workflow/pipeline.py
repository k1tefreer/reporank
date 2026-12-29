"""修复流水线（Workflow 架构）。

固定的多阶段流程，参考 Agentless：

  ① 检索        由调用方完成（rrf-best），传入候选文件排序
  ② 文件定位    LLM 从前 top_n 个候选里选出最多 max_files 个要改的文件
  ③ 函数定位    LLM 看这些文件的大纲，选出要读、要改的函数和类
  ④ 生成修复    LLM 输出 SEARCH/REPLACE 修改块
  ⑤ 验证        能否精确应用、改完能否通过 ast 解析；失败则把错误反馈给 LLM 重试
  ⑥ 输出        由代码生成 git diff

每个 LLM 阶段都有降级方案：输出解析不了、或者选了候选以外的东西，就退回
检索排名（文件定位）或词项重叠排名（函数定位），并在阶段日志里记一笔 fallback。
流水线不会因为某一步的模型输出不合格而整条失败。

这一版的「验证」只有静态检查。跑仓库测试需要装好依赖的执行环境，放到 W12。

流水线不依赖检索器和仓库快照：调用方传入候选文件排序和一个读文件的函数。
这样它可以用假 LLM 和内存里的文件做单元测试。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from ..llm.client import LLMClient
from . import prompts
from .context import (
    MODULE,
    Symbol,
    excerpt,
    lexical_rank,
    outline,
    render_outline,
    symbol_span,
    top_level_names,
)
from .edits import apply_edits, make_patch, parse_edit_blocks


@dataclass
class WorkflowConfig:
    top_n: int = 10                # 给 LLM 看的候选文件数
    max_files: int = 3
    max_locations: int = 5
    max_attempts: int = 3          # 生成修复的最多尝试次数（含第一次）
    context_lines: int = 15        # 摘录时每个位置前后多给的行数
    max_code_lines: int = 600      # 修复阶段给 LLM 看的代码总行数上限
    max_issue_chars: int = 6000
    names_per_file: int = 15       # 文件定位时，每个候选列出的顶层名字数
    select_files: bool = True      # False：跳过 LLM 文件定位，直接用检索前 max_files 个（消融）


@dataclass
class StageLog:
    name: str
    ok: bool
    fallback: bool = False
    detail: str = ""


@dataclass
class WorkflowResult:
    instance_id: str
    retrieved: list[str] = field(default_factory=list)
    selected_files: list[str] = field(default_factory=list)
    locations: list[dict] = field(default_factory=list)   # {"file", "symbol", "start", "end"}
    patch: str = ""
    attempts: int = 0
    errors: list[str] = field(default_factory=list)       # 最后一次尝试的错误
    stages: list[StageLog] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def extract_json(text: str) -> dict | None:
    """从模型输出里取出 JSON 对象。容忍代码块包裹和前后的说明文字。"""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for candidate in (text, (m.group(0) if (m := re.search(r"\{.*\}", text, re.S)) else "")):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except (ValueError, TypeError):
            continue
    return None


def _usage_delta(before: dict, after: dict) -> dict:
    return {k: round(after[k] - before[k], 3) if isinstance(after[k], float) else after[k] - before[k]
            for k in after}


class RepairWorkflow:
    def __init__(self, llm: LLMClient, config: WorkflowConfig | None = None) -> None:
        self.llm = llm
        self.cfg = config or WorkflowConfig()

    # ------------------------------------------------------------------ ②

    def _select_files(self, repo, issue, candidates, texts, res):
        cfg = self.cfg
        if not cfg.select_files:
            res.stages.append(StageLog("select_files", True, detail="跳过 LLM，使用检索排名"))
            return candidates[: cfg.max_files]

        rows = [(p, top_level_names(outline(p, texts[p]), cfg.names_per_file)) for p in candidates]
        msgs = prompts.select_files(repo, issue, rows, cfg.max_files, cfg.max_issue_chars)
        reply = extract_json(self.llm.chat(msgs, stage="select_files", max_tokens=512).text)

        files = (reply or {}).get("files")
        chosen: list[str] = []
        for f in files if isinstance(files, list) else []:
            if isinstance(f, str) and f in candidates and f not in chosen:
                chosen.append(f)
        chosen = chosen[: cfg.max_files]
        if chosen:
            res.stages.append(StageLog("select_files", True, detail=", ".join(chosen)))
            return chosen
        res.stages.append(StageLog("select_files", False, fallback=True,
                                   detail="输出无效或为空，退回检索排名"))
        return candidates[: cfg.max_files]

    # ------------------------------------------------------------------ ③

    def _locate(self, issue, files, texts, res) -> list[tuple[str, Symbol]]:
        cfg = self.cfg
        outlines = {f: outline(f, texts[f]) for f in files}
        msgs = prompts.locate(issue, [render_outline(f, outlines[f]) for f in files],
                              cfg.max_locations, cfg.max_issue_chars)
        reply = extract_json(self.llm.chat(msgs, stage="locate", max_tokens=512).text)

        by_name = {f: {s.qualname: s for s in outlines[f]} for f in files}
        chosen: list[tuple[str, Symbol]] = []
        items = (reply or {}).get("locations", [])
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict):
                continue
            f, name = it.get("file"), it.get("symbol")
            sym = by_name.get(f, {}).get(name) if isinstance(f, str) and isinstance(name, str) else None
            if sym and (f, sym) not in chosen:
                chosen.append((f, sym))
        chosen = chosen[: cfg.max_locations]
        if chosen:
            res.stages.append(StageLog("locate", True,
                                       detail=", ".join(f"{f}:{s.qualname}" for f, s in chosen)))
            return chosen

        # 退路：按词项重叠选，每个文件至少保留一个位置
        ranked = []
        for f in files:
            r = lexical_rank(issue, f, outlines[f], texts[f])
            # 文件里只有模块级代码时，退到它本身
            ranked.append([(f, s) for _, s in r] or [(f, outlines[f][0])])
        chosen = []
        while len(chosen) < cfg.max_locations and any(ranked):
            for lst in ranked:
                if lst and len(chosen) < cfg.max_locations:
                    chosen.append(lst.pop(0))
        res.stages.append(StageLog("locate", False, fallback=True,
                                   detail="输出无效或为空，退回词项重叠排名"))
        return chosen

    # ------------------------------------------------------------------ ④⑤

    def _repair(self, issue, locs, texts, res) -> None:
        cfg = self.cfg
        spans: dict[str, list[tuple[int, int]]] = {}
        for f, s in locs:
            spans.setdefault(f, []).append(symbol_span(s))
        per_file = max(cfg.max_code_lines // max(len(spans), 1), 50)
        code = {f: excerpt(texts[f], spans[f], cfg.context_lines, per_file) for f in spans}
        originals = {f: texts[f] for f in spans}

        msgs = prompts.repair(issue, code, cfg.max_issue_chars)
        errors: list[str] = []
        for attempt in range(1, cfg.max_attempts + 1):
            res.attempts = attempt
            reply = self.llm.chat(msgs, stage="repair" if attempt == 1 else "repair_retry").text
            blocks, parse_errors = parse_edit_blocks(reply)
            applied = apply_edits(blocks, originals)
            errors = parse_errors + applied.errors
            if not errors and applied.ok:
                res.patch = make_patch(originals, applied.new_files)
                res.errors = []
                res.stages.append(StageLog("repair", True, detail=f"第 {attempt} 次成功"))
                return
            msgs = msgs + [{"role": "assistant", "content": reply}, prompts.retry_feedback(errors)]

        res.errors = errors
        res.stages.append(StageLog("repair", False, detail=f"{cfg.max_attempts} 次均失败"))

    # ------------------------------------------------------------------

    def run(
        self,
        *,
        instance_id: str,
        repo: str,
        issue: str,
        retrieved: list[str],
        read_file: Callable[[str], str | None],
    ) -> WorkflowResult:
        t0 = time.time()
        before = dict(self.llm.usage)
        res = WorkflowResult(instance_id=instance_id, retrieved=list(retrieved[: self.cfg.top_n]))

        texts: dict[str, str] = {}
        candidates: list[str] = []
        for p in retrieved:
            if len(candidates) >= self.cfg.top_n:
                break
            if not p.endswith(".py"):
                continue
            t = read_file(p)
            if t is not None:
                texts[p] = t
                candidates.append(p)

        if not candidates:
            res.stages.append(StageLog("select_files", False, detail="没有可读的候选文件"))
        else:
            res.selected_files = self._select_files(repo, issue, candidates, texts, res)
            locs = self._locate(issue, res.selected_files, texts, res)
            res.locations = [{"file": f, "symbol": s.qualname, "start": symbol_span(s)[0],
                              "end": symbol_span(s)[1]} for f, s in locs]
            self._repair(issue, locs, texts, res)

        res.usage = _usage_delta(before, self.llm.usage)
        res.seconds = round(time.time() - t0, 2)
        return res
