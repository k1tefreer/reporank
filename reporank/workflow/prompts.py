"""三个阶段的提示词。

提示词用英文写：目标模型在代码任务上的英文指令遵循更稳定，SWE-bench 的
issue 也都是英文。每个阶段都要求固定格式的输出（JSON 或 SEARCH/REPLACE），
格式不对时由流水线降级处理，不依赖模型「一定听话」。
"""

from __future__ import annotations

SYSTEM = (
    "You are an expert software engineer. You read GitHub issues and locate and fix "
    "the code that causes them. You follow output formats exactly."
)


def _issue(issue: str, max_chars: int) -> str:
    if len(issue) > max_chars:
        issue = issue[:max_chars] + "\n... (issue truncated)"
    return f"<issue>\n{issue.strip()}\n</issue>"


def select_files(repo: str, issue: str, candidates: list[tuple[str, list[str]]], k: int,
                 max_issue_chars: int) -> list[dict]:
    rows = []
    for i, (path, names) in enumerate(candidates, 1):
        defines = f"  — defines: {', '.join(names)}" if names else ""
        rows.append(f"{i}. {path}{defines}")
    user = f"""Repository: {repo}

{_issue(issue, max_issue_chars)}

Candidate files, ranked by a retrieval system. The file to edit is usually near the top, but not always:
{chr(10).join(rows)}

Which files must be edited to resolve the issue? Choose at most {k}, most likely first.
Only choose from the candidates above. Do not choose test files.

Respond with JSON only:
{{"files": ["path/one.py", "path/two.py"], "reason": "one sentence"}}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def locate(issue: str, outlines: list[str], k: int, max_issue_chars: int) -> list[dict]:
    user = f"""{_issue(issue, max_issue_chars)}

Outlines of the files that may need changes. Each line gives a line range and a class, method or function.
<module> means imports and other module-level code.

{chr(10).join(outlines)}

Which classes, methods or functions must be read or edited to fix the issue? Choose at most {k}.
Use the names exactly as they appear in the outlines.

Respond with JSON only:
{{"locations": [{{"file": "path/one.py", "symbol": "ClassName.method_name"}}]}}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def repair(issue: str, code: dict[str, str], max_issue_chars: int) -> list[dict]:
    parts = [f"### {path}\n```python\n{body}```" for path, body in code.items()]
    user = f"""{_issue(issue, max_issue_chars)}

Relevant code. These are excerpts; "..." marks lines that are not shown.

{chr(10).join(parts)}

Write the smallest change that resolves the issue, as one or more SEARCH/REPLACE blocks in exactly this format:

### path/to/file.py
<<<<<<< SEARCH
exact lines copied from the code above, including indentation
=======
the replacement lines
>>>>>>> REPLACE

Rules:
- SEARCH must match the current code exactly and must occur only once in the file. Include enough surrounding lines to make it unique.
- Do not include "..." or line numbers in SEARCH.
- Edit only the files shown above. Do not edit tests.
- Keep the rest of the code unchanged."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def retry_feedback(errors: list[str]) -> dict:
    lines = "\n".join(f"- {e}" for e in errors)
    return {"role": "user", "content": f"""Your edit could not be applied:
{lines}

Reply again with the complete set of SEARCH/REPLACE blocks for the whole change (all blocks, not only the failing one)."""}
