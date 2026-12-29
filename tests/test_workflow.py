"""W8：修改块、补丁指标、LLM 客户端、修复流水线。"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from reporank.workflow.edits import (
    EditBlock,
    apply_edits,
    make_diff,
    make_patch,
    parse_edit_blocks,
)

SRC = "def f(x):\n    if x > 1:\n        return 1\n    return 0\n"


def block(search, replace, path="a.py"):
    return f"### {path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


# ---------------------------------------------------------------- 解析

class TestParse:
    def test_single_block(self):
        bs, errs = parse_edit_blocks(block("    if x > 1:\n", "    if x >= 1:\n"))
        assert errs == [] and bs == [EditBlock("a.py", "    if x > 1:\n", "    if x >= 1:\n")]

    def test_multiple_blocks_and_files(self):
        text = block("a\n", "b\n", "x.py") + "some prose\n" + block("c\n", "d\n", "y.py")
        bs, _ = parse_edit_blocks(text)
        assert [b.path for b in bs] == ["x.py", "y.py"]

    def test_ignores_code_fences_and_prose(self):
        text = "Here is the fix:\n```python\n" + block("a\n", "b\n") + "```\nDone."
        bs, errs = parse_edit_blocks(text)
        assert len(bs) == 1 and errs == []

    def test_unclosed_block_reported(self):
        _, errs = parse_edit_blocks("### a.py\n<<<<<<< SEARCH\nx\n=======\ny\n")
        assert errs and "not closed" in errs[0]

    def test_block_without_path_reported(self):
        _, errs = parse_edit_blocks("<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n")
        assert errs


# ---------------------------------------------------------------- 应用

class TestApply:
    def files(self):
        return {"a.py": SRC}

    def test_exact_match(self):
        r = apply_edits([EditBlock("a.py", "    if x > 1:\n", "    if x >= 1:\n")], self.files())
        assert r.ok and "x >= 1" in r.new_files["a.py"]

    def test_trailing_whitespace_tolerated(self):
        r = apply_edits([EditBlock("a.py", "    if x > 1:   \n", "    if x >= 1:\n")], self.files())
        assert r.ok

    def test_not_found_gives_hint(self):
        r = apply_edits([EditBlock("a.py", "  if x > 1:\n", "  if x >= 1:\n")], self.files())
        assert not r.ok and "not found" in r.errors[0] and "closest line" in r.errors[0]

    def test_match_must_start_at_line_boundary(self):
        # `x = 1` 不能匹配到 `max = 1` 的后半段
        r = apply_edits([EditBlock("a.py", "x = 1\n", "x = 2\n")], {"a.py": "max = 1\nx = 1\n"})
        assert r.ok and r.new_files["a.py"] == "max = 1\nx = 2\n"

    def test_ambiguous_match(self):
        files = {"a.py": "x = 1\nx = 1\n"}
        r = apply_edits([EditBlock("a.py", "x = 1\n", "x = 2\n")], files)
        assert not r.ok and "2 places" in r.errors[0]

    def test_disallowed_file(self):
        r = apply_edits([EditBlock("b.py", "x\n", "y\n")], self.files())
        assert not r.ok and "not one of the files" in r.errors[0]

    def test_syntax_error_rejected(self):
        r = apply_edits([EditBlock("a.py", "    if x > 1:\n", "    if x > 1\n")], self.files())
        assert not r.ok and "syntax error" in r.errors[0]

    def test_noop_rejected(self):
        r = apply_edits([EditBlock("a.py", "    return 0\n", "    return 0\n")], self.files())
        assert not r.ok and "unchanged" in r.errors[0]

    def test_no_blocks(self):
        assert "No SEARCH/REPLACE" in apply_edits([], self.files()).errors[0]

    def test_sequential_blocks_same_file(self):
        bs = [EditBlock("a.py", "        return 1\n", "        return 2\n"),
              EditBlock("a.py", "    return 0\n", "    return -1\n")]
        r = apply_edits(bs, self.files())
        assert r.ok and "return 2" in r.new_files["a.py"] and "return -1" in r.new_files["a.py"]

    def test_file_without_final_newline(self):
        files = {"a.py": "x = 1\ny = 2"}
        r = apply_edits([EditBlock("a.py", "y = 2\n", "y = 3\n")], files)
        assert r.ok and r.new_files["a.py"] == "x = 1\ny = 3"


# ---------------------------------------------------------------- diff 与 git apply

def git_apply_check(tmp_path, files: dict[str, str], patch: str) -> subprocess.CompletedProcess:
    for p, c in files.items():
        f = tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(c)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "fix.patch").write_text(patch)
    return subprocess.run(["git", "apply", "--check", "fix.patch"], cwd=tmp_path,
                          capture_output=True, text=True)


class TestDiff:
    def test_git_apply_accepts_patch(self, tmp_path):
        new = SRC.replace("x > 1", "x >= 1")
        patch = make_patch({"pkg/a.py": SRC}, {"pkg/a.py": new})
        assert patch.startswith("diff --git a/pkg/a.py b/pkg/a.py\n")
        r = git_apply_check(tmp_path, {"pkg/a.py": SRC}, patch)
        assert r.returncode == 0, r.stderr

    def test_git_apply_no_final_newline(self, tmp_path):
        old, new = "x = 1\ny = 2", "x = 1\ny = 3"
        patch = make_diff("a.py", old, new)
        assert "\\ No newline at end of file" in patch
        r = git_apply_check(tmp_path, {"a.py": old}, patch)
        assert r.returncode == 0, r.stderr

    def test_identical_files_give_empty_diff(self):
        assert make_diff("a.py", SRC, SRC) == ""


# ---------------------------------------------------------------- 补丁指标

from reporank.eval.patch_metrics import score_patch, spans_hit, touched_lines

GOLD = """diff --git a/pkg/a.py b/pkg/a.py
index 1111111..2222222 100644
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -10,7 +10,7 @@ class A:
     def f(self):
         x = 1
         y = 2
-        return x > y
+        return x >= y
 
     def g(self):
         pass
"""


class TestPatchMetrics:
    def test_touched_lines_modification(self):
        assert touched_lines(GOLD) == {"pkg/a.py": {13}}

    def test_touched_lines_pure_insertion(self):
        patch = make_diff("a.py", "a\nb\nc\n", "a\nb\nNEW\nc\n")
        assert touched_lines(patch) == {"a.py": {2, 3}}

    def test_make_diff_roundtrip(self):
        old = "".join(f"line{i}\n" for i in range(1, 21))
        new = old.replace("line13\n", "LINE13\n")
        assert touched_lines(make_diff("a.py", old, new)) == {"a.py": {13}}

    def test_score_hit(self):
        pred = make_diff("pkg/a.py", "".join(f"l{i}\n" for i in range(1, 30)),
                         "".join(f"l{i}\n" if i != 14 else "X\n" for i in range(1, 30)))
        s = score_patch(pred, GOLD)
        assert s.has_patch and s.file_hit and s.file_exact and s.line_hit

    def test_score_wrong_location(self):
        pred = make_diff("pkg/a.py", "".join(f"l{i}\n" for i in range(1, 60)),
                         "".join(f"l{i}\n" if i != 50 else "X\n" for i in range(1, 60)))
        s = score_patch(pred, GOLD)
        assert s.file_hit and not s.line_hit

    def test_score_wrong_file(self):
        s = score_patch(make_diff("b.py", "x\n", "y\n"), GOLD)
        assert s.has_patch and not s.file_hit and not s.line_hit

    def test_empty_prediction(self):
        s = score_patch("", GOLD)
        assert not s.has_patch and s.gold_files == ["pkg/a.py"]

    def test_spans_hit(self):
        assert spans_hit({"pkg/a.py": [(5, 12)]}, GOLD)          # 12 + window 3 覆盖 13
        assert not spans_hit({"pkg/a.py": [(20, 30)]}, GOLD)
        assert not spans_hit({"other.py": [(1, 100)]}, GOLD)


# ---------------------------------------------------------------- LLM 客户端

import reporank.llm.client as L
from reporank.llm.client import (
    LLMClient,
    LLMConfigError,
    ScriptedLLM,
    TransientLLMError,
    load_dotenv,
)

MSG = [{"role": "user", "content": "hi"}]


@pytest.fixture
def llm_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LLM_CACHE", tmp_path / "llm")


def counting_transport(text="ok", fail_first=0, exc=TransientLLMError):
    state = {"n": 0}

    def t(model, messages, temperature, max_tokens):
        state["n"] += 1
        if state["n"] <= fail_first:
            raise exc("boom")
        return text, 10, 3

    return t, state


class TestLLMClient:
    def test_cache_avoids_second_call(self, llm_cache):
        t, st = counting_transport()
        c = LLMClient("m", transport=t)
        assert c.chat(MSG).text == "ok" and st["n"] == 1
        r = LLMClient("m", transport=t).chat(MSG)          # 新实例，只能命中磁盘缓存
        assert r.cached and st["n"] == 1

    def test_cache_key_depends_on_messages(self, llm_cache):
        t, st = counting_transport()
        c = LLMClient("m", transport=t)
        c.chat(MSG); c.chat([{"role": "user", "content": "other"}])
        assert st["n"] == 2

    def test_retries_transient_errors(self, llm_cache):
        t, st = counting_transport(fail_first=2)
        sleeps = []
        c = LLMClient("m", transport=t, sleep=sleeps.append)
        assert c.chat(MSG).text == "ok"
        assert st["n"] == 3 and sleeps == [2.0, 4.0] and c.usage["retries"] == 2

    def test_gives_up_after_max_retries(self, llm_cache):
        t, _ = counting_transport(fail_first=99)
        with pytest.raises(TransientLLMError):
            LLMClient("m", transport=t, max_retries=2, sleep=lambda s: None).chat(MSG)

    def test_non_transient_error_not_retried(self, llm_cache):
        t, st = counting_transport(fail_first=1, exc=LLMConfigError)
        with pytest.raises(LLMConfigError):
            LLMClient("m", transport=t, sleep=lambda s: None).chat(MSG)
        assert st["n"] == 1

    def test_usage_counts_billed_and_cached_separately(self, llm_cache):
        t, _ = counting_transport()
        c = LLMClient("m", transport=t)
        c.chat(MSG); c.chat(MSG)
        assert c.usage["calls"] == 1 and c.usage["cached_calls"] == 1
        assert c.usage["prompt_tokens"] == 10 and c.usage["completion_tokens"] == 3

    def test_trace_receives_each_call(self, llm_cache):
        t, _ = counting_transport()
        c = LLMClient("m", transport=t)
        seen = []
        c.set_trace(seen.append)
        c.chat(MSG, stage="repair")
        assert seen[0]["stage"] == "repair" and seen[0]["response"] == "ok"

    def test_missing_key_is_config_error(self):
        with pytest.raises(LLMConfigError):
            LLMClient("m", base_url="http://x")

    def test_repr_hides_key(self):
        c = LLMClient("m", base_url="http://x", api_key="sk-secret")
        assert "sk-secret" not in repr(c)

    def test_from_env_requires_model(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv(L.ENV_MODEL, raising=False)
        with pytest.raises(LLMConfigError):
            LLMClient.from_env(provider="deepseek")

    def test_unknown_provider(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv(L.ENV_BASE_URL, raising=False)
        with pytest.raises(LLMConfigError):
            LLMClient.from_env(provider="nope", model="m")

    def test_dotenv_does_not_override(self, monkeypatch, tmp_path):
        (tmp_path / ".env").write_text("A_TEST_KEY=from_file\nB_TEST_KEY='quoted'\n# comment\n")
        monkeypatch.setenv("A_TEST_KEY", "from_env")
        monkeypatch.delenv("B_TEST_KEY", raising=False)
        load_dotenv(tmp_path / ".env")
        import os
        assert os.environ["A_TEST_KEY"] == "from_env" and os.environ["B_TEST_KEY"] == "quoted"

    def test_scripted_llm(self):
        s = ScriptedLLM(["one", "two"], default="dflt")
        assert [s.chat(MSG).text for _ in range(3)] == ["one", "two", "dflt"]


# ---------------------------------------------------------------- 代码上下文

from reporank.workflow.context import MODULE, Symbol, excerpt, outline, render_outline, symbol_span

TOKEN_PY = '''import time


class TokenValidator:
    def __init__(self, ttl):
        self.ttl = ttl

    def is_expired(self, issued_at):
        return time.time() - issued_at > self.ttl
'''


class TestContext:
    def test_outline_lists_methods_with_lines(self):
        syms = {s.qualname: s for s in outline("t.py", TOKEN_PY)}
        assert syms["TokenValidator.is_expired"] == Symbol("TokenValidator.is_expired", 8, 9)
        assert MODULE in syms

    def test_render_outline_indents_methods(self):
        text = render_outline("t.py", outline("t.py", TOKEN_PY))
        assert text.startswith("### t.py") and "L8-9    TokenValidator.is_expired" in text

    def test_module_span_is_file_head(self):
        assert symbol_span(Symbol(MODULE, 1, 5000)) == (1, 80)

    def test_excerpt_merges_and_marks_gaps(self):
        text = "".join(f"l{i}\n" for i in range(1, 101))
        out = excerpt(text, [(40, 41), (44, 45), (90, 90)], context=2)
        assert out.splitlines()[0] == "..." and "l38" in out and "l47" in out
        assert out.count("...") == 3 and "l60" not in out

    def test_excerpt_truncates(self):
        text = "".join(f"l{i}\n" for i in range(1, 101))
        assert "(truncated)" in excerpt(text, [(1, 100)], context=0, max_lines=10)


# ---------------------------------------------------------------- 流水线

from reporank.workflow.pipeline import RepairWorkflow, WorkflowConfig, extract_json

REPO_FILES = {
    "pkg/other.py": "def helper():\n    return 1\n",
    "pkg/token.py": TOKEN_PY,
    "tests/test_token.py": "def test_x():\n    assert True\n",
}
RETRIEVED = ["pkg/other.py", "README.md", "pkg/token.py", "tests/test_token.py"]
ISSUE = "Tokens stay valid one second too long: is_expired uses > instead of >= against ttl."

SELECT_OK = '{"files": ["pkg/token.py"], "reason": "is_expired lives here"}'
LOCATE_OK = '```json\n{"locations": [{"file": "pkg/token.py", "symbol": "TokenValidator.is_expired"}]}\n```'
REPAIR_OK = """### pkg/token.py
<<<<<<< SEARCH
        return time.time() - issued_at > self.ttl
=======
        return time.time() - issued_at >= self.ttl
>>>>>>> REPLACE
"""
REPAIR_BAD = REPAIR_OK.replace("        return time.time()", "    return time.time()", 1)
GOLD_FIX = make_diff("pkg/token.py", TOKEN_PY, TOKEN_PY.replace("> self.ttl", ">= self.ttl"))


def run_wf(responses, **cfg):
    llm = ScriptedLLM(responses)
    wf = RepairWorkflow(llm, WorkflowConfig(**cfg))
    res = wf.run(instance_id="t-1", repo="acme/pkg", issue=ISSUE, retrieved=RETRIEVED,
                 read_file=REPO_FILES.get)
    return res, llm


class TestPipeline:
    def test_happy_path(self):
        res, llm = run_wf([SELECT_OK, LOCATE_OK, REPAIR_OK])
        assert res.patch and res.attempts == 1 and res.errors == []
        assert [s for s, _ in llm.calls] == ["select_files", "locate", "repair"]
        assert res.selected_files == ["pkg/token.py"]
        assert res.locations[0]["symbol"] == "TokenValidator.is_expired"
        s = score_patch(res.patch, GOLD_FIX)
        assert s.file_exact and s.line_hit
        assert res.usage["calls"] == 3

    def test_patch_applies_with_git(self, tmp_path):
        res, _ = run_wf([SELECT_OK, LOCATE_OK, REPAIR_OK])
        r = git_apply_check(tmp_path, {"pkg/token.py": TOKEN_PY}, res.patch)
        assert r.returncode == 0, r.stderr

    def test_retry_feeds_back_errors(self):
        res, llm = run_wf([SELECT_OK, LOCATE_OK, REPAIR_BAD, REPAIR_OK])
        assert res.patch and res.attempts == 2
        assert [s for s, _ in llm.calls][-2:] == ["repair", "repair_retry"]
        retry_msgs = llm.calls[-1][1]
        assert retry_msgs[-2]["role"] == "assistant" and "not found" in retry_msgs[-1]["content"]

    def test_all_attempts_fail(self):
        res, _ = run_wf([SELECT_OK, LOCATE_OK, REPAIR_BAD, REPAIR_BAD, REPAIR_BAD])
        assert res.patch == "" and res.attempts == 3 and res.errors
        assert res.stages[-1].name == "repair" and not res.stages[-1].ok

    def test_fallbacks_when_outputs_are_invalid(self):
        bad_locate = '{"locations": [{"file": "pkg/token.py", "symbol": "NoSuchThing"}]}'
        res, _ = run_wf(["not json at all", bad_locate, REPAIR_OK])
        st = {s.name: s for s in res.stages}
        assert st["select_files"].fallback and st["locate"].fallback
        # 退回检索排名：跳过非 .py 的 README，保留前 3 个
        assert res.selected_files == ["pkg/other.py", "pkg/token.py", "tests/test_token.py"]
        assert any(l["symbol"] == "TokenValidator.is_expired" for l in res.locations)
        assert res.patch

    def test_non_candidate_file_is_ignored(self):
        res, _ = run_wf(['{"files": ["somewhere/else.py"]}', LOCATE_OK, REPAIR_OK])
        assert res.stages[0].fallback

    def test_skip_file_selection_ablation(self):
        res, llm = run_wf([LOCATE_OK, REPAIR_OK], select_files=False, max_files=2)
        assert [s for s, _ in llm.calls] == ["locate", "repair"]
        assert res.selected_files == ["pkg/other.py", "pkg/token.py"]

    def test_no_readable_candidates(self):
        llm = ScriptedLLM()
        res = RepairWorkflow(llm).run(instance_id="x", repo="r", issue="i",
                                      retrieved=["README.md"], read_file=REPO_FILES.get)
        assert res.patch == "" and llm.calls == []


class TestExtractJson:
    def test_plain(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_with_prose(self):
        assert extract_json('Sure:\n```json\n{"a": [1, 2]}\n```\nhope this helps') == {"a": [1, 2]}

    def test_garbage(self):
        assert extract_json("no json here") is None

    def test_non_object(self):
        assert extract_json("[1, 2]") is None
