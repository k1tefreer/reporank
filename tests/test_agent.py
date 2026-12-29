"""W9 Agent：工具调用的格式转换、仓库工具、ReAct 循环。全部离线，用假 LLM。"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace as NS

import pytest

import reporank.llm.client as L
from reporank.agent import prompts
from reporank.agent.loop import AgentConfig, ReActAgent
from reporank.agent.tools import MAX_OBS_CHARS, RepoEnv
from reporank.index.chunker import chunk_by_ast
from reporank.llm.client import LLMClient, ScriptedLLM

RST = '''from .fixedwidth import FixedWidth


class RST(FixedWidth):
    """reStructuredText table."""

    _format_name = "rst"

    def __init__(self):
        super().__init__(delimiter_pad=None, bookend=False)

    def write(self, lines):
        lines = super().write(lines)
        return lines
'''

FIXED = "class FixedWidth:\n    def __init__(self, delimiter_pad=None, bookend=True, header_rows=None):\n" \
        "        self.header_rows = header_rows\n"

LONG = "\n".join([f"def f{i}():\n    return {i}\n" for i in range(80)])

FILES = {"pkg/rst.py": RST, "pkg/fixedwidth.py": FIXED, "pkg/long.py": LONG,
         "pkg/checks.py": "def check():\n    return 'models.E028 db_table is used by multiple models'\n"}


def make_env(files=FILES, ranking=None):
    docs = [d for p, t in files.items() for d in chunk_by_ast(p, t)]
    ranking = ranking or list(files)
    return RepoEnv.from_docs(docs, lambda p: files.get(p), lambda q, k: ranking[:k])


@pytest.fixture
def llm_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LLM_CACHE", tmp_path / "llm")


# ---------------------------------------------------------------- 格式转换

HISTORY = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "grep", "arguments": '{"pattern": "x"}'}]},
    {"role": "tool", "tool_call_id": "c1", "content": "no matches"},
    {"role": "assistant", "content": "thinking out loud", "tool_calls": []},
]


class TestConverters:
    def test_chat_format(self):
        m = L.messages_to_chat(HISTORY)
        assert m[2] == {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}]}
        assert m[3] == {"role": "tool", "tool_call_id": "c1", "content": "no matches"}
        assert "tool_calls" not in m[4]

    def test_responses_format(self):
        ins, items = L.messages_to_responses(HISTORY)
        assert ins == "S"
        assert items[0] == {"role": "user", "content": "U"}
        assert items[1] == {"type": "function_call", "call_id": "c1", "name": "grep", "arguments": '{"pattern": "x"}'}
        assert items[2] == {"type": "function_call_output", "call_id": "c1", "output": "no matches"}
        assert items[3] == {"role": "assistant", "content": "thinking out loud"}
        assert all("id" not in it for it in items)      # 不带服务端 item id

    def test_tool_specs(self):
        t = [{"name": "a", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        assert L.tools_to_chat(t)[0]["function"]["name"] == "a"
        assert L.tools_to_responses(t)[0] == {"type": "function", **t[0]}


class TestToolStream:
    def _done(self, calls=(), text="", output=None):
        resp = NS(usage=NS(input_tokens=50, output_tokens=7), output_text=text, output=output or [])
        return NS(type="response.completed", response=resp)

    def test_collects_calls_from_item_done(self):
        evs = [NS(type="response.output_text.delta", delta="ok "),
               NS(type="response.output_item.done", item=NS(type="function_call", call_id="c9", name="grep",
                                                             arguments='{"pattern": "E028"}')),
               NS(type="response.output_item.done", item=NS(type="reasoning")),
               self._done()]
        text, calls, pt, ct, cached = L.collect_tool_stream(evs)
        assert text == "ok " and (pt, ct, cached) == (50, 7, 0)
        assert calls == [{"id": "c9", "name": "grep", "arguments": '{"pattern": "E028"}'}]

    def test_falls_back_to_final_output(self):
        out = [NS(type="function_call", call_id="c1", name="view_file", arguments='{"path": "a.py"}')]
        _, calls, _, _, _ = L.collect_tool_stream([self._done(output=out)])
        assert calls[0]["name"] == "view_file"

    def test_failed_event(self):
        with pytest.raises(L.TransientLLMError):
            L.collect_tool_stream([NS(type="response.failed", response=NS(error="boom"))])


class TestChatToolsClient:
    def _transport(self, state):
        def t(model, messages, tools, max_tokens):
            state["n"] += 1
            return "hi", [{"id": "c1", "name": "grep", "arguments": "{}"}], 30, 4
        return t

    def test_cache_restores_tool_calls(self, llm_cache):
        st = {"n": 0}
        mk = lambda: LLMClient("m", transport=lambda *a: ("", 0, 0), tool_transport=self._transport(st))
        a = mk().chat_tools(HISTORY[:2], [{"name": "grep"}])
        b = mk().chat_tools(HISTORY[:2], [{"name": "grep"}])
        assert st["n"] == 1 and b.cached and b.tool_calls[0].name == "grep" and a.text == b.text

    def test_cache_key_depends_on_tools(self, llm_cache):
        st = {"n": 0}
        c = LLMClient("m", transport=lambda *a: ("", 0, 0), tool_transport=self._transport(st))
        c.chat_tools(HISTORY[:2], [{"name": "a"}]); c.chat_tools(HISTORY[:2], [{"name": "b"}])
        assert st["n"] == 2

    def test_retries_transient(self, llm_cache):
        st = {"n": 0}

        def flaky(*a):
            st["n"] += 1
            if st["n"] < 3:
                raise L.TransientLLMError("x")
            return "", [], 1, 1
        c = LLMClient("m", transport=lambda *a: ("", 0, 0), tool_transport=flaky, sleep=lambda s: None)
        c.chat_tools(HISTORY[:2], [])
        assert st["n"] == 3 and c.usage["retries"] == 2

    def test_without_tool_transport_is_config_error(self):
        with pytest.raises(L.LLMConfigError):
            LLMClient("m", transport=lambda *a: ("", 0, 0)).chat_tools(HISTORY[:2], [])


# ---------------------------------------------------------------- 工具

class TestTools:
    def test_find_definition_short_name(self):
        out = make_env().call("find_definition", {"name": "RST"})
        assert out.startswith("pkg/rst.py:4-")

    def test_find_definition_qualified_and_method(self):
        env = make_env()
        assert "pkg/rst.py:9-10  RST.__init__" in env.call("find_definition", {"name": "RST.__init__"})
        inits = env.call("find_definition", {"name": "__init__"})
        assert "pkg/rst.py" in inits and "pkg/fixedwidth.py" in inits

    def test_find_definition_missing(self):
        assert "grep" in make_env().call("find_definition", {"name": "Nope"})

    def test_grep(self):
        env = make_env()
        assert env.call("grep", {"pattern": "models.E028"}).startswith("pkg/checks.py:2:")
        assert "No matches" in env.call("grep", {"pattern": "models.E028", "path_prefix": "other"})

    def test_view_long_file_gives_outline(self):
        env = make_env()
        out = env.call("view_file", {"path": "pkg/long.py"})
        assert "Outline" in out and "f79" in out and env.viewed == ["pkg/long.py"]

    def test_view_range_has_line_numbers(self):
        out = make_env().call("view_file", {"path": "pkg/rst.py", "start_line": 9, "end_line": 10})
        assert "    9|     def __init__(self):" in out and "(showing lines 9-10" in out

    def test_view_missing(self):
        assert make_env().call("view_file", {"path": "../etc/passwd"}).startswith("File not found")

    def test_edit_requires_view(self):
        env = make_env()
        out = env.call("edit_file", {"edits": EDIT})
        assert "have not viewed" in out and not env.working

    def test_edit_applies_and_accumulates(self):
        env = make_env()
        env.call("view_file", {"path": "pkg/rst.py"})
        out = env.call("edit_file", {"edits": EDIT})
        assert out.startswith("Edit applied") and "+    def __init__(self, header_rows=None):" in out
        env.call("edit_file", {"edits": EDIT2})          # 在第一次修改的基础上继续改
        assert "header_rows=header_rows" in env.working["pkg/rst.py"]
        assert env.patch().startswith("diff --git a/pkg/rst.py b/pkg/rst.py")

    def test_edit_strips_copied_line_numbers(self):
        env = make_env()
        env.call("view_file", {"path": "pkg/rst.py"})
        assert env.call("edit_file", {"edits": EDIT_NUMBERED}).startswith("Edit applied")
        assert "    def __init__(self, header_rows=None):" in env.working["pkg/rst.py"]

    def test_edit_bad_search_changes_nothing(self):
        env = make_env()
        env.call("view_file", {"path": "pkg/rst.py"})
        bad = EDIT.replace("def __init__(self):", "def __init__(this):", 1)
        assert "Edit rejected" in env.call("edit_file", {"edits": bad}) and not env.working

    def test_patch_applies_with_git(self, tmp_path):
        env = make_env()
        env.call("view_file", {"path": "pkg/rst.py"})
        env.call("edit_file", {"edits": EDIT})
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg/rst.py").write_text(RST)
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        (tmp_path / "p.diff").write_text(env.patch())
        r = subprocess.run(["git", "apply", "--check", "p.diff"], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    def test_unknown_tool_and_bad_args(self):
        env = make_env()
        assert env.call("rm_rf", {}).startswith("Unknown tool")
        assert env.call("grep", {"nope": 1}).startswith("Bad arguments")

    def test_output_truncated(self):
        files = {"a.py": "\n".join(f"x{i} = 'needle'" for i in range(5000))}
        env = make_env(files)
        env_out = env.call("view_file", {"path": "a.py", "start_line": 1, "end_line": 200})
        assert len(env_out) <= MAX_OBS_CHARS + 80

    def test_search_code_describes_files(self):
        out = make_env(ranking=["pkg/rst.py"]).call("search_code", {"query": "rst header"})
        assert out == "1. pkg/rst.py  — defines: RST"


EDIT = """### pkg/rst.py
<<<<<<< SEARCH
    def __init__(self):
        super().__init__(delimiter_pad=None, bookend=False)
=======
    def __init__(self, header_rows=None):
        super().__init__(delimiter_pad=None, bookend=False)
>>>>>>> REPLACE
"""

EDIT2 = """### pkg/rst.py
<<<<<<< SEARCH
        super().__init__(delimiter_pad=None, bookend=False)
=======
        super().__init__(delimiter_pad=None, bookend=False, header_rows=header_rows)
>>>>>>> REPLACE
"""

EDIT_NUMBERED = """### pkg/rst.py
<<<<<<< SEARCH
    9|     def __init__(self):
   10|         super().__init__(delimiter_pad=None, bookend=False)
=======
    9|     def __init__(self, header_rows=None):
   10|         super().__init__(delimiter_pad=None, bookend=False)
>>>>>>> REPLACE
"""


# ---------------------------------------------------------------- 循环

def run(turns, max_steps=8, default=None):
    llm = ScriptedLLM(tool_turns=turns, default_tool_turn=default)
    env = make_env()
    tr: list = []
    res = ReActAgent(llm, AgentConfig(max_steps=max_steps)).run(
        instance_id="x", repo="o/r", issue="RST does not accept header_rows", candidates=["1. pkg/fixedwidth.py"],
        env=env, transcript=tr)
    return res, llm, tr


class TestLoop:
    def test_happy_path(self):
        res, llm, tr = run([
            {"calls": [("find_definition", {"name": "RST"})]},
            {"calls": [("view_file", {"path": "pkg/rst.py"})]},
            {"calls": [("edit_file", {"edits": EDIT})]},
            {"text": "done", "calls": [("finish", {"summary": "accept header_rows"})]},
        ])
        assert res.stop_reason == "finish" and res.steps == 4
        assert res.patch.startswith("diff --git a/pkg/rst.py")
        assert res.viewed_files == ["pkg/rst.py"] and res.edited_files == ["pkg/rst.py"]
        assert res.tool_counts == {"find_definition": 1, "view_file": 1, "edit_file": 1, "finish": 1}
        # 每次工具调用都有对应的 tool 消息
        assert sum(1 for m in tr if m["role"] == "tool") == 4
        assert tr[0]["content"] == prompts.SYSTEM

    def test_give_up_discards_edits(self):
        res, _, _ = run([
            {"calls": [("view_file", {"path": "pkg/rst.py"})]},
            {"calls": [("edit_file", {"edits": EDIT})]},
            {"calls": [("give_up", {"reason": "not sure"})]},
        ])
        assert res.stop_reason == "give_up" and res.gave_up and res.patch == ""

    def test_idle_turns_end_the_run(self):
        res, llm, tr = run([], default={"text": "hmm", "calls": []})
        assert res.stop_reason == "no_tool_call" and res.steps == 3
        assert sum(1 for m in tr if m["role"] == "user") == 1 + 2        # 首条 + 两次催促

    def test_max_steps_submits_valid_edits(self):
        res, llm, tr = run([
            {"calls": [("view_file", {"path": "pkg/rst.py"})]},
            {"calls": [("edit_file", {"edits": EDIT})]},
        ], max_steps=4, default={"calls": [("grep", {"pattern": "rst"})]})
        assert res.stop_reason == "max_steps" and res.steps == 4 and res.patch
        assert any(m["role"] == "user" and m["content"] == prompts.LAST_STEP for m in tr)

    def test_invalid_json_is_an_observation(self):
        res, _, tr = run([
            {"calls": [("grep", "{not json")]},
            {"calls": [("give_up", {"reason": "x"})]},
        ])
        assert any(m["role"] == "tool" and m["content"].startswith("Invalid JSON") for m in tr)
        assert res.stop_reason == "give_up"

    def test_calls_after_finish_in_same_turn_are_skipped(self):
        res, _, tr = run([{"calls": [("finish", {"summary": ""}), ("grep", {"pattern": "x"})]}])
        assert res.stop_reason == "finish" and res.tool_counts == {"finish": 1}

    def test_usage_is_per_run(self):
        res, llm, _ = run([{"calls": [("give_up", {"reason": "x"})]}])
        assert res.usage["calls"] == 1

    def test_first_message_lists_candidates_and_budget(self):
        m = prompts.first_message("o/r", "x" * 10, ["1. a.py"], 20, 5)
        assert "1. a.py" in m and "20 steps" in m and "(issue truncated)" in m
