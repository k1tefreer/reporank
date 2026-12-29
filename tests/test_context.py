"""W10：观察遮蔽与 token 统计。"""

from __future__ import annotations

import json

import pytest

import reporank.llm.client as L
from reporank.agent.context import MaskConfig, mask_observations
from reporank.agent.loop import AgentConfig, ReActAgent
from reporank.llm.client import LLMClient, ScriptedLLM
from test_agent import EDIT, make_env


def hist(*tools):
    """tools: (name, args, content) 依次组成一段历史。"""
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    for k, (name, args, content) in enumerate(tools):
        msgs.append({"role": "assistant", "content": f"t{k}",
                     "tool_calls": [{"id": f"c{k}", "name": name, "arguments": json.dumps(args)}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{k}", "content": content})
    return msgs


BIG = "x" * 2000


class TestMask:
    def test_keeps_last_k_and_masks_older_long_outputs(self):
        msgs = hist(*[("view_file", {"path": f"f{i}.py"}, BIG) for i in range(5)])
        out, n = mask_observations(msgs, MaskConfig(keep_last=3, min_chars=600))
        tool = [m["content"] for m in out if m["role"] == "tool"]
        assert n == 2 and tool[2:] == [BIG] * 3
        assert tool[0].startswith("[Output of view_file(path='f0.py') omitted") and "2000 characters" in tool[0]

    def test_short_outputs_and_edits_are_never_masked(self):
        msgs = hist(("find_definition", {"name": "RST"}, "pkg/rst.py:4-14  RST"),
                    ("edit_file", {"edits": BIG}, "Edit applied." + BIG),
                    *[("view_file", {"path": "a.py"}, BIG)] * 3)
        out, n = mask_observations(msgs, MaskConfig(keep_last=1, min_chars=600))
        tool = [m["content"] for m in out if m["role"] == "tool"]
        assert tool[0] == "pkg/rst.py:4-14  RST" and tool[1].startswith("Edit applied.")
        assert n == 2

    def test_does_not_modify_input_and_keeps_assistant_turns(self):
        msgs = hist(*[("grep", {"pattern": "p"}, BIG)] * 4)
        before = json.dumps(msgs)
        out, _ = mask_observations(msgs, MaskConfig(keep_last=1))
        assert json.dumps(msgs) == before
        assert [m for m in out if m["role"] == "assistant"] == [m for m in msgs if m["role"] == "assistant"]

    def test_placeholder_hides_edit_payload(self):
        msgs = hist(("view_file", {"path": "a.py", "start_line": 10, "end_line": 90}, BIG),
                    ("grep", {"pattern": "q"}, "short"))
        out, _ = mask_observations(msgs, MaskConfig(keep_last=1))
        assert "start_line=10" in out[3]["content"] and "end_line=90" in out[3]["content"]

    def test_keep_last_zero_masks_everything_long(self):
        msgs = hist(("view_file", {"path": "a.py"}, BIG))
        assert mask_observations(msgs, MaskConfig(keep_last=0))[1] == 1


def run(context, turns, keep_last=1):
    llm = ScriptedLLM(tool_turns=turns)
    tr: list = []
    res = ReActAgent(llm, AgentConfig(max_steps=10, context=context, mask=MaskConfig(keep_last, 100))).run(
        instance_id="x", repo="o/r", issue="i", candidates=[], env=make_env(), transcript=tr)
    return res, llm, tr


TURNS = [
    {"calls": [("view_file", {"path": "pkg/rst.py"})]},
    {"calls": [("view_file", {"path": "pkg/long.py", "start_line": 1, "end_line": 100})]},
    {"calls": [("view_file", {"path": "pkg/rst.py"})]},
    {"calls": [("edit_file", {"edits": EDIT})]},
    {"calls": [("finish", {"summary": "s"})]},
]


class TestLoopWithMask:
    def test_mask_changes_what_is_sent_but_not_the_transcript(self):
        res, llm, tr = run("mask", TURNS)
        last_sent = llm.calls[-1][1]
        sent_tools = [m["content"] for m in last_sent if m["role"] == "tool"]
        assert sent_tools[0].startswith("[Output of view_file")      # 第一次查看被遮蔽
        full_tools = [m["content"] for m in tr if m["role"] == "tool"]
        assert full_tools[0].startswith("pkg/rst.py\n")              # 落盘的对话是完整的
        assert res.masked >= 2 and res.stop_reason == "finish" and res.patch

    def test_full_mode_sends_the_history_unchanged(self):
        res, llm, tr = run("full", TURNS)
        assert llm.calls[-1][1] == tr[: len(llm.calls[-1][1])]
        assert res.masked == 0

    def test_mask_sends_fewer_chars(self):
        a, _, _ = run("full", TURNS)
        b, _, _ = run("mask", TURNS)
        assert b.sent_chars < a.sent_chars

    def test_repeat_views_counted(self):
        res, _, _ = run("full", TURNS)
        assert res.repeat_views == 1                                   # pkg/rst.py 看了两次


@pytest.fixture
def llm_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LLM_CACHE", tmp_path / "llm")


class TestTokenAccounting:
    def test_total_counts_local_cache_hits(self, llm_cache):
        t = lambda *a: ("", [], 100, 5, 40)
        mk = lambda: LLMClient("m", transport=lambda *a: ("", 0, 0), tool_transport=t)
        a = mk(); a.chat_tools([{"role": "user", "content": "q"}], [])
        b = mk(); b.chat_tools([{"role": "user", "content": "q"}], [])
        assert a.usage["prompt_tokens"] == 100 and a.usage["provider_cached_tokens"] == 40
        assert b.usage["prompt_tokens"] == 0 and b.usage["cached_calls"] == 1
        assert b.usage["total_prompt_tokens"] == 100 and b.usage["total_completion_tokens"] == 5

    def test_four_tuple_transport_still_works(self, llm_cache):
        c = LLMClient("m", transport=lambda *a: ("", 0, 0), tool_transport=lambda *a: ("", [], 7, 1))
        c.chat_tools([{"role": "user", "content": "q"}], [])
        assert c.usage["total_prompt_tokens"] == 7 and c.usage["provider_cached_tokens"] == 0

    def test_stream_reports_provider_cache(self):
        from types import SimpleNamespace as NS
        u = NS(input_tokens=900, output_tokens=10, input_tokens_details=NS(cached_tokens=640))
        done = NS(type="response.completed", response=NS(usage=u, output_text="", output=[]))
        assert L.collect_tool_stream([done])[4] == 640
