"""运行 ReAct Agent（W9）。

用法：
  # 1. 不调用 LLM，验证整条链路（假 LLM 第一步就放弃）
  python scripts/run_agent.py --data data/swebench_lite.jsonl --limit 2 --llm dry-run

  # 2. 真实运行（.env 配置同 run_workflow.py）
  python scripts/run_agent.py --data data/swebench_lite.jsonl --limit 5 --run-name agent_try5

  # 3. 和 W8 对比
  python scripts/agent_report.py results/agent_try5 --workflow results/wf_sol_dev50_top20

  # 4. W10：观察遮蔽，和完整历史对比
  python scripts/run_agent.py --data data/swebench_lite.jsonl --limit 50 --context mask --run-name agent_mask
  python scripts/context_report.py results/agent_mask --baseline results/agent_full

起点和 W8 最终配置一致：issue + rrf-best 前 20 个候选（附每个文件定义的顶层名字）。
区别只在于 agent 可以调用工具，自己决定看什么、改什么、要不要放弃。

输出（results/<run-name>/）：
  predictions.jsonl   SWE-bench 官方评测格式
  per_instance.jsonl  每条实例的指标、结束方式、工具调用日志、token 用量
  transcripts.jsonl   每条实例的完整对话
  traces.jsonl        每次 LLM 调用的摘要
  summary.json / config.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_workflow import build_retriever, make_reader  # noqa: E402

from reporank.agent.context import MaskConfig  # noqa: E402
from reporank.agent.loop import AgentConfig, ReActAgent  # noqa: E402
from reporank.agent.tools import RepoEnv  # noqa: E402
from reporank.data import repo as repo_mod  # noqa: E402
from reporank.data.swebench import load_jsonl  # noqa: E402
from reporank.eval.patch_metrics import score_patch  # noqa: E402
from reporank.llm.client import PROVIDERS, LLMClient, LLMConfigError, ScriptedLLM  # noqa: E402


def rate(rows: list[dict], key: str) -> float:
    return mean(1.0 if r.get(key) else 0.0 for r in rows) if rows else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--llm", choices=["api", "dry-run"], default="api")
    ap.add_argument("--provider", choices=sorted(PROVIDERS))
    ap.add_argument("--model")
    ap.add_argument("--emb-model", default="bge-small")
    ap.add_argument("--chunking", default="ast", choices=["file", "window", "ast"])
    ap.add_argument("--local-corpus", help="用本地目录当仓库（跳过 git），用于冒烟测试")
    ap.add_argument("--top-n", type=int, default=20, help="起始候选数（W8 最终配置为 20）")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--context", choices=["full", "mask"], default="full",
                    help="full：每步发完整历史（W9）；mask：遮蔽较早的长工具输出（W10）")
    ap.add_argument("--keep-last", type=int, default=3, help="mask 模式下原样保留的最近工具输出条数")
    ap.add_argument("--mask-min-chars", type=int, default=600, help="短于此长度的工具输出不遮蔽")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    if args.llm == "dry-run":
        llm = ScriptedLLM(default_tool_turn={"text": "", "calls": [("give_up", {"reason": "dry run"})]})
    else:
        try:
            llm = LLMClient.from_env(provider=args.provider, model=args.model, use_cache=not args.no_cache)
        except LLMConfigError as e:
            sys.exit(f"LLM 配置错误：{e}")

    agent = ReActAgent(llm, AgentConfig(max_steps=args.max_steps, context=args.context,
                                        mask=MaskConfig(args.keep_last, args.mask_min_chars)))
    make_retriever = build_retriever(args.emb_model)

    instances = load_jsonl(args.data)[args.offset : args.offset + args.limit]
    run_name = args.run_name or f"agent_{args.llm}_{datetime.now():%m%d_%H%M}"
    out = Path(args.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"running agent [{llm.model} via {getattr(llm, 'api', '-')}, context={args.context}] "
          f"on {len(instances)} instances -> {out}")

    rows: list[dict] = []
    t_start = time.time()
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f_pred, \
         open(out / "per_instance.jsonl", "w", encoding="utf-8") as f_row, \
         open(out / "transcripts.jsonl", "w", encoding="utf-8") as f_tr, \
         open(out / "traces.jsonl", "w", encoding="utf-8") as f_trace:
        for k, ins in enumerate(instances, 1):
            llm.set_trace(lambda d, iid=ins.instance_id: f_trace.write(
                json.dumps({"instance_id": iid, **d}, ensure_ascii=False) + "\n"))
            gold = set(ins.gold_files)
            row: dict = {"instance_id": ins.instance_id, "gold_files": sorted(gold)}
            transcript: list = []
            try:
                root = Path(args.local_corpus) if args.local_corpus else \
                    repo_mod.export_snapshot(ins.repo, ins.base_commit)
                docs = repo_mod.build_corpus(root, chunking=args.chunking)
                retriever = make_retriever()
                retriever.index(docs)
                retrieved = retriever.search_files(ins.query, top_k=args.top_n)
                env = RepoEnv.from_docs(docs, make_reader(root),
                                        lambda q, n, r=retriever: r.search_files(q, top_k=n))
                candidates = [f"{i}. {env._describe(p)}" for i, p in enumerate(retrieved, 1)]

                res = agent.run(instance_id=ins.instance_id, repo=ins.repo, issue=ins.problem_statement,
                                candidates=candidates, env=env, transcript=transcript)
                s = score_patch(res.patch, ins.patch)
                row.update({
                    "retrieval_top1_hit": bool(retrieved) and retrieved[0] in gold,
                    "retrieval_hit": bool(gold & set(retrieved)),
                    "retrieved": retrieved,
                    "seen_gold": bool(gold & set(res.viewed_files)),
                    "first_view_hit": bool(res.viewed_files) and res.viewed_files[0] in gold,
                    "has_patch": s.has_patch, "file_hit": s.file_hit,
                    "file_exact": s.file_exact, "line_hit": s.line_hit,
                    "pred_files": s.pred_files,
                    **res.to_dict(),
                })
            except LLMConfigError as e:
                sys.exit(f"\nLLM 配置错误（第 {k} 条）：{e}")
            except Exception as e:  # 单条失败不中断整轮
                row.update({"error": f"{type(e).__name__}: {e}", "has_patch": False})

            rows.append(row)
            f_row.write(json.dumps(row, ensure_ascii=False) + "\n")
            f_tr.write(json.dumps({"instance_id": ins.instance_id, "messages": transcript},
                                  ensure_ascii=False) + "\n")
            f_pred.write(json.dumps({"instance_id": ins.instance_id,
                                     "model_name_or_path": f"reporank-{run_name}",
                                     "model_patch": row.get("patch", "")}, ensure_ascii=False) + "\n")
            for f in (f_row, f_tr, f_pred, f_trace):
                f.flush()

            u = row.get("usage", {})
            flag = "ERROR " + row["error"][:60] if "error" in row else (
                f"{row['stop_reason']:<12} patch={'Y' if row['has_patch'] else '-'} "
                f"file={'Y' if row['file_hit'] else '-'} line={'Y' if row['line_hit'] else '-'} "
                f"seen_gold={'Y' if row['seen_gold'] else '-'} steps={row['steps']:>2} "
                f"tokens={u.get('total_prompt_tokens', 0)}+{u.get('total_completion_tokens', 0)}"
                + (f" masked={row['masked']}" if args.context == "mask" else ""))
            print(f"  [{k}/{len(instances)}] {ins.instance_id:32} {flag}")

    ok = [r for r in rows if "error" not in r]
    tools: Counter = Counter()
    for r in ok:
        tools.update(r["tool_counts"])
    wrong = [r for r in ok if r["has_patch"] and not r["file_hit"]]
    summary = {
        "instances": len(rows), "errors": len(rows) - len(ok),
        "retrieval_top1_hit": rate(ok, "retrieval_top1_hit"),
        "retrieval_hit@top_n": rate(ok, "retrieval_hit"),
        "seen_gold": rate(ok, "seen_gold"),
        "has_patch": rate(rows, "has_patch"),
        "file_hit": rate(ok, "file_hit"),
        "file_exact": rate(ok, "file_exact"),
        "line_hit": rate(ok, "line_hit"),
        "wrong_file_patches": len(wrong),
        "gave_up": sum(1 for r in ok if r["gave_up"]),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in ok)),
        "mean_steps": mean(r["steps"] for r in ok) if ok else 0.0,
        "max_steps_used": max((r["steps"] for r in ok), default=0),
        "tool_calls": dict(tools),
        "repeat_views": sum(r["repeat_views"] for r in ok),
        "sent_chars": sum(r["sent_chars"] for r in ok),
        "llm_calls": llm.usage["calls"], "llm_cached_calls": llm.usage["cached_calls"],
        "prompt_tokens": llm.usage["prompt_tokens"], "completion_tokens": llm.usage["completion_tokens"],
        "total_prompt_tokens": llm.usage["total_prompt_tokens"],
        "total_completion_tokens": llm.usage["total_completion_tokens"],
        "provider_cached_tokens": llm.usage["provider_cached_tokens"],
        "seconds": round(time.time() - t_start, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "model_resolved": llm.model, "base_url": getattr(llm, "base_url", None),
         "api": getattr(llm, "api", None), "reasoning": getattr(llm, "reasoning", None)},
        indent=2, ensure_ascii=False))

    n = summary["instances"]
    print()
    print(f"实例 {n}   出错 {summary['errors']}   用时 {summary['seconds']}s")
    print(f"  定位   检索 Top-1 {summary['retrieval_top1_hit']:.2f}   "
          f"检索前 {args.top_n} 名有 gold {summary['retrieval_hit@top_n']:.2f}   "
          f"agent 看过 gold {summary['seen_gold']:.2f}")
    print(f"  补丁   产出补丁 {summary['has_patch']:.2f}   改对文件 {summary['file_hit']:.2f}   "
          f"改对位置 {summary['line_hit']:.2f}   改错文件的补丁 {summary['wrong_file_patches']}   "
          f"放弃 {summary['gave_up']}")
    print(f"  过程   结束方式 {summary['stop_reasons']}   平均步数 {summary['mean_steps']:.1f}   "
          f"最多 {summary['max_steps_used']}")
    print(f"  工具   {summary['tool_calls']}")
    print(f"  用量   调用 {summary['llm_calls']} 次（本地缓存命中 {summary['llm_cached_calls']}）   "
          f"计费 token {summary['prompt_tokens']} 输入 + {summary['completion_tokens']} 输出   "
          f"其中服务商缓存命中 {summary['provider_cached_tokens']}")
    print(f"         全部 token（含本地缓存命中）{summary['total_prompt_tokens']} 输入 + "
          f"{summary['total_completion_tokens']} 输出   重复查看 {summary['repeat_views']} 次")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
