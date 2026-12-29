"""运行修复流水线（W8）。

用法：
  # 1. 不调用 LLM，先验证整条链路能跑通（没有 key 也能跑）
  python scripts/run_workflow.py --data data/swebench_lite.jsonl --limit 3 --llm dry-run

  # 2. 真实运行。key 放在仓库根目录的 .env（已在 .gitignore 里）：
  #      REPORANK_LLM_API_KEY=sk-...
  python scripts/run_workflow.py --data data/swebench_lite.jsonl --limit 5 \\
      --provider deepseek --model <控制台里的模型名>

输出（results/<run-name>/）：
  predictions.jsonl  SWE-bench 官方评测工具的输入格式（W12 用）
  per_instance.jsonl 每条实例的定位与补丁指标、各阶段日志、token 用量
  traces.jsonl       每次 LLM 调用的完整输入输出，用于排查
  summary.json       汇总
  config.json        运行配置（不含 API key）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reporank.data import repo as repo_mod
from reporank.data.swebench import load_jsonl
from reporank.eval.patch_metrics import score_patch, spans_hit
from reporank.llm.client import PROVIDERS, LLMClient, LLMConfigError, ScriptedLLM
from reporank.workflow.pipeline import RepairWorkflow, WorkflowConfig


def build_retriever(emb_model: str):
    """W5 的最终检索配置 rrf-best。嵌入模型全程共享一个实例。"""
    from reporank.index.embedder import Embedder
    from reporank.retrieval.fusion import HybridRetriever

    emb = Embedder(emb_model)
    return lambda: HybridRetriever(method="rrf", rrf_k=10, dense_weight=2.0, embedder=emb)


def make_reader(root: Path):
    root = root.resolve()

    def read(path: str) -> str | None:
        p = (root / path).resolve()
        if root not in p.parents or not p.is_file():
            return None
        try:
            return p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return None

    return read


def rate(rows: list[dict], key: str) -> float:
    return mean(1.0 if r.get(key) else 0.0 for r in rows) if rows else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--offset", type=int, default=0, help="跳过前 N 条（用于留出集）")
    ap.add_argument("--llm", choices=["api", "dry-run"], default="api")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), help="服务商；也可用环境变量 REPORANK_LLM_BASE_URL")
    ap.add_argument("--model", help="模型名；也可用环境变量 REPORANK_LLM_MODEL")
    ap.add_argument("--emb-model", default="bge-small")
    ap.add_argument("--chunking", default="ast", choices=["file", "window", "ast"])
    ap.add_argument("--local-corpus", help="用本地目录当仓库（跳过 git），用于 fixture 冒烟测试")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--max-files", type=int, default=3)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--no-select-files", action="store_true", help="消融：跳过 LLM 文件定位")
    ap.add_argument("--no-cache", action="store_true", help="不使用 LLM 响应缓存")
    ap.add_argument("--out", default="results")
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()

    if args.llm == "dry-run":
        llm = ScriptedLLM(default="")
    else:
        try:
            llm = LLMClient.from_env(provider=args.provider, model=args.model, use_cache=not args.no_cache)
        except LLMConfigError as e:
            sys.exit(f"LLM 配置错误：{e}")

    cfg = WorkflowConfig(top_n=args.top_n, max_files=args.max_files, max_attempts=args.max_attempts,
                         select_files=not args.no_select_files)
    wf = RepairWorkflow(llm, cfg)
    make_retriever = build_retriever(args.emb_model)

    instances = load_jsonl(args.data)[args.offset : args.offset + args.limit]
    run_name = args.run_name or f"wf_{args.llm}_{datetime.now():%m%d_%H%M}"
    out = Path(args.out) / run_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"running workflow [{llm.model} via {getattr(llm, 'api', '-')}] on {len(instances)} instances -> {out}")

    rows: list[dict] = []
    t_start = time.time()
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f_pred, \
         open(out / "per_instance.jsonl", "w", encoding="utf-8") as f_row, \
         open(out / "traces.jsonl", "w", encoding="utf-8") as f_trace:
        for k, ins in enumerate(instances, 1):
            llm.set_trace(lambda d, iid=ins.instance_id: f_trace.write(
                json.dumps({"instance_id": iid, **d}, ensure_ascii=False) + "\n"))
            gold = set(ins.gold_files)
            row: dict = {"instance_id": ins.instance_id, "gold_files": sorted(gold)}
            try:
                root = Path(args.local_corpus) if args.local_corpus else \
                    repo_mod.export_snapshot(ins.repo, ins.base_commit)
                docs = repo_mod.build_corpus(root, chunking=args.chunking)
                retriever = make_retriever()
                retriever.index(docs)
                retrieved = retriever.search_files(ins.query, top_k=args.top_n)

                res = wf.run(instance_id=ins.instance_id, repo=ins.repo, issue=ins.problem_statement,
                             retrieved=retrieved, read_file=make_reader(root))
                s = score_patch(res.patch, ins.patch)
                spans: dict[str, list[tuple[int, int]]] = {}
                for loc in res.locations:
                    spans.setdefault(loc["file"], []).append((loc["start"], loc["end"]))
                row.update({
                    "retrieval_top1_hit": bool(retrieved) and retrieved[0] in gold,
                    "retrieval_hit": bool(gold & set(retrieved)),
                    "select_top1_hit": bool(res.selected_files) and res.selected_files[0] in gold,
                    "select_hit": bool(gold & set(res.selected_files)),
                    "location_hit": spans_hit(spans, ins.patch),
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
            f_pred.write(json.dumps({
                "instance_id": ins.instance_id,
                "model_name_or_path": f"reporank-{run_name}",
                "model_patch": row.get("patch", ""),
            }, ensure_ascii=False) + "\n")
            f_row.flush(); f_pred.flush(); f_trace.flush()

            u = row.get("usage", {})
            flag = "ERROR " + row["error"][:60] if "error" in row else (
                f"patch={'Y' if row['has_patch'] else '-'} file={'Y' if row['file_hit'] else '-'} "
                f"line={'Y' if row['line_hit'] else '-'} attempts={row['attempts']} "
                f"tokens={u.get('prompt_tokens', 0)}+{u.get('completion_tokens', 0)}")
            print(f"  [{k}/{len(instances)}] {ins.instance_id:32} {flag}")

    ok = [r for r in rows if "error" not in r]
    fallbacks: dict[str, int] = {}
    for r in ok:
        for st in r["stages"]:
            if st["fallback"]:
                fallbacks[st["name"]] = fallbacks.get(st["name"], 0) + 1
    summary = {
        "instances": len(rows), "errors": len(rows) - len(ok),
        "retrieval_top1_hit": rate(ok, "retrieval_top1_hit"),
        "retrieval_hit@top_n": rate(ok, "retrieval_hit"),
        "select_top1_hit": rate(ok, "select_top1_hit"),
        "select_hit": rate(ok, "select_hit"),
        "location_hit": rate(ok, "location_hit"),
        "has_patch": rate(rows, "has_patch"),
        "file_hit": rate(ok, "file_hit"),
        "file_exact": rate(ok, "file_exact"),
        "line_hit": rate(ok, "line_hit"),
        "mean_attempts": mean(r["attempts"] for r in ok) if ok else 0.0,
        "fallbacks": fallbacks,
        "llm_calls": llm.usage["calls"], "llm_cached_calls": llm.usage["cached_calls"],
        "prompt_tokens": llm.usage["prompt_tokens"], "completion_tokens": llm.usage["completion_tokens"],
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
          f"LLM 选中的第 1 个文件 {summary['select_top1_hit']:.2f}   "
          f"LLM 选中的文件里有 gold {summary['select_hit']:.2f}   "
          f"函数定位覆盖 gold 改动 {summary['location_hit']:.2f}")
    print(f"  补丁   产出合法补丁 {summary['has_patch']:.2f}   改对文件 {summary['file_hit']:.2f}   "
          f"文件完全一致 {summary['file_exact']:.2f}   改对位置 {summary['line_hit']:.2f}   "
          f"平均尝试 {summary['mean_attempts']:.2f}")
    print(f"  降级   {fallbacks or '无'}")
    print(f"  用量   调用 {summary['llm_calls']} 次（缓存命中 {summary['llm_cached_calls']}）   "
          f"token {summary['prompt_tokens']} 输入 + {summary['completion_tokens']} 输出")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
