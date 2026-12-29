"""诊断修复阶段为什么失败：逐个检查 LLM 写的 SEARCH 块和真实文件对不上的原因。

用法：
  python scripts/repair_diag.py results/<run> --instance astropy__astropy-14182
  python scripts/repair_diag.py results/<run>                # 所有失败过的修复尝试
  python scripts/repair_diag.py results/<run> --rank         # 另外算 gold 文件在检索里排第几

每个 SEARCH 块归为一类：
  ok            在文件里找到了（这次尝试可能因为别的块失败）
  ellipsis      SEARCH 里有 "..." 行：模型把摘录里的省略号当成了代码
  gap           每一行文件里都有，但不连续：SEARCH 跨过了摘录省略掉的部分
  indent        去掉缩进后能对上：缩进写错了
  invented      有的行文件里根本没有：模型改写或编造了代码
  wrong_file    块指向的文件不在本次给模型看的文件里
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reporank.data import repo as repo_mod  # noqa: E402
from reporank.data.swebench import load_jsonl  # noqa: E402
from reporank.workflow.edits import parse_edit_blocks  # noqa: E402

ELLIPSIS = {"...", "# ...", "    ...", "…"}


def classify(search: str, text: str | None) -> tuple[str, str]:
    """返回 (类别, 说明)。"""
    if text is None:
        return "wrong_file", "文件不存在或没给模型看"
    s_lines = search.splitlines()
    f_lines = text.splitlines()
    if not s_lines:
        return "invented", "SEARCH 为空"
    if any(l.strip() in {"...", "…", "# ..."} for l in s_lines):
        return "ellipsis", "SEARCH 里含有省略号行"

    n = len(s_lines)
    for i in range(len(f_lines) - n + 1):
        if f_lines[i : i + n] == s_lines:
            return "ok", f"第 {i + 1} 行起找到"

    f_set = set(f_lines)
    missing = [l for l in s_lines if l not in f_set and l.strip()]
    if not missing:
        # 每行都在，看看第一处不连续在哪
        pos = [next(j for j, fl in enumerate(f_lines) if fl == sl) for sl in s_lines if sl.strip()]
        jumps = [(a + 1, b + 1) for a, b in zip(pos, pos[1:]) if b != a + 1]
        where = f"文件第 {jumps[0][0]} 行之后跳到第 {jumps[0][1]} 行" if jumps else ""
        return "gap", f"每行都存在但不连续。{where}"

    f_strip = [l.strip() for l in f_lines]
    s_strip = [l.strip() for l in s_lines]
    for i in range(len(f_strip) - n + 1):
        if f_strip[i : i + n] == s_strip:
            return "indent", f"去掉缩进后在第 {i + 1} 行起对上"
    return "invented", f"{len(missing)}/{n} 行文件里没有，例如：{missing[0]!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="results/ 下的某次运行目录")
    ap.add_argument("--instance", help="只看一个实例")
    ap.add_argument("--data", default="data/swebench_lite.jsonl")
    ap.add_argument("--rank", action="store_true", help="重新检索，看 gold 文件排第几（较慢）")
    ap.add_argument("--rank-depth", type=int, default=50)
    ap.add_argument("--emb-model", default="bge-small")
    args = ap.parse_args()

    run = Path(args.run)
    rows = {json.loads(l)["instance_id"]: json.loads(l)
            for l in open(run / "per_instance.jsonl", encoding="utf-8")}
    traces: dict[str, list[dict]] = {}
    for l in open(run / "traces.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["stage"] in ("repair", "repair_retry"):
            traces.setdefault(d["instance_id"], []).append(d)
    instances = {ins.instance_id: ins for ins in load_jsonl(args.data)}

    ids = [args.instance] if args.instance else [i for i, r in rows.items() if r.get("attempts", 0) > 1
                                                 or not r.get("has_patch")]
    if not ids:
        print("没有失败过的修复尝试。")
        return

    total = Counter()
    for iid in ids:
        ins = instances[iid]
        row = rows.get(iid, {})
        root = repo_mod.export_snapshot(ins.repo, ins.base_commit)
        print(f"=== {iid}   gold={ins.gold_files}   选中={row.get('selected_files')}")

        if args.rank:
            from reporank.index.embedder import Embedder
            from reporank.retrieval.fusion import HybridRetriever

            r = HybridRetriever(method="rrf", rrf_k=10, dense_weight=2.0, embedder=Embedder(args.emb_model))
            r.index(repo_mod.build_corpus(root, chunking="ast"))
            files = r.search_files(ins.query, top_k=args.rank_depth)
            for g in ins.gold_files:
                rk = files.index(g) + 1 if g in files else None
                print(f"  检索排名  {g}: {rk if rk else f'>{args.rank_depth}'}")

        for k, t in enumerate(traces.get(iid, []), 1):
            blocks, fmt_errors = parse_edit_blocks(t["response"])
            print(f"  尝试 {k} ({t['stage']})：{len(blocks)} 个块")
            for e in fmt_errors:
                print(f"    [format    ] {e}")
                total["format"] += 1
            if not blocks:
                print("    没解析出 SEARCH/REPLACE 块。回答开头：", t["response"][:200].replace("\n", "\\n"))
                total["no_blocks"] += 1
            for b in blocks:
                p = root / b.path
                text = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else None
                cat, why = classify(b.search, text)
                total[cat] += 1
                print(f"    [{cat:<10}] {b.path}：{why}")
                if cat != "ok":
                    head = "\n".join("      | " + l for l in b.search.splitlines()[:8])
                    print(head)
        print()

    print("汇总：", dict(total))


if __name__ == "__main__":
    main()
