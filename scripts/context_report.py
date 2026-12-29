"""对比 Agent 的两种上下文配置（W10）：观察遮蔽 vs 完整历史。

用法：
  python scripts/context_report.py results/agent_mask --baseline results/agent_full

输入规模用 total_prompt_tokens（含本地缓存命中的调用）。只看计费 token 会有偏差：
遮蔽模式的前几步和完整历史一模一样，会命中先跑那次留下的缓存，看起来更省。
baseline 必须是用 W10 代码跑的（有 total_* 字段）；W9 的旧结果没有这一项，可以用
--context full 从缓存重放一遍，不花钱。

判断规则在跑实验之前定好（见 README W10）：
  输入 token 至少减少 40%，且改对文件的净变化不低于 -2
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PRICE_IN, PRICE_OUT = 2.0, 10.0  # 美元 / 百万 token，gpt-6.2-sol 官方价，不计服务商缓存折扣


def load(run: Path) -> dict[str, dict]:
    rows = [json.loads(l) for l in open(run / "per_instance.jsonl", encoding="utf-8")]
    return {r["instance_id"]: r for r in rows if "error" not in r}


def tokens(r: dict) -> tuple[int, int]:
    u = r.get("usage", {})
    return u.get("total_prompt_tokens", 0), u.get("total_completion_tokens", 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--baseline", required=True)
    args = ap.parse_args()

    M, F = load(Path(args.run)), load(Path(args.baseline))
    ids = [i for i in M if i in F]
    n = len(ids)
    if not n:
        print("两边没有共同的实例。")
        return
    if any("total_prompt_tokens" not in F[i].get("usage", {}) for i in ids):
        print("注意：baseline 是旧代码跑的，没有 total_prompt_tokens。请先用 --context full 重放一遍。\n")

    def cnt(rows, key):
        return sum(1 for r in rows if r.get(key))

    m_rows, f_rows = [M[i] for i in ids], [F[i] for i in ids]
    m_wrong = sum(1 for r in m_rows if r["has_patch"] and not r["file_hit"])
    f_wrong = sum(1 for r in f_rows if r["has_patch"] and not r["file_hit"])

    print(f"共同实例 {n}\n")
    print("                  完整历史    遮蔽")
    for label, a, b in [("改对文件", cnt(f_rows, "file_hit"), cnt(m_rows, "file_hit")),
                        ("改对位置", cnt(f_rows, "line_hit"), cnt(m_rows, "line_hit")),
                        ("产出补丁", cnt(f_rows, "has_patch"), cnt(m_rows, "has_patch")),
                        ("改错文件的补丁", f_wrong, m_wrong),
                        ("放弃", cnt(f_rows, "gave_up"), cnt(m_rows, "gave_up")),
                        ("看过 gold", cnt(f_rows, "seen_gold"), cnt(m_rows, "seen_gold"))]:
        width = sum(2 if ord(ch) > 127 else 1 for ch in label)   # 中文字符占两格
        print(f"  {label}{' ' * (16 - width)}{a:>8}{b:>8}")
    print()

    def flips(key):
        up = [i for i in ids if M[i][key] and not F[i][key]]
        down = [i for i in ids if F[i][key] and not M[i][key]]
        return up, down
    fu, fd = flips("file_hit")
    lu, ld = flips("line_hit")
    print(f"改对文件：救回 {len(fu)}，误伤 {len(fd)}，净 {len(fu) - len(fd):+d}  {fd or ''}")
    print(f"改对位置：救回 {len(lu)}，误伤 {len(ld)}，净 {len(lu) - len(ld):+d}  {ld or ''}")
    print()

    fi = [tokens(F[i])[0] for i in ids]
    mi = [tokens(M[i])[0] for i in ids]
    fo = sum(tokens(F[i])[1] for i in ids)
    mo = sum(tokens(M[i])[1] for i in ids)
    red = 1 - sum(mi) / sum(fi) if sum(fi) else 0.0

    def dist(xs):
        s = sorted(xs)
        top5 = sum(s[-5:]) / sum(s) if sum(s) else 0.0
        return f"中位数 {statistics.median(s):>7.0f}   最多 {s[-1]:>7}   前 5 条占 {top5:.0%}"
    print("输入 token（含本地缓存命中）")
    print(f"  完整历史  合计 {sum(fi):>9}   {dist(fi)}")
    print(f"  遮蔽      合计 {sum(mi):>9}   {dist(mi)}")
    print(f"  减少 {red:.0%}")
    print(f"输出 token  完整历史 {fo}   遮蔽 {mo}")
    cost_f = (sum(fi) * PRICE_IN + fo * PRICE_OUT) / 1e6
    cost_m = (sum(mi) * PRICE_IN + mo * PRICE_OUT) / 1e6
    print(f"按官方价（不计服务商缓存折扣）  完整历史 ${cost_f:.2f}   遮蔽 ${cost_m:.2f}")
    pc = sum(M[i].get("usage", {}).get("provider_cached_tokens", 0) for i in ids)
    print(f"遮蔽这次的服务商缓存命中 {pc} 输入 token（只统计本次真正发出的请求）")
    print()

    sf = [F[i]["steps"] for i in ids]
    sm = [M[i]["steps"] for i in ids]
    print(f"步数     完整历史 平均 {statistics.mean(sf):.1f}   遮蔽 平均 {statistics.mean(sm):.1f}")
    print(f"重复查看 完整历史 {sum(F[i].get('repeat_views', 0) for i in ids)}   "
          f"遮蔽 {sum(M[i].get('repeat_views', 0) for i in ids)}")
    more = [(i, tokens(M[i])[0] - tokens(F[i])[0]) for i in ids if tokens(M[i])[0] > tokens(F[i])[0]]
    if more:
        print(f"遮蔽反而用了更多输入 token 的实例 {len(more)} 条：")
        for i, d in sorted(more, key=lambda x: -x[1])[:5]:
            print(f"  {i:<32} +{d}  步数 {F[i]['steps']} -> {M[i]['steps']}")
    print()

    net = len(fu) - len(fd)
    ok = red >= 0.40 and net >= -2
    print("事先定好的判断规则")
    print(f"  输入 token 减少 >= 40% 且改对文件净变化 >= -2   减少 {red:.0%}，净 {net:+d}  -> "
          f"{'满足' if ok else '不满足'}")


if __name__ == "__main__":
    main()
