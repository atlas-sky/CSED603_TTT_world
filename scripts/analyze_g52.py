"""§5.2 closed-loop 결과 요약: 조건별 성공률, frozen 대비 짝 차이, guided 서버 기록(선택 묶음 · 건너뜀 · grounding 실패율).

  python scripts/analyze_g52.py results/g52_dev [--base frozen]
결과 폴더 아래 <조건>/<task>/ep*.npz, <조건>/server_slot*.jsonl 구조 (collect_rollouts.sh 의 OUT).
"""

import argparse
import collections
import glob
import json
import os

import numpy as np


def load_success(d):
    out = {}
    for f in glob.glob(f"{d}/*/ep*.npz"):
        if f.endswith(".tmp.npz"):
            continue
        out[(f.split("/")[-2], f.split("/")[-1])] = bool(np.load(f)["success"].any())
    return out


def mcnemar_p(b, c):
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def server_rows(d):
    rows = []
    for f in glob.glob(f"{d}/server_slot*.jsonl"):
        rows += [json.loads(line) for line in open(f)]
    return [r for r in rows if r.get("k", 0) > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--base", default="frozen")
    a = ap.parse_args()
    conds = sorted(c for c in os.listdir(a.root) if os.path.isdir(f"{a.root}/{c}"))
    succ = {c: load_success(f"{a.root}/{c}") for c in conds}
    base = succ.get(a.base, {})
    print(f"{'cond':14s} {'n':>4s} {'succ%':>6s}  vs {a.base}: {'diff':>7s} {'only_c':>6s} {'only_b':>6s} {'p':>6s}")
    for c in conds:
        s = succ[c]
        if not s:
            continue
        line = f"{c:14s} {len(s):4d} {100 * np.mean(list(s.values())):6.1f}"
        k = [x for x in s if x in base]
        if c != a.base and k:
            oc = sum(s[x] and not base[x] for x in k)
            ob = sum(base[x] and not s[x] for x in k)
            diff = 100 * (np.mean([s[x] for x in k]) - np.mean([base[x] for x in k]))
            line += f"  {diff:+7.1f} {oc:6d} {ob:6d} {mcnemar_p(oc, ob):6.3f}"
        print(line)
    for c in conds:
        rr = server_rows(f"{a.root}/{c}")
        if not rr or not any("chosen" in r or "skipped" in r for r in rr):
            continue
        print(f"\n[{c}] queries={len(rr)}  sec/q={np.mean([r['sec'] for r in rr]):.2f}")
        print("  chosen :", dict(collections.Counter(str(r.get("chosen")) for r in rr)))
        print("  skipped:", dict(collections.Counter(str(r.get("skipped")) for r in rr)))
        per = collections.defaultdict(list)
        phr = {}
        for r in rr:
            t = r["key"].split(":")[0]
            if "phrases" in r:
                per[t].append(r.get("skipped") in ("no_region", "few_eval_tokens"))
                phr[t] = r["phrases"]
        if per:
            print("  grounding fail rate by task (no_region / few_eval_tokens):")
            for t, v in sorted(per.items(), key=lambda x: -np.mean(x[1])):
                print(f"    {t[:48]:48s} {100 * np.mean(v):5.1f}%  {phr.get(t)}")


if __name__ == "__main__":
    main()
