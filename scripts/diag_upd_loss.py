"""g52 서버 기록에서 갱신 직전 loss(upd_loss)가 에피소드 안에서 줄어드는지 (청크 위치 구간별 평균)."""
import json, sys, glob, collections
import numpy as np
root = sys.argv[1]
bins = [(1, 9), (10, 24), (25, 44)]
for env in ("vscam", "gpcam", "gpnoise", "gpclean"):
    for cond in sys.argv[2:]:
        acc = collections.defaultdict(list)
        for f in glob.glob(f"{root}/{env}/{cond}/server_slot*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                if "upd_loss" not in r or r.get("skipped") == "nonfinite":
                    continue
                for a, b in bins:
                    if a <= r["k"] <= b:
                        acc[(a, b)].append(r["upd_loss"])
        print(env, cond, "  ".join(f"k{a}-{b}: {np.mean(acc[(a,b)]):.4f} (n={len(acc[(a,b)])})" for a, b in bins if acc[(a, b)]))
