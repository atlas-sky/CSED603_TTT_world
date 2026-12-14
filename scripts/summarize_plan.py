"""plan_offline 결과: 점수별로 고른 후보의 전문가 대비 행동 MSE, single(=frozen) 대비 상대 변화 (에피소드 단위 SE)."""
import sys, json, glob
import numpy as np, pandas as pd
for run in sys.argv[1:]:
    df = pd.DataFrame([json.loads(l) for f in glob.glob(f"{run}/shard*.jsonl") for l in open(f)])
    ep = df.groupby(["task", "ep"])[["single", "medoid", "vgmatch", "vgpatch", "vgglob", "vgmin", "idcycle", "mean", "oracle"]].sum()
    print(f"\n{run}: {len(ep)} episodes, {len(df)} chunks, single act_mse={df.single.mean():.5f}")
    for c in ["medoid", "vgmatch", "vgpatch", "vgglob", "vgmin", "idcycle", "mean", "oracle"]:
        rel = ep[c].sum() / ep.single.sum() - 1
        boot = [ (lambda s: s[c].sum() / s.single.sum() - 1)(ep.sample(len(ep), replace=True, random_state=i)) for i in range(1000)]
        win = (ep[c] < ep.single).mean()
        print(f"  {c:8s} {100*rel:+6.1f}%  95%CI [{100*np.percentile(boot,2.5):+.1f}, {100*np.percentile(boot,97.5):+.1f}]  better eps {100*win:.0f}%")
