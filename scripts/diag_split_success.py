"""replay 결과를 rollout 성공/실패 에피소드로 나눠 frozen 대비 id_loss 상대 변화."""
import sys, json, glob
import pandas as pd
df = pd.DataFrame([json.loads(l) for f in glob.glob(f"{sys.argv[1]}/shard*.jsonl") for l in open(f)])
base = df[df.cfg == "frozen"].set_index(["task", "ep", "k"])
for m in ("id_loss", "pol_loss"):
    for cfg, g in df[df.cfg != "frozen"].groupby("cfg"):
        g = g.set_index(["task", "ep", "k"])
        b = base.loc[g.index]
        out = []
        for s in (True, False):
            sel = (g.success == s).values
            out.append(f"success={s}: {100*(g[m][sel].sum()/b[m][sel].sum()-1):+.1f}% (eps {g[sel].reset_index().groupby(['task','ep']).ngroups})")
        print(m, cfg, " | ".join(out))
print("frozen id_loss by success:", base.groupby("success").id_loss.mean().to_dict())
