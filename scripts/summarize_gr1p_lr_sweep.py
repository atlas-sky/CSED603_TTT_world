"""GR1-Plus closed-loop 학습률 비교: η = 3e-4 (<범주>_ttt) / 1e-3 / 3e-3 (<범주>_ttt_lr*) 을 같은 frozen 과 짝짓는다.

    python scripts/summarize_gr1p_lr_sweep.py

범주별 성공률 차이 · 짝 부트스트랩 95% 구간 · 한쪽만 성공 수 · McNemar p · 에피소드 끝 ‖ΔW‖/‖W‖, 교란 7 개 합계,
camera · noise 의 강도별 성공 수를 찍는다. 결과는 docs/gr1p_closed_loop_results.md §2.2.
"""
import glob, json, numpy as np, collections as C
from scipy.stats import binomtest
R="results/gr1p_cl"; CATS=["clean","camera","noise","light","robot_init","language","background","layout"]
LRS=[("3e-4","_ttt"),("1e-3","_ttt_lr1e-3"),("3e-3","_ttt_lr3e-3")]
def succ(d): return {str(np.load(f)['variant']):bool(np.load(f)['success'].any()) for f in glob.glob(f"{R}/{d}/*/ep*.npz")}
def drift(d):
    last={}
    for f in glob.glob(f"{R}/{d}/server_slot*.jsonl"):
        for l in open(f):
            j=json.loads(l)
            if 'drift' in j and (j['key'] not in last or j['k']>last[j['key']][0]): last[j['key']]=(j['k'],j['drift'])
    return 100*np.mean([v[1] for v in last.values()])
def level(c):
    m={}
    for f in glob.glob(f"{R}/{c}_ttt/episodes/*.jsonl"):
        for l in open(f):
            j=json.loads(l)
            if "result" not in j: m[j["variant"]]=j["level"]
    return m
rng=np.random.default_rng(0)
pool=C.defaultdict(list)
print("cat | frozen | " + " | ".join(f"lr{n}: ttt diff [CI] f/t p drift" for n,_ in LRS))
for c in CATS:
    F=succ(f"{c}_frozen"); row=[f"{c:10s} F {100*np.mean(list(F.values())):.1f}"]
    for n,suf in LRS:
        T=succ(c+suf); k=sorted(set(F)&set(T)); f=np.array([F[x] for x in k]); t=np.array([T[x] for x in k])
        d=t.astype(float)-f; bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
        fo,to=int((f&~t).sum()),int((t&~f).sum()); p=binomtest(to,fo+to).pvalue if fo+to else 1
        if c!="clean": pool[n]+= list(zip(f,t))
        row.append(f"{n}: {100*t.mean():.1f} {100*d.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}] {fo}/{to} p={p:.3f} dr={drift(c+suf):.2f}%")
    print(" | ".join(row))
for n,_ in LRS:
    x=pool[n]; fo=sum(a and not b for a,b in x); to=sum(b and not a for a,b in x)
    print(f"pooled7 lr{n}: frozen {sum(a for a,b in x)}/{len(x)} ttt {sum(b for a,b in x)} f/t {fo}/{to} p={binomtest(to,fo+to).pvalue:.3f}")
for c in ["camera","noise"]:
    m=level(c); F=succ(f"{c}_frozen")
    for n,suf in LRS:
        T=succ(c+suf); g=C.defaultdict(lambda:[0,0,0])
        for v,lv in m.items(): g[lv][0]+=F[v]; g[lv][1]+=T[v]; g[lv][2]+=1
        print(c, n, " ".join(f"L{lv}:{g[lv][0]}->{g[lv][1]}" for lv in sorted(g)))
