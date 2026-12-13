"""GR1-Plus 검증 로그(episodes_check_*.jsonl) 감사: 섭동이 의도대로 걸렸는지 숫자로 확인한다.

    python scripts/audit_gr1_plus.py [--root DIR]     # 결과는 <root>/logs/audit.log 에도 남는다
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
CHARSET = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.\n\t[]{}()!?'_:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    from ttt.paths import GR1_PLUS_ROOT
    root = Path(args.root or GR1_PLUS_ROOT)
    variants = {json.loads(l)["id"]: json.loads(l) for l in open(root / "variants.jsonl")}
    recs = {}
    for f in sorted(glob.glob(str(root / "logs" / "episodes_check_*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            recs[r["variant"]] = r
    out = open(root / "logs" / "audit.log", "w")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        out.write(msg + "\n")

    say(f"records {len(recs)} / variants {len(variants)}; missing: {sorted(set(variants) - set(recs))[:5]}")

    # language
    lang = [r["language"] for r in recs.values() if "language" in r]
    say("\n[language]", len(lang), "variants")
    say("  template matched:", sum(x["matched"] for x in lang), "/", len(lang))
    say("  unknown nouns:", Counter(n for x in lang for n in x.get("unknown_nouns", [])) or "none")
    lens = [len("unlocked_waist: " + x["perturbed"]) for x in lang]
    say(f"  length incl. prefix: max {max(lens)} (limit 256)")
    bad = [x["perturbed"] for x in lang if set(x["perturbed"]) - CHARSET]
    say("  outside charset:", len(bad), bad[:3])
    by_lvl = defaultdict(list)
    for r in recs.values():
        if "language" in r:
            o, p = r["language"]["original"], r["language"]["perturbed"]
            by_lvl[r["level"]].append(len(p.split()) / len(o.split()))
    say("  word-count ratio perturbed/original by level:",
        {L: round(float(np.mean(v)), 2) for L, v in sorted(by_lvl.items())})

    # layout
    add = [r for r in recs.values() if "confounders_requested" in r]
    say("\n[layout add]", len(add), "variants")
    per = defaultdict(list)
    for r in add:
        per[r["confounders_requested"]].append(len(r["confounders_placed"]))
    for n, placed in sorted(per.items()):
        say(f"  requested {n}: placed mean {np.mean(placed):.2f}, min {min(placed)}, all placed {sum(p == n for p in placed)}/{len(placed)}")
    disp = [r for r in recs.values() if "layout_offsets_cm" in r]
    say("[layout displace]", len(disp), "variants")
    for L in range(1, 6):
        offs = [np.hypot(*o) for r in disp if r["level"] == L for o in r["layout_offsets_cm"].values()]
        if offs:
            say(f"  L{L}: |offset| mean {np.mean(offs):.2f} cm, p95 {np.percentile(offs, 95):.2f}, max {max(offs):.2f}, groups {len(offs)}")

    # robot_init
    say("\n[robot_init]")
    for L in range(1, 6):
        req, got = [], []
        for vid, r in recs.items():
            if r["category"] != "robot_init" or r["level"] != L:
                continue
            p = variants[vid]["params"]
            a = r["robot_init_delta_applied"]
            for side in ("right", "left"):
                names = [n for n in a if n.startswith(f"robot0_{side[0]}_")]
                req.append(np.linalg.norm(p[f"delta_{side}"]))
                got.append(np.linalg.norm([a[n] for n in names]))
        say(f"  L{L}: requested L2/arm {np.mean(req):.3f} rad, applied after joint-limit clip {np.mean(got):.3f} (min {min(got):.3f})")

    # camera
    say("\n[camera]")
    for st in ("orbit", "fov_scale", "rotate"):
        rs = [r["camera"] for r in recs.values() if r.get("camera", {}).get("subtype") == st]
        if st == "orbit":
            mv = [np.linalg.norm(np.subtract(c["after_pos"], c["before_pos"])) for c in rs]
            pz = Counter(round(c["pivot"][2], 3) for c in rs)
            say(f"  orbit: {len(rs)}; camera moved mean {100*np.mean(mv):.1f} cm (max {100*max(mv):.1f}); pivot z values {dict(pz)}")
        elif st == "fov_scale":
            say(f"  fov_scale: {len(rs)}; fovy {min(c['after_fovy'] for c in rs):.1f}..{max(c['after_fovy'] for c in rs):.1f} deg (base 77)")
        else:
            say(f"  rotate: {len(rs)}")

    # light / background / noise
    say("\n[light]", Counter(r["light"]["subtype"] for r in recs.values() if "light" in r))
    say("[background]", sum("textures" in r for r in recs.values()), "variants with textures applied")
    say("[noise]", Counter((r["noise"]["type"]) for r in recs.values() if "noise" in r))

    # 짝 비교: 같은 장면 시드의 clean 과 물체 구성이 같은가 (layout add 는 물체를 더하므로 제외)
    say("\n[pairing with clean twin: same object set]")
    clean_by_seed = {r["scene_seed"]: r for r in recs.values() if r["category"] == "clean"}
    agree = Counter()
    for r in recs.values():
        if r["category"] == "clean":
            continue
        c = clean_by_seed[r["scene_seed"]]
        objs = [o for o in r["objects"] if not o.startswith("gr1plus_confounder_")]
        agree[(r["category"], objs == c["objects"])] += 1
    for axis in ("camera", "robot_init", "language", "light", "background", "noise", "layout"):
        say(f"  {axis}: {agree[(axis, True)]}/{agree[(axis, True)] + agree[(axis, False)]}")
    out.close()


if __name__ == "__main__":
    main()
