"""GR1-Plus 평가 결과를 한 장짜리 HTML 보고서로 만든다 (Artifact 로 게시하는 파일).

    python scripts/build_gr1_plus_report.py --run results/seungjoo/<run_id> --out <report.html>

입력: <run>/summary.json (summarize_gr1_plus.py), <run>/episodes/*.jsonl, <run>/frames/<variant>/*.jpg,
      GR1_PLUS_ROOT 의 variants.jsonl. 프레임은 base64 로 박아 넣는다 (외부 파일 참조 없음).
정성 예시: 축마다 '같은 장면의 clean 은 성공, 섭동은 실패' 인 가장 높은 수준의 변형을 고른다.
"""

from __future__ import annotations

import argparse
import base64
import glob
import html
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

AXES = ("camera", "robot_init", "language", "light", "background", "noise", "layout")
AXIS_LABEL = {"camera": "Camera", "robot_init": "Robot", "language": "Language", "light": "Light",
              "background": "Background", "noise": "Noise", "layout": "Layout"}

AUGMENT = [
    ("Camera", "Head camera orbited around its gaze point on the table, rotated in place, or given a wider field of view",
     "orbit 1–15° → 61–75° (+15° up, p=0.5) · rotate ±2° → ±10° · FOV 85° → 116°",
     "LIBERO-Plus orbit/rotate ranges; distance scale ×1.15–2.0 applied as FOV, since pulling a head camera back puts the robot's head in view"),
    ("Robot", "Both arms start from an offset pose: a random unit direction over each arm's 7 joints times m",
     "m = 0.1 → 0.5 rad", "Same construction and magnitudes as LIBERO-Plus (new_init.py), applied per arm on top of RoboCasa's own reset jitter"),
    ("Language", "Instruction rewritten: polite frame, paraphrase, irrelevant context, functional re-reference of containers, then of the object too",
     "L1 original kept → L5 no original nouns", "LIBERO-Plus rewrite types; templates written for GR1's two instruction forms"),
    ("Light", "Scene light and headlight changed in intensity, direction, colour, or with cast shadows",
     "×0.6/1.6 → ×0.1/3.5 · tilt 15° → 75° · tint 0.15 → 0.75 · shadows at 20° → 60°", "RoboCasa-native lighting (LIBERO-Plus light XMLs not used)"),
    ("Background", "Table top, walls and floor replaced by RoboCasa's AI-generated textures",
     "distance to training textures: lowest → highest quintile", "RoboCasa texture pool, graded by colour/contrast distance"),
    ("Noise", "Policy image corrupted every step: motion, gaussian, zoom, fog or glass blur",
     "severity 1–2 → 9–10 (of 10)", "LIBERO-Plus corruption functions and severity tables, unchanged"),
    ("Layout", "Start positions of task objects shifted, or 1–5 unrelated objects added to the workspace",
     "σ 0.7 → 3.5 cm · +1 → +5 objects", "LIBERO-Plus shift statistics reproduced (mean 0.9 → 4.3 cm)"),
]


# 수준별 섭동 크기 (scripts/make_gr1_plus.py 의 수준표와 같은 값). Background 는 background_textures.json 에서 채운다.
SCALE = [
    ("Camera", [
        ("orbit around gaze point, |azimuth|", ["1–15°", "16–30°", "31–45°", "46–60°", "61–75°"]),
        ("orbit, elevation (p = 0.5)", ["+15°"] * 5),
        ("field of view (77° originally)", ["85–93°", "93–100°", "100–106°", "106–111°", "111–116°"]),
        ("rotate in place, yaw and pitch", ["±2°", "±4°", "±6°", "±8°", "±10°"]),
    ]),
    ("Robot", [
        ("arm joint offset, L2 norm per arm", ["0.1 rad", "0.2 rad", "0.3 rad", "0.4 rad", "0.5 rad"]),
    ]),
    ("Language", [
        ("instruction rewrite", ["polite frame, original kept", "verbs and syntax paraphrased",
                                 "irrelevant context added", "containers described by function",
                                 "object and containers described, paraphrased"]),
    ]),
    ("Light", [
        ("intensity, dim / bright", ["×0.6 / ×1.6", "×0.45 / ×2.0", "×0.3 / ×2.5", "×0.2 / ×3.0", "×0.1 / ×3.5"]),
        ("direction, tilt from vertical", ["15°", "30°", "45°", "60°", "75°"]),
        ("colour, tint strength α", ["0.15", "0.30", "0.45", "0.60", "0.75"]),
        ("shadows on, tilt from vertical", ["20°", "30°", "40°", "50°", "60°"]),
        ("headlight (direction, shadow)", ["×0.88", "×0.76", "×0.64", "×0.52", "×0.40"]),
    ]),
    ("Background", [
        ("table texture distance from training textures", None),
    ]),
    ("Noise", [
        ("severity (of 10)", ["1–2", "3–4", "5–6", "7–8", "9–10"]),
        ("e.g. gaussian blur σ", ["1–2 px", "3–4 px", "5–6 px", "7–8 px", "9–10 px"]),
    ]),
    ("Layout", [
        ("start-position shift, σ per axis", ["0.7 cm", "1.4 cm", "2.1 cm", "2.8 cm", "3.5 cm"]),
        ("added objects", ["1", "2", "3", "4", "5"]),
    ]),
]


FINE_TITLE = {
    "camera_azimuth": ("Orbit azimuth", "°", 0), "camera_elevation": ("Orbit elevation", "°", 0),
    "camera_yaw": ("Yaw in place", "°", 0), "camera_pitch": ("Pitch in place", "°", 0),
    "camera_fov": ("Field of view", "°", 77),
    "noise_motion_blur": ("Motion blur", "", 0), "noise_gaussian_blur": ("Gaussian blur", "", 0),
    "noise_zoom_blur": ("Zoom blur", "", 0), "noise_fog": ("Fog", "", 0), "noise_glass_blur": ("Glass blur", "", 0),
}


def fine_panel(cat: str, sweep: dict, clean_sr: float) -> str:
    """스윕 하나의 작은 선 그래프 (SVG). x = 파라미터 값 (원점 = 섭동 없음), y = 성공률 0–100%."""
    title, unit, x0 = FINE_TITLE[cat]
    cells = [c for c in sweep["cells"] if c["sr"] is not None]
    W, H, l, r, t, b = 300, 190, 34, 12, 14, 30
    xs = [x0] + [c["value"] for c in sweep["cells"]]
    xmin, xmax = min(xs), max(xs)
    X = lambda v: l + (v - xmin) / (xmax - xmin) * (W - l - r)          # noqa: E731
    Y = lambda v: t + (1 - v / 100) * (H - t - b)                       # noqa: E731
    g = []
    for yv in (0, 25, 50, 75, 100):
        g.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" class="grid"/>'
                 f'<text x="{l - 6}" y="{Y(yv) + 4:.1f}" class="tick" text-anchor="end">{yv}</text>')
    # x 눈금: 값 중에서 18px 이상 떨어진 것만
    last = -1e9
    for v in xs:
        if X(v) - last >= 18 or v == xs[-1]:
            if v == xs[-1] and X(v) - last < 18 and g[-1].startswith("<text"):
                g.pop()
            g.append(f'<text x="{X(v):.1f}" y="{H - b + 16}" class="tick" text-anchor="middle">{v:g}</text>')
            last = X(v)
    g.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(clean_sr):.1f}" y2="{Y(clean_sr):.1f}" class="ref"/>')
    pts = [(x0, clean_sr, None)] + [(c["value"], c["sr"], c) for c in cells]
    band_top = " ".join(f"{X(c['value']):.1f},{Y(min(100, c['sr'] + c['se'])):.1f}" for c in cells)
    band_bot = " ".join(f"{X(c['value']):.1f},{Y(max(0, c['sr'] - c['se'])):.1f}" for c in reversed(cells))
    if cells:
        g.append(f'<polygon points="{band_top} {band_bot}" class="band"/>')
    g.append('<polyline points="' + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in pts) + '" class="line"/>')
    for x, y, c in pts:
        if c is None:
            tip = f"No perturbation: {y:.1f}% (n=240)"
            g.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" class="pt0" data-tip="{tip}"/>')
        else:
            pc = "" if c["paired_clean_sr"] is None else f", same scenes unperturbed {c['paired_clean_sr']:.0f}%"
            tip = f"{title} {x:g}{unit}: {y:.1f}% ± {c['se']:.1f} (n={c['n']}){pc}"
            g.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" class="pt" data-tip="{tip}"/>'
                     f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="11" class="hit" data-tip="{tip}"/>')
    xlabel = f"{title}{' (' + unit + ')' if unit else ' severity (of 10)'}"
    return (f'<figure class="panel"><figcaption>{title}</figcaption>'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{xlabel} vs success rate">{"".join(g)}'
            f'<text x="{(l + W - r) / 2}" y="{H - 2}" class="axis" text-anchor="middle">{xlabel}</text></svg></figure>')


def b64(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def frames_of(d: Path) -> list[Path]:
    fs = sorted(glob.glob(str(d / "t*.jpg")))
    last = sorted(glob.glob(str(d / "last_*.jpg")))
    return [Path(f) for f in fs] + [Path(f) for f in last]


def pick_frames(fs: list[Path], k: int = 3) -> list[Path]:
    """처음, 중간, 마지막."""
    if len(fs) <= k:
        return fs
    return [fs[0], fs[len(fs) // 2], fs[-1]]


def fmt(x, d=1):
    return "—" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--fine-run", default=None, help="세분화 스윕 run (fine_summary.json 이 있는 폴더)")
    args = ap.parse_args()
    from ttt.paths import GR1_PLUS_ROOT

    run = Path(args.run)
    rid = args.run_id or run.name
    S = json.loads((run / "summary.json").read_text())
    variants = {json.loads(l)["id"]: json.loads(l) for l in open(GR1_PLUS_ROOT / "variants.jsonl")}
    from ttt.envs.gr1_plus_results import frame_dir, job_variants, load
    loaded = load(run, job_variants(list(variants.values())))      # 완료된 시도만
    res = {v: x["result"] for v, x in loaded.items()}
    recs = {v: x["record"] for v, x in loaded.items()}
    fdir = {v: frame_dir(run, x["job"], x["attempt"], v) for v, x in loaded.items()}
    clean_by_seed = {variants[v]["scene_seed"]: v for v in res if variants[v]["category"] == "clean"}

    # ------------------------------------------------------------ 주 표
    drops = [S["axes"][a]["drop"] or 0 for a in AXES]
    dmax = max([d for d in drops if d is not None] + [1])

    def shade(d):
        if d is None or d <= 0:
            return "0"
        return f"{min(1.0, d / max(dmax, 1)):.2f}"

    head = "".join(f"<th>{AXIS_LABEL[a]}</th>" for a in AXES)
    sr_row = "".join(f'<td><span class="v">{fmt(S["axes"][a]["sr"])}</span>'
                     f'<span class="se">±{fmt(S["axes"][a]["se"])}</span></td>' for a in AXES)

    def drop_cell(a):
        d = S["axes"][a]["drop"]
        if d is None:
            return "<td>—</td>"
        arrow = "↓" if d > 0 else "↑"
        return f'<td class="drop" style="--k:{shade(d)}">{arrow}{abs(d):.1f}</td>'

    drop_row = "".join(drop_cell(a) for a in AXES)

    # ------------------------------------------------------------ 수준별 표
    def heat(v):
        return "" if v is None else f' style="--h:{v / 100:.2f}"'

    lvl_rows = ""
    for a in AXES:
        cells = "".join(f'<td class="heat"{heat(S["axes"][a]["levels"][str(L)]["sr"])}>'
                        f'{fmt(S["axes"][a]["levels"][str(L)]["sr"], 0)}</td>' for L in range(1, 6))
        lvl_rows += f"<tr><th>{AXIS_LABEL[a]}</th>{cells}</tr>"
    c = S["clean"]
    n_lvl = S["axes"]["camera"]["levels"]["1"]["n"]

    sub_rows = ""
    for a in AXES:
        subs = S["axes"][a]["subtypes"]
        if len(subs) > 1:
            parts = " · ".join(f"{k.replace('_', ' ')} {fmt(v['sr'], 0)}" for k, v in subs.items())
            sub_rows += f"<li><b>{AXIS_LABEL[a]}</b> {parts}</li>"

    # ------------------------------------------------------------ 정성 예시
    qual = ""
    for a in AXES:
        cands = []
        for vid, r in res.items():
            v = variants[vid]
            if v["category"] != a or r["success"]:
                continue
            twin = clean_by_seed.get(v["scene_seed"])
            if twin and res[twin]["success"]:
                cands.append((v["level"], vid, twin))
        if not cands:
            continue
        cands.sort(reverse=True)
        L, vid, twin = cands[0]
        v = variants[vid]
        p = v["params"]
        if a == "language" and vid in recs and "language" in recs[vid]:
            detail = (f'<p class="lang"><span>original</span> {html.escape(recs[vid]["language"]["original"])}</p>'
                      f'<p class="lang"><span>given</span> {html.escape(recs[vid]["language"]["perturbed"])}</p>')
        else:
            desc = {k: val for k, val in p.items() if k not in ("delta_right", "delta_left", "offset_seed", "textures",
                                                                 "distance", "region_pos", "region_size", "max_size",
                                                                 "obj_groups", "tint_rgb", "k", "surfaces")}
            detail = f'<p class="params">{html.escape(", ".join(f"{k} {val}" for k, val in desc.items()))}</p>'
        imgs_c = "".join(f'<img src="{b64(f)}" alt="clean, {f.stem}" loading="lazy">' for f in pick_frames(frames_of(fdir[twin])))
        imgs_p = "".join(f'<img src="{b64(f)}" alt="{AXIS_LABEL[a]} L{L}, {f.stem}" loading="lazy">' for f in pick_frames(frames_of(fdir[vid])))
        qual += f"""
<article class="ex">
  <header><h3>{AXIS_LABEL[a]} <span class="lv">L{L}</span></h3>
    <p class="task">{html.escape(v['env_name'])} · scene {v['scene_seed']}</p></header>
  {detail}
  <div class="strip"><span class="tag ok">clean · success</span><div class="imgs">{imgs_c}</div></div>
  <div class="strip"><span class="tag bad">{AXIS_LABEL[a]} L{L} · failure</span><div class="imgs">{imgs_p}</div></div>
  <p class="vid">videos: <code>videos/{html.escape(twin)}__success1.mp4</code>, <code>videos/{html.escape(vid)}__success0.mp4</code></p>
</article>"""

    aug = "".join(f"<tr><th>{n}</th><td>{html.escape(w)}</td>"
                  f"<td>{html.escape(s)}</td></tr>" for n, w, m, s in AUGMENT)

    # ------------------------------------------------------------ 수준별 섭동 크기 표
    edges = json.loads((GR1_PLUS_ROOT / "background_textures.json").read_text())["table"]["quintile_edges"]
    bg = [f"&lt; {edges[0]:.1f}"] + [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(3)] + [f"&gt; {edges[3]:.1f}"]
    scale_rows = ""
    for typ, rows in SCALE:
        for j, (sub, vals) in enumerate(rows):
            if typ == "Background":
                vals = bg
            th = f'<th rowspan="{len(rows)}">{typ}</th>' if j == 0 else ""
            scale_rows += (f"<tr{' class=first' if j == 0 else ''}>{th}<td class='sub'>{sub}</td>"
                           + "".join(f"<td>{v}</td>" for v in vals) + "</tr>")

    # ------------------------------------------------------------ 요약 문장 (숫자에서 만든다)
    c_sr, c_se = S["clean"]["sr"], S["clean"]["se"]
    find = []
    order = sorted(AXES, key=lambda a: -(S["axes"][a]["drop"] or 0))
    for a in order:
        e = S["axes"][a]
        d, se_d = e["drop"], (e["se"] ** 2 + c_se ** 2) ** 0.5     # 짝 상관을 무시한 보수적 표준오차
        lv = [e["levels"][str(L)]["sr"] for L in range(1, 6)]
        subs = e["subtypes"]
        subtxt = ""
        if len(subs) > 1:
            items = sorted(subs.items(), key=lambda kv: kv[1]["sr"])
            subtxt = " Worst subtype " + f"{items[0][0].replace('_', ' ')} {items[0][1]['sr']:.1f}%, " \
                     f"mildest {items[-1][0].replace('_', ' ')} {items[-1][1]['sr']:.1f}%."
        if d > 2 * se_d:
            find.append(f"<li><b>{AXIS_LABEL[a]}</b>: {e['sr']:.1f}% (↓{d:.1f}). L1 {lv[0]:.0f}% → L5 {lv[4]:.0f}%.{subtxt}</li>")
    flat = [a for a in AXES if abs(S["axes"][a]["drop"]) <= 2 * (S["axes"][a]["se"] ** 2 + c_se ** 2) ** 0.5]
    if flat:
        ch = [-S["axes"][a]["drop"] for a in flat]                  # 섭동 SR - 원본 SR
        find.append(f"<li><b>{', '.join(AXIS_LABEL[a] for a in flat)}</b>: overall within two standard errors of the original "
                    f"(success rate changes of {min(ch):+.1f} to {max(ch):+.1f} points), so no measurable effect at these sizes.</li>")
        for a in flat:                                              # 축 전체는 평평해도 특정 수준만 떨어지는 경우
            for L in range(1, 6):
                x = S["axes"][a]["levels"][str(L)]
                if x["sr"] is None:
                    continue
                if c_sr - x["sr"] > 2 * (x["se"] ** 2 + c_se ** 2) ** 0.5:
                    extra = ""
                    subs = {}
                    for vid, r in res.items():
                        v = variants[vid]
                        if v["category"] == a and v["level"] == L:
                            st = v["params"].get("subtype") or v["params"].get("type") or "-"
                            subs.setdefault(st, []).append(r["success"])
                    if len(subs) > 1:
                        extra = "; " + ", ".join(f"{k.replace('_', ' ')} {sum(x)}/{len(x)}" for k, x in sorted(subs.items()))
                    find.append(f"<li><b>{AXIS_LABEL[a]} L{L}</b> is the exception: {x['sr']:.1f}% (↓{c_sr - x['sr']:.1f}, "
                                f"{x['n']} episodes){extra}.</li>")
    findings = "".join(find)

    # ------------------------------------------------------------ 세분화 스윕
    fine_html = ""
    if args.fine_run:
        F = json.loads((Path(args.fine_run) / "fine_summary.json").read_text())
        csr, cse = F["clean"]["sr"], F["clean"]["se"]
        first = []
        for cat, sw in F["sweeps"].items():
            title, unit, _ = FINE_TITLE[cat]
            hit = next((c for c in sw["cells"] if c["sr"] is not None and c["n"] >= 20    # 작은 n 은 SE 가 0 으로 나와 판정 불가
                        and csr - c["sr"] > 2 * (c["se"] ** 2 + cse ** 2) ** 0.5), None)
            val = "none in range" if hit is None else f"{hit['value']:g}{unit}"
            sr = "" if hit is None else f"{hit['sr']:.0f}%"
            first.append(f"<tr><th>{title}</th><td>{val}</td><td>{sr}</td></tr>")
        cam = "".join(fine_panel(c, F["sweeps"][c], csr) for c in F["sweeps"] if c.startswith("camera"))
        noi = "".join(fine_panel(c, F["sweeps"][c], csr) for c in F["sweeps"] if c.startswith("noise"))
        rows = ""
        for cat, sw in F["sweeps"].items():
            title, unit, _ = FINE_TITLE[cat]
            cells = []
            for c in sw["cells"]:
                sr = "—" if c["sr"] is None else f"{c['sr']:.0f}"
                cells.append(f"<td>{c['value']:g}{unit}: {sr}</td>")
            rows += f"<tr><th>{title}</th>" + "".join(cells) + "</tr>"
        partial = "" if F["n_results"] >= F["n_variants"] else \
            f'<p class="partial">Partial results: {F["n_results"]} of {F["n_variants"]} episodes.</p>'
        n_cell = max(c["n"] for sw in F["sweeps"].values() for c in sw["cells"])
        fine_html = f"""
<section id="fine">
  <h2>Finer sweeps: camera and noise</h2>
  <p>The two types that broke LDA, re-run with one parameter changed at a time and finer steps:
     {F['n_variants']:,} more episodes, {n_cell} per point (2 per task). The leftmost point and the dashed line are the
     unperturbed success rate ({csr:.1f}%) on the same scenes; the band is ±1 standard error.</p>
  {partial}
  <h3>Camera</h3>
  <div class="panels">{cam}</div>
  <h3>Noise</h3>
  <div class="panels">{noi}</div>
  <h3>First setting with a significant drop</h3>
  <div class="scroll"><table class="first"><thead><tr><th>Sweep</th><th>Value</th><th>SR</th></tr></thead>
    <tbody>{''.join(first)}</tbody></table></div>
  <p class="note">Significant = drop larger than twice the combined standard error of that point and the unperturbed rate.</p>
  <details><summary>All values as a table</summary><div class="scroll"><table class="finetab"><tbody>{rows}</tbody></table></div></details>
</section>"""

    tot = S["total"]
    done = S["n_results"]
    page = TEMPLATE.format(
        head=head, sr_row=sr_row, findings=findings, scale_rows=scale_rows, fine_html=fine_html, drop_row=drop_row, orig=fmt(c["sr"]), orig_se=fmt(c["se"]),
        total=fmt(tot["sr"]), total_se=fmt(tot["se"]), lvl_rows=lvl_rows, sub_rows=sub_rows, qual=qual, aug=aug,
        n_clean=c["n"], n_axis=S["axes"]["camera"]["n"], n_lvl=n_lvl, done=done, n_total=S["n_variants"], rid=rid,
        status="" if done >= S["n_variants"] else
        f'<p class="partial">Partial results: {done} of {S["n_variants"]} episodes. Numbers will change.</p>')
    Path(args.out).write_text(page)
    print(args.out, len(page) // 1024, "KB")


TEMPLATE = """<title>LDA on GR1-Plus</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=Source+Sans+3:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
/* Layout: one reading column; the headline table and the level grid are the only wide elements, each in its own scroller. */
:root {{
  --bg: #f5f7f7; --surface: #ffffff; --ink: #17212a; --muted: #5b6a72; --rule: #c9d3d6;
  --accent: #0e6b66; --drop: 178, 72, 52; --heat: 14, 107, 102; --ok: #1d7a4a; --bad: #a8402c;
  --display: "Archivo", "Helvetica Neue", Arial, sans-serif;
  --body: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #11171b; --surface: #182126; --ink: #e3eaec; --muted: #94a5ac; --rule: #2e3b42;
  --accent: #5cc3b8; --drop: 226, 120, 98; --heat: 92, 195, 184; --ok: #6cc795; --bad: #ef8a72; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #11171b; --surface: #182126; --ink: #e3eaec; --muted: #94a5ac; --rule: #2e3b42;
  --accent: #5cc3b8; --drop: 226, 120, 98; --heat: 92, 195, 184; --ok: #6cc795; --bad: #ef8a72; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--ink); font: 16px/1.55 var(--body); }}
main {{ max-width: 980px; margin: 0 auto; padding-block: 40px 72px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 44px; }}
h1, h2, h3 {{ font-family: var(--display); text-wrap: balance; margin: 0; letter-spacing: -0.01em; }}
h1 {{ font-size: clamp(30px, 5vw, 44px); font-weight: 800; }}
h2 {{ font-size: 22px; font-weight: 700; }}
h3 {{ font-size: 17px; font-weight: 700; }}
p {{ margin: 0; max-width: 68ch; }}
section {{ display: grid; gap: 14px; min-width: 0; }}
.eyebrow {{ font: 600 12px/1 var(--mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }}
.lede {{ color: var(--muted); font-size: 18px; }}
.partial {{ font: 600 14px var(--mono); color: var(--bad); }}
.scroll {{ overflow-x: auto; min-width: 0; }}
table {{ border-collapse: collapse; font-variant-numeric: tabular-nums; width: 100%; }}
.main th, .main td {{ padding: 8px 10px; text-align: center; white-space: nowrap; }}
.main thead th {{ font: 600 15px var(--body); border-bottom: 1px solid var(--ink); }}
.main {{ border-top: 2px solid var(--ink); border-bottom: 2px solid var(--ink); font-size: 18px; }}
.main tbody th {{ text-align: left; font-weight: 600; }}
.main .v {{ display: block; font-family: var(--display); font-weight: 500; }}
.main .se {{ display: block; font: 12px var(--mono); color: var(--muted); }}
.main td.drop {{ background: rgba(var(--drop), calc(0.12 + 0.55 * var(--k))); font-size: 17px; }}
.main td.orig {{ font-family: var(--display); }}
.note {{ font-size: 14px; color: var(--muted); }}
.lvl th, .lvl td {{ padding: 7px 12px; text-align: center; border-bottom: 1px solid var(--rule); }}
.lvl thead th {{ font: 600 12px var(--mono); letter-spacing: 0.06em; color: var(--muted); }}
.lvl tbody th {{ text-align: left; font-weight: 600; }}
.lvl td.heat {{ background: rgba(var(--heat), calc(0.06 + 0.5 * var(--h))); font-family: var(--mono); }}
ul.find {{ margin: 0; padding-left: 20px; display: grid; gap: 8px; max-width: 72ch; }}
ul.subs {{ margin: 0; padding-left: 18px; display: grid; gap: 4px; font-size: 15px; }}
.aug th, .aug td {{ padding: 10px 12px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--rule); font-size: 15px; }}
.aug thead th {{ font: 600 12px var(--mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); border-bottom: 1px solid var(--ink); }}
.aug td:nth-child(2) {{ min-width: 220px; }}
.aug td:last-child {{ color: var(--muted); min-width: 200px; }}
.mono {{ font-family: var(--mono); font-size: 13px; }}
.panels {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }}
.panel {{ margin: 0; background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 10px 10px 4px; min-width: 0; }}
.panel figcaption {{ font: 600 14px var(--display); margin-bottom: 4px; }}
.panel svg {{ width: 100%; height: auto; display: block; overflow: visible; }}
.panel .grid {{ stroke: var(--rule); stroke-width: 1; }}
.panel .ref {{ stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 4 4; }}
.panel .band {{ fill: var(--accent); fill-opacity: 0.14; stroke: none; }}
.panel .line {{ fill: none; stroke: var(--accent); stroke-width: 2; stroke-linejoin: round; }}
.panel .pt {{ fill: var(--accent); stroke: var(--surface); stroke-width: 2; }}
.panel .pt0 {{ fill: var(--surface); stroke: var(--muted); stroke-width: 2; }}
.panel .hit {{ fill: transparent; cursor: pointer; }}
.panel .tick, .panel .axis {{ font: 10px var(--mono); fill: var(--muted); }}
.panel .axis {{ fill: var(--ink); }}
#tip {{ position: fixed; pointer-events: none; background: var(--ink); color: var(--bg); font: 12px var(--mono); padding: 5px 8px; border-radius: 4px; z-index: 20; max-width: 260px; }}
.first th, .first td, .finetab th, .finetab td {{ padding: 6px 10px; border-bottom: 1px solid var(--rule); text-align: left; font-size: 14px; white-space: nowrap; font-variant-numeric: tabular-nums; }}
.first thead th {{ font: 600 12px var(--mono); color: var(--muted); border-bottom: 1px solid var(--ink); }}
.finetab td {{ font: 12px var(--mono); }}
details summary {{ cursor: pointer; font-weight: 600; }}
.scale th, .scale td {{ padding: 7px 10px; text-align: center; border-bottom: 1px solid var(--rule); font-size: 14px; font-variant-numeric: tabular-nums; }}
.scale thead th {{ font: 600 12px var(--mono); letter-spacing: 0.06em; color: var(--muted); border-bottom: 1px solid var(--ink); }}
.scale thead th:nth-child(-n+2) {{ text-align: left; }}
.scale tbody th {{ text-align: left; vertical-align: top; font-weight: 600; white-space: nowrap; }}
.scale td.sub {{ text-align: left; color: var(--muted); min-width: 200px; }}
.scale tr.first > * {{ border-top: 1px solid var(--ink); }}
.scale td:not(.sub) {{ min-width: 84px; }}
.qual {{ display: grid; gap: 22px; }}
.ex {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 18px; display: grid; gap: 10px; min-width: 0; }}
.ex header {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; }}
.ex .lv {{ font: 600 13px var(--mono); color: var(--accent); }}
.ex .task, .ex .params, .ex .vid {{ font: 13px var(--mono); color: var(--muted); overflow-wrap: anywhere; }}
.lang {{ font-size: 15px; }}
.lang span {{ display: inline-block; width: 64px; font: 600 12px var(--mono); color: var(--muted); text-transform: uppercase; }}
.strip {{ display: grid; gap: 6px; }}
.imgs {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }}
.imgs img {{ width: 100%; aspect-ratio: 1; object-fit: cover; object-position: center; border-radius: 3px; display: block; }}
.tag {{ font: 600 12px var(--mono); letter-spacing: 0.04em; }}
.tag.ok {{ color: var(--ok); }} .tag.bad {{ color: var(--bad); }}
code {{ font-family: var(--mono); font-size: 0.92em; }}
dl.facts {{ display: grid; grid-template-columns: max-content 1fr; gap: 6px 18px; margin: 0; font-size: 15px; }}
dl.facts dt {{ color: var(--muted); }} dl.facts dd {{ margin: 0; min-width: 0; overflow-wrap: anywhere; }}
@media (max-width: 560px) {{ dl.facts {{ grid-template-columns: 1fr; }} dl.facts dt {{ margin-top: 6px; }} }}
</style>
<main>
<header style="display:grid;gap:12px">
  <span class="eyebrow">Robustness evaluation · RoboCasa-GR1 tabletop, 24 tasks</span>
  <h1>LDA on GR1-Plus</h1>
  <p class="lede">The LDA checkpoint post-trained on the 24 GR1 tasks, evaluated on the same tasks under the seven LIBERO-Plus perturbation types. Each perturbed episode has an unperturbed twin on the same scene.</p>
  {status}
</header>

<section>
  <h2>What breaks LDA</h2>
  <ul class="find">{findings}</ul>
</section>

<section>
  <h2>Success rate by perturbation</h2>
  <div class="scroll"><table class="main">
    <thead><tr><th></th><th>Original</th>{head}<th>Total</th></tr></thead>
    <tbody>
      <tr><th>LDA</th><td class="orig"><span class="v">{orig}</span><span class="se">±{orig_se}</span></td>{sr_row}
        <td><span class="v">{total}</span><span class="se">±{total_se}</span></td></tr>
      <tr><th></th><td></td>{drop_row}<td></td></tr>
    </tbody></table></div>
  <p class="note">SR in %, one episode per variant. Original = {n_clean} unperturbed episodes; each perturbation column = {n_axis} episodes across all 24 tasks and 5 levels. ↓ is the drop against the paired original episodes on the same scenes; darker shading means a larger drop. ± is the binomial standard error.</p>
</section>

<section>
  <h2>By level</h2>
  <div class="scroll"><table class="lvl">
    <thead><tr><th></th><th>L1</th><th>L2</th><th>L3</th><th>L4</th><th>L5</th></tr></thead>
    <tbody>{lvl_rows}</tbody></table></div>
  <p class="note">SR in %, {n_lvl} episodes per cell (standard error about ±10 points at these rates). Levels are set by perturbation magnitude.</p>
  <ul class="subs">{sub_rows}</ul>
</section>

{fine_html}

<section>
  <h2>Failures under perturbation</h2>
  <p>For each type, the highest-level case where LDA succeeded on the original scene and failed once the perturbation was added. Frames are the 256×256 image the policy receives: start, middle, end.</p>
  <div class="qual">{qual}</div>
</section>

<section>
  <h2>How RoboCasa was perturbed</h2>
  <p>GR1-Plus applies the seven LIBERO-Plus perturbation types to the RoboCasa-GR1 tabletop simulator. Each type has five levels by magnitude and two variants per task and level: 1,680 perturbed variants plus 240 original ones, 1,920 in all.</p>
  <div class="scroll"><table class="aug">
    <thead><tr><th>Type</th><th>What changes</th><th>Relation to LIBERO-Plus</th></tr></thead>
    <tbody>{aug}</tbody></table></div>
  <h3>Perturbation size by level</h3>
  <div class="scroll"><table class="scale">
    <thead><tr><th>Type</th><th>Parameter</th><th>L1</th><th>L2</th><th>L3</th><th>L4</th><th>L5</th></tr></thead>
    <tbody>{scale_rows}</tbody></table></div>
  <p class="note">Each variant uses one camera operation and one light change. Camera azimuth and light direction signs/azimuths are random per variant. Background distance is in CIELAB colour plus contrast units; walls and floor are swapped from the same level's quintile of their own pools.</p>
  <p class="note">For GR1, layout shifts and robot start offsets at LIBERO-Plus sizes stay close to RoboCasa's own reset randomization (objects over ~70×30 cm, arm joints ±0.2 rad), so these two types are milder than in LIBERO.</p>
</section>

<section>
  <h2>Setup</h2>
  <dl class="facts">
    <dt>Model</dt><dd>LDA-robocasa (Qwen3-VL-4B + 1.77B MM-DiT + DINOv3-S), bf16. Post-trained on the same 24 GR1 tasks, 1,000 demos each.</dd>
    <dt>Episodes</dt><dd>{done} of {n_total} variants, max 720 steps, 12-step action chunks</dd>
    <dt>Run</dt><dd><code>{rid}</code></dd>
    <dt>Outputs</dt><dd><code>results/seungjoo/{rid}/</code>: per-episode results, policy frames, videos</dd>
    <dt>Benchmark</dt><dd><code>datasets/seungjoo/robocasa_gr1_plus/</code>, README describes every perturbation</dd>
    <dt>Original SR</dt><dd>{orig}% here on 240 episodes; our earlier 24-task reproduction measured 52.5% on 1,200 episodes and the LDA paper reports 55.4%. The difference from 52.5 is within about 1.5 standard errors.</dd>
    <dt>Caveat</dt><dd>DINOv3 preprocessing was rebuilt from defaults (the original config is gated). It affects original and perturbed runs equally.</dd>
  </dl>
</section>
</main>
<div id="tip" hidden></div>
<script>
(() => {{
  const tip = document.getElementById("tip");
  document.addEventListener("pointermove", (e) => {{
    const t = e.target.closest && e.target.closest("[data-tip]");
    if (!t) {{ tip.hidden = true; return; }}
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
    const x = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + "px"; tip.style.top = (e.clientY + 14) + "px";
  }});
}})();
</script>
"""


if __name__ == "__main__":
    main()
