"""GR1-Plus 미리보기 격자: 행 = 섭동 축, 열 = clean, L1..L5 (같은 장면).

    python scripts/plot_gr1_plus_previews.py [--root DIR]

입력은 validate_gr1_plus.py --preview 가 남긴 <root>/previews/frames/*__preview.png,
출력은 <root>/previews/<EnvName>.png. language 행은 그림이 clean 과 같으므로 지시문을
그림 아래 글자로 붙인다 (<root>/logs/episodes_preview_*.jsonl 에서 읽는다).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
AXES = ("camera", "robot_init", "language", "light", "background", "noise", "layout")
ROWS = [(a, a, "preview") for a in AXES[:-1]] + [("layout", "layout move", "preview"),
                                                  ("layout", "layout add", "preview_add")]


def _label(img: np.ndarray, text: str, h: int = 26) -> np.ndarray:
    bar = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    from ttt.paths import GR1_PLUS_ROOT
    root = Path(args.root or GR1_PLUS_ROOT)
    frames = root / "previews" / "frames"

    langs = {}
    for f in glob.glob(str(root / "logs" / "episodes_preview_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if "language" in r:
                langs[r["variant"]] = r["language"]["perturbed"]

    tasks = sorted({Path(p).name.split("__")[0] for p in glob.glob(str(frames / "*__preview.png"))})
    for task in tasks:
        tile = lambda vid: cv2.imread(str(frames / f"{vid}.png"))  # noqa: E731
        clean = tile(f"{task}__clean__L0__preview")
        H, W = clean.shape[:2]
        header = [np.full((26, 150, 3), 255, np.uint8)] + [
            _label(np.zeros((0, W, 3), np.uint8), c) for c in ("clean", "L1", "L2", "L3", "L4", "L5")]
        rows = [np.hstack(header)]
        for axis, label, suffix in ROWS:
            name = np.full((H, 150, 3), 255, np.uint8)
            cv2.putText(name, label, (6, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            cells = [name, clean]
            for L in range(1, 6):
                im = tile(f"{task}__{axis}__L{L}__{suffix}")
                cells.append(im if im is not None else np.zeros_like(clean))
            rows.append(np.hstack(cells))
        grid = np.vstack(rows)
        # 언어 섭동은 영상이 아니라 글자다
        text = [f"L{L}: {langs.get(f'{task}__language__L{L}__preview', '?')}" for L in range(1, 6)]
        lines = [ln for t in text for ln in _wrap(t, 150)]
        foot = np.full((22 * len(lines) + 10, grid.shape[1], 3), 255, np.uint8)
        for i, ln in enumerate(lines):
            cv2.putText(foot, ln, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        out = root / "previews" / f"{task}.png"
        cv2.imwrite(str(out), np.vstack([grid, foot]))
        print(out)


if __name__ == "__main__":
    main()
