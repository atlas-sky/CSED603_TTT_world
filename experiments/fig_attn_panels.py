"""어텐션 패널 그림 — Stage B 가 저장한 데이터로만 그린다(GPU 불필요).

열 구성:
    입력 | DiT b.. | ...   (VLM 은 레이어별 패널에서 따로 본다)
맨 윗줄이 마스크 없는 기준(Original) 이라 그게 곧 참조다.

단독 실행도 되고 Stage B 가 import 해서 호출하기도 한다.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("/home/khj20343/TTT_world/results")


def _load(in_dir: Path, conds: list[str]):
    """attn_data.npz + (없으면) input_*.npz 에서 조건별 img/vlm/dit 을 모은다."""
    z = np.load(in_dir / "attn_data.npz")
    out = {}
    for c in conds:
        if f"{c}_img" in z.files:
            img = z[f"{c}_img"]
        else:
            # 노이즈 대조군 'none(seed1)' 처럼 입력 파일이 따로 없는 조건은 접미사를 뗀다
            stem = re.sub(r"\(.*\)$", "", c)
            img = np.load(in_dir / f"input_{stem}.npz")["image224"]
        dit = {int(k.split("_dit")[1]): z[k] for k in z.files if k.startswith(f"{c}_dit")}
        out[c] = dict(img=img, vlm=z[f"{c}_vlm"], dit=dit)
        if f"{c}_vlmall" in z.files:
            out[c]["vlm_all"] = z[f"{c}_vlmall"]
        xa = {int(k.split("_xattn")[1]): z[k] for k in z.files if f"{c}_xattn" in k}
        if xa:
            out[c]["xattn"] = xa
    return out


def _plot_conds(conds):
    """그림에 넣을 조건만 남긴다. 'none(seed1)' 같은 진단용 대조군은 제외한다 —
    숫자는 로그·표에만 남기고 그림에는 조건 이름만 나오게 한다."""
    return [c for c in conds if "(" not in c]


def _label(cond):
    """그림에 찍는 이름. 마스크 없는 기준 조건은 'Original' 로 부른다."""
    return "Original" if cond == "none" else cond[:1].upper() + cond[1:]


def _overlay(ax, img, amap, title):
    ax.imshow(img)
    up = cv2.resize(amap.astype(np.float32), (img.shape[1], img.shape[0]),
                    interpolation=cv2.INTER_CUBIC)
    up = np.clip((up - up.min()) / (up.max() - up.min() + 1e-9), 0, 1)
    ax.imshow(up, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def build(in_dir, conds, blocks, tag="", results=None):
    in_dir = Path(in_dir)
    R = results if results is not None else _load(in_dir, conds)
    conds = _plot_conds(conds)
    base = conds[0]
    n_dit = len(R[base]["dit"])

    # ---------------- 절대 어텐션 ----------------
    # VLM 은 레이어별 패널(attn_vlm_layers*.png)에서 따로 본다. 여기서는 DiT 만.
    cols = 1 + len(blocks)                    # 입력 + 블록들
    fig, axes = plt.subplots(len(conds), cols, figsize=(3.1 * cols, 3.0 * len(conds)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(conds):
        axes[r, 0].imshow(R[c]["img"]); axes[r, 0].axis("off")
        axes[r, 0].set_title(_label(c), fontsize=12)
        for j, bi in enumerate(blocks):
            _overlay(axes[r, 1 + j], R[c]["img"], R[c]["dit"][bi], f"MM-DiT block {bi}")
    fig.suptitle(f"action tokens $\\rightarrow$ DINOv3 image patches"
                 f"   (MM-DiT joint self-attention, {n_dit} blocks)", fontsize=14)
    plt.tight_layout()
    p1 = RES / f"attn_maps{tag}.png"
    plt.savefig(p1, dpi=120); plt.close(fig); print("저장:", p1)

    if len(conds) < 2:
        return
    # ---------------- 기준 대비 차이 ----------------
    cols = 1 + len(blocks)
    fig, axes = plt.subplots(len(conds) - 1, cols, figsize=(3.1 * cols, 3.0 * (len(conds) - 1)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(conds[1:]):
        dv = np.abs(R[c]["vlm"] - R[base]["vlm"])
        _overlay(axes[r, 0], R[c]["img"], dv, f"{_label(c)}   VLM   {dv.sum():.3f}")
        for j, bi in enumerate(blocks):
            dd = np.abs(R[c]["dit"][bi] - R[base]["dit"][bi])
            _overlay(axes[r, 1 + j], R[c]["img"], dd,
                     f"{_label(c)}   MM-DiT block {bi}   {dd.sum():.3f}")
    fig.suptitle(f"change in attention vs {_label(base)}"
                 f"   (Qwen3-VL text decoder | MM-DiT joint self-attention)", fontsize=14)
    plt.tight_layout()
    p2 = RES / f"attn_maps_diff{tag}.png"
    plt.savefig(p2, dpi=120); plt.close(fig); print("저장:", p2)


def build_vlm(conds, layers, tag="", results=None, in_dir=None):
    """VLM 텍스트 디코더를 레이어별로 펼친 패널. DiT 블록 패널과 같은 형식."""
    R = results if results is not None else _load(Path(in_dir), conds)
    conds = _plot_conds(conds)
    if "vlm_all" not in R[conds[0]]:
        print("vlm_all 없음 — VLM 레이어 패널 건너뜀"); return
    n_l = R[conds[0]]["vlm_all"].shape[0]
    cols = 1 + len(layers)
    fig, axes = plt.subplots(len(conds), cols, figsize=(3.1 * cols, 3.0 * len(conds)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(conds):
        axes[r, 0].imshow(R[c]["img"]); axes[r, 0].axis("off")
        axes[r, 0].set_title(_label(c), fontsize=12)
        for j, li in enumerate(layers):
            _overlay(axes[r, 1 + j], R[c]["img"], R[c]["vlm_all"][li],
                     f"Qwen3-VL layer {li}")
    fig.suptitle(f"instruction tokens $\\rightarrow$ image tokens"
                 f"   (Qwen3-VL text decoder, {n_l} layers)", fontsize=14)
    plt.tight_layout()
    p = RES / f"attn_vlm_layers{tag}.png"
    plt.savefig(p, dpi=120); plt.close(fig); print("저장:", p)


def build_xattn(conds, blocks, tag="", results=None, in_dir=None):
    """액션 토큰이 Qwen3-VL 최종 hidden 의 이미지 토큰을 얼마나 보는가.
    joint_attn 이 보는 것은 DINOv3 패치이고, 이쪽이 VLM -> 액션의 유일한 통로다."""
    R = results if results is not None else _load(Path(in_dir), conds)
    conds = _plot_conds(conds)
    if "xattn" not in R[conds[0]]:
        print("xattn 없음 — cross-attention 패널 건너뜀"); return
    cols = 1 + len(blocks)
    fig, axes = plt.subplots(len(conds), cols, figsize=(3.1 * cols, 3.0 * len(conds)))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(conds):
        axes[r, 0].imshow(R[c]["img"]); axes[r, 0].axis("off")
        axes[r, 0].set_title(_label(c), fontsize=12)
        for j, bi in enumerate(blocks):
            _overlay(axes[r, 1 + j], R[c]["img"], R[c]["xattn"][bi],
                     f"MM-DiT block {bi}")
    fig.suptitle(f"action tokens $\\rightarrow$ Qwen3-VL image tokens"
                 f"   (MM-DiT cross-attention, {len(R[conds[0]]['xattn'])} blocks)", fontsize=14)
    plt.tight_layout()
    p = RES / f"attn_xattn{tag}.png"
    plt.savefig(p, dpi=120); plt.close(fig); print("저장:", p)


if __name__ == "__main__":
    in_dir = os.environ.get("ATTN_IN", str(RES / "attn_dyn"))
    conds = os.environ.get("ATTN_CONDS", "none,static,dynamic").split(",")
    if os.environ.get("ATTN_NOISE_COND"):
        conds = conds + [os.environ["ATTN_NOISE_COND"]]
    blocks = [int(x) for x in os.environ.get("ATTN_BLOCKS", "0,4,8,12,15").split(",")]
    tag = os.environ.get("ATTN_TAG", "")
    build(in_dir, conds, blocks, tag)
    layers = [int(x) for x in os.environ.get("ATTN_VLM_LAYERS", "0,9,18,27,35").split(",")]
    build_vlm(conds, layers, tag, in_dir=in_dir)
    build_xattn(conds, blocks, tag, in_dir=in_dir)
