"""[Stage B / ttt-world env, GPU] 마스킹 조건별 내부 어텐션 추출·시각화.

두 지점에서 어텐션을 뽑는다:

1) VLM featurizer (Qwen3-VL)
   - 텍스트(지시문) 토큰이 이미지 토큰을 얼마나 보는가.
   - 주의: QWen3.py:59 가 flash_attention_2 를 하드코딩하는데, flash 는 어텐션
     확률을 물화하지 않아 output_attentions 가 성립하지 않는다. 로드 후 모든
     서브모듈 config 의 _attn_implementation 을 "eager" 로 바꾼다
     (transformers 4.57 은 forward 시점에 config 값으로 디스패치한다).

2) Action decoder (MM-DiT, 16블록)
   - joint self-attention 에서 액션 토큰(query)이 이미지 패치 토큰(key)을
     얼마나 보는가.
   - JointAttention 은 x_transformers 의 Attend 서브모듈을 쓰므로
     forward pre-hook 으로 (q,k)를 잡아 softmax(qk^T/sqrt(d)) 를 재계산한다.
   - 토큰 배치는 코드에서 읽었다: 이미지 스트림 = [32 mmdit-register][1 cls]
     [4 dino-reg][196 패치] = 233, 액션 스트림 = [1 state][16 action] = 17.
     런타임에 shape 로 재검증한다 (틀리면 즉시 죽는다).
   - predict_action 은 denoise 4스텝 x 16블록이라 블록당 4회 잡힌다 -> 평균.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/home1/khj20343/TTT_world")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party" / "LDA-1B"))

IN_DIR = Path("/home/khj20343/TTT_world/results/attn_probe")
CKPT = "/home/khj20343/TTT_world/pretrained/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt"
CONDS = ["none", "robot", "hand", "arm", "object"]
DIT_BLOCKS_SHOW = [0, 7, 15]
N_PATCH, GRID = 196, 14

# ------------------------------------------------------------------ 모델
from lda.model.framework.base_framework import baseframework

print("[1] 모델 로드")
model = baseframework.from_pretrained(CKPT)
model = model.to(torch.bfloat16).to("cuda").eval()

# VLM 을 eager 로: flash 는 어텐션 확률을 물화하지 않는다
n_sw = 0
for m in model.qwen_vl_interface.modules():
    cfg = getattr(m, "config", None)
    if cfg is not None and hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "eager"
        n_sw += 1
print(f"    eager 로 전환한 config: {n_sw}개")

# ------------------------------------------------------------------ DiT 훅
dit_lens = {}          # {"img": L_img, "act": L_act}
dit_maps = {}          # block_idx -> [ [196] ... ]  (denoise 스텝별)
_block_of_attend = {}

for bi, blk in enumerate(model.action_model.model.blocks):
    _block_of_attend[id(blk.joint_attn.attend)] = bi

    def len_hook(mod, args, kwargs, _bi=bi):
        ins = kwargs.get("inputs", args[0] if args else None)
        dit_lens["img"], dit_lens["act"] = ins[0].shape[1], ins[1].shape[1]
    blk.joint_attn.register_forward_pre_hook(len_hook, with_kwargs=True)

def attend_hook(mod, args, kwargs):
    bi = _block_of_attend[id(mod)]
    q, k = args[0], args[1]
    L_img, L_act = dit_lens["img"], dit_lens["act"]
    assert q.shape[2] == L_img + L_act, (q.shape, dit_lens)
    with torch.no_grad():
        qa = q[:, :, L_img:, :].float()                    # 액션 쿼리 [B,H,L_act,d]
        kf = k.float()
        attn = torch.softmax(qa @ kf.transpose(-1, -2) * qa.shape[-1] ** -0.5, dim=-1)
        patch = attn[..., L_img - N_PATCH:L_img]           # 이미지 스트림 끝 196개 = 패치
        dit_maps.setdefault(bi, []).append(
            patch.mean(dim=(0, 1, 2)).cpu().numpy())       # [196]

for blk in model.action_model.model.blocks:
    blk.joint_attn.attend.register_forward_pre_hook(attend_hook, with_kwargs=True)

# ------------------------------------------------------------------ VLM 어텐션
def vlm_attention(images_pil, lang):
    """지시문 토큰 -> 현재 프레임 이미지 토큰 어텐션. 뒤쪽 절반 레이어·헤드 평균."""
    iface = model.qwen_vl_interface
    inputs = iface.build_qwenvl_inputs(images=[images_pil], instructions=[lang])
    with torch.no_grad():
        out = iface.model(**{k: v for k, v in inputs.items()},
                          output_attentions=True, return_dict=True)
    input_ids = inputs["input_ids"][0]
    img_tok_id = iface.model.config.image_token_id
    img_pos = (input_ids == img_tok_id).nonzero().squeeze(-1)
    grid_thw = inputs["image_grid_thw"]                    # [n_img, 3]
    merge = getattr(iface.processor.image_processor, "merge_size", 2)
    per_img = [int(t * (h // merge) * (w // merge)) for t, h, w in grid_thw.tolist()]
    assert sum(per_img) == len(img_pos), (per_img, len(img_pos))
    # 현재 프레임 = 마지막 이미지 블록
    cur_pos = img_pos[-per_img[-1]:]
    gh, gw = int(grid_thw[-1, 1] // merge), int(grid_thw[-1, 2] // merge)

    q_start = int(img_pos[-1]) + 1                         # 마지막 이미지 토큰 이후 = 지시문
    layers = out.attentions[len(out.attentions) // 2:]
    acc = torch.zeros(len(cur_pos), dtype=torch.float32)
    for a in layers:                                       # [B,H,L,L]
        acc += a[0, :, q_start:, cur_pos].float().mean(dim=(0, 1)).cpu()
    acc /= len(layers)
    return (acc / acc.sum()).reshape(gh, gw).numpy()

# ------------------------------------------------------------------ 실행
results = {}
for cond in CONDS:
    z = np.load(IN_DIR / f"input_{cond}.npz")
    img224 = z["image224"]
    from PIL import Image
    pil = Image.fromarray(img224)
    example = {"image": [np.array(pil), np.array(pil)],   # 히스토리=현재 (에피소드 시작 관례)
               "lang": str(z["lang"]), "state": z["state"].astype(np.float32),
               "embodiment_id": 0}

    dit_maps.clear()
    with torch.no_grad():
        model.predict_action([example])
    n_calls = len(dit_maps.get(0, []))
    dit = {bi: np.mean(dit_maps[bi], axis=0).reshape(GRID, GRID) for bi in dit_maps}

    vlm = vlm_attention([pil, pil], str(z["lang"]))
    results[cond] = dict(img=img224, dit=dit, vlm=vlm)
    print(f"  {cond:8} DiT 블록 {len(dit)}개 x {n_calls}회, "
          f"토큰 배치 {dit_lens}, VLM grid {vlm.shape}")

# ------------------------------------------------------------------ 그림
def overlay(ax, img, amap, title):
    ax.imshow(img)
    import cv2
    up = cv2.resize(amap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    up = np.clip((up - up.min()) / (up.max() - up.min() + 1e-9), 0, 1)
    ax.imshow(up, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=9)
    ax.axis("off")

cols = 1 + 1 + len(DIT_BLOCKS_SHOW)
fig, axes = plt.subplots(len(CONDS), cols, figsize=(3.1 * cols, 3.0 * len(CONDS)))
for r, cond in enumerate(CONDS):
    R = results[cond]
    axes[r, 0].imshow(R["img"]); axes[r, 0].axis("off")
    axes[r, 0].set_title(f"input: {cond}", fontsize=10)
    overlay(axes[r, 1], R["img"], R["vlm"], "VLM (Qwen3-VL)\ninstr->image attn")
    for c, bi in enumerate(DIT_BLOCKS_SHOW):
        overlay(axes[r, 2 + c], R["img"], R["dit"][bi], f"MM-DiT block {bi}\naction->patch attn")
fig.suptitle("attention under masking — VLM featurizer vs action-decoder DiT "
             "(same scene & state)", fontsize=12)
plt.tight_layout()
p1 = "/home/khj20343/TTT_world/results/attn_maps.png"
plt.savefig(p1, dpi=120); print("저장:", p1)

# 차이 그림: |attn(cond) - attn(none)|
fig, axes = plt.subplots(len(CONDS) - 1, cols - 1, figsize=(3.1 * (cols - 1), 3.0 * (len(CONDS) - 1)))
base = results["none"]
for r, cond in enumerate(CONDS[1:]):
    R = results[cond]
    dv = np.abs(R["vlm"] - base["vlm"])
    overlay(axes[r, 0], R["img"], dv, f"{cond}: |dVLM| (sum={dv.sum():.3f})")
    for c, bi in enumerate(DIT_BLOCKS_SHOW):
        dd = np.abs(R["dit"][bi] - base["dit"][bi])
        overlay(axes[r, 1 + c], R["img"], dd, f"{cond}: |dDiT b{bi}| (sum={dd.sum():.3f})")
fig.suptitle("|attention(masked) - attention(none)|  — where does each component shift?",
             fontsize=12)
plt.tight_layout()
p2 = "/home/khj20343/TTT_world/results/attn_maps_diff.png"
plt.savefig(p2, dpi=120); print("저장:", p2)
np.savez("/home/khj20343/TTT_world/results/attn_probe/attn_data.npz",
         **{f"{c}_vlm": results[c]["vlm"] for c in CONDS},
         **{f"{c}_dit{b}": results[c]["dit"][b] for c in CONDS for b in results[c]["dit"]})
print("완료")
