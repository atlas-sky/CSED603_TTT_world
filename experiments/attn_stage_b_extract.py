"""[Stage B / ttt-world env, GPU] 마스킹 조건별 내부 어텐션 추출·시각화.

환경변수로 대상을 바꾼다:
  ATTN_IN     입력 npz 디렉터리 (기본 results/attn_probe)
  ATTN_CONDS  쉼표 구분 조건 (기본 none,robot,hand,arm,object) — 첫 번째가 기준
  ATTN_BLOCKS 그림에 그릴 DiT 블록 (기본 0,7,15)
  ATTN_TAG    출력 파일 접미사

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

입력 디렉터리에 masks.npz(static/dynamic) 가 있으면 추가로,
어텐션 질량이 정적/동적 영역에 각각 얼마나 떨어지는지 블록별로 잰다.
"""
import os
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

RES = Path("/home/khj20343/TTT_world/results")
IN_DIR = Path(os.environ.get("ATTN_IN", str(RES / "attn_probe")))
CONDS = os.environ.get("ATTN_CONDS", "none,robot,hand,arm,object").split(",")
DIT_BLOCKS_SHOW = [int(x) for x in os.environ.get("ATTN_BLOCKS", "0,7,15").split(",")]
TAG = os.environ.get("ATTN_TAG", "")
CKPT = "/home/khj20343/TTT_world/pretrained/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt"
N_PATCH, GRID = 196, 14
BASE = CONDS[0]

# ------------------------------------------------------------------ 모델
from lda.model.framework.base_framework import baseframework

print(f"[0] 입력 {IN_DIR}  조건 {CONDS}")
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

# ------------------------------------------------------ DiT cross-attention 훅
# joint_attn 이 보는 이미지 토큰은 **DINOv3** 패치다. Qwen3-VL 이 액션에 영향을 주는
# 유일한 통로는 action_cross_attn 이고, 그 key/value 는 Qwen 마지막 레이어 출력
# (vl_embs = hidden_states[-1], MMDiT_ActionHeader_rope_embedding.py:975) 이다.
# diffusers Attention 은 확률을 물화하지 않으므로 to_q/to_k 로 직접 계산한다.
qwen_layout = {}        # {"img_pos": LongTensor, "gh": int, "gw": int, "seq": int}
xattn_maps = {}         # block -> [ [n_img_tok] ... ] (denoise 스텝별)
xattn_imgfrac = {}      # block -> [ 이미지 토큰이 가져가는 어텐션 비율 ]
_block_of_xattn = {}

for bi, blk in enumerate(model.action_model.model.blocks):
    _block_of_xattn[id(blk.action_cross_attn)] = bi


def xattn_hook(mod, args, kwargs):
    bi = _block_of_xattn[id(mod)]
    x = kwargs.get("hidden_states", args[0] if args else None)
    ctx = kwargs.get("encoder_hidden_states")
    if ctx is None or not qwen_layout:
        return
    with torch.no_grad():
        B, La, _ = x.shape
        h = mod.heads
        q = mod.to_q(x).view(B, La, h, -1).transpose(1, 2)          # [B,h,La,d]
        k = mod.to_k(ctx).view(B, ctx.shape[1], h, -1).transpose(1, 2)
        if getattr(mod, "norm_q", None) is not None:
            q = mod.norm_q(q)
        if getattr(mod, "norm_k", None) is not None:
            k = mod.norm_k(k)
        q, k = q.float(), k.float()
        a = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1)
        a = a.mean(dim=(0, 1, 2))                                   # [L_text]
        assert a.shape[0] == qwen_layout["seq"], (a.shape, qwen_layout["seq"])
        pos = qwen_layout["img_pos"]
        xattn_maps.setdefault(bi, []).append(a[pos].cpu().numpy())
        xattn_imgfrac.setdefault(bi, []).append(float(a[pos].sum()))


for blk in model.action_model.model.blocks:
    blk.action_cross_attn.register_forward_pre_hook(xattn_hook, with_kwargs=True)


def set_qwen_layout(images_pil, lang):
    """predict_action 과 **동일한** 전처리로 토큰 배치를 구한다.
    현재 프레임 이미지 토큰의 위치를 잡아 두면 훅이 그 자리만 뽑아 쓴다."""
    from lda.model.framework.QwenMMDiT_rope_embedding import resize_images, to_pil_preserve  # noqa
    iface = model.qwen_vl_interface
    imgs = [images_pil]
    size = getattr(model.config.datasets.vla_data, "image_size", None)
    if size:
        imgs = resize_images(imgs, target_size=size)
    inp = iface.build_qwenvl_inputs(images=imgs, instructions=[lang])
    ids = inp["input_ids"][0]
    img_pos = (ids == iface.model.config.image_token_id).nonzero().squeeze(-1)
    grid = inp["image_grid_thw"]
    merge = getattr(iface.processor.image_processor, "merge_size", 2)
    per_img = [int(t * (hh // merge) * (ww // merge)) for t, hh, ww in grid.tolist()]
    assert sum(per_img) == len(img_pos), (per_img, len(img_pos))
    qwen_layout.clear()
    qwen_layout.update(img_pos=img_pos[-per_img[-1]:],          # 현재 프레임만
                       gh=int(grid[-1, 1] // merge), gw=int(grid[-1, 2] // merge),
                       seq=int(ids.shape[0]))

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
    cur_pos = img_pos[-per_img[-1]:]                       # 현재 프레임 = 마지막 이미지 블록
    gh, gw = int(grid_thw[-1, 1] // merge), int(grid_thw[-1, 2] // merge)

    q_start = int(img_pos[-1]) + 1                         # 마지막 이미지 토큰 이후 = 지시문
    # DiT 를 16블록 따로 보는 것과 맞추려면 VLM 도 레이어를 뭉개면 안 된다.
    # 텍스트 디코더 36레이어를 전부 남기고, 각 레이어에서 합이 1이 되게 정규화한다.
    per_layer = []
    for a in out.attentions:                               # [B,H,L,L] x n_layers
        v = a[0, :, q_start:, cur_pos].float().mean(dim=(0, 1)).cpu()
        per_layer.append((v / (v.sum() + 1e-9)).reshape(gh, gw).numpy())
    return np.stack(per_layer)                             # [n_layers, gh, gw]

# ------------------------------------------------------------------ 실행
# ★ action_model 은 diffusion(DDIM 4스텝) 이라 predict_action 이 확률적이다.
#   시드를 고정하지 않으면 조건 간 차이가 마스킹 때문인지 노이즈 때문인지 알 수 없다
#   (실측: 시드 미고정 시 static 조차 액션 cos=0.005 로 무상관이 나온다).
#   같은 입력을 다른 시드로 한 번 더 돌려 '노이즈 바닥'을 대조군으로 남긴다.
SEED = int(os.environ.get("ATTN_SEED", "0"))
# 배포 인터페이스와 같은 값을 써야 한다 (model2robocasa_interface_with_history.py:29,49):
#   embodiment_id=24 (GR1 RoboCasa), 그리고 출력 138차원 중 앞 29차원만 실제로 쓴다
#   (left_arm7 + right_arm7 + left_hand6 + right_hand6 + waist3). 나머지는 다른
#   embodiment 용 패딩이라 값이 무의미하다 — 여기까지 넣고 비교하면 노이즈만 본다.
EMBODIMENT_ID = int(os.environ.get("ATTN_EMBODIMENT", "24"))
ACTION_DIM = int(os.environ.get("ATTN_ACTION_DIM", "29"))


def run_once(img224, state, lang, seed, prev224=None):
    from PIL import Image
    pil = Image.fromarray(img224)
    prev = Image.fromarray(prev224) if prev224 is not None else pil
    example = {"image": [np.array(prev), np.array(pil)],   # [과거, 현재] — 서버와 같은 순서
               "lang": lang, "state": state.astype(np.float32), "embodiment_id": EMBODIMENT_ID}
    dit_maps.clear(); xattn_maps.clear(); xattn_imgfrac.clear()
    set_qwen_layout([prev, pil], lang)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        act = model.predict_action([example])
    # predict_action 은 {"normalized_actions": [B, chunk_len, action_dim]} 를 돌려준다
    act = np.asarray(act["normalized_actions"] if isinstance(act, dict) else act,
                     dtype=np.float32)
    n_calls = len(dit_maps.get(0, []))
    dit = {bi: np.mean(dit_maps[bi], axis=0).reshape(GRID, GRID) for bi in dit_maps}
    gh, gw = qwen_layout["gh"], qwen_layout["gw"]
    xa = {bi: np.mean(xattn_maps[bi], axis=0).reshape(gh, gw) for bi in xattn_maps}
    xfrac = {bi: float(np.mean(xattn_imgfrac[bi])) for bi in xattn_imgfrac}
    vlm_all = vlm_attention([prev, pil], lang)              # [n_layers, gh, gw]
    # 기존 패널이 쓰던 요약값: 뒤쪽 절반 레이어 평균
    vlm = vlm_all[len(vlm_all) // 2:].mean(axis=0)
    return dict(img=img224, dit=dit, vlm=vlm, vlm_all=vlm_all,
                xattn=xa, xfrac=xfrac, act=act), n_calls


results = {}
for cond in CONDS:
    z = np.load(IN_DIR / f"input_{cond}.npz")
    R, n_calls = run_once(z["image224"], z["state"], str(z["lang"]), SEED,
                          prev224=z["image224_prev"] if "image224_prev" in z.files else None)
    results[cond] = R
    print(f"  {cond:14} DiT 블록 {len(R['dit'])}개 x {n_calls}회, "
          f"토큰 배치 {dit_lens}, VLM {R['vlm_all'].shape[0]}레이어, "
          f"cross-attn {len(R['xattn'])}블록 x grid "
          f"{qwen_layout['gh']}x{qwen_layout['gw']}")

# 노이즈 바닥: 마스킹 없이 시드만 바꾼 것. 아래 모든 차이는 이 값보다 커야 의미가 있다.
zb = np.load(IN_DIR / f"input_{BASE}.npz")
results[f"{BASE}(seed{SEED+1})"], _ = run_once(
    zb["image224"], zb["state"], str(zb["lang"]), SEED + 1,
    prev224=zb["image224_prev"] if "image224_prev" in zb.files else None)
NOISE = f"{BASE}(seed{SEED+1})"
CONDS = CONDS + [NOISE]
print(f"  {NOISE:14} 노이즈 바닥 대조군")

n_blocks = len(results[BASE]["dit"])

# ------------------------------------------------------------------ 그림
# 패널 그리기는 experiments/fig_attn_panels.py 가 전담한다 (GPU 없이 다시 그릴 수 있게).
sys.path.insert(0, str(REPO / "experiments"))
from fig_attn_panels import build as build_panels

build_panels(IN_DIR, CONDS, DIT_BLOCKS_SHOW, TAG, results=results)

VLM_LAYERS = [int(x) for x in os.environ.get("ATTN_VLM_LAYERS", "0,9,18,27,35").split(",")]
from fig_attn_panels import build_vlm, build_xattn
build_vlm(CONDS, VLM_LAYERS, TAG, results)
build_xattn(CONDS, DIT_BLOCKS_SHOW, TAG, results)

# ------------------------------------------------------------------ 블록별 요약
nb = len(results[BASE]["xattn"])
print(f"\n블록별 action->Qwen cross-attention (base={BASE})")
print(f"{'block':>5}{'img token 비중':>16}" + "".join(f"{c + ' |dX|':>16}" for c in CONDS[1:]))
xdelta = {c: [] for c in CONDS[1:]}
for bi in range(nb):
    row = f"{bi:5d}{100*results[BASE]['xfrac'][bi]:15.1f}%"
    for c in CONDS[1:]:
        d = float(np.abs(results[c]["xattn"][bi] - results[BASE]["xattn"][bi]).sum())
        xdelta[c].append(d)
        row += f"{d:16.4f}"
    print(row)

n_vlm = results[BASE]["vlm_all"].shape[0]
print(f"\n레이어별 |dVLM| (base={BASE}, L1 합, 텍스트 디코더 {n_vlm}레이어)")
print(f"{'layer':>5}" + "".join(f"{c:>16}" for c in CONDS[1:]))
vdelta = {c: [] for c in CONDS[1:]}
for li in range(n_vlm):
    row = f"{li:5d}"
    for c in CONDS[1:]:
        d = float(np.abs(results[c]["vlm_all"][li] - results[BASE]["vlm_all"][li]).sum())
        vdelta[c].append(d)
        row += f"{d:16.4f}"
    if li % 3 == 0 or li == n_vlm - 1:
        print(row)

print(f"\n블록별 |dDiT| (base={BASE}, L1 합)")
print(f"{'block':>5}" + "".join(f"{c:>16}" for c in CONDS[1:]))
delta = {c: [] for c in CONDS[1:]}
for bi in range(n_blocks):
    row = f"{bi:5d}"
    for c in CONDS[1:]:
        d = float(np.abs(results[c]["dit"][bi] - results[BASE]["dit"][bi]).sum())
        delta[c].append(d)
        row += f"{d:16.4f}"
    print(row)

# ------------------------------------------------------------------ 영역별 어텐션 질량
mask_path = IN_DIR / "masks.npz"
mass = None
if mask_path.exists():
    mk = np.load(mask_path)
    # 224x224 마스크 -> 14x14 패치 격자 (패치당 16x16 픽셀의 평균 점유율)
    def to_patch(m):
        return m.reshape(GRID, 224 // GRID, GRID, 224 // GRID).mean(axis=(1, 3))
    ps, pd = to_patch(mk["static"]), to_patch(mk["dynamic"])
    mass = {}
    print(f"\nDiT 액션->패치 어텐션 질량이 어디에 떨어지나 "
          f"(패치 점유율 가중, static/dynamic 면적은 동일 {100*mk['static'].mean():.1f}%)")
    print(f"{'block':>5}" + "".join(f"{c + ' S/D':>20}" for c in CONDS))
    for bi in range(n_blocks):
        row = f"{bi:5d}"
        for c in CONDS:
            a = results[c]["dit"][bi]
            a = a / a.sum()
            s, d = float((a * ps).sum()), float((a * pd).sum())
            mass.setdefault(c, []).append((s, d))
            row += f"{100*s:9.1f}%/{100*d:6.1f}%"
        print(row)

# ------------------------------------------------------------------ 요약 그림
if len(CONDS) > 1:
    ncol = 4 if mass else 3
    fig, ax = plt.subplots(1, ncol, figsize=(6.2 * ncol, 4.4), squeeze=False)
    for c in CONDS[1:]:
        ax[0, 0].plot(range(n_blocks), delta[c], marker="o", label=c)
    ax[0, 0].set_xlabel("MM-DiT block"); ax[0, 0].set_ylabel(f"$\\sum$|attn $-$ attn({BASE})|")
    ax[0, 0].set_title("how much each block's action->patch attention moves")
    ax[0, 0].grid(alpha=.3); ax[0, 0].legend(fontsize=9)
    for c in CONDS[1:]:
        ax[0, 1].plot(range(n_vlm), vdelta[c], marker=".", label=c)
    ax[0, 1].set_xlabel("Qwen3-VL text-decoder layer")
    ax[0, 1].set_ylabel(f"$\\sum$|attn $-$ attn({BASE})|")
    ax[0, 1].set_title("VLM featurizer: instr->image attention shift")
    ax[0, 1].grid(alpha=.3); ax[0, 1].legend(fontsize=8)
    for c in CONDS[1:]:
        ax[0, 2].plot(range(nb), xdelta[c], marker="o", label=c)
    ax[0, 2].set_xlabel("MM-DiT block")
    ax[0, 2].set_ylabel(f"$\\sum$|attn $-$ attn({BASE})|")
    ax[0, 2].set_title("action to Qwen3-VL cross-attention shift")
    ax[0, 2].grid(alpha=.3); ax[0, 2].legend(fontsize=8)
    if mass:
        for c in CONDS:
            ax[0, 3].plot(range(n_blocks), [100 * m[1] for m in mass[c]],
                          marker="o", label=f"{c}")
        # 균일 어텐션이면 질량 = 패치 점유율 평균. 이 선 위면 '동적 영역을 더 본다'.
        ax[0, 3].axhline(100 * pd.mean(), ls="--", c="k", lw=1,
                         label=f"uniform attention ({100*pd.mean():.1f}%)")
        ax[0, 3].set_xlabel("MM-DiT block")
        ax[0, 3].set_ylabel("attention mass on dynamic region (%)")
        ax[0, 3].set_title("does the action decoder look at moving pixels?")
        ax[0, 3].grid(alpha=.3); ax[0, 3].legend(fontsize=8)
    plt.tight_layout()
    p3 = RES / f"attn_block_summary{TAG}.png"
    plt.savefig(p3, dpi=130); print("저장:", p3)

print(f"\n예측 액션이 얼마나 달라지나 "
      f"(base={BASE}, 원본 {results[BASE]['act'].shape} -> 실사용 {ACTION_DIM}차원)")
for dims, tag in ((ACTION_DIM, f"앞 {ACTION_DIM}차원 (실제 로봇에 나가는 값)"),
                  (results[BASE]["act"].shape[-1], "138차원 전체 (패딩 포함, 참고용)")):
    a0 = results[BASE]["act"][..., :dims]
    scale = float(np.abs(a0).mean())
    print(f"  -- {tag}")
    print(f"  {'조건':18}{'RMSE':>10}{'RMSE/|a|':>10}{'max|d|':>10}{'cos':>8}")
    for c in CONDS[1:]:
        a = results[c]["act"][..., :dims]
        d = a - a0
        rmse = float(np.sqrt((d ** 2).mean()))
        cos = float((a.ravel() @ a0.ravel()) /
                    (np.linalg.norm(a) * np.linalg.norm(a0) + 1e-9))
        print(f"  {c:18}{rmse:10.4f}{rmse/scale:10.3f}{float(np.abs(d).max()):10.4f}{cos:8.3f}")

np.savez(IN_DIR / "attn_data.npz",
         **{f"{c}_img": results[c]["img"] for c in CONDS},
         **{f"{c}_act": results[c]["act"] for c in CONDS},
         **{f"{c}_vlm": results[c]["vlm"] for c in CONDS},
         **{f"{c}_vlmall": results[c]["vlm_all"] for c in CONDS},
         **{f"{c}_xattn{b}": results[c]["xattn"][b] for c in CONDS for b in results[c]["xattn"]},
         **{f"{c}_dit{b}": results[c]["dit"][b] for c in CONDS for b in results[c]["dit"]})
print("완료")
