"""facebook/dinov3-vits16-pretrain-lvd1689m 이 gated 라 받을 수 없을 때의 우회.

LDA 체크포인트는 strict=True 로 로드되므로 vision encoder 가중치도 그 안에 들어 있다.
따라서 gated 레포에서 실제로 필요한 것은 '가중치' 가 아니라 '아키텍처 config' 뿐이다.
이 스크립트는 체크포인트의 state_dict 에서 형상을 역산해 로컬 스텁을 만든다.
(가중치는 무작위 초기화 — 직후 체크포인트가 전부 덮어쓴다.)

전처리 상수는 LDA 가 벤더링한 image_processing_dinov3_vit_fast.py 의 클래스 기본값
(BILINEAR / IMAGENET mean·std / 224) 을 그대로 쓴다.

주의: 이건 재구성이다. 가능하면 HF 에서 정식 접근 권한을 받아 원본으로 교체할 것.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party" / "LDA-1B"))

PREFIX = "action_model.vision_encoder."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="…/pretrained/dinov3-vits16-pretrain-lvd1689m")
    args = ap.parse_args()

    print(f"[1] 체크포인트 키 스캔: {args.checkpoint}")
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    keys = [k for k in sd if k.startswith(PREFIX)]
    if not keys:
        sys.exit(
            "체크포인트에 vision_encoder 가중치가 없다. 이 우회는 성립하지 않는다.\n"
            "→ HF 에서 facebook/dinov3-vits16-pretrain-lvd1689m 접근 권한을 받아야 한다.\n"
            f"  (참고: 체크포인트 최상위 접두사 예시 {sorted({k.split('.')[0] for k in sd})[:8]})"
        )
    print(f"    vision_encoder 키 {len(keys)}개 발견")

    # --- 형상 역산 ---
    def shape(name):
        return tuple(sd[PREFIX + name].shape) if PREFIX + name in sd else None

    # embeddings.patch_embeddings.weight : (hidden, in_ch, patch, patch)
    pw = shape("embeddings.patch_embeddings.weight")
    hidden = pw[0] if pw else (shape("embeddings.cls_token") or (None, None, None))[-1]
    patch = pw[-1] if pw else None
    n_channels = pw[1] if pw else 3

    # embeddings.register_tokens : (1, num_register_tokens, hidden)
    rs = shape("embeddings.register_tokens")
    reg = rs[1] if rs and len(rs) == 3 else (rs[0] if rs else 0)

    n_layers = 1 + max(
        (int(t.split(".")[1]) for t in (k[len(PREFIX):] for k in keys) if t.startswith("layer.")),
        default=-1,
    )

    # mlp.up_proj.weight : (intermediate, hidden)
    up = shape("layer.0.mlp.up_proj.weight")
    inter = up[0] if up else None
    n_heads = hidden // 64 if hidden else None      # DINOv3 ViT-S/16 = 384/64 = 6

    # q/v/o 에는 bias 가 있고 k 에는 없다 -> config 의 key_bias=False 와 일치해야
    # strict=True 로드가 통과한다. 체크포인트에서 직접 확인한다.
    bias = {
        "query_bias": (PREFIX + "layer.0.attention.q_proj.bias") in sd,
        "key_bias": (PREFIX + "layer.0.attention.k_proj.bias") in sd,
        "value_bias": (PREFIX + "layer.0.attention.v_proj.bias") in sd,
        "proj_bias": (PREFIX + "layer.0.attention.o_proj.bias") in sd,
        "mlp_bias": (PREFIX + "layer.0.mlp.up_proj.bias") in sd,
    }

    print(f"[2] 역산 결과: hidden={hidden} patch={patch} layers={n_layers} heads={n_heads} "
          f"intermediate={inter} register_tokens={reg}")
    print(f"    bias: {bias}")

    from lda.model.modules.dinov3_vit import DINOv3ViTModel
    from lda.model.modules.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig

    kw = {"num_register_tokens": reg, "num_channels": n_channels, **bias}
    if hidden:
        kw["hidden_size"] = hidden
    if patch:
        kw["patch_size"] = patch
    if n_layers > 0:
        kw["num_hidden_layers"] = n_layers
    if inter:
        kw["intermediate_size"] = inter
    if n_heads:
        kw["num_attention_heads"] = n_heads
    cfg = DINOv3ViTConfig(**kw)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[3] 스텁 생성: {out}")
    model = DINOv3ViTModel(cfg)
    model.save_pretrained(out)     # config.json + model.safetensors

    (out / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "DINOv3ViTImageProcessorFast",
        "do_resize": True,
        "size": {"height": 224, "width": 224},
        "resample": 2,                      # PILImageResampling.BILINEAR
        "do_rescale": True,
        "rescale_factor": 0.00392156862745098,
        "do_normalize": True,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "do_center_crop": False,
    }, indent=2))

    # 스텁 가중치가 체크포인트로 완전히 덮이는지 확인
    stub_keys = {PREFIX + k for k in model.state_dict()}
    missing = stub_keys - set(sd)
    print(f"[4] 스텁 파라미터 {len(stub_keys)}개 중 체크포인트에 없는 것: {len(missing)}")
    if missing:
        print("    ! 아래 키는 무작위 초기화로 남는다:")
        for k in sorted(missing)[:10]:
            print("      ", k)
        sys.exit(1)
    print("    전부 체크포인트가 덮어쓴다 -> 무작위 초기화 영향 없음")
    print("완료")


if __name__ == "__main__":
    main()
