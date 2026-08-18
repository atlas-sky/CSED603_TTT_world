"""LDA-1B 스모크 테스트 + TTT 가설 검증.

두 가지를 확인한다.
  1. 공개 체크포인트(Wayer2/LDA-robocasa)가 이 환경에서 로드되고 forward/predict 가 도는가
  2. TTT 설계의 전제가 실제 모델에서 성립하는가
       - assigned_task="video_gen" 으로 action label 없이 loss 를 만들 수 있는가
       - 그 loss 에 gradient 가 흐르는가 (dynamics_loss 는 detach 되어 있다는 가설)
       - predict_action 이 @torch.inference_mode() 라 loss 경로로 쓸 수 없다는 가설
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party" / "LDA-1B"))


def build_fake_batch(cfg, batch_size=2, task="policy"):
    am = cfg.framework.action_model
    n_views = int(am.num_views)
    # curr 는 시간축을 채널로 접고(rearrange "(b v t) n c -> b (v n) (c t)"),
    # future 는 토큰으로 접는다("(b v t) n c -> b (v t n) c"). 그래서 프레임 수가 다르다:
    #   curr   : obs_horizon 프레임  -> [B, n_tok, C*obs_horizon]
    #   future : 1 프레임            -> [B, n_tok, C]
    # 둘을 dim=-1 로 concat 하므로 obs_merger 입력은 C*(obs_horizon+1) 이어야 한다.
    # 체크포인트 실측: obs_merger.weight = (1536, 1152) = 384*(2+1)  -> future 는 1 프레임.
    V_curr = int(am.obs_horizon) * n_views
    V_future = 1 * n_views
    T = int(am.future_action_window_size) + 1
    H = W = 224

    def one():
        return {
            "image": np.random.randint(0, 255, (V_curr, H, W, 3), dtype=np.uint8),
            "future_image": np.random.randint(0, 255, (V_future, H, W, 3), dtype=np.uint8),
            "lang": "pick up the mug and place it on the counter",
            "action": np.random.uniform(-1, 1, (T, int(am.action_dim))).astype(np.float32),
            "action_mask": np.ones((T, int(am.action_dim)), dtype=np.float32),
            "history_action": None,
            "state": np.random.uniform(-1, 1, (1, int(am.state_dim))).astype(np.float32),
            "assigned_task": task,
            "embodiment_id": 0,
        }

    return [one() for _ in range(batch_size)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vision-encoder-path", required=True, help="dinov3-vits16-... 의 부모 디렉터리")
    ap.add_argument("--base-vlm", required=True)
    ap.add_argument("--view-dir", required=True, help="경로 패치된 config 를 둘 디렉터리")
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    from lda.model.framework.base_framework import baseframework

    from ttt.adapters.lda import make_local_checkpoint_view

    print("=" * 72)
    print("[0] 경로 패치된 체크포인트 뷰 생성")
    print("=" * 72)
    # LDA 의 from_pretrained 에는 config_overrides 가 없다(포크 drift). config.yaml 자체를 바꾼다.
    local_ckpt = make_local_checkpoint_view(
        args.checkpoint,
        args.view_dir,
        {
            "framework.qwenvl.base_vlm": args.base_vlm,
            "framework.action_model.vision_encoder_path": args.vision_encoder_path,
        },
    )
    print(f"  {local_ckpt}")

    print()
    print("=" * 72)
    print("[1] 체크포인트 로드")
    print("=" * 72)
    model = baseframework.from_pretrained(local_ckpt)
    model = model.to("cuda").eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"  OK  framework={type(model).__name__}  params={n/1e9:.2f}B")
    print(f"      GPU mem allocated={torch.cuda.memory_allocated()/1e9:.2f} GB")

    cfg = model.config

    print()
    print("=" * 72)
    print("[2] forward — task 혼합 배치 (원래 학습 경로)")
    print("=" * 72)
    # 4-task 분기는 policy / forward_dynamics / inverse_dynamics / video_gen 이 섞인 배치를 전제한다.
    # 전부 policy 로 넣으면 obs_velocity 가 비어서 깨진다(실측).
    mixed = ["policy", "forward_dynamics", "inverse_dynamics", "video_gen"]
    batch = [build_fake_batch(cfg, 1, task=t)[0] for t in mixed]
    out = model(batch)
    for k, v in out.items():
        print(f"  {k:16} = {float(v):.6f}   requires_grad={getattr(v,'requires_grad',None)}")

    print()
    print("=" * 72)
    print("[3] forward — 전부 video_gen  ★ TTT 용 label-free 경로 후보")
    print("=" * 72)
    print("  가설: policy/inverse 인덱스가 비면 그 항들은 빈 텐서 -> sum()=0.0 이 되어")
    print("        total_loss = obs_loss (action label 불필요) 만 남는다.")
    batch_vg = build_fake_batch(cfg, 4, task="video_gen")
    out_vg = model(batch_vg)
    for k, v in out_vg.items():
        print(f"  {k:16} = {float(v):.6f}   requires_grad={getattr(v,'requires_grad',None)}")

    total = out_vg["loss"]
    dyn = out_vg["dynamics_loss"]
    act = out_vg["action_loss"]
    print()
    print("  검증:")
    print(f"    action_loss == 0 (label 미사용)     : {float(act) == 0.0}")
    print(f"    total_loss == dynamics_loss         : {abs(float(total) - float(dyn)) < 1e-6}")
    print(f"    total_loss 에 grad 가 흐르는가       : {bool(getattr(total,'requires_grad',False))}")
    print(f"    dynamics_loss 는 detach 되었는가     : {not bool(getattr(dyn,'requires_grad',False))}")
    print(f"    유한한 값인가 (nan/inf 아님)         : {bool(torch.isfinite(total))}")

    print()
    print("=" * 72)
    print("[4] backward — gradient 가 파라미터까지 도달하는가")
    print("=" * 72)
    model.zero_grad(set_to_none=True)
    total.backward()
    got = [(nm, p.grad.abs().mean().item()) for nm, p in model.named_parameters() if p.grad is not None]
    nonzero = [(nm, g) for nm, g in got if g > 0]
    print(f"  grad 가 생긴 텐서: {len(got)}  (그중 0 이 아닌 것: {len(nonzero)})")
    for nm, g in nonzero[:5]:
        print(f"    {nm[:64]:66} |grad|={g:.3e}")
    norms = [nm for nm, g in nonzero if "norm" in nm.lower()]
    print(f"  그중 norm 계열(TTT 기본 scope): {len(norms)}")
    vlm = [nm for nm, g in nonzero if nm.startswith("qwen_vl_interface")]
    dit = [nm for nm, g in nonzero if nm.startswith("action_model")]
    print(f"  qwen_vl_interface: {len(vlm)}   action_model: {len(dit)}")

    print()
    print("=" * 72)
    print("[5] predict_action")
    print("=" * 72)
    pred = model.predict_action(batch)
    print(f"  normalized_actions shape={np.asarray(pred['normalized_actions']).shape}")

    print()
    print("=" * 72)
    print("[6] predict_action / video_gen 위에 TTT loss 를 얹을 수 있는가")
    print("=" * 72)
    import inspect
    for fn_name in ("predict_action", "video_gen"):
        fn = getattr(type(model), fn_name)
        src = inspect.getsource(fn).split("def ")[0]
        deco = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("@")]
        print(f"  {fn_name:16} 데코레이터: {deco}")
    try:
        t = torch.as_tensor(model.predict_action(batch)["normalized_actions"])
        t.float().mean().backward()
        print("  ! 예상과 다름: predict_action 결과로 backward 가 성공했다")
    except Exception as e:
        print(f"  예상대로 실패: {type(e).__name__}: {str(e)[:120]}")

    print()
    print("=" * 72)
    print("[7] LdaAdapter + TTTEngine 실제 구동 (label 없는 롤아웃)")
    print("=" * 72)
    from ttt.adapters.base import AdaptSpec
    from ttt.adapters.lda import LdaAdapter
    from ttt.engine import TTTConfig, TTTEngine

    adapter = LdaAdapter(model=model, future_obs_lag=1)

    am = cfg.framework.action_model
    n_views, H, W = int(am.num_views), 224, 224
    def obs():
        return {"image": np.random.randint(0, 255, (n_views, H, W, 3), dtype=np.uint8),
                "lang": "pick up the mug",
                "state": np.random.uniform(-1, 1, (1, int(am.state_dim))).astype(np.float32),
                "embodiment_id": 0}

    # lr 을 바꿔 가며: 적응이 실제로 파라미터를 움직이는지 / 에피소드 종료 후 원복되는지
    for lr in (1e-6, 1e-4, 1e-2):
        engine = TTTEngine(adapter, TTTConfig(
            schedule="every_k_steps", every_k=1, lr=lr, optimizer="sgd",
            adapt=AdaptSpec(scope="norm"), reset="per_episode",
        ))
        before = {nm: p.detach().clone() for nm, p in model.named_parameters() if p.requires_grad}

        engine.on_episode_start("ep0")
        for _ in range(4):
            a = engine.step(obs())
        cur = dict(model.named_parameters())
        moved = sum(1 for nm, p0 in before.items() if not torch.allclose(p0, cur[nm]))
        maxdelta = max((p0 - cur[nm]).abs().max().item() for nm, p0 in before.items())
        engine.on_episode_end()
        cur = dict(model.named_parameters())
        reverted = all(torch.allclose(p0, cur[nm]) for nm, p0 in before.items())

        print(f"  lr={lr:<8.0e} 적응 {len(engine.stats)}회  움직인 텐서 {moved:3d}/{len(before)}  "
              f"max|Δ|={maxdelta:.3e}  원복={reverted}")
        print(f"             losses={[round(x['loss'], 5) for x in engine.stats]}")

    print(f"  액션 shape={np.asarray(a).shape}")

    print()
    print("스모크 테스트 통과")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
