"""LDA-1B 어댑터.

세 WAM 중 TTT 준비도가 가장 높다. QwenMMDiT.forward() 가
    {"loss", "action_loss", "dynamics_loss"}
를 반환하고, 헤더가 latent forecasting 경로를 직접 노출한다:
    lda/model/modules/action_model/MMDiT_ActionHeader.py
        encode_future_img() / get_next_obs_tokens() / video_gen()

dynamics_loss(=obs_loss) 는 DINOv3 latent 공간에서의 미래 관측 예측 MSE 이고
action label 이 필요 없다. 따라서 test time 에 그대로 쓸 수 있다 —
단, 정답이 '다음 실제 관측' 이므로 한 스텝 지연된다(RolloutWindow 참조).

주의: LDA 는 starVLA 하드포크라 패키지명이 lda 다. starVLA 와 클래스 이름이
겹치므로 두 어댑터를 한 프로세스에 동시에 올리지 말 것 (sys.path 충돌).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ttt.adapters.base import AdaptSpec, RolloutWindow, WamAdapter
from ttt.adapters.registry import register
from ttt.engine.param_selection import select_parameters

_LDA_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "LDA-1B"


def make_local_checkpoint_view(checkpoint: str, out_dir: str, overrides: dict) -> str:
    """경로가 저자 머신 기준으로 박혀 있는 LDA 체크포인트를 로컬에서 쓸 수 있게 만든다.

    LDA 의 baseframework.from_pretrained 는 starVLA 와 달리 config_overrides 인자가 없다
    (포크 시점이 그 기능 추가 이전이라 kwargs 로 조용히 무시된다). 그래서 override 를
    적용하려면 read_mode_config 가 읽는 config.yaml 자체를 바꿔야 한다.

    원본을 훼손하지 않기 위해, 패치한 config.yaml 과 실제 파일로의 심볼릭 링크만 담은
    별도 run 디렉터리를 만든다(14GB 를 복사하지 않는다). read_mode_config 는
    <run_dir>/checkpoints/<name>.pt 레이아웃을 요구한다.

    overrides 는 "framework.action_model.vision_encoder_path" 같은 점 표기 키를 받는다.
    """
    from omegaconf import OmegaConf

    src_pt = Path(checkpoint).resolve()
    src_run = src_pt.parents[1]
    out = Path(out_dir).resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.load(str(src_run / "config.yaml"))
    OmegaConf.set_struct(cfg, False)
    for dotted, value in overrides.items():
        OmegaConf.update(cfg, dotted, value, merge=True)
    OmegaConf.save(cfg, str(out / "config.yaml"))

    for rel in ("dataset_statistics.json", "stats.json"):
        if (src_run / rel).exists():
            link = out / rel
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src_run / rel)

    dst_pt = out / "checkpoints" / src_pt.name
    if dst_pt.is_symlink() or dst_pt.exists():
        dst_pt.unlink()
    dst_pt.symlink_to(src_pt)
    return str(dst_pt)


def _views(example: dict, n_views: int) -> np.ndarray:
    """한 타임스텝의 관측을 [num_views, H, W, C] uint8 로 만든다.

    LDA 의 example["image"] 는 obs_horizon 개 타임스텝을 이어붙인
    [obs_horizon*num_views, H, W, C] 이지만, 롤아웃에서 환경이 주는 것은
    한 타임스텝(num_views 프레임)뿐이다. 히스토리는 RolloutWindow 에서 만든다.
    """
    img = example["image"]
    if isinstance(img, (list, tuple)):
        arr = np.stack([np.asarray(v) for v in img], axis=0)
    else:
        arr = np.asarray(img)
        if arr.ndim == 3:
            arr = arr[None]
    if arr.shape[0] != n_views:
        raise ValueError(f"num_views={n_views} 인데 관측에 뷰가 {arr.shape[0]}개다")
    return arr.astype(np.uint8)


def _stack_history(window, upto: int, obs_h: int, n_views: int) -> np.ndarray:
    """window.examples[:upto] 의 뒤쪽 obs_h 타임스텝을 [obs_h*n_views, H, W, C] 로 쌓는다.

    에피소드 시작 직후처럼 히스토리가 모자라면 가장 오래된 프레임을 반복해 채운다
    (학습 시 데이터로더가 하는 것과 같은 처리).
    """
    frames = [_views(e, n_views) for e in window.examples[:upto][-obs_h:]]
    while len(frames) < obs_h:
        frames.insert(0, frames[0])
    return np.concatenate(frames, axis=0)


@register("lda")
class LdaAdapter(WamAdapter):
    def __init__(
        self,
        checkpoint: str | None = None,
        model=None,
        base_vlm: str | None = None,
        vision_encoder_path: str | None = None,
        view_dir: str | None = None,
        device: str = "cuda",
        future_obs_lag: int = 1,
    ):
        """공개 LDA 체크포인트는 config.yaml 에 저자 머신 경로가 박혀 있고, LDA 의
        from_pretrained 에는 config_overrides 가 없다(포크 drift). base_vlm /
        vision_encoder_path 를 주면 경로만 패치한 뷰를 만들어서 로드한다.

        model 을 직접 넘기면 이미 로드된 모델을 재사용한다(테스트/디버깅용)."""
        if str(_LDA_ROOT) not in sys.path:
            sys.path.insert(0, str(_LDA_ROOT))

        if model is not None:
            self.model = model
        else:
            if checkpoint is None:
                raise ValueError("checkpoint 또는 model 중 하나는 필요하다")
            overrides = {}
            if base_vlm:
                overrides["framework.qwenvl.base_vlm"] = base_vlm
            if vision_encoder_path:
                overrides["framework.action_model.vision_encoder_path"] = vision_encoder_path
            if overrides:
                if view_dir is None:
                    view_dir = str(Path(checkpoint).resolve().parents[1]) + "-local"
                checkpoint = make_local_checkpoint_view(checkpoint, view_dir, overrides)

            from lda.model.framework.base_framework import baseframework  # noqa: E402

            self.model = baseframework.from_pretrained(checkpoint)
            self.model.to(device).eval()

        self.device = device
        self.future_obs_lag = future_obs_lag

    def predict_action(self, example: dict, window: RolloutWindow | None = None) -> np.ndarray:
        """LDA-robocasa 는 obs_horizon=2 라 예측에도 히스토리 프레임이 필요하다.

        실측(job 738984): 현재 관측 1 타임스텝만 넣으면 obs_merger 에서
        (201x768) x (1152x1536) 로 터진다 — curr 가 384*1 밖에 못 채우기 때문.
        """
        am = self.model.config.framework.action_model
        obs_h, n_views = int(am.obs_horizon), int(am.num_views)

        ex = dict(example)
        if obs_h > 1:
            if window is None or len(window) == 0:
                frames = [_views(example, n_views)] * obs_h
                ex["image"] = np.concatenate(frames, axis=0)
            else:
                ex["image"] = _stack_history(window, len(window), obs_h, n_views)
        out = self.model.predict_action([ex])
        return out["normalized_actions"][0]

    def ttt_loss(self, window: RolloutWindow) -> torch.Tensor | None:
        """latent dynamics loss 를 test-time objective 로 재사용한다.

        근거 (job 738977, A100-80GB 실측):
          배치의 모든 샘플에 assigned_task="video_gen" 을 주면 policy /
          inverse_dynamics 인덱스가 비어 그 항들이 빈 텐서가 되고 .sum()==0.0 이 된다.
          그 결과 forward() 의
              total_loss = policy_act_loss + inverse_act_loss + obs_loss
          가 obs_loss 만 남는다. 실측값:
              loss=0.249135  action_loss=0.000000  dynamics_loss=0.249135
              loss.requires_grad=True, 유한
          즉 action label 없이 gradient 가 흐르는 loss 를 얻을 수 있다.

        반드시 "loss" 를 써야 한다. "dynamics_loss" 는 .detach() 되어 나온다
        (MMDiT_ActionHeader.py:838-840).

        정답이 '다음 실제 관측' 이므로 lag 스텝만큼 지연된다:
          curr   = t-lag 시점에서 끝나는 obs_horizon 프레임
          future = t 시점의 1 프레임
        (프레임 수 비대칭은 obs_merger.weight=(1536,1152)=384*(2+1) 로 확인)
        """
        lag = self.future_obs_lag
        if len(window) <= lag:
            return None  # supervision 아직 없음

        am = self.model.config.framework.action_model
        obs_h, n_views = int(am.obs_horizon), int(am.num_views)
        chunk = int(am.future_action_window_size) + 1
        action_dim = int(am.action_dim)

        curr_img = _stack_history(window, len(window) - lag, obs_h, n_views)
        future = window.examples[-1]                            # 1 프레임
        future_img = _views(future, n_views)

        # action 은 label 이 아니라 '실제로 실행한 행동' 이다. video_gen 경로에서는
        # 손실 계산에 쓰이지 않지만 forward() 가 형상을 요구하므로 채워 준다.
        taken = window.actions_taken[-1] if window.actions_taken else None
        action = np.zeros((chunk, action_dim), dtype=np.float32)
        if taken is not None:
            t = np.asarray(taken, dtype=np.float32).reshape(-1, action_dim)[:chunk]
            action[: len(t)] = t

        state = future.get("state")
        example = {
            "image": curr_img,
            "future_image": future_img,
            "lang": future.get("lang", ""),
            "action": action,
            "action_mask": np.zeros((chunk, action_dim), dtype=np.float32),  # policy 항 무력화
            "history_action": None,
            "state": np.asarray(state, dtype=np.float32).reshape(1, -1) if state is not None else None,
            "assigned_task": "video_gen",
            "embodiment_id": int(future.get("embodiment_id", 0)),
        }

        out = self.model([example])
        return out["loss"]

    def adapt_parameters(self, spec: AdaptSpec) -> list[nn.Parameter]:
        return select_parameters(self.model, spec)
