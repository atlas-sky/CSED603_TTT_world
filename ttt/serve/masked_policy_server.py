"""마스킹을 적용하는 LDA 정책 서버.

third_party 를 수정하지 않기 위해, LDA 의 WebsocketPolicyServer 는 그대로 쓰고
정책 객체만 감싼다. 시뮬레이터(simulation_env.py) 쪽은 포트만 이 서버로 바꾸면 된다.

    [robocasa-gr1] simulation_env.py  --args.port <PORT>
                        |  websocket (payload: examples=[{image:[hist,curr], lang, state, ...}])
    [ttt-world]    이 서버 -> 이미지에 마스크 적용 -> LDA.predict_action

--record-dir 을 주면 마스킹 전 원본 프레임을 저장한다. 시간 분산 맵을 만들 때 쓴다
(정책이 실제로 보는 입력 공간에서 계산해야 하므로 비디오 파일 대신 여기서 뽑는다).
"""

from __future__ import annotations

import argparse
import logging
import socket
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party" / "LDA-1B"))

logger = logging.getLogger("masked_server")


class MaskedPolicy:
    """LDA 프레임워크를 감싸 predict_action 직전에 이미지를 가린다."""

    def __init__(self, model, mask_mode: str, var_map_path: str | None,
                 frac: float, sigma: float, record_dir: str | None):
        from ttt.analysis.masking import (build_mask, frame_motion_masks,
                                          gaussian_blur_region)

        self.model = model
        self.mask_mode = mask_mode
        self.frac = frac
        self.sigma = sigma
        self._build_mask = build_mask
        self._frame_masks = frame_motion_masks
        self._blur = gaussian_blur_region
        # frame:static / frame:dynamic 은 관측이 올 때마다 마스크를 새로 만든다
        self.per_frame = mask_mode.startswith("frame:")
        self.frame_kind = mask_mode.split(":", 1)[1] if self.per_frame else None
        self._area_log: list[float] = []
        self._n_skipped = 0
        self.var_map = np.load(var_map_path) if var_map_path else None
        self._mask_cache: dict[tuple[int, int], np.ndarray | None] = {}

        self.record_dir = Path(record_dir) if record_dir else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self._n_frames = 0
        self._n_calls = 0

    def _mask_for(self, shape: tuple[int, int]):
        if shape not in self._mask_cache:
            vm = self.var_map
            if vm is not None and vm.shape != shape:
                import cv2
                vm = cv2.resize(vm, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
            m = self._build_mask(self.mask_mode, shape, vm, self.frac)
            self._mask_cache[shape] = m
            if m is not None:
                logger.info("mask %s: shape=%s, 가린 면적 %.1f%%",
                            self.mask_mode, shape, 100.0 * m.mean())
        return self._mask_cache[shape]

    def predict_action(self, examples, **kwargs):
        self._n_calls += 1
        for ex in examples:
            frames = [np.asarray(f) for f in ex["image"]]
            if self.record_dir:
                for f in frames:
                    if self._n_frames < 4000:
                        np.save(self.record_dir / f"f{self._n_frames:06d}.npy", f)
                        self._n_frames += 1

            if self.per_frame:
                # 이 관측 시점의 움직임으로 마스크를 새로 만든다.
                # frames = [과거, 현재]. 두 프레임에 같은 마스크를 적용해야
                # 히스토리와 현재가 어긋나지 않는다.
                mm = self._frame_masks(frames[0], frames[-1])
                if mm is None:                    # 에피소드 첫 호출: 움직임 정보 없음
                    self._n_skipped += 1
                    m = None
                else:
                    m = mm[self.frame_kind]
                    self._area_log.append(float(m.mean()))
                ex["image"] = frames if m is None else [
                    self._blur(f, m, self.sigma) for f in frames]
            else:
                out = []
                for f in frames:
                    gm = self._mask_for(f.shape[:2])
                    out.append(f if gm is None else self._blur(f, gm, self.sigma))
                ex["image"] = out

        if self.per_frame and self._n_calls % 200 == 0 and self._area_log:
            a = np.asarray(self._area_log)
            logger.info("mask %s: 호출 %d, 가린 면적 평균 %.1f%% (마스크 없이 지나간 호출 %d)",
                        self.mask_mode, self._n_calls, 100.0 * a.mean(), self._n_skipped)
        return self.model.predict_action(examples=examples, **kwargs)

    def __getattr__(self, name):        # 나머지 속성은 원본 모델로 위임
        return getattr(self.model, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--port", type=int, default=5678)
    ap.add_argument("--use_bf16", action="store_true")
    ap.add_argument("--idle_timeout", type=int, default=-1)
    ap.add_argument("--mask-mode", default="none",
                    help="none | static | dynamic | grid:<n>:<i> | invert:<mode>")
    ap.add_argument("--var-map", default=None, help="시간 분산 맵 .npy (static/dynamic 에 필요)")
    ap.add_argument("--mask-frac", type=float, default=0.5)
    ap.add_argument("--blur-sigma", type=float, default=12.0)
    ap.add_argument("--record-dir", default=None, help="마스킹 전 원본 프레임 저장")
    args = ap.parse_args()

    import torch
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from lda.model.framework.base_framework import baseframework

    logging.basicConfig(level=logging.INFO)
    logger.info("체크포인트 로드: %s", args.ckpt_path)
    vla = baseframework.from_pretrained(args.ckpt_path)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to("cuda").eval()

    policy = MaskedPolicy(vla, args.mask_mode, args.var_map,
                          args.mask_frac, args.blur_sigma, args.record_dir)
    logger.info("mask_mode=%s frac=%.2f sigma=%.1f record=%s",
                args.mask_mode, args.mask_frac, args.blur_sigma, args.record_dir)

    server = WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port,
        idle_timeout=args.idle_timeout,
        metadata={"env": "robocasa_gr1", "mask_mode": args.mask_mode},
    )
    logger.info("서버 대기 중 (%s:%d)", socket.gethostname(), args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
