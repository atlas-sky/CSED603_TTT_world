"""TTT 를 하면서 행동을 내는 LDA 정책 서버 (closed-loop 실험).

LDA 의 WebsocketPolicyServer 와 시뮬레이터 클라이언트(PolicyWarper)는 그대로 쓰고 정책 객체만 바꾼다.
쿼리마다:
  1. 직전 쿼리의 두 프레임 · 상태 · 실제로 실행한 16 개 행동과 지금 프레임으로 고른 가중치를 한 스텝 갱신한다.
     정답 · 위치 · 크기는 replay_ttt 설정 문자열과 같다 (예: id:vit:all:3e-4). 갱신은 replay_ttt.ttt_step 그대로다.
  2. 갱신된 가중치로 다음 16 개 행동을 샘플한다.
  3. 이번 쿼리를 다음 갱신용으로 보관한다.
클라이언트가 episode_start=True 와 episode_key 를 보내면 가중치를 원래대로 되돌리고 난수를 episode_key 로 맞춘다
(같은 장면 · 같은 첫 행동에서 frozen 과 TTT 를 짝지어 비교하려고).

--config 를 주지 않으면 frozen 이다. 비교군도 같은 서버 · 같은 수치 경로(lda_dit)를 쓴다.

갱신에 쓰는 "실행한 행동" 은 정책이 낸 정규화 행동을 PolicyWarper 처럼 [-1, 1] 로 자르고 되돌린 뒤 학습 때와 같은
방식으로 다시 정규화한 것이다 — env 에 실제로 들어간 값과 같다.

  python experiments/ttt_policy_server.py --port 5900 [--config id:vit:all:3e-4] [--log logs/x.jsonl]
"""

import argparse
import json
import logging
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments"), str(REPO / "third_party" / "LDA-1B")]
import replay_ttt as R  # noqa: E402
from ttt.adapters import lda_dit as L  # noqa: E402

logger = logging.getLogger("ttt_policy_server")


class TTTPolicy:
    def __init__(self, model, cfg: "R.Cfg | None", update_draws: int, log_path: Path | None):
        self.model, self.cfg, self.update_draws = model, cfg, update_draws
        self.dev = model.action_model.device
        self.stats = model.norm_stats["gr1"]["action"]
        self.action_dim = int(model.config.framework.action_model.action_dim)
        self.params = []
        if cfg is not None:
            if cfg.stream in R.QWEN_STREAMS:
                layer_sets, select = R.QWEN_STREAMS[cfg.stream]
                mods = select(model, layer_sets[cfg.layers])
                for m in mods:
                    m.float()   # bf16 에서는 상대 1e-4 갱신이 반올림으로 사라진다 (replay_ttt.run_config 와 같다)
                self.params = [m.weight for m in mods]
            else:
                self.params = L.ffn_down_weights(model, cfg.stream, R.LAYERS[cfg.layers])
            for p in self.params:
                p.requires_grad_(True)
        self.saved = [p.detach().clone() for p in self.params]
        self.w_norm = torch.sqrt(sum((p.float() ** 2).sum() for p in self.params)).item() if self.params else 0.0
        self.log = open(log_path, "a") if log_path else None
        self.key, self.k, self.prev = "init", 0, None
        self._reseed("init")

    def _reseed(self, key: str):
        s = zlib.crc32(key.encode())
        self.gen_act = torch.Generator(device=self.dev).manual_seed(s)
        self.gen_upd = torch.Generator(device=self.dev).manual_seed(s + 1)

    def _reset(self, key: str):
        with torch.no_grad():
            for p, s in zip(self.params, self.saved):
                p.copy_(s)
        self.key, self.k, self.prev = key, 0, None
        self._reseed(key)

    def _executed(self, a: torch.Tensor):
        """정책 출력(정규화) -> env 에 들어간 행동을 학습 때처럼 정규화한 값과 마스크, (1, 16, action_dim)."""
        mn, mx = np.asarray(self.stats["min"]), np.asarray(self.stats["max"])
        raw = (np.clip(a[0, :, :29].float().cpu().numpy(), -1, 1) + 1) / 2 * (mx - mn) + mn   # PolicyWarper.unnormalize_actions
        a_norm, m = R._norm_actions(raw, self.stats)
        pad = lambda x: torch.from_numpy(np.pad(x, ((0, 0), (0, self.action_dim - 29))))[None].float().to(self.dev)  # noqa: E731
        return pad(a_norm), pad(m)

    def predict_action(self, examples, episode_start: bool = False, episode_key: str = "", **_):
        t0 = time.time()
        if episode_start:
            self._reset(episode_key or f"ep{time.time()}")
        ex = examples[0]
        frames = [np.asarray(f, dtype=np.uint8) for f in ex["image"]]   # [o(t-5), o(t)], 224 x 224
        z = L.encode_frames(self.model, np.stack(frames))
        row = {"key": self.key, "k": self.k}
        if self.cfg is not None and self.prev is not None:
            ch = R.Chunk(self.k, 0, self.prev["cond"], self.prev["z"], z[1][None], self.prev["act"], self.prev["mask"], {})
            row["upd_loss"], row["gnorm"] = R.ttt_step(self.model, ch, self.cfg, self.params, self.w_norm,
                                                       self.gen_upd, self.update_draws)
            with torch.no_grad():
                row["drift"] = torch.sqrt(sum(((p - s) ** 2).sum() for p, s in zip(self.params, self.saved))).item() / self.w_norm
        cond = L.encode_cond(self.model, frames, z, ex["lang"], np.asarray(ex["state"], dtype=np.float32),
                             int(ex.get("embodiment_id", 24)))
        noise = torch.randn((1, R.H, self.action_dim), generator=self.gen_act, device=self.dev)
        a = L.sample(self.model, cond, "policy", noise)
        act, mask = self._executed(a)
        self.prev = {"cond": cond, "z": z[1][None], "act": act, "mask": mask}
        self.k += 1
        if self.log:
            row["sec"] = round(time.time() - t0, 3)
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
        return {"normalized_actions": a.float().cpu().numpy()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--config", help="replay_ttt 설정 문자열 (예: id:vit:all:3e-4). 없으면 frozen")
    ap.add_argument("--update-draws", type=int, default=16)
    ap.add_argument("--log", type=Path, help="쿼리마다 갱신 loss · 시간, 에피소드 끝마다 ‖ΔW‖/‖W‖ 를 jsonl 로")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

    model = L.load_model(str(R.CKPT), str(REPO / "pretrained"), f"/tmp/lda_ckpt_view_ttt_server_{args.port}")
    cfg = R.Cfg.parse(args.config) if args.config else None
    policy = TTTPolicy(model, cfg, args.update_draws, args.log)
    logger.info("TTT policy server: port %d, config %s", args.port, args.config or "frozen")
    WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=args.port, idle_timeout=-1,
                          metadata={"env": "robocasa_gr1", "ttt": args.config or "frozen"}).serve_forever()


if __name__ == "__main__":
    main()
