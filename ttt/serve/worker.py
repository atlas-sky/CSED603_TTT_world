"""격리 env 안에서 도는 TTT worker.

이 프로세스는 대상 WAM 의 env(예: cosmos-policy 의 uv/docker 환경)에서 실행되며,
모델과 옵티마이저를 소유하고 적응까지 전부 여기서 수행한다.
ttt/ 본체는 RemoteAdapter 로 붙기만 한다.
"""

from __future__ import annotations

import argparse
import logging
import traceback

from ttt.serve import protocol as P

logger = logging.getLogger("ttt.worker")


def main() -> None:
    import zmq

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="이 env 안에서 만들 로컬 어댑터 이름")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--scope", default="norm")
    args = ap.parse_args()

    from ttt.adapters import build_adapter
    from ttt.adapters.base import AdaptSpec
    from ttt.engine import TTTConfig, TTTEngine

    adapter = build_adapter(args.adapter, checkpoint=args.checkpoint, device=args.device)
    cfg = TTTConfig(lr=args.lr, adapt=AdaptSpec(scope=args.scope))
    engine = TTTEngine(adapter, cfg)   # 원격 프로세스 안에서는 이게 로컬 엔진이다

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://*:{args.port}")
    logger.info("worker listening on :%d (adapter=%s)", args.port, args.adapter)

    while True:
        req = P.decode(sock.recv())
        method, kwargs = req["method"], req.get("kwargs", {})
        try:
            if method == P.PING:
                result = "pong"
            elif method == P.PREDICT:
                result = adapter.predict_action(kwargs["example"], kwargs.get("window"))
            elif method == P.ADAPT:
                # 엔진의 내부 적응 스텝만 원격에서 수행하고 loss 값만 돌려준다.
                result = _adapt_once(engine, kwargs["window"], kwargs.get("inner_steps", 1))
            elif method == P.SNAPSHOT:
                adapter.snapshot(cfg.adapt); result = None
            elif method == P.RESTORE:
                adapter.restore(); result = None
            else:
                raise ValueError(f"unknown method {method!r}")
            sock.send(P.encode({"result": result}))
        except Exception:
            sock.send(P.encode({"error": traceback.format_exc()}))


def _adapt_once(engine, window, inner_steps: int) -> float | None:
    import torch

    last = None
    for _ in range(inner_steps):
        loss = engine.adapter.ttt_loss(window)
        if loss is None:
            return last
        engine._opt.zero_grad(set_to_none=True)
        loss.backward()
        if engine.cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(engine.params, engine.cfg.grad_clip)
        engine._opt.step()
        last = float(loss.detach())
    return last


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
