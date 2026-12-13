"""LDA 를 GR1-Plus 전체(1,920 변형)에 평가하는 오케스트레이터. SLURM 없이 GPU 몇 장에서 돌린다.

구조: 슬롯 = (GPU, 포트). 슬롯마다 정책 서버를 한 번 띄워 두고(체크포인트 14GB 로드는 1~2분),
작업 큐에서 (태스크, 선택자) 작업을 하나씩 받아 시뮬레이터 프로세스를 돌린다.
작업 하나 = gr1_plus/<TASK>__<axis> 의 10 변형 x 1 에피소드.

    python scripts/eval_gr1_plus.py --out results/seungjoo/<run_id> --gpus 4,5 --slots-per-gpu 2 \
        --ckpt pretrained/ckpt/LDA-robocasa-local/checkpoints/LDA-robocasa.pt --log-dir SEUNGJOO_LOG/run_logs/<run_id>

재개 가능: 이미 결과가 모두 있는 작업은 건너뛴다(<out>/episodes/*.jsonl 의 result 줄 기준).
진행 상황은 <out>/progress.json 과 표준출력에 남는다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ttt.envs.gr1_plus_results import attempt_files, job_variants, read_file  # noqa: E402
from ttt.envs.gr1_plus_results import load as load_results  # noqa: E402
LDA = REPO / "third_party" / "LDA-1B"
ENVS = REPO / "envs" / "miniforge" / "envs"
SELECTORS = ("clean", "camera", "robot_init", "language", "light", "background", "noise", "layout")
ROBOT = "GR1ArmsAndWaistFourierHands"

_print_lock = threading.Lock()


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(msg: str) -> None:
    with _print_lock:
        print(f"[{now()}] {msg}", flush=True)


def port_free(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) != 0



class Slot(threading.Thread):
    def __init__(self, gpu: int, port: int, jobs: queue.Queue, args, stats: dict):
        super().__init__(daemon=True)
        self.gpu, self.port, self.jobs, self.args, self.stats = gpu, port, jobs, args, stats
        self.name_ = f"gpu{gpu}:{port}"
        self.server = None

    def env(self) -> dict:
        e = dict(os.environ)
        e.update(CUDA_VISIBLE_DEVICES=str(self.gpu), CUDA_HOME=str(ENVS / "ttt-world"),
                 PYTHONPATH=f"{LDA}:{REPO}", MUJOCO_GL="egl")
        return e

    def server_env(self) -> dict:
        # 추론은 GPU 에서 하는데 CPU 스레드 수 제한이 없으면 서버 하나가 ~11.5코어를 붙잡는다
        # (실측 2026-10-17: 서버 4개 = 46코어, 스레드 387개). 다른 사용자 몫을 지키려고 제한한다.
        e = self.env()
        n = str(self.args.server_threads)
        e.update(OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, NUMEXPR_NUM_THREADS=n,
                 TOKENIZERS_PARALLELISM="false")
        return e

    def start_server(self) -> bool:
        log = open(Path(self.args.log_dir) / f"server_{self.name_.replace(':', '_')}.log", "a")
        log.write(f"\n===== start {now()} =====\n")
        log.flush()
        self.server = subprocess.Popen(
            [str(ENVS / "ttt-world" / "bin" / "python"), "deployment/model_server/server_policy.py",
             "--ckpt_path", self.args.ckpt, "--port", str(self.port), "--use_bf16", "--idle_timeout", "-1"],
            cwd=LDA, env=self.server_env(), stdout=log, stderr=subprocess.STDOUT)
        for _ in range(90):                                  # 최대 15분
            if self.server.poll() is not None:
                say(f"{self.name_} 서버가 죽었다 (exit {self.server.returncode})")
                return False
            if not port_free(self.port):
                say(f"{self.name_} 서버 준비됨")
                return True
            time.sleep(10)
        say(f"{self.name_} 서버 기동 시간 초과")
        return False

    def run(self):
        """서버 하나에 시뮬레이터 N 개를 붙인다. 서버는 상태가 없고(요청마다 히스토리 프레임을 받는다)
        요청을 하나씩 처리하므로, 여러 시뮬레이터가 같은 서버를 써도 결과는 같고 요청만 줄을 선다."""
        if not self.start_server():
            return
        self._restart_lock = threading.Lock()
        workers = [threading.Thread(target=self.worker, args=(i,), daemon=True)
                   for i in range(self.args.sims_per_server)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        if self.server and self.server.poll() is None:
            self.server.terminate()
        say(f"{self.name_} 종료")

    def worker(self, i: int):
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                break
            with self._restart_lock:
                if self.server.poll() is not None:
                    say(f"{self.name_} 서버가 중간에 죽음 -> 재기동")
                    if not self.start_server():
                        self.jobs.put(job)
                        break
            self.run_job(job, i)

    def rename_videos(self, out: Path, jid: str, vtmp: Path, ep: Path) -> None:
        """비디오 래퍼는 uuid 로 파일을 만든다. 한 시뮬은 에피소드를 순서대로 하나씩 돌리므로
        마지막 수정 시각 순 = 이 작업의 result 줄 순서다. 개수가 맞을 때만 <variant>__success{0,1}.mp4 로 옮긴다.
        성공 표시는 env 기록(에피소드 중 한 번이라도 성공) 기준이다 (래퍼 파일명은 마지막 스텝 기준)."""
        vids = sorted(vtmp.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        results = []
        if ep.exists():
            results = [json.loads(l) for l in open(ep) if '"result"' in l]
        if not vids:
            say(f"{self.name_} {jid}: 비디오 없음")
            return
        if len(vids) != len(results):
            say(f"{self.name_} {jid}: 비디오 {len(vids)}개 vs 결과 {len(results)}개 불일치 -> {vtmp} 에 그대로 둔다")
            return
        for v, r in zip(vids, results):
            v.rename(out / "videos" / f"{r['variant']}__success{int(r['success'])}.mp4")
        try:
            vtmp.rmdir()
        except OSError:
            pass

    def run_job(self, job: dict, i: int = 0):
        out = Path(self.args.out)
        jid = job["job"]
        k = job["attempt"]
        tag = jid if k == 0 else f"{jid}.a{k}"          # 재시도는 파일을 따로 쓴다 (ttt/envs/gr1_plus_results.py)
        ep = out / "episodes" / f"{tag}.jsonl"
        env = self.env()
        env.update(GR1_PLUS_EPISODE_LOG=str(ep),
                   GR1_PLUS_FRAME_DIR=str(out / "frames" if k == 0 else out / "frames" / tag))
        log_path = Path(self.args.log_dir) / "jobs" / f"{tag}.log"
        vtmp = out / "videos" / "_tmp" / tag
        extra = ["--video-dir", str(vtmp), "--video-crf", str(self.args.video_crf)] if self.args.videos else []
        t0 = time.time()
        with open(log_path, "a") as log:
            log.write(f"\n===== {now()} slot {self.name_} sim {i} attempt {k} =====\n")
            log.flush()
            try:
                p = subprocess.run(
                    [str(ENVS / "robocasa-gr1" / "bin" / "python"), str(REPO / "scripts" / "gr1_plus_sim.py"),
                     "--env-name", f"ttt.envs.gr1_plus:gr1_plus/{job['task_env']}__{job['selector']}",
                     "--port", str(self.port), "--n-episodes", str(job["n"]), "--ckpt", self.args.ckpt] + extra,
                    cwd=LDA, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=self.args.job_timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        dt_ = time.time() - t0
        if self.args.videos:
            self.rename_videos(out, tag, vtmp, ep)
        got = [r for r in (read_file(ep)[0] if ep.exists() else []) if r["variant"] in job["variants"]]
        succ = sum(r["success"] for r in got)
        with _print_lock:
            self.stats["jobs_done"] += 1
            self.stats["episodes_done"] += len(got)
            self.stats["job_secs"].append(dt_)
            if rc != 0 or len(got) < job["n"]:
                self.stats["failed_jobs"].append(tag)
        say(f"{self.name_}/{i} {tag}: exit {rc}, {len(got)}/{job['n']} 결과, 성공 {succ}, {dt_/60:.1f}분")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gpus", default="4,5")
    ap.add_argument("--slots-per-gpu", type=int, default=2, help="GPU 당 정책 서버 수")
    ap.add_argument("--sims-per-server", type=int, default=1, help="서버 하나에 붙는 시뮬레이터 수")
    ap.add_argument("--server-threads", type=int, default=4, help="서버의 OMP/MKL CPU 스레드 수")
    ap.add_argument("--port-base", type=int, default=6150)
    ap.add_argument("--tasks", default=None, help="tasks.txt 번호 (예: 0,1). 기본 전부")
    ap.add_argument("--selectors", default=",".join(SELECTORS))
    ap.add_argument("--job-timeout", type=int, default=4 * 3600)
    ap.add_argument("--videos", action="store_true", help="에피소드 비디오 저장 (<out>/videos/<variant>__success*.mp4)")
    ap.add_argument("--video-crf", type=int, default=28)
    args = ap.parse_args()

    # 서버/시뮬은 LDA 레포에서 실행되므로 절대경로로. resolve() 는 쓰지 않는다 — 체크포인트는 심볼릭 링크라
    # 따라가면 run_dir 이 원본(저자 경로가 박힌 config.yaml)으로 바뀐다.
    args.ckpt = os.path.abspath(args.ckpt)
    args.out = os.path.abspath(args.out)
    args.log_dir = os.path.abspath(args.log_dir)
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    if args.videos:
        (out / "videos" / "_tmp").mkdir(parents=True, exist_ok=True)
    (Path(args.log_dir) / "jobs").mkdir(parents=True, exist_ok=True)

    from ttt.paths import GR1_PLUS_ROOT  # noqa: E402  (gr1_plus 는 robocasa 를 import 하므로 여기선 파일만 읽는다)
    variants = [json.loads(l) for l in open(GR1_PLUS_ROOT / "variants.jsonl") if l.strip()]
    tasks = list(dict.fromkeys(v["env_name"] for v in variants))
    if args.tasks:
        tasks = [tasks[int(i)] for i in args.tasks.split(",")]
    sels = args.selectors.split(",")
    jv = job_variants(variants)
    done = load_results(out, jv)
    attempts = attempt_files(out)

    jobs, n_ep_total, n_ep_todo = [], 0, 0
    for t in tasks:                                       # 태스크 우선: 중간 결과도 같은 태스크 집합에서 축끼리 비교된다
        for sel in sels:
            vs = [v["id"] for v in variants if v["env_name"] == t and v["category"] == sel]
            n_ep_total += len(vs)
            if all(v in done for v in vs):
                continue
            n_ep_todo += len(vs)
            jid = f"{t}__{sel}"
            nxt = max([k for k, _ in attempts.get(jid, [])], default=-1) + 1   # 끊긴 시도가 있으면 새 시도 번호
            jobs.append({"job": jid, "task_env": f"{t}_{ROBOT}_Env", "selector": sel,
                         "n": len(vs), "variants": vs, "attempt": nxt})
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    slots = []
    gpus = [int(g) for g in args.gpus.split(",")]
    port = args.port_base
    for g in gpus:
        for _ in range(args.slots_per_gpu):
            while not port_free(port):
                port += 1
            slots.append((g, port))
            port += 1
    retry = [j["job"] + f".a{j['attempt']}" for j in jobs if j["attempt"] > 0]
    say(f"작업 {len(jobs)}개 ({n_ep_todo} 에피소드 남음 / 전체 {n_ep_total}), 이미 끝난 변형 {len(done)}, "
        f"슬롯 {slots} x 시뮬 {args.sims_per_server}, 서버 스레드 {args.server_threads}, 재시도 {retry}, ckpt {args.ckpt}")

    stats = {"jobs_done": 0, "episodes_done": 0, "job_secs": [], "failed_jobs": [], "start": time.time()}
    threads = [Slot(g, p, q, args, stats) for g, p in slots]
    for i, th in enumerate(threads):
        th.start()
        time.sleep(20 if i < len(threads) - 1 else 0)     # 서버 동시 로드로 디스크/CPU 몰림 완화

    while any(th.is_alive() for th in threads):
        time.sleep(300)
        el = time.time() - stats["start"]
        ed = stats["episodes_done"]
        rate = ed / el if el > 0 else 0
        eta = (n_ep_todo - ed) / rate / 3600 if rate > 0 else float("nan")
        prog = {"time": now(), "episodes_done": ed, "episodes_todo": n_ep_todo, "jobs_done": stats["jobs_done"],
                "jobs_total": len(jobs), "elapsed_h": round(el / 3600, 2), "eta_h": round(eta, 2),
                "failed_jobs": stats["failed_jobs"]}
        (out / "progress.json").write_text(json.dumps(prog, indent=1))
        say(f"진행 {ed}/{n_ep_todo} 에피소드, 작업 {stats['jobs_done']}/{len(jobs)}, "
            f"경과 {el/3600:.2f}h, ETA {eta:.2f}h, 실패 작업 {len(stats['failed_jobs'])}")
    say(f"끝. 실패 작업: {stats['failed_jobs']}")


if __name__ == "__main__":
    main()
