"""GR1-Plus 평가 결과 읽기 (오케스트레이터·집계·보고서가 같은 규칙을 쓰도록 한 곳에 둔다).

작업(job) = (태스크, 축) 의 변형 10개. 작업을 재시작하면 시도(attempt)마다 파일을 따로 쓴다:
    episodes/<job>.jsonl            첫 시도 (attempt 0)
    episodes/<job>.a<k>.jsonl       k 번째 재시도
    frames/<variant>/               attempt 0 의 프레임
    frames/<job>.a<k>/<variant>/    k 번째 재시도의 프레임
중간에 끊긴 시도의 파일은 지우지 않고 남겨 두되 결과로 쓰지 않는다. 한 시도 파일에 그 작업의
모든 변형 결과가 있을 때만 '완료' 로 보고, 완료된 시도가 여럿이면 가장 늦은 시도를 쓴다.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

_ATTEMPT = re.compile(r"^(?P<job>.+?)(?:\.a(?P<k>\d+))?\.jsonl$")


def attempt_files(run: Path) -> dict[str, list[tuple[int, Path]]]:
    """job -> [(attempt, path), ...] (attempt 오름차순)."""
    out: dict[str, list[tuple[int, Path]]] = {}
    for f in glob.glob(str(Path(run) / "episodes" / "*.jsonl")):
        m = _ATTEMPT.match(Path(f).name)
        if m:
            out.setdefault(m["job"], []).append((int(m["k"] or 0), Path(f)))
    return {j: sorted(v) for j, v in out.items()}


def read_file(path: Path) -> tuple[list[dict], list[dict]]:
    """(result 줄, 적용 기록 줄)."""
    res, recs = [], []
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        (res if r.get("result") else recs).append(r)
    return res, recs


def load(run: Path, job_variants: dict[str, list[str]]) -> dict[str, dict]:
    """variant -> {"result": ..., "record": ..., "attempt": k, "job": job} — 완료된 시도에서만."""
    out = {}
    for job, files in attempt_files(run).items():
        want = set(job_variants.get(job, []))
        best = None
        for k, path in files:
            res, recs = read_file(path)
            got = {r["variant"] for r in res}
            if want and want <= got:
                best = (k, res, recs)
        if best is None:
            continue
        k, res, recs = best
        rec_by = {}
        for r in recs:
            rec_by.setdefault(r["variant"], r)
        for r in res:
            out.setdefault(r["variant"], {"result": r, "record": rec_by.get(r["variant"], {}),
                                          "attempt": k, "job": job})
    return out


def frame_dir(run: Path, job: str, attempt: int, variant: str) -> Path:
    if attempt == 0:
        return Path(run) / "frames" / variant
    return Path(run) / "frames" / f"{job}.a{attempt}" / variant


def job_variants(variants: list[dict]) -> dict[str, list[str]]:
    """variants.jsonl -> job 이름(<env_name>__<category>) -> 변형 id 목록."""
    out: dict[str, list[str]] = {}
    for v in variants:
        out.setdefault(f"{v['env_name']}__{v['category']}", []).append(v["id"])
    return out
