"""도커 빌더 스테이지의 결과물을 크기 상한이 있는 묶음 여러 개로 나눈다 (docker/Dockerfile 전용).

레이어 하나가 수십 GB 면 docker push 가 그 블롭을 연결 하나로 올리다 끊긴다
(2026-10-08 실측: 26.5GB 레이어에서 `use of closed network connection`).
그래서 <root> 아래 파일을 경로 순서대로 out/00, out/01, ... 에 옮겨 담고,
최종 스테이지가 `COPY --from=builder /split/NN/ /` 로 하나씩 붙인다.

- 파일은 이동(rename)한다. 경로는 / 기준 절대 경로 그대로 보존된다.
- 디렉터리는 전부 00 에 (빈 디렉터리 포함) 원본 권한으로 만든다.
- 슬롯 수보다 많이 필요하면 실패한다 — Dockerfile 의 COPY 줄 수를 늘릴 것.

    python docker_split_layers.py /workspace/TTT_world /split --slots 32 --chunk-gb 1.5
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys


def mirror_dir(src_dir: str, out_root: str) -> None:
    dst = out_root + src_dir
    if not os.path.isdir(dst):
        os.makedirs(dst, exist_ok=True)
    shutil.copystat(src_dir, dst, follow_symlinks=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--chunk-gb", type=float, default=1.5)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    limit = int(args.chunk_gb * 1024**3)

    dirs, files = [], []
    for d, subdirs, names in os.walk(root):
        subdirs.sort()
        dirs.append(d)
        for n in sorted(names):
            p = os.path.join(d, n)
            files.append((p, os.lstat(p).st_size))
        # 디렉터리 심볼릭 링크는 walk 가 따라가지 않으므로 파일처럼 옮긴다
        for n in list(subdirs):
            p = os.path.join(d, n)
            if os.path.islink(p):
                files.append((p, 0))
                subdirs.remove(n)

    chunks, cur, cur_size = [], [], 0
    for p, size in files:
        if cur and cur_size + size > limit:
            chunks.append(cur)
            cur, cur_size = [], 0
        cur.append(p)
        cur_size += size
    chunks.append(cur)
    if len(chunks) > args.slots:
        sys.exit(f"묶음 {len(chunks)}개 > 슬롯 {args.slots}개. Dockerfile 의 COPY 줄과 --slots 를 늘려라.")

    for i in range(args.slots):
        os.makedirs(os.path.join(args.out, f"{i:02d}"), exist_ok=True)
    out0 = os.path.join(args.out, "00")
    # 루트의 상위 경로(/workspace 등)부터 원본 권한으로
    parent, chain = os.path.dirname(root), []
    while parent not in ("/", ""):
        chain.append(parent)
        parent = os.path.dirname(parent)
    for d in reversed(chain):
        mirror_dir(d, out0)
    for d in dirs:
        mirror_dir(d, out0)

    total = 0
    for i, chunk in enumerate(chunks):
        out_i = os.path.join(args.out, f"{i:02d}")
        size = 0
        for p in chunk:
            dst = out_i + p
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            size += os.lstat(p).st_size
            os.rename(p, dst)
        total += size
        print(f"  {i:02d}: {len(chunk):6d} files  {size / 1024**3:5.2f} GB  {chunk[0][len(root):]}")
    # 하위 묶음의 디렉터리 권한도 원본과 맞춘다 (COPY 가 기존 디렉터리 메타데이터를 덮어쓸 수 있다)
    for i in range(1, len(chunks)):
        out_i = os.path.join(args.out, f"{i:02d}")
        for d, _, _ in os.walk(out_i):
            src = d[len(out_i):] or "/"
            if os.path.isdir(src):
                shutil.copystat(src, d, follow_symlinks=False)
    shutil.rmtree(root)
    print(f"총 {total / 1024**3:.1f} GB, 묶음 {len(chunks)}개 / 슬롯 {args.slots}개")


if __name__ == "__main__":
    main()
