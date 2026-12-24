# TTT-World

사전학습된 World-Action Model(LDA-1B)에 test-time training(TTT)을 적용하는 코드.
RoboCasa-GR1 시뮬레이터에서 정책이 실행한 행동으로 Qwen-VL 비전 인코더를 청크마다 갱신하고,
카메라·노이즈 등 교란 환경에서 frozen 정책과 성공률을 비교한다.

## 구성

```
ttt/            프레임워크 (어댑터, TTT 엔진, 교란 환경 ttt/envs/)
experiments/    실험 코드 (TTT 정책 서버, 롤아웃 수집, 분석)
scripts/        환경 설정, 벤치마크 생성, 실행, 집계 스크립트
third_party/    starVLA, LDA-1B, cosmos-policy (submodule, 수정하지 않음)
tests/          엔진 테스트
```

## 환경 설정

```bash
git clone --recurse-submodules https://github.com/atlas-sky/CSED603_TTT_world.git
cd TTT_world
```

Docker (권장):

```bash
bash scripts/build_docker.sh                 # ttt-world:latest 이미지
PRETRAINED=/path/to/pretrained DATASETS=/path/to/datasets RESULTS=/path/to/results \
  bash scripts/run_docker.sh
bash scripts/prepare_pretrained.sh           # 컨테이너 안에서: LDA-robocasa, Qwen3-VL-4B 등 가중치 받기
```

conda로 직접 설치할 경우:

```bash
bash scripts/setup_envs.sh                   # ttt-world env (starVLA + LDA + ttt)
bash scripts/setup_robocasa_gr1_env.sh       # robocasa-gr1 시뮬레이터 env
bash scripts/download_lda_weights.sh         # 가중치 (DEST 로 저장 위치 지정)
```

가중치는 `pretrained/`, 데이터는 `datasets/`, 결과는 `results/`에 둔다 (git에는 포함하지 않음).
`SERVER=guided`는 Grounding DINO base([IDEA-Research/grounding-dino-base](https://huggingface.co/IDEA-Research/grounding-dino-base))를 `pretrained/grounding-dino-base`에서 읽는다: `DEST=pretrained bash scripts/download_lda_weights.sh IDEA-Research/grounding-dino-base:grounding-dino-base`
실행 스크립트는 레포 경로를 `REPO` 환경변수로 받는다. 아래 예시는 레포 루트에서 `REPO=$PWD`로 실행한다고 가정한다.

설치 확인:

```bash
pytest tests/ -q
bash scripts/robolab_smoke_lda.sh            # LDA 정책 한 번 실행
```

## GR1-Plus 교란 벤치마크 생성

RoboCasa-GR1 24개 태스크에 LIBERO-Plus 방식의 교란 7종(camera, robot_init, language, light,
background, noise, layout)을 5단계로 건 변형 목록을 만든다. 시드가 고정되어 있어 같은 목록이 나온다.

```bash
python scripts/make_gr1_plus.py              # datasets/seungjoo/robocasa_gr1_plus/
python scripts/make_gr1_plus_fine.py         # 강도 세분화 스윕
python scripts/make_gr1_plus_mild.py         # 약~중 강도 (fine 결과 필요)
python scripts/make_gr1_plus_geo.py          # 카메라 강도 3단계 + roll/translate/lens
python scripts/make_gr1_plus_geo2.py
python scripts/validate_gr1_plus.py          # 변형 미리보기 · 검사
```

## 실험 실행

closed-loop 롤아웃은 GPU마다 정책 서버를 띄우고 시뮬레이터 클라이언트가 접속하는 구조다.
`CONFIG`는 `<정답>:<갱신 모듈>:<층 범위>:<학습률>` 형식이며 비우면 frozen이다.

frozen vs TTT, GR1-Plus camera 교란:

```bash
OUT=results/gr1p/camera_frozen SERVER=ttt GR1_PLUS=camera EPISODES=0:10 \
  GPUS="0 1 2 3" SLOTS_PER_GPU=1 BASE_PORT=5900 bash scripts/collect_rollouts.sh &
OUT=results/gr1p/camera_ttt SERVER=ttt CONFIG=id:vit:all:3e-4 GR1_PLUS=camera EPISODES=0:10 \
  GPUS="4 5 6 7" SLOTS_PER_GPU=1 BASE_PORT=5950 bash scripts/collect_rollouts.sh &
wait
python scripts/summarize_closed_loop.py results/gr1p/camera_frozen results/gr1p/camera_ttt
```

같은 장면끼리 짝지어 성공률을 비교하고 McNemar 검정 결과를 출력한다.

- `GR1_PLUS`: `clean`, `camera`, `noise`, `light`, `robot_init`, `language`, `background`, `layout`
- 합성 화면 이동: `GR1_PLUS` 대신 `SHIFT=camera` 또는 `SHIFT=light`
- 층 선택 방식(instruction-guided): `SERVER=guided GUIDED_ARGS="--select guided --tokens instruction"`
  (옵션 목록은 `experiments/guided_ttt_policy_server.py` 참고)

frozen 정책만 GR1-Plus 전체에 평가:

```bash
python scripts/eval_gr1_plus.py --out results/gr1p_eval --gpus 0,1 --slots-per-gpu 2 \
  --ckpt pretrained/ckpt/LDA-robocasa/checkpoints/LDA-robocasa.pt --log-dir logs/gr1p_eval
python scripts/summarize_gr1_plus.py --run results/gr1p_eval
```

오프라인 replay TTT (시뮬레이터 없이 저장된 롤아웃으로 갱신 설정 비교):

```bash
RUN=dev GPUS="0 1 2 3" EPISODES=0:1 bash scripts/replay_ttt.sh id:vit:all:3e-4 fd:both:all:1e-4
```

## License

MIT ([LICENSE](LICENSE)). `third_party/`의 submodule은 각자의 라이선스를 따른다.
