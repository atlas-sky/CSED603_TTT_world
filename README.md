# TTT-World

사전학습된 **WAM(World-Action Model)** 에 **Test-Time Training** 을 적용하기 위한 프레임워크와,
그 전 단계로 WAM 이 관측의 어디에 의존하는지 보는 분석 실험(마스킹·어텐션)을 담는다.

대상 WAM 은 세 계열이다.

| WAM | 위치 | 프로세스 |
|---|---|---|
| starVLA WM4A (`WanPI/OFT/GR00T`, `CosmoPredict2PI/OFT/GR00T`) | `third_party/starVLA` | in-process |
| LDA-1B | `third_party/LDA-1B` | in-process |
| cosmos-policy | `third_party/cosmos-policy` | **out-of-process (env 격리 필수)** |

## 시작하기

```bash
git clone --recurse-submodules git@github.com:kimhyeonejun/TTT_world.git
cd TTT_world
# 이미 클론했다면: git submodule update --init --recursive

bash scripts/setup_envs.sh            # env A: starVLA + LDA + ttt 본체
pytest tests/ -q                      # 엔진 회귀 테스트 (GPU 불필요)
```

체크포인트·데이터셋·실행 산출물은 레포 밖에 두고 심볼릭 링크로 연결한다
(`pretrained/`, `datasets/`, `results/`, `logs/` 는 git 에 들어가지 않는다).
LDA 가중치는 `scripts/download_lda_weights.sh`, RoboCasa-GR1 시뮬레이터 env 는
`scripts/setup_robocasa_gr1_env.sh` 로 준비한다.

---

## 설계 원칙

1. **`third_party/` 는 read-only.** 세 레포 전부 submodule 이다. 직접 수정하지 않는다.
   수정이 필요하면 `ttt/` 에서 감싼다.
   (선행 사례: LDA-1B 는 starVLA 를 하드포크해서 `lda/` 로 rename 했고, 그 결과
   포크 이후 upstream 에 추가된 `WM4A/` 계열이 통째로 빠져 있다.)
2. **스키마를 새로 만들지 않는다.** 관측/행동은 starVLA 의 raw example dict
   (`{"image", "lang", "state", "action"}`) 를 그대로 쓴다. 새 스키마를 만들면 세 레포와 전부 어긋난다.
3. **TTT 알고리즘은 모델을 모른다.** `ttt/engine`, `ttt/objectives` 는 모델 무관.
   모델을 아는 코드는 `ttt/adapters/` 안에만 있다.

## 구조

```
ttt/
├── adapters/        WAM 별 어댑터 — 모델을 아는 유일한 곳
│   ├── base.py        ★ WamAdapter 계약 (이 레포의 핵심 설계 산출물)
│   ├── starvla_wm4a.py
│   ├── lda.py
│   ├── cosmos_policy.py / remote.py
│   └── registry.py
├── engine/          TTT 알고리즘 (모델 무관, 구현 완료)
│   ├── ttt_engine.py    적응 스케줄 · 옵티마이저 · 되돌리기 · 발산 가드
│   ├── param_selection.py  norm / lora / action_head / backbone_last_n / full
│   └── buffer.py        롤아웃 버퍼 (지연된 supervision 처리)
├── objectives/      label 없는 test-time objective
├── analysis/        마스크 생성 (시간 분산 맵, 프레임별 움직임 마스크)
├── envs/            세그멘테이션 기반 마스킹 GR1 env
├── serve/           격리 env 용 worker + RPC, 마스킹 정책 서버
├── eval/            벤치마크 롤아웃 훅
└── configs/
third_party/         submodule 3개 (read-only)
experiments/         실험 .py (probe_*, attn_*, fig_*)
scripts/             셋업 · SLURM 제출 · 집계
docs/                결과 문서, LaTeX 표 (docs/tables/)
tests/
```

---

## ★ WAM 별 TTT 준비도 (upstream 코드 실측)

TTT 는 test time 에 label 없이 계산되는 loss 가 있어야 성립한다. 세 WAM 은 이 지점에서 크게 다르다.

| | test-time objective | 상태 | 근거 |
|---|---|---|---|
| **LDA-1B** | ✅ 있음 | **A100 실측 확인** | 전 샘플 `assigned_task="video_gen"` 으로 `forward()` 하면 `total_loss == obs_loss` 만 남는다 (`action_loss=0.000000`, `loss.requires_grad=True`). 구현: `LdaAdapter.ttt_loss`. 상세: [docs/lda_smoke_results.md](docs/lda_smoke_results.md) |
| **cosmos-policy** | ✅ 있음 | 미검증 | 비디오 확산 모델을 policy 로 파인튜닝한 구조라 미래 프레임 예측 objective 를 원래 갖고 있음 |
| **starVLA WM4A** | ❌ **없음** | 코드 확인 | 6종 전부 `forward()` 가 `{"action_loss"}` 하나만 반환. 월드모델 백본은 hidden state 추출기로만 쓰이고 생성 loss 는 upstream 이 TODO 로 비워둠 |

```python
# third_party/starVLA/starVLA/model/modules/world_model/Wan2.py:361
self.loss = loss  # TODO if you want to add loss for image reconstruction
                  # or other auxiliary objectives, you can include it here
```

→ WM4A 계열에 TTT 를 걸려면 objective 를 직접 붙여야 한다.
`ttt/objectives/latent_forecast.py`(백본 동결 + forecasting head 추가) 또는
`ttt/objectives/action_consistency.py`(augmentation 간 액션 일관성) 중 선택.

### 또 하나의 제약: 추론 경로에는 gradient 가 안 흐른다

WM4A 6종과 LDA 의 `predict_action()`, 그리고 LDA 의 `video_gen()` 은 전부
`@torch.inference_mode()` 다 (`MMDiT_ActionHeader.video_gen` 은 `@torch.no_grad()` 까지
이중). inference_mode 안에서 만들어진 텐서는 **이후 autograd 에도 쓸 수 없다.**
따라서 어떤 objective 도 그 위에 얹을 수 없고, 반드시 `forward()` 를 타야 한다.

### 세 번째 제약: `obs_horizon > 1` 인 모델은 예측에도 히스토리가 필요하다

LDA-robocasa 는 `obs_horizon=2` 라 `predict_action` 에도 과거 프레임이 있어야 한다.
그래서 계약이 `predict_action(example, window)` 다 — 엔진이 롤아웃 윈도우를 함께 넘긴다.
`_stack_history()` 를 예측과 loss 양쪽이 공유해서 train/test 불일치를 막는다.

---

## 분석: LDA-1B 는 관측의 어디에 의존하는가

TTT 로 무엇을 적응시킬지 정하기 전에, RoboCasa-GR1 에서 LDA-1B 의 입력을 부분적으로
가려 성공률이 어떻게 변하는지 쟀다. 모든 수치는 논문 프로토콜(24 tasks × 51 trials)이다.
표 원본은 `docs/tables/` 에 있고 `scripts/make_latex_tables.py` 로 다시 만든다.

**재현.** 마스킹 없이 평균 **52.5%** (논문 55.4%, −2.9pp). → `docs/tables/reproduction.tex`

**부위별 마스킹** (MuJoCo 세그멘테이션으로 픽셀 단위 마스크, `ttt/envs/masked_gr1.py`).
단일 부위를 지워도 −1.4 ~ −3.0pp 에 그친다. → `docs/tables/mask24.tex`

| 가린 영역 | 면적 | 성공률 | Δ |
|---|---:|---:|---:|
| 없음 | 0.0% | 52.5 | — |
| 로봇 (팔 + 손) | 17.4% | 50.0 | −2.5 |
| 손만 | 15.3% | 49.7 | −2.8 |
| 팔/몸통만 | 2.4% | 51.1 | −1.4 |
| 타깃 물체 | 2.3% | 49.5 | −3.0 |

**프레임별 움직임 마스킹** (`ttt/analysis/masking.py:frame_motion_masks`). 정책이 받는
[과거, 현재] 프레임 쌍의 밝기 차로 매 관측마다 유효 픽셀을 같은 면적(33.9%)의
static / dynamic 으로 나눈다. 움직이는 영역을 지우면 성공률이 무너진다. 3 시드 평균.
→ `docs/tables/framemask24.tex`

| 조건 | 성공률 |
|---|---:|
| 없음 | 49.4 ± 1.5 |
| static 가림 | 45.6 ± 2.4 |
| dynamic 가림 | **13.9 ± 1.5** |

위 두 표는 가린 영역을 가우시안 블러(σ=12)로 채운 결과다. 블러는 저주파(색·위치)를
남겨 정보가 새므로, 이후 실행은 완전 차폐(`TTT_MASK_FILL=black`, 기본값)를 쓴다.
채움 방식 비교는 `experiments/probe_mask_fill_choice.py`.

**어텐션.** `experiments/attn_stage_{a,b}_*.py` 는 같은 장면에서 VLM(Qwen3-VL) 과
MM-DiT 의 어텐션을 뽑아 마스킹 전후를 비교한다. DiT 의 민감도는 깊이에 따라 단조
증가한다 (블록 0: 0.006 → 블록 15: 0.22).

### 실행

```bash
sbatch scripts/eval_all_tasks.sbatch           # 재현 (마스킹 없음)
sbatch scripts/eval_mask_all_tasks.sbatch      # 부위별 마스킹
sbatch scripts/eval_dynmask_all_tasks.sbatch   # 프레임별 static / dynamic
bash   scripts/summarize_robocasa_eval.sh      # 결과 집계
```

부위별 마스킹 env 는 `simulation_env.py` 를 고치지 않고 env 이름으로 고른다:

```bash
--args.env_name "ttt.envs.masked_gr1:gr1_masked/<TASK>_<ROBOT>_Env__<target>"
# target: robot | arm | hand | object | distractor  (+ _shuffled: 면적만 맞춘 대조군)
```

---

## 환경

**env 는 두 개로 나뉜다. 하나로 합치려 하지 말 것.**

| | torch | transformers | numpy | 관리 |
|---|---|---|---|---|
| starVLA + LDA-1B | 2.6.0 / tv 0.21.0 | 4.57.0 | 1.26.4 | pip |
| cosmos-policy | 2.7.0 또는 2.9.0 | 4.57.1 | **≥2.0 (override)** | uv + docker |

starVLA 와 LDA 는 LDA 가 starVLA 포크라서 핀이 동일하다 (`av` 만 12.3.0 vs 15.0.0).
cosmos-policy 만 절대 안 섞이므로 `ttt/serve/worker.py` 로 프로세스를 분리한다.

```bash
# env A: starVLA + LDA + ttt 본체
conda create -n ttt-world python=3.10 && conda activate ttt-world
pip install -r third_party/starVLA/requirements.txt
pip install -e .

# env B: cosmos-policy (third_party/cosmos-policy/SETUP.md 의 docker/uv 절차를 따른다)
#   그 안에서 worker 를 띄우고
python -m ttt.serve.worker --adapter cosmos_policy_local --checkpoint <ckpt> --port 5599
#   env A 에서 RemoteAdapter 로 붙는다
```

## 사용

```python
from ttt.adapters import build_adapter
from ttt.adapters.base import AdaptSpec
from ttt.engine import TTTConfig, TTTEngine
from ttt.eval import run_suite

adapter = build_adapter("lda", checkpoint="/path/to/ckpt.pt")
engine  = TTTEngine(adapter, TTTConfig(
    schedule="every_k_steps", every_k=5, lr=1e-4,
    adapt=AdaptSpec(scope="norm"),
    reset="per_episode",      # ★ 에피소드 간 drift 방지
))
results = run_suite(engine, episodes, obs_to_example)
```

기본 설정은 `ttt/configs/ttt_default.yaml`. `lr=1e-6` 은 LDA(scope=norm)에서 갱신량이
float 정밀도 아래로 내려가 사실상 무동작이므로 `1e-4` 부터 시작한다.

> **`reset="per_episode"` 를 함부로 끄지 말 것.** TTT 구현에서 가장 흔한 버그가
> 에피소드마다 파라미터를 건드려 놓고 되돌리지 않아 적응 효과가 누적되고 평가가
> 오염되는 것이다. `tests/test_engine.py` 가 이 동작을 회귀 테스트로 잡는다.

## 현재 상태

구현 완료 (더미 회귀 테스트 6/6 + LDA 실모델 A100 검증):
- `WamAdapter` 계약, 어댑터 레지스트리
- TTT 엔진 — 스케줄 / 파라미터 선택 / 옵티마이저 / 에피소드 되돌리기 / 발산 가드
- 롤아웃 버퍼 (지연된 supervision)
- 격리 env RPC (worker + RemoteAdapter)
- 벤치마크 롤아웃 훅
- **`LdaAdapter`** — `predict_action` / `ttt_loss` 실동작. 공개 체크포인트의 저자 경로도
  `make_local_checkpoint_view()` 가 자동 처리. `scripts/smoke_lda.sbatch` 로 재현 가능
- 마스킹 분석 파이프라인 (세그멘테이션 env, 프레임별 움직임 마스크, 마스킹 정책 서버)

미구현 (`NotImplementedError` + 파일 안에 구현 지침 TODO):
- `LatentForecast` — WM4A hidden-state 경로 연결
- `ActionConsistency` — grad 가 흐르는 액션 경로
- cosmos-policy worker 쪽 로컬 어댑터

```bash
sbatch scripts/smoke_lda.sbatch     # LDA 실모델 검증 (A100 1장, ~1분)
pytest tests/ -q
```

## License

MIT — [LICENSE](LICENSE). `third_party/` 의 각 submodule 은 각자의 라이선스를 따른다.
