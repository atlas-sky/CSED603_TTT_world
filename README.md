# TTT-World

사전학습된 **WAM(World-Action Model)** 에 **Test-Time Training** 을 적용하기 위한 프레임워크.

대상 WAM 은 세 계열이다.

| WAM | 위치 | 프로세스 |
|---|---|---|
| starVLA WM4A (`WanPI/OFT/GR00T`, `CosmoPredict2PI/OFT/GR00T`) | `third_party/starVLA` | in-process |
| LDA-1B | `third_party/LDA-1B` | in-process |
| cosmos-policy | `third_party/cosmos-policy` | **out-of-process (env 격리 필수)** |

---

## 설계 원칙

1. **`third_party/` 는 read-only.** 세 레포 전부 submodule 이다. 직접 수정하지 않는다.
   수정이 필요하면 `ttt/` 에서 감싸거나 `patches/` 로 관리한다.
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
├── serve/           격리 env 용 worker + RPC
├── eval/            벤치마크 롤아웃 훅
└── configs/
third_party/         submodule 3개 (read-only)
experiments/ scripts/ results/ datasets/
```

---

## ★ WAM 별 TTT 준비도 (upstream 코드 실측)

TTT 는 test time 에 label 없이 계산되는 loss 가 있어야 성립한다. 세 WAM 은 이 지점에서 크게 다르다.

| | test-time objective | 상태 | 근거 |
|---|---|---|---|
| **LDA-1B** | ✅ 있음 | **A100 실측 확인** | 전 샘플 `assigned_task="video_gen"` 으로 `forward()` 하면 `total_loss == obs_loss` 만 남는다 (`action_loss=0.000000`, `loss.requires_grad=True`). 구현: `LdaAdapter.ttt_loss`. 상세: [experiments/lda_smoke/RESULTS.md](experiments/lda_smoke/RESULTS.md) |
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

# env B: cosmos-policy (SETUP.md 의 docker/uv 절차를 따른다)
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
    schedule="every_k_steps", every_k=5, lr=1e-5,
    adapt=AdaptSpec(scope="norm"),
    reset="per_episode",      # ★ 에피소드 간 drift 방지
))
results = run_suite(engine, episodes, obs_to_example)
```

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

미구현 (`NotImplementedError` + 파일 안에 구현 지침 TODO):
- `LatentForecast` — WM4A hidden-state 경로 연결
- `ActionConsistency` — grad 가 흐르는 액션 경로
- cosmos-policy worker 쪽 로컬 어댑터

```bash
sbatch scripts/smoke_lda.sbatch     # LDA 실모델 검증 (A100 1장, ~1분)
```

```bash
pytest tests/ -q
```
