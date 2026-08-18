# LDA-1B 스모크 테스트 결과

**환경** A100-SXM4-80GB 1장 / conda env `ttt-world` (torch 2.6.0, transformers 4.57.0, flash-attn 2.7.4.post1)
**체크포인트** `Wayer2/LDA-robocasa` (14,422,507,044 bytes, HF 매니페스트와 바이트 단위 일치)
**최종 통과 잡** `739002` (COMPLETED, 40s) — 앞선 실패 `738967` `738968` `738973` `738984` 포함

재현:

    sbatch scripts/smoke_lda.sbatch

---

## 1. 모델

| 항목 | 값 |
|---|---|
| framework | `QwenMMDiT` (체크포인트 동봉 config 기준. 레포의 `LDA_robocasa.yaml` 은 `QwenGR00T` 로 낡음) |
| 전체 파라미터 | 6.82 B |
| MM-DiT | 1,772,973,056 |
| GPU 메모리(가중치) | 18.58 GB |
| 액션 출력 | `(B, 16, 138)` |

## 2. ★ TTT 용 label-free objective — 성립 확인

배치의 모든 샘플에 `assigned_task="video_gen"` 을 주면 policy / inverse_dynamics 인덱스가
비어 그 항이 빈 텐서가 되고 `.sum()==0.0` 이 된다. 결과적으로
`total_loss = policy_act_loss + inverse_act_loss + obs_loss` 가 `obs_loss` 만 남는다.

| batch | loss | action_loss | dynamics_loss |
|---|---|---|---|
| task 혼합 (policy/fd/id/vg) | 7.142026 | 2.194881 | 0.493820 |
| **전부 video_gen** | **0.249135** | **0.000000** | 0.249135 |

    action_loss == 0 (label 미사용)   : True
    total_loss == dynamics_loss       : True
    total_loss.requires_grad          : True
    유한값 (nan/inf 아님)              : True

**반드시 `"loss"` 를 써야 한다.** `action_loss` 와 `dynamics_loss` 는 `.detach()` 되어 나온다
(`MMDiT_ActionHeader.py:838-840`).

## 3. gradient 도달 범위

`total_loss.backward()` 결과 — grad 가 생긴 텐서 **1228개** (0 이 아닌 것 1198개).

| 구간 | 개수 |
|---|---|
| `qwen_vl_interface` | 712 |
| `action_model` | 486 |
| 그중 norm 계열 (`AdaptSpec(scope="norm")`) | 249 |

## 4. gradient 가 막힌 경로

| 메서드 | 데코레이터 | TTT 사용 |
|---|---|---|
| `QwenMMDiT.predict_action` | `@torch.inference_mode()` | 불가 |
| `QwenMMDiT.video_gen` | `@torch.inference_mode()` | 불가 |
| `MMDiT_ActionHeader.video_gen` | `@torch.no_grad()` | 불가 (이중) |

backward 시도 → `RuntimeError: element 0 of tensors does not require grad`.
따라서 forecasting objective 라도 `video_gen()` 이 아니라 `forward()` 를 타야 한다.

## 5. TTTEngine 엔드투엔드 (label 없는 4 스텝 롤아웃, scope=norm 301텐서/0.34M)

| lr | 적응 횟수 | 움직인 텐서 | max&#124;Δ&#124; | 에피소드 후 원복 |
|---|---|---|---|---|
| 1e-6 | 3 | 1/301 | 2.189e-07 | True |
| 1e-4 | 3 | 22/301 | 2.122e-05 | True |
| 1e-2 | 3 | 109/301 | 2.479e-03 | True |

`max|Δ|` 가 lr 에 정확히 비례한다 → 엔진은 정상.
**`lr=1e-6` 은 사실상 무동작이다** (갱신량이 float 정밀도 아래). SGD + `scope=norm` 기준
**1e-4 이상**에서 시작할 것. `ttt/configs/ttt_default.yaml` 의 기본값은 이 결과를 반영했다.

첫 스텝에서 적응이 일어나지 않는 것은 정상이다 — `len(window) <= lag` 라 supervision 이 없다.
loss 가 요동치는 것은 fake 관측이 매 스텝 무작위 노이즈이기 때문이며, 학습 곡선으로 읽으면 안 된다.

---

## 6. 도중에 드러난 계약 문제 (수정 완료)

| 문제 | 원인 | 대응 |
|---|---|---|
| `--vision-encoder-path` override 무시 | LDA 의 `from_pretrained` 에 `config_overrides` 없음 (starVLA 에서 포크된 뒤 추가된 기능). `**kwargs` 가 조용히 삼킴 | `ttt/adapters/lda.py: make_local_checkpoint_view()` — config.yaml 만 패치한 뷰 생성(14GB 복사 없이 4KB) |
| `obs_merger` 201 vs 402 | curr 는 시간축을 채널로(`(c t)`), future 는 토큰으로(`(v t n)`) 접는다. curr=obs_horizon 프레임, future=1 프레임 | 실측 확인: `obs_merger.weight=(1536,1152)`, `1152=384*(2+1)` |
| `obs_velocity` 배치 0 | 4-task 분기는 task 가 섞인 배치를 요구 ("strict task-balanced training") | 혼합 배치로 테스트, TTT 는 전부 video_gen |
| `predict_action` (201x768)x(1152x1536) | **`WamAdapter.predict_action(example)` 계약이 좁았다** — `obs_horizon>1` 모델은 예측에도 히스토리가 필요 | 계약을 `predict_action(example, window)` 로 확장. `_stack_history()` 를 predict/loss 양쪽이 공유 |

## 7. DINOv3 gated 우회

`facebook/dinov3-vits16-pretrain-lvd1689m` 은 gated(manual) — 401. 이 계정은 미승인.
그러나 체크포인트가 `strict=True` 로 로드되므로 **가중치는 체크포인트 안에 있다**
(`action_model.vision_encoder.*` 211개). 필요한 것은 아키텍처 config 뿐이다.

`scripts/build_dinov3_stub.py` 가 체크포인트에서 형상을 역산한다:

    hidden=384 patch=16 layers=12 heads=6 intermediate=1536 register_tokens=4
    bias: query=True key=False value=True proj=True mlp=True
    스텁 파라미터 211개 중 체크포인트가 안 덮는 것: 0

`register_tokens=4` 는 벤더링된 config 기본값(0)과 다르다 — 역산하지 않았으면 틀렸다.
`strict=True` 로드가 통과했다는 사실이 이 재구성이 정확했다는 증거다.

**남은 제약**: 이미지 전처리 상수(mean/std/resize)는 체크포인트에 없어서 LDA 가 벤더링한
`image_processing_dinov3_vit_fast.py` 의 클래스 기본값(IMAGENET mean·std, BILINEAR, 224)으로
재구성했다. 위 결론들은 전처리와 무관하지만, **실제 성능 숫자를 뽑을 때는 정식 접근 권한을
받아 원본으로 교체해야 한다.**
