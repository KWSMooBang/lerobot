# T047 — denoising step 별 action expert attention (LIBERO Goal · Spatial · Object · Long)

pi05 (`lerobot/pi05_libero_finetuned`)는 action 을 한 번에 내지 않고, 순수 noise 에서 시작해 **10 번 고쳐 가며**(denoising step) 만든다.
이 폴더는 그 10 step 동안 action expert 의 attention 이 **어디로 옮겨 가는지**를 네 가지로 본다.

1. **head × step**: 어떤 head 가 step 에 따라 역할을 바꾸나
2. **상황별 step 곡선**: suite · 시기(잡기 전 / 옮기는 중 / 놓은 뒤) · cand31 결과(new / trained / nothing)
3. **step 별 이미지 overlay**: 이른 step 은 물체·목적지를, 늦은 step 은 gripper 를 보나
4. **동작이 정해지는 step**: 중간 예측 action 이 언제 최종 action 에 붙나, 그때 attention 이 같이 바뀌나

- 코드: branch `exp/sc-denoise-attn`, `scripts/shortcut/analysis/`
  - `denoise_attn.py` (select / extract / check)
  - `denoise_attn_agg.py` (에피소드별 요약)
  - `denoise_attn_figs.py` (그림 · 표 · numbers.json)
  - `denoise_attn_common.py` (공통 정의)
- 원자료: `/data0/woosung/datasets/VLA-shortcut-exps/cache/t047_denoise_attn/` (16.6 GB, 에피소드 하나에 npz 하나; `agg/agg.npz` = 요약)
- 실행 스크립트·로그: `logs/` (`run_gpu.sh`, `extract.log`, `extract.jsonl`)

## 에피소드

| 묶음 | 에피소드 | call 수 | 비고 |
|---|---|---|---|
| Goal train10 | 100 (성공 97) | 30 / ep | T028 `goal/ours-goal-custom-train10` |
| Spatial train10 | 100 (성공 98) | 28 | `libero3/ours-spat-custom-train10` |
| Object train10 | 100 (성공 99) | 28 | `libero3/ours-obj-custom-train10` |
| Long train10 | 100 (성공 97) | 52 | `libero3/ours-l10-custom-train10` |
| Goal cand31 | 310: new 60 · trained 208 · nothing 42 | 30 | 결과 분류는 `libero_goal_composition` 과 같은 규칙 (README 표 합계 60 / 208 / 42 와 일치) |

- 합계 710 에피소드, 23,100 call. 목록: `episodes.csv` (`outcome3` 열 = success/fail 또는 new/trained/nothing)
- suite 별 그림(분석 1–4)은 **train10** 만 쓴다. cand31 은 결과별 비교(분석 2, 4)에만 쓴다.

## 재생 (Stage 1)

- **입력:** T038 과 같은 방법. 저장된 policy 입력(T021 obs npz)을 다시 넣는다.
  - noise 는 에피소드 seed 로 `torch.manual_seed` 를 걸고 call 마다 한 번씩 뽑아 그대로 재현한다.
- **장비:** VGI-102 GPU 4 (RTX 4090) 한 장, queue lock 사용
- **비용:** **0.73 GPU-h** (wall 2,612 s, 모델 로딩 포함; 에피소드 계산만 0.70 h), 디스크 **16.6 GB** (상한 3 GPU-h · 40 GB 안)

call 마다 저장한 것 (action query 50 개 평균):

| 키 | shape | 내용 |
|---|---|---|
| `mass` | (C, 10, 18, 8, 7) f32 | step × 층 × head 별, attention 이 입력 종류 7 개(agentview, wrist, BOS, instruction, state, template, action)로 가는 몫 |
| `img` | (C, 10, 18, 512) f16 | step × 층 별 patch attention (head 평균). 0–255 = agentview, 256–511 = wrist, 각 16 × 16 |
| `img_head` | (C, 10, 8, 8, 512) f16 | 같은 것의 head 별 값. 주요 이미지 head 가 있는 층 L0, L2, L3, L4, L7, L8, L13, L14 만 |
| `attn_mass`, `attn_head`, `act_pred`, `t` | | 검증용 |

### 검증 (`checks.json`) — 모두 통과

| 비교 | 결과 |
|---|---|
| action vs T028 `act_pred` (같은 4090) | 710 개 모두 **차이 0** |
| 새 `mass` 의 head 평균 vs T028 `attn_mass` | r ≥ 0.99999999999999, 최대 차이 2.4e-7 |
| 새 `mass` 의 step 평균 vs T028 `attn_head` | r ≥ 0.99999999999999, 최대 차이 3.6e-7 |
| T038 36 개: `mass` | 최대 차이 8.3e-7 |
| T038 36 개: patch (head 평균) | r ≥ 0.99999996, 최대 차이 8.7e-5 (f16 반올림) |
| T038 36 개: patch (head 별) | 완전히 같음 |
| T038 36 개: action | 차이 0 |
| 원래 run(A100)에 기록된 action | 620/710 에피소드는 모든 call 이 0.05 안. 나머지에서 최대 차이 ≈ 2 는 gripper ±1 이 뒤집힌 call (A100 vs 4090 수치 차이); 가장 나쁜 에피소드도 call 의 94 % 일치. T028 · T038 과 같은 현상 |
| 한 층·head 의 7 몫 합 | 1 ± 1.2e-3 |
| x̂(step 9) vs 최종 chunk | 최대 차이 4.8e-7 (아래 정의가 맞다는 확인) |

### 예전 그림과 일치 확인

`libero_goal_composition/5_analysis/analysis.md` §2 (Goal train10 + cand31, 410 에피소드, head 평균)와 비교:

| | 예전 (step 0 → 9) | 이번 (step 0 → 9) |
|---|---|---|
| L4 agentview | 28 → 11 % | 28.3 → 11.2 % |
| L4 wrist | 25 → 6 % | 24.9 → 6.1 % |
| L4 state | 13.5 → 3.2 % | 13.5 → 3.2 % |
| L4 action 자기 자신 | 5 → 63 % | 5.0 → 63.4 % |
| instruction (전체 층 평균) | 4.2 → 3.4 % | 4.2 → 3.4 % |
| action 자기 자신 (전체 층 평균) | 27 → 44 % | 27.3 → 43.8 % |

**일치한다.** 예전 값은 이번 데이터의 head 평균과 같다.

## 그림 읽는 법 (공통)

- **step:** denoising 의 한 번 고침
  - step 0 = 가장 noise 가 많은 첫 번째 (flow-matching 시간 t = 1.0)
  - step 9 = 마지막 (t = 0.1)
  - step k 의 t = 1 − k/10. pi05 는 t = 1 이 순수 noise 이고 t = 0 이 깨끗한 action 이다.
  - 그림 가로축의 숫자는 step 번호이고, 축 제목에 이 t 를 적었다.
- **몫(share):** 한 층·한 head 의 attention 을 입력 종류 7 개로 나눈 비율. 7 개를 더하면 100 %.
  - 입력 종류: agentview·wrist = 카메라 patch 256 개씩 / BOS = 문장 시작 토큰 / instruction = 지시문 단어 / state = 숫자로 쓴 로봇 상태 / template = "Task: … State: … Action:" 의 고정 글자 / action = action 토큰끼리.
- **층 묶음(head 평균):** L0–5 · L6–11 · L12–17 · all L = 그 층들의 8 head 평균.
- **주요 head** (T038 에서 역할이 정해진 head):

  | 역할 | head |
  |---|---|
  | 지시문 | L16 H3 |
  | agentview | L3 H0, L4 H0, L7 H7, L8 H7 |
  | wrist | L0 H6, L2 H7, L13 H3, L14 H1 |
  | state | L6 H2 |
  | template | L11 H0 |

- **선과 띠:** 선 = 에피소드 평균, 색 띠 = 에피소드를 다시 뽑아(bootstrap 1000 번) 얻은 95 % 구간.
  - 에피소드마다 먼저 call 평균을 내고, 그 다음 에피소드끼리 평균한다. 그래서 n 은 에피소드 수다.
- **색:**
  - 입력 종류: agentview 파랑, wrist 주황, BOS 청록, instruction 노랑, state 분홍, template 초록, action 보라
  - suite: goal 파랑, spatial 주황, object 청록, long 노랑
  - 시기: 잡기 전 파랑, 옮기는 중 주황, 놓은 뒤 청록
  - cand31: new 청록, trained 주황, nothing 회색, train10 파랑
  - 차이 지도: 빨강 = 늘어남, 파랑 = 줄어듦, 흰색 = 그대로
- **시기 (T025 이벤트, manifest `grasp_call` / `release_call`):** 잡기 전 = grasp call 이전, 옮기는 중 = grasp ≤ call < release, 놓은 뒤 = release 이후.
  - 잡기 이벤트가 없는 에피소드(서랍·스토브 task, 일부 실패)는 시기 그림에서 뺀다.
  - 시기가 있는 에피소드 수: Goal 66, Spatial 91, Object 100, **Long 36** (64 개는 이벤트 없음).
  - Long 의 이벤트는 **첫 번째** 물체의 잡기·놓기뿐이라, Long 의 "놓은 뒤" 에는 두 번째 물체를 집는 동작이 섞여 있다.

## 1. head × step — `figures/<suite>/1_*`, `figures/compare/1_*`, `tables/head_step_delta.csv`, `tables/head_role_flip.csv`

- **`1_delta_layer_head.png`:** 입력 종류별 패널 7 개.
  - 칸 하나 = 층(세로 L0–L17) × head(가로 H0–H7).
  - 색 = 마지막 step 몫 − 첫 step 몫, %p (빨강 = 늘어남).
  - 색 범위는 패널마다 따로라서 칸 안 숫자로 비교한다.
  - 제목의 "mean a → b" = 144 칸 평균이 step 0 → 9 에 어떻게 바뀌는지.
- **`1_key_heads_stacked.png`:** 주요 head 마다, step(가로)별로 7 종류 몫을 쌓은 막대. 막대 높이 합 = 100 %.
- **`1_key_heads_profile.png`:** 주요 head 의 주 입력 종류, 그리고 가장 많이 바뀌는 두 종류의 step 곡선 (95 % 구간).
- **`compare/1_delta_<종류>.png`:** 같은 차이 지도를 네 suite 나란히, 색 범위 공유.
- **`compare/1_key_heads_by_suite.png`:** 주요 head 의 주 종류 몫, suite 별.
- **표:**
  - `head_step_delta.csv`: suite × 층 × head × 종류 마다 step 0 몫, step 9 몫, 차이, 95 % 구간
  - `head_role_flip.csv`: head 마다 step 0 과 step 9 에서 가장 큰 종류(= 주 역할)와 바뀌었는지

## 2. 상황별 step 곡선 — `2_*`

- **`<suite>/2_types_by_step.png`:** 패널 15 개 (층 묶음 4 + 주요 head 11). 각 패널에 7 종류 몫이 step 에 따라 어떻게 변하는지.
- **`<suite>/2_phase.png`** (+ `_key_heads`, `_key_heads_b`):
  - 줄 = 입력 종류 (agentview, wrist, instruction, state, action), 칸 = 층 묶음 또는 주요 head
  - 선 = 시기 (잡기 전 / 옮기는 중 / 놓은 뒤)
- **`compare/2_suites*.png`:** 같은 배치, 선 = suite.
- **`compare/2_phase_suites.png`:** 전체 층 평균의 시기별 곡선, suite 별 한 칸씩.
- **`goal/2_outcome_cand31*.png`:** 선 = cand31 결과 (new / trained / nothing) + 기준선 train10 성공 에피소드.
- **`goal/2_outcome_new_minus_trained.png`:** new − trained 의 step 별 차이 (%p, 95 % 구간). 실선 = 전체 층, 점선 = L0–5.

## 3. step 별 이미지 — `3_*`

**점 세 개를 어떻게 찾았나 (proxy):**
- 시뮬레이터 객체 mask 는 저장돼 있지 않다. 그래서 **sim 의 agentview 카메라 행렬**(T008 `hf_libero_viz_cache/render/<suite>_t<task>.npz` 의 `P`, task 마다 하나)로 3D 위치를 화면에 투영했다.
  - gripper = 그 call 의 end-effector 위치
  - 물체 = **잡은 순간(grasp call)의 end-effector 위치** (잡기 전에는 물체가 그 자리에 있음)
  - 목적지 = **놓은 순간(release call)의 end-effector 위치**
- 투영이 맞는지는 5 개 장면 × 여러 call 에서 그림에 점을 찍어 눈으로 확인했다.
  - 저장된 프레임은 sim 화면을 180° 돌린 것이고, 카메라 행렬의 화면은 위아래만 뒤집힌 것이다. 그래서 가로만 뒤집으면 맞는다.
- wrist 카메라의 gripper 는 화면 **아래쪽 3 patch 줄**(손가락이 늘 보이는 띠, 256 patch 중 48 = 18.75 %)로 잡았다.

**그림:**
- **`<suite>/3_examples/3_example_<에피소드>_<카메라>_<groups|heads>.jpg`:** 예시 에피소드 (suite 마다 2 개, cand31 은 new · trained 하나씩).
  - 줄 = 핵심 call 5 개: 시작 / 잡기 2 call 전 / 잡기 / 옮기는 중 / 놓기
  - 칸 = (층 묶음 또는 주요 head) × step 0 · 4 · 9
  - 타일 색(inferno) = 그 타일 안에서 상대적으로 많이 보는 patch (타일마다 97 번째 백분위로 나눔)
  - 왼쪽 위 % = 그 카메라 256 patch 로 간 몫 (절대량)
  - agentview 원: 빨강 = gripper, 초록 = 물체, 파랑 = 목적지
- **`<suite>/3_phase_mean_<카메라>_<groups|heads>.png`:** 시기별(줄) 평균 attention 지도, step 0 / 4 / 9. 배경은 그 suite 첫 프레임들의 평균이다. 장면이 에피소드마다 조금씩 달라 흐리다.
- **`<suite>/3_centred_<gripper|object|destination>.png`:** "그 점을 중심에 놓고 보면 attention 이 어디 있나".
  - 각 call 의 agentview 지도(그 카메라 몫을 1 로 맞춤)를 그 점이 가운데(+) 오도록 11 × 11 patch 로 잘라 평균했다.
  - 줄 = 지도(층 묶음 4 + agentview head 4), 칸 = step 0–9. 색 범위는 줄마다 같다.
  - 위 숫자 = 가운데 3 × 3 patch 에 든 몫.
  - 물체 중심은 잡기 전 call, 목적지 중심은 옮기는 중 call 만 쓴다.
- **`<suite>/3_region_enrichment.png`:**
  - **집중도(enrichment)** = 점 주위 반지름 1.5 patch 원 안에 든 agentview attention 몫 ÷ 그 원의 면적 비율(≈ 2.7 %). 1 = 우연 수준(점선), 10 = 면적보다 10 배 많이 봄.
  - 윗줄 = 잡기 전, gripper 가 물체에서 3 patch 이상 떨어진 call (두 원이 겹치지 않게). gripper vs 물체.
  - 아랫줄 = 옮기는 중, gripper 가 목적지에서 3 patch 이상 떨어진 call. gripper vs 목적지.
- **`compare/3_target_vs_gripper.png`:** log2(물체 또는 목적지 집중도 ÷ gripper 집중도), suite 별. 0 보다 크면 gripper 보다 목표를 더 본다.
- **`<suite>/3_wrist_finger.png`:** wrist attention 중 손가락 띠에 든 몫, 시기별. 점선 = 면적 18.75 %.

## 4. 동작이 정해지는 step — `4_*`, `tables/decided_step.csv`

**정의:**
- step k 에서 모델이 보는 것은 x_k(아직 noise 가 섞인 action)이고, 내놓는 것은 속도 v_k 다.
- 그 둘로 계산한 **중간 예측 clean action** x̂_k = x_k − t_k · v_k (t_k = 1 − k/10).
  - 이 식은 pi05 의 시간 방향(t = 1 이 noise, t = 0 이 clean)에서 나온다. 명세의 "x̂₁" 과 같은 것이다.
  - 마지막 step 의 x̂(step 9)는 최종 action 과 정확히 같다.
  - 입력 x_k · v_k 는 T028 `den_x` · `den_v`.
- **거리** = x̂_k 와 최종 action 의 RMS 차이. 실제로 실행되는 앞 10 action 에 대해 계산한다.
  - 단위는 정규화된 action (MEAN_STD, 데이터셋 표준편차 1 단위).
  - 따로 계산하는 세 부분: translation(dim 0–2), rotation(3–5), gripper(6).
- **정해진 step(decided step)** = 그 step 과 이후 모든 step 에서 거리가 τ 미만인 첫 step.
  - 기본 τ = 0.05 std. 민감도로 0.025, 0.1 도 계산했다.
  - 0 = 첫 예측부터 이미 τ 안.

**그림:**
- **`<suite>/4_xhat_distance.png`:** 가로 step, 세로 거리. 선 = 시기 (점선 = 모든 call). 가로 점선 = τ 세 값.
- **`compare/4_xhat_distance_suites.png`:** 같은 것을 suite 별로.
- **`goal/4_outcome_xhat_distance.png`:** 같은 것을 cand31 결과별로.
- **`compare/4_decided_step_hist.png`:** 정해진 step 의 분포 (call 의 %), 줄 = τ, 칸 = 세 부분, 막대 = suite.
- **`<suite>/4_attention_by_decided_step.png`:** translation 이 정해진 step 으로 call 을 네 묶음(0–2 / 3–5 / 6–7 / 8–9)으로 나누고, 묶음별 attention step 곡선을 그렸다.
- **`compare/4_attention_aligned_on_decided*.png`:** "정해지는 순간 attention 이 따로 크게 바뀌나".
  - 각 call 에서 step k 로 넘어갈 때 몫이 바뀐 양을 구하고, 같은 call 들의 평균 변화량을 뺐다 (= 그 step 의 일반적인 변화를 뺀 나머지).
  - 그 값을 정해진 step 을 0 으로 맞춰 평균했다. 정해진 step 이 1–8 인 call 만 쓴다.
  - 0 근처에 뾰족한 값이 있으면 "정해지는 순간 따로 바뀜" 이다.
  - 첫 그림 = 전체 층 평균, `_key_heads` = L8 H7 · L4 H0 · L6 H2 · L13 H3.

## 관찰 (수치는 `numbers.json`)

1. **head × step: 이미지·state head 는 step 이 갈수록 action 토큰으로 넘어가고, 지시문 head 만 그대로다. 네 suite 가 같다.**
   - step 0 → 9 변화 (Goal / Spatial / Object / Long):

     | head | 변화 (%p) |
     |---|---|
     | state head L6 H2 | −25 / −26 / −30 / −24 |
     | agentview L3 H0 | −21 / −20 / −21 / −21 |
     | agentview L4 H0 | −21 / −18 / −18 / −20 |
     | agentview L7 H7 | −22 / −19 / −18 / −19 |
     | wrist L0 H6 | −23 / −21 / −24 / −22 |

   - 줄어든 몫은 대부분 action 으로 간다 (예: L6 H2 action 9 → 34 %, L7 H7 17 → 44 %).
   - **지시문 head L16 H3 은 거의 그대로다:** Goal 66 → 63 % (−2.7), Spatial −1.2, Object +0.1, Long +0.7.
   - step 0 과 9 에서 주 역할이 바뀐 head 가 suite 마다 34–36 개다. 대부분 wrist / BOS → action 이다.
     - 예: L4 H2 wrist 38 % → action 98 %, L8 H0 · L8 H3 BOS 70–82 % → action 96 % (Goal).
   - 즉 L2, L4, L6–L8 의 많은 head 는 **첫 step 에는 입력을 읽고, 마지막 step 에는 action 끼리만 본다.**
2. **상황별: step 곡선의 모양은 suite · 시기 · 결과와 무관하다. 다른 것은 높이뿐이다.**
   - 시기별 전체 층 agentview (step 0 → 9, Goal): 잡기 전 9.7 → 7.0, 옮기는 중 9.9 → 6.9, 놓은 뒤 7.8 → 5.1 %. 세 시기 모두 같은 비율로 줄어든다.
   - cand31: new − trained 차이가 모든 입력 종류에서 step 0 · 9 모두 1 %p 미만이다.
     - instruction −0.9 → −0.7 %p 로 step 에 따라 거의 일정하다.
     - 결과가 갈리는 것은 "언제(어느 step) 보느냐" 가 아니다.
3. **이미지: 이른 step 에 목표를 보다 늦은 step 에 gripper 로 옮기는 것은 L8 H7 하나뿐이다. 나머지 agentview head 는 처음부터 gripper 를 본다.**
   - L8 H7, 잡기 전 물체 집중도 step 0 → 9: Goal 6.8 → 1.8, Spatial 6.0 → 1.5, Object 5.1 → 1.5, Long 2.8 → 1.0. 같은 call 에서 gripper 집중도는 9.8 → 13.4 (Goal) 로 오른다.
   - L8 H7, 옮기는 중 목적지 집중도: Goal 4.7 → 2.0, Spatial 3.9 → 1.8, Object 4.2 → 2.1, Long 2.4 → 1.2.
   - L3 H0 · L4 H0 · L7 H7 은 모든 step 에서 gripper 집중도 10–16 배이고, 물체 · 목적지는 우연 수준(0.3–1.3)이다. step 이 가면 gripper 집중도가 조금 내려갈 뿐이다 (L4 H0 잡기 전 12.9 → 10.2, Goal).
   - 층 묶음 평균으로 보면 이 차이가 섞여서, 물체 / gripper 비가 step 에 따라 거의 변하지 않는다 (`compare/3_target_vs_gripper.png`).
   - wrist 손가락 띠 몫은 step 에 따라 거의 일정하다 (전체 층 33 → 35 %).
4. **동작이 정해지는 step: 첫 step 의 예측이 이미 최종 action 에 가깝고, 이후 거의 직선으로 붙는다. 정해지는 순간 attention 이 따로 뚝 떨어지지는 않는다.**
   - step 0 의 x̂ 와 최종 action 거리 (translation / rotation / gripper, 데이터셋 std 단위):

     | suite | 거리 |
     |---|---|
     | Goal | 0.107 / 0.145 / 0.051 |
     | Spatial | 0.107 / 0.133 / 0.056 |
     | Long | 0.086 / 0.119 / 0.059 |
     | Object | 0.044 / 0.055 / 0.027 |

     - 이 거리는 step 이 갈수록 거의 일정하게 줄어든다. 특정 step 에서 급히 줄지 않는다.
   - τ = 0.05 기준, 정해진 step 평균 (translation): Goal 4.0, Spatial 4.1, Long 2.7, Object 1.1.
     - gripper 는 call 의 85–96 % 에서 step 0 부터 이미 정해져 있다.
     - 이 숫자는 τ 에 크게 좌우된다 (translation, Goal: τ 0.025 → 7.1, τ 0.1 → 1.6). "정해지는 step" 은 기준을 고르는 문제에 가깝다.
   - 정해진 step 에 맞춰 정렬한 attention 변화:
     - 전체 층 평균: 일반 변화를 뺀 나머지가 |0.12| %p 이하. 같은 시리즈의 step 당 평균 변화량은 agentview 0.3, state 0.15, action 1.8 %p.
     - 주요 head (L6 H2 · L8 H7): 0.4 %p 이하. 같은 head 의 step 당 평균 변화량은 1.4–3.4 %p.
     - 예외로 Long 의 wrist head L13 H3 은 정해진 뒤 4 step 에 걸쳐 0.1 → 0.8 %p 로 서서히 커진다. 정해진 step(0)에서 튀는 것이 아니라 그 뒤로 천천히 쌓인다.
     - 이미지 · state attention 은 동작이 정해지는 때와 상관없이 step 을 따라 꾸준히 줄어든다.
   - cand31 의 nothing 에피소드는 첫 예측이 최종 action 에서 더 멀다 (rotation 0.19 vs new 0.14) 그리고 더 늦게 정해진다 (translation 5.4 vs new 4.4, trained 4.4, train10 4.0).

## 다시 만들기

```bash
cd <worktree exp/sc-denoise-attn>; source /workspace/VLA-shortcut-exps-kubectl/env.sh
$PY scripts/shortcut/analysis/denoise_attn.py select
/outputs/VLA-shortcut-exps/experiments/denoise_attention/logs/run_gpu.sh     # GPU 4, flock
$PY scripts/shortcut/analysis/denoise_attn.py check
$PY scripts/shortcut/analysis/denoise_attn_agg.py --workers 8
$PY scripts/shortcut/analysis/denoise_attn_figs.py --workers 8
```
