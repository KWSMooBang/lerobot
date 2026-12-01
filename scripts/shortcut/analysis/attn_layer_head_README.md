# T038 — action expert attention, 층 18 × head 8 그대로 (LIBERO-Goal · Spatial · Object)

예전 overlay·attention 분석(T021, cand31, basket, libero3, T036)은 head 8개를 평균하고 층을 초반 0–5 / 중반 6–11 / 후반 12–17 로 묶었다. 여기서는 **평균·묶음 없이 층 × head 하나하나**를 본다.

- 에피소드 36개: Goal(train10)·Spatial·Object 30 task 마다 성공 1개(성공한 init 중 가장 작은 것) + 실패 전부. 실패 6개 = Goal G1 i9, G3 i2, G4 i8 · Spatial S4 i4, S5 i0 · Object O8 i6. 목록 `episodes.csv`, 결과 파일 목록·검증 값 `index.csv`.
- 방법: T021 replay 입력(정책이 본 360² 이미지·state·지시문)을 pi05 에 다시 넣고 원래 잡음(`torch.manual_seed(episode seed)`, 호출마다 1번 뽑기)으로 재생 (T028 `rich_extract.py` 와 같은 경로). VGI-102 GPU 1.
- 스크립트: branch `exp/sc-attn-layer-head`, `scripts/shortcut/analysis/attn_layer_head.py` (select / extract / check), `attn_layer_head_figs.py` (그림). GPU 실행 스크립트·로그 `logs/`.
- 원자료(층 × head patch attention): `/data0/woosung/datasets/VLA-shortcut-exps/cache/t038_attn_layer_head/<suite>/<task>/i<NN>_<outcome>.npz` (1.19 GB)

## 원자료 키 (에피소드마다 npz, C = 호출 수 28–30)

| 키 | 모양 | 뜻 |
|---|---|---|
| `patch` | (C, 10, 18, 8, 512) f16 | denoising 단계 × 층 × head 별, action query 50개 평균 attention 이 agentview patch 256개(0–255)·wrist patch 256개(256–511)에 가는 확률. 각 256 = SigLIP 16 × 16, row-major |
| `mass` | (C, 10, 18, 8, 7) f32 | 같은 것을 입력 종류 7개(agentview, wrist, BOS, instruction, state, template, action)로 합한 몫 |
| `cam3_mass` | (C, 10, 18, 8) | 빈 세 번째 카메라 256 key 로 가는 몫. **36개 전부 0** (mask 됨) → 그림에서 뺌 |
| `attn_mass`, `attn_head`, `attn_img` | T021 정의 | 검증용 (기존 키와 같은 계산) |
| `act_pred`, `t`, `seg_ntok`, `meta` | | 실행 action, env step, 종류별 key 수, 정보 |

## 폴더

`<suite>/<task>/i<NN>_<success|fail>/`
- `1_mass_layer_head.png` — 입력 종류별 heatmap 7개
- `1b_mass_layer_head_phase.png` — 같은 것을 잡기 전 / 잡기→놓기 / 놓은 뒤 로 나눔
- `2_mass_time.png` — 입력 종류(줄 7) × head(칸 8), 칸마다 층 × 호출 heatmap
- `3_overlay_<agentview|wrist>_c<호출>_<시점>.jpg` — 핵심 호출 5개에서 18 × 8 overlay 격자
- `4_overlay_<agentview|wrist>.mp4` — 호출 1번 = 1 프레임, 3 fps, 같은 격자 (h264 / yuv420p / CRF 28 / faststart, 808 × 1864)
- 실패 에피소드만: `5_diff_vs_success.png`, `5_side_<cam>_<k>_<시점>.jpg` (왼쪽 같은 task 성공 | 오른쪽 실패)

`summary/` — 36개 평균(전체·suite 별) `mass_layer_head_mean.png`, 에피소드 사이 표준편차 `mass_layer_head_std.png`, 실패 6개의 실패 − 성공 `fail_minus_success_all.png`, 수치 `stats.json`.
`checks.json` — 검증 값(에피소드별). `episodes.csv`, `index.csv`.

## 그림 읽는 법

**공통**: 값은 action query 50개(=예측할 action 50 step)의 attention 이 어디로 가는지의 **몫**이다. 한 층·한 head 에서 7 종류의 몫을 더하면 1(100%). denoising 10 단계와 query 50개는 평균했다.
입력 종류: agentview·wrist = 카메라 patch 각 256개 / BOS = 문장 시작 토큰 1개 / instruction = 지시문 단어 / state = 숫자로 쓴 로봇 상태 / template = "Task: … , State: …;\nAction:" 의 고정 글자 / action = action 토큰끼리.

**1 · 1b (layer × head heatmap)**: 줄 = expert 층 L0(위)–L17(아래), 칸 = head H0–H7. 색 = 그 칸의 몫(호출 전체 평균), 흰색 0 → 진한 파랑 최대. **색 범위는 패널(입력 종류)마다 따로**라서 패널끼리 색 비교 말고 칸 안 숫자(%)로 비교. 제목의 mean = 144 칸 평균(= head 평균·층 평균한 예전 값). 1b 는 같은 열(입력 종류) 안에서 색 범위 공유. grasp 가 없는 에피소드(서랍 열기·켜기 같은 task, 대부분의 실패)는 시기 대신 에피소드를 3등분했다(그림 제목에 표시).

**2 (시간)**: 칸 하나 = head 하나, 그 안 가로 = 정책 호출(시간), 세로 = 층(위 L0). 같은 줄(입력 종류) 안에서는 색 범위 공유(99.5 백분위). 빨간 실선 = 잡기 호출, 빨간 점선 = 놓기 호출 (T025 이벤트, manifest `grasp_call`/`release_call`).

**3 · 4 (overlay 격자)**: 타일 하나 = 층 하나 × head 하나가 그 호출에서 그 카메라 이미지의 어디를 보는지. 맨 위 오른쪽 작은 그림은 원본 프레임, 왼쪽 글자는 suite/task/init/결과, 지시문, 카메라·호출(env step = 호출 × 10), grasp/release 호출.
- 색(inferno)은 **타일마다 따로** 그 타일 patch 의 97번째 백분위로 나눠 칠했다(cand31 과 같은 방식). 그래서 거의 안 보는 head 도 밝게 보인다 → **타일 왼쪽 위 %** 가 그 head 의 attention 중 이 카메라 256 patch 로 간 몫이다. 1% 미만 타일의 무늬는 사실상 의미 없음(대부분 고정 위치 patch). 양은 % 로, 위치는 색으로 읽을 것.
- 이미지는 정책이 본 upright 360² 프레임(SigLIP 224² 로 줄여 넣음) 그대로, 뒤집기 없음 (T036 방향 검증과 같음).
- 핵심 호출 5개: grasp·release 가 있으면 start(0) / pregrasp(grasp−1) / grasp / carry(잡기·놓기 중간) / release. grasp 만 있으면 carry = grasp+3, 마지막 = last. 없으면 0 / 25% / 50% / 75% / 마지막.

**5 (성공 vs 실패)**: `5_diff_vs_success.png` = 실패 − 성공(같은 task, 성공 init) 의 layer × head 몫 차이, %p. 빨강 = 실패에서 더 많이, 파랑 = 더 적게, 흰색 = 같음. 색 범위는 패널마다 ±최대 |차이|. 윗줄 = 호출 전체 평균, 아랫줄 = 첫 5 호출(아직 행동이 크게 갈라지기 전; 단 init 이 달라 장면은 처음부터 다름). `5_side_*` = 같은 시점의 성공 격자(왼쪽) | 실패 격자(오른쪽). 실패에 grasp 이벤트가 있으면(S4 i4, O8 i6) 각자의 이벤트로 시점을 맞추고, 없으면 성공 쪽 시점과 **같은 호출 번호**를 쓴다(제목에 표시).

**예전 층 묶음 overlay 와 비교하는 법**: 예전 "초반 L0–5" 칸 = 이 격자의 L0–L5 줄 48 타일(정규화 전 값)을 평균한 것; 중반 = L6–11, 후반 = L12–17. 즉 예전 칸은 몫이 큰 몇 head(예: agentview 는 L3–4 H0, L7–8 H7)가 거의 정하고, 나머지 head 의 무늬는 거의 안 보였다. 예전 칸 위 % = 그 48 타일 % 의 평균. 이번 재생 값을 그렇게 평균하면 예전 `attn_img` 와 r ≥ 0.99994 로 같다(아래 검증).

## 검증 (`checks.json`)

- **T028 rich_acts 와 비교**: 같은 기계(4090)·같은 코드 경로라 action 차이 0, `attn_head` 최대 차이 3.6e-7, `attn_img`(head 평균·층 묶음으로 다시 계산) r = 1.000000, 최대 차이 1.6e-5 (f16 반올림).
- **T021 원래 추출(A100) 과 비교**: `attn_img` r 최소 0.99994 (중앙 0.99996), `attn_head` r 최소 0.999995 (최대 차이 0.025), `attn_mass` r 최소 0.999997. 기존 T021 `attn_img` 의 세 번째 카메라 부분도 0.
- 두 기존 추출끼리도 같은 수준으로 일치(`attn_head` r ≥ 0.999995).
- **기록된 action 과 비교**: 호출마다 실행한 10 step 중 97.5–100% (중앙 100%) 가 0.05 이내, 최대 차이 중앙 0.011. 최대 차이가 큰 에피소드 5개(G10 i0 0.37, S4 i4 0.12, S5 i0 1.69, O4 i0 1.82, O8 i6 1.98)는 한두 step 에서 gripper 부호(−1↔+1)가 바뀐 경우로, T028 이 같은 에피소드에서 낸 값과 같다 (A100 원래 실행 vs 4090 재생 수치 차이).
- 한 층·head 의 7 종류 몫 합 = 1 ± 1.2e-3, 빈 세 번째 카메라 몫 = 0.

## 비용

- GPU: VGI-102 GPU 1, 모델 로드 포함 wall 403 s ≈ **0.11 GPU-h** (에피소드 계산만 0.044 GPU-h, 에피소드당 4–5 s). 상한 0.5 GPU-h 이내. GPU 0 사용 안 함.
- 디스크: 원자료 1.19 GB (/data0), 그림·영상 0.45 GB (/outputs). CPU 그림 생성 8 worker 83 s.

## 관찰 (36 에피소드, 탐색적)

1. **head 분업은 task·suite 와 거의 무관하게 고정**: suite 별 평균 지도(`summary/mass_layer_head_mean.png`)가 세 suite 에서 거의 같다.
   - agentview 를 주로 읽는 head: **L3–4 H0** (52–66%), **L7–8 H7** (35–44%), L0 H2·H4 (30–40%). 나머지 대부분은 < 10%.
   - wrist: **L0 H6** (81%), **L2 H7** (70%), **L13 H3** (79%), **L14 H0–H1** (54–70%), L8 H2 (64%), L5 H3·H5 (60%). wrist 를 보는 head 가 agentview 보다 훨씬 많고 층 전체에 퍼져 있다.
   - instruction: 거의 **L16 H3 하나**(평균 71%; 다른 칸은 대부분 < 10%). template: L11 H0·H7 (60%), L5 H7 (71%). state: L6 H2 (42%). BOS(attention sink): L0–1 의 거의 모든 head, L11 H1·H2·H6. L15–17 은 거의 action 토큰끼리.
   - 그래서 예전의 head 평균 "instruction 3%" 는 "모든 head 가 조금씩" 이 아니라 "한 head 가 주로" 였다.
2. **지시문 head L16 H3 의 몫은 Goal 에서 task 마다 크게 다르다**: Spatial 0.71–0.89, Object 0.75–0.89 로 고른데, Goal 은 0.05(G1 서랍 열기)–0.96. G1 은 이 head 가 거의 지시문을 안 보고(호출 대부분 0–0.2) template·wrist 로 간다.
3. **실패 중 "잡지 못하고 헤매는" 실패(G3 i2, G4 i8, S5 i0)는 같은 head 들이 같은 방향으로 바뀐다**: L12 H4 가 wrist → action 으로(+32–+52 %p action, wrist −36–−50 %p), L13 H4 의 BOS 몫 ↓(−17–−36 %p; 실패 6개 모두 −9 이하), L6 H2 state ↑(+8–+17 %p), 지시문 head L16 H3 ↓(G4 −49, S5 −30 %p). 이 셋은 144 × 7 칸 중 229–257 칸이 성공 30개의 범위 밖. 반면 잡고 놓기까지 한 실패(S4 i4, O8 i6)는 성공과 거의 같다(범위 밖 15–36 칸). 또 다른 미잡기 실패 G1 i9 (서랍 열기) 는 같은 방향이지만 약하다(L12 H4 wrist −12, action +10 %p). 다만 n=6 이고, 헤매는 실패는 장면·행동 자체가 성공과 달라서 이 차이가 원인인지 결과인지(로봇이 물체를 못 잡은 상태라 wrist 에 볼 게 없음)는 이 자료로 구분할 수 없다.

## 다시 만들기

```bash
source /workspace/VLA-shortcut-exps-kubectl/env.sh   # $PY
cd <worktree exp/sc-attn-layer-head>
$PY scripts/shortcut/analysis/attn_layer_head.py select
logs/run_gpu.sh                                         # GPU 1, flock, 이미 있는 npz 는 건너뜀
$PY scripts/shortcut/analysis/attn_layer_head.py check
$PY scripts/shortcut/analysis/attn_layer_head_figs.py --workers 8
```
