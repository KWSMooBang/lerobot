# π0.5 정보 흐름 — 논문용 실험 프로토콜 (T105, 2026-12-25 고정)

결과를 보기 전에 정한 설계. 여기 없는 조건은 결과표에 "탐색"으로 따로 표시한다. 바꿀 때는 이 파일에 날짜와 이유를 적는다 (git 기록이 사전 등록 증거).

## 0. 사람 결정 (2026-12-25)

- 범위: LIBERO는 openpi 공식 pi05_libero, 다른 벤치마크도 각 벤치마크의 공식 checkpoint. "논문에 넣을 수 있을 정도로 엄밀히, 모호하면 물어볼 것."
- CALVIN: 공식 π0.5 checkpoint가 없으므로 RLinf-Pi05-CALVIN-ABC-D-SFT를 유지한다 (제3자 공개 checkpoint로 명시). 벤치마크는 1000 연쇄로 다시 잰다.
- DROID (pi05_droid): 지금은 제외하고 나중에 결정한다.
- 실험 묶음: 영역·층 (충분·필요), VLM 내부 경로, 읽는 방식 축, agentview → 손목 전달 (지시문 경로와 화면 정보 둘 다), denoising step 세분화.
- 표본: 모든 follow 쌍 × 조건당 10 episode.
- init 분리: 쌍 선별은 init/trial 0–9, 본 실험은 10–19.
- denoising: step 하나씩 (k = 0…9) + step k부터 끝까지 (k = 1…9).
- 쌍 구성: VLABench 장면 추가, LIBERO-Long 쌍 추가 (자연 2쌍 + 같은 장면의 LIBERO-90 지시문).
- 층 창: 4층 창 + 위쪽 누적 (아래 E2).
- 이동 층: attention edge 고정 (모든 쌍) + residual 재현 (같은 token 수 쌍).
- "효과 없음": B 비율 95% CI 상한 < 0.05.
- 필요조건 대조: 무작위 지시문 C로 교체 (resample ablation).
- 주 지표: 원 B 비율 (base_B와 나란히). 정규화는 보조.
- 화면 정보 실험: LIBERO는 closed-loop (쌍둥이 env), CALVIN·VLABench는 open-loop replay.
- GPU: 1, 4, 5 ("일단 1,4,5").

## 1. 모델 · 벤치마크

| 벤치마크 | checkpoint | 입력 | 재현 |
|---|---|---|---|
| LIBERO (Goal · Object · Long) | openpi `pi05_libero` (T090 연결) | agentview + 손목, 프롬프트 `<bos>{지시문}\n`, 상태 없음, chunk 10 · replan 5 | 4 suite 평균 96.40 vs 보고 96.85 |
| CALVIN ABC→D | RLinf-Pi05-CALVIN-ABC-D-SFT (제3자) | static + gripper, 같은 프롬프트 형식, 상태 없음, chunk 5 | 100 연쇄 3.49 vs 3.84 → 1000 연쇄로 다시 |
| VLABench primitive | VLABench/pi05-primitive-10task (공식) | 정면 · 측면 · 손목, 상태 없음, chunk 10 · replan 5 | track 1 0.391 vs 0.406 |

세 모델 모두 PaliGemma 18층, prefix는 [카메라1 256][카메라2 256][카메라3 256 (LIBERO · CALVIN은 빈 칸)][text]이고 양방향 attention이다. action expert는 10 Euler step 동안 층마다 prefix K/V를 읽는다. 모든 본 실험은 VGI-104에서 같은 코드로 돌린다.

## 2. 쌍

- **쌍 (A, B)**: A 과제의 초기 장면에서 지시문만 B로 바꾼 것. 로봇은 A 지시문으로 돌리고, 매 호출마다 같은 관측으로 B 지시문 prefix를 한 번 더 계산한다 (source).
- **선별 (init/trial 0–9)**: 기존 기준선을 쓴다.
  - LIBERO: B 지시문만 줬을 때 B ≥ 8/10이면 follow.
  - CALVIN: 같은 조건에서 A와 B 모두 ≥ 8/10.
  - VLABench: A와 B 모두 ≥ 4/5.
  - 선별에 쓴 init은 본 실험에서 쓰지 않는다.
- **본 실험 (init/trial 10–19)**:
  - LIBERO는 과제 init state 10–19.
  - CALVIN · VLABench는 장면이 고정이고 chunk noise seed만 trial 10–19.
  - 모든 조건이 같은 init과 같은 noise를 쓴다 (짝지은 비교). 선별된 쌍은 본 실험 결과와 무관하게 모두 보고한다 (재선별 없음).
- **쌍 집합**:
  - LIBERO Goal train follow 88 · Goal compose follow 3 · Object follow 10
  - LIBERO Long: 자연 2쌍 (LIVING_ROOM_SCENE2 과제 0 ↔ 1) + 같은 장면의 LIBERO-90 지시문을 B로 (후보 35). B 목표가 A 목표에 포함되거나 A 목표가 B 목표에 포함되는 쌍은 판정이 애매하므로 뺀다. 선별 기준은 위와 같다.
  - CALVIN 88 (fixture 48 · color 28 · direction 12)
  - VLABench: 기존 44 + track 1 생성기로 만든 새 장면에서 찾은 쌍. 과제별 결과와 과제 균형 평균을 함께 보고한다.

## 3. 판정 · 지표 · 통계

- **episode 결과**: B 목표 달성 > A 목표 달성 > 다른 학습 목표 > none (기존 스크립트 판정).
- **주 지표**: 쌍별 B 비율 (10 episode)의 쌍 평균, 집합별로.
  - 항상 같이 보고: base_B (B 지시문, 패치 없음)의 B 비율, A 비율, none 비율.
  - 보조 지표: 정규화 효과 (조건의 B 비율 ÷ 그 쌍의 base_B B 비율). base_B B = 0인 쌍은 정규화에서 뺀 수를 적는다.
- **신뢰구간**: 쌍 단위 계층 bootstrap (쌍 재표집 → 쌍 안 episode 재표집, 10,000회), 95% percentile.
- **조건 비교**: 쌍 단위 짝지은 차이의 bootstrap CI + Wilcoxon signed-rank. 실험 묶음(E1, E2, …)마다 Holm 보정을 한다.
- **"효과 없음"**: 원 B 비율의 95% CI 상한 < 0.05.
- **"충분"**: 정규화 효과의 CI 하한 ≥ 0.8은 "거의 충분", 그 외에는 값만 보고한다.

## 4. 조건 (사전 등록)

영역 이름은 벤치마크마다 다음과 같이 대응한다.

| 이름 | LIBERO | CALVIN | VLABench |
|---|---|---|---|
| img | agentview + 손목 | static + gripper | 정면 + 측면 + 손목 |
| wrist | 손목 (cam2) | gripper (cam2) | 손목 (cam3) |
| third | agentview (cam1) | static (cam1) | 정면 + 측면 (cam1 + cam2) |
| front / side | — | — | 정면 / 측면 (각각) |
| text | text 전부 (B의 mask 포함) | 같음 | 같음 |
| text_nb | text에서 BOS 뺀 것 (지시문 + 줄바꿈) | 같음 | 같음 |
| bos | BOS 하나 | 같음 | 같음 |

**E0 기준선**
- base_A: A 지시문, 패치 없음
- base_B: B 지시문, 패치 없음

**E1 영역 (action expert가 읽는 K/V, 18층 전부)**
- 충분 (그 영역만 B): img · wrist · third (· front · side) · text · text_nb · bos
- 필요 (그 영역만 A, 나머지 B): img · wrist · third · text
- 필요-resample (그 영역만 C, 나머지 B): img · wrist · third · text. C는 같은 집합의 다른 학습 지시문 (A · B 제외)이고, episode마다 seed로 고른다. LIBERO는 같은 suite의 학습 지시문, CALVIN은 같은 조건에서 base ≥ 8/10인 다른 과제, VLABench는 같은 장면의 다른 후보 지시문.
- 무작위 방향 (그 영역 K · V = A + (B − A)·Q): img · wrist. Q는 층마다 고정된 무작위 직교 행렬 (head 공간)이라, token마다 바뀌는 크기는 같고 방향만 무작위다.

**E2 층 창 (img K/V)**
- 충분: L0–3 · L4–7 · L8–11 · L12–15 · L16–17 · ≥8 · ≥12 · ≥14
- 필요 (창만 A, 나머지 B): L8–17 · L8–15 · L12–15

**E3 VLM 내부 경로**
- 지시문 → 이미지 이동 층 (모든 쌍):
  - B prefix에서 이미지 query가 text의 key/value를 A prefix의 것으로 읽게 한다 (edge freeze; 길이가 달라도 됨).
  - 창: L0–3 · L4–7 · L8–11 · L12–17 · 전 층.
  - action expert는 이미지 K/V만 B (text는 A).
- residual 재현 (같은 token 수 쌍만):
  - 지시문 token residual을 B로, 들어가는 층 s = 0…10부터 끝까지. action expert의 text K/V는 A로 고정.
  - 창: s = 0, 되돌리는 층 e + 1, e = 3 · 5 · 7 · 9 · 11 · 13.
- 지시문의 text → 손목 경로 (직접 vs 3인칭 경유):
  - action expert는 손목 K/V만 B.
  - B prefix에서 고정하는 edge: 손목←third · 손목←text · third←text · 손목←text + 손목←third.
- 화면 정보 third → 손목:
  - 장면: third 이미지에서만 대상 물체와 다른 물체의 위치를 맞바꾼다. 손목 이미지는 실제 장면.
  - 조건: 손목 K/V · third K/V · img K/V · 손목 K/V + freeze (손목←third).
  - LIBERO: closed-loop. 잡기 전 호출에서 로봇 관절을 맞춘 쌍둥이 env로 렌더링하고, 결과는 맞바꾼 물체를 처음 잡는 비율.
  - CALVIN · VLABench: replay frame에서 open-loop. 결과는 source 쪽 action 투영 (T100 방식).

**E4 읽는 방식 (img K/V, 18층)**
- key만 · value만
- 잡기 전 호출만 · 잡은 뒤 호출만 (LIBERO만, 두 손가락 접촉). CALVIN · VLABench는 돌리지 않음 (사람 결정 2026-12-25 "LIBERO에서만").
- denoising step k 하나만 (k = 0…9)
- step k…9 (k = 1…9)

## 5. 검사

- **CPU bit 검사 (실행 전)**:
  - freeze에서 참조가 자기 자신이면 → 패치 없음과 bit 동일
  - Q = I → B 패치와 같음
  - C = B → B 패치와 같음
  - text_nb ∪ bos = text
  - 모든 step = step 지정 없음
- **GPU 검사**:
  - 패치 없음과 수정한 attention 함수의 action 차이 0
  - base_B와 "모든 K/V B" (hybrid)가 같은지
- **기록**: 모든 job에 spec · seed · GPU · git sha · 시간을 남긴다. 실패한 job은 다시 돌리고 그 수를 보고한다.

## 6. 실행 순서

1. LIBERO E0 · E1 (기존 기능 영역) · E2 · E4 — 기존 패치 코드로 가능, 바로 시작.
2. 새 기능 (text_nb/bos, resample C, 무작위 방향 K·V, edge freeze) 구현 → 검사 → LIBERO E1 나머지 · E3.
3. LIBERO-Long 쌍 선별 → 본 실험.
4. CALVIN: 1000 연쇄 재현 → E0–E4.
5. VLABench: 장면 추가 → 쌍 선별 → E0–E4.
6. 화면 정보 실험: LIBERO 쌍둥이 env closed-loop, CALVIN · VLABench open-loop.

## 7. 변경 기록

- 2026-12-25 (결과 보기 전): E3 이동 층에 "그 창만 열기" 조건 4개를 추가 (openT_img_L0-3 · L4-7 · L8-11 · L12-17 = 창 밖 모든 층에서 이미지←text를 고정). 창 하나를 막는 조건(필요)만으로는 충분 쪽을 알 수 없어서.
- 2026-12-25: E1 필요 (A로 되돌림)에서 img와 text는 서로 보완 영역이라 nec(img) = 충분(text), nec(text) = 충분(img)와 같은 조건이 됨 → 따로 돌리지 않음. 새로 도는 것은 nec(wrist), nec(third).
- 2026-12-25: 무작위 방향 회전은 모든 쌍에 같은 고정 Q (seed 1)를 씀. resample C는 seed 105 + init 번호로 episode마다 고름.
- 2026-12-25 (본 실험 결과 보기 전, CPU 검사 · CALVIN smoke 후):
  - CPU 검사 (phase43_check.py, 공식 LIBERO checkpoint, CPU): exact 13개 모두 max|Δ| 0 — text_nb ∪ bos = text (같은 길이 · 다른 길이), 회전 c = 0 → A, C = B → B (같은 길이 · 다른 길이 · 섞음), 빈 edge → B, 아무 위치도 고정하지 않는 edge 경로 → B, Q = I → B, 자기 자신 참조 freeze (img←text + 손목←agentview · img←text · 손목←text) → A. edge 구현은 eager 위에 고정한 query 행만 eager로 다시 계산하는 방식 (처음 구현인 key 집합 이어 붙이기는 합 순서 차이로 최대 2.5e-3 → 폐기).
  - edge 조건의 query 영역이 겹쳐도 되게 함 (img와 손목을 한 층에서): 카메라 · text 단위로 쪼개서 Y 열을 합친다.
  - frzT_img_all · frz_WTA는 돌리지 않음: 영역으로 들어오는 edge를 모든 층에서 전부 고정하면 그 영역의 K/V가 A와 bit 단위로 같아져 (CALVIN smoke의 patch 통계 diff_norm 0, CPU 검사 edges_self 0) base_A와 같은 조건이 된다.
  - kv_img@s9-9는 한 step 조건 (k = 9)과 누적 조건 (k = 9..9)이 같은 조건 → 한 번만 돌리고 두 곳에 같이 쓴다.
  - kv_text_nb는 모든 층 · B의 padding으로 (길이가 다른 쌍도 가능).
  - CALVIN: 잡기 전/후 조건 (pre: · post:)은 잡기 기준이 정해질 때까지 빼고 나머지를 돌린다. C 후보 = 같은 조건에서 base ≥ 8/10인 과제의 검증 지시문 (A · B 제외). pybullet EGL은 따로 지정하지 않으면 EGL 장치 0에서 그리는데 EGL 순서가 GPU 순서와 달라 (GPU 5 = EGL 7) 실행 GPU로 고정한다 (같은 GPU 모델이라 그림은 같음). 각 job에 patch 통계를 남긴다.
  - CALVIN 1000 연쇄 벤치마크는 E0와 같이 시작한다 (순서상 먼저지만 GPU를 기다리지 않으려고). 벤치마크가 RLinf 보고치와 크게 다르면 CALVIN 결과를 보류하고 원인을 찾는다.
- 2026-12-25 사람 결정 (4차 질문):
  - 잡기 전/후 조건은 LIBERO에서만.
  - VLABench 새 장면: 과제당 100개 (VLABench 생성기 load_env(random_init=True) → env.save(), 장면 seed 고정). 선별은 기존과 같음 (1 trial로 고른 뒤 5 trial, A · B 모두 ≥ 4/5), trial 0–4.
  - 화면 정보 실험 쌍: LIBERO-Object follow 10쌍 + Goal follow 쌍 가운데 base_A와 base_B가 처음 잡는 물체가 다른 쌍 (선별 split init 0–9의 기준선에서 다수결: A 물체 = A 과제 자기 쌍 (gs · os) 기준선, B 물체 = 쌍의 B 기준선). 맞바꾸는 두 물체 = A가 처음 잡는 물체와 B가 처음 잡는 물체.
  - GPU는 1 · 4 · 5만.
- 2026-12-25 (화면 정보 실험 · Long · VLABench 시작 전, 본 실험 결과 보기 전):
  - LIBERO 쌍둥이 env: robosuite는 control step 안의 substep에서 카메라를 그리고, MuJoCo mj_step 뒤의 세계 좌표 (xpos 등)는 적분 전 위치라 그려진 로봇이 qpos보다 한 substep 늦다. 그래서 쌍둥이는 상태 (qpos 등)만이 아니라 실제 env가 agentview를 그릴 때의 세계 좌표 (body · geom · site · 카메라 · 조명)를 그대로 받아 그리고, 맞바꾸는 두 물체만 xy를 옮긴다 (높이 · 회전 유지).
  - 쌍둥이 동일성 검사 (GPU): 맞바꾸지 않은 쌍둥이 이미지를 source로 쓴 vis_all = base_A, 300 step 전체에서 action · 말단 위치 · gripper · 접촉이 bit 단위로 같음 (첫 3 호출의 이미지 차이 0). 맞바꾼 쌍둥이 이미지는 눈으로 확인 (두 물체만 자리 바뀜). 쌍둥이의 손목 이미지는 쓰지 않는다.
  - GPU 검사 (§5): A 지시문 + 모든 K/V를 B source에서 = base_B, 300 step 전체 bit 단위로 같음 (ga1b2, init 10). 패치 없음 = 자기 자신 source 전체 패치도 bit 단위로 같음 (앞서).
  - CPU 검사를 src_images · ever_grasped 추가 뒤 다시 돌림: exact 13개 모두 max|Δ| 0.
  - CALVIN · VLABench open-loop 화면 정보 실험: 두 번째 env (쌍둥이)는 CALVIN에서 pybullet EGL이 두 번째 client의 table texture를 다르게 그려서 쓰지 않음. 대신 실제 env에서 상태 저장 (saveState) → 두 블록 xy 맞바꿈 → static 카메라만 렌더 → 상태 복원 (restoreState). 검사: 복원 뒤 다시 그린 이미지 = 관측, 맞바꿈을 넣은 60 step 궤적 = 넣지 않은 궤적 (이미지 · 상태 bit 단위로 같음). 호출 0 · 3 · 6 · 9 가운데 로봇이 두 블록 어느 것도 아직 건드리지 않은 호출만 쓴다 (pybullet 접촉점). vis_all = a_S (bit 단위) 를 매 frame 기록. 같은 frame에서 다른 noise의 action 차이 (noise 바닥)도 함께 기록.
  - CALVIN 화면 정보 쌍 = color 28쌍 (두 블록), trial 10–19, 로봇은 A 지시문 closed-loop (= base_A 궤적).
  - LIBERO-Long 선별 결과 (init 0–9, B 지시문만): follow 5쌍 = 자연 2 (la0_nat0 · la1_nat0) + LIBERO-90 3 (la0_902 · la1_901 · la1_905). shortcut 4 · fail 9는 본 실험에서 뺀다 (기준대로). 본 실험 314 job (res_instr는 token 수가 같은 쌍만).
  - VLABench 새 장면 1000개 (과제당 100, track 1 장면과 겹침 0, 장면 안 중복 0, 후보 평균 2.0–6.5). 선별 1단계 3461 (장면, 후보) job.
- 2026-12-26:
  - CALVIN 1000 연쇄 벤치마크 (RLinf SFT, scene D): 평균 길이 3.859 (RLinf 보고 3.838), 1–5 연속 성공 0.938 · 0.845 · 0.759 · 0.693 · 0.624 → CALVIN 결과를 그대로 쓴다.
  - GPU 1에서 우리 것이 아닌 보이지 않는 process가 약 21 GB를 쓰는 동안 (02:49–03:55) LIBERO job 17개가 CUDA OOM · EGL 오류로 시작하지 못함 (episode 0개) + 1개가 env 생성에서 멈춤 (54분). 멈춘 job을 끝내는 watchdog.py (run.log가 15분 동안 안 바뀌면 SIGKILL) 를 붙였다. 실패 job은 모두 같은 설정으로 다시 돌려 채운다 (결과 보기 전 결정).
  - VLABench: 저장한 장면 가운데 일부 (add_condiment)는 불러올 때 reset의 physics step에서 이미 PhysicsError가 남. 이것이 잡히지 않아 선별 1단계 worker가 죽어 add_condiment · insert_flower 641 job이 안 돌았음. reset에서의 PhysicsError도 episode 오류 (평가기처럼 제외)로 기록하게 고치고, 남은 641 job을 다시 돌린다.
- 2026-12-26 사람 결정 (VLABench 쌍 상한, 본 실험 결과 보기 전):
  - 선별 결과 (add_condiment · insert_flower 새 장면은 아직 선별 중): 기존 44쌍 + 새 장면 108쌍 = 152쌍 (69장면, 장면마다 두 방향). drink · toy · painting은 쌍 0.
  - 본 실험 쌍 = 과제당 최대 10쌍, 장면 단위로 두 방향 모두 (최대 5장면). 과제마다 track 1 장면을 먼저 (넘치면 무작위), 모자라면 새 장면을 무작위로 채운다. 무작위 순서는 장면 id만으로 정함 (seed "105:<과제>:<출처>"), 결과와 무관. 코드 phase43_paper.vlb_capped, 목록 vlabench/paper_pairs.csv.
  - 지금 확정 48쌍: chemistry 10 · mahjong 10 · poker 10 · add_condiment 6 · fruit 6 · book 6. add_condiment (최대 2장면 추가) · insert_flower (최대 5장면)는 선별이 끝나면 같은 규칙으로 더한다.
  - VLABench 통계의 bootstrap 단위는 장면 (두 방향 쌍을 한 묶음으로).
  - CALVIN rs_ 조건은 추적 과제를 못 이뤄 episode가 끝까지 (360 step) 가므로 job이 6배 길다 → CALVIN에 GPU 4 worker 1개를 더함 (shard는 GPU별 worker 수에 비례하게 고침).
- 2026-12-26 (VLABench 선별 끝 · VLABench open-loop 화면 정보 실험 시작 전, 본 실험 결과 보기 전):
  - 선별 2단계 나머지 (add_condiment 새 장면 3 · chemistry 8 · poker 6 run, 17 장면) 끝: pairs.csv에 새 쌍 없음 (add_condiment 새 장면은 두 방향 모두 ≥ 0.8을 못 넘음). insert_flower는 2단계에 갈 장면이 없음 (1단계에서 두 후보 이상 맞힌 장면 0). → VLABench 본 실험 쌍은 48쌍으로 확정 (add_condiment 6 · book 6 · chemistry 10 · fruit 6 · mahjong 10 · poker 10, 24 장면).
  - VLB 본 실험에 GPU 5 worker 1개 더함 (선별 slot이 빔): 17:59에 slots 1:2,5:1로 다시 시작 (그때까지 103 job 끝, 남은 3245; 첫 시작의 run.json은 shards_paper/run_1430.json으로 보관). 끝난 trial은 그대로 쓰고 진행 중이던 trial만 다시 돈다.
  - VLABench open-loop 화면 정보 실험 (phase43_vis_open.py vlabench): 48쌍 × trial 10–19, 로봇은 A 지시문 closed-loop (paper 본 실험과 같은 chunk noise seed). 호출 0 · 3 · 6 · 9 가운데 로봇이 두 물체 어느 것도 아직 건드리지 않은 호출 (MuJoCo 접촉, 로봇 body 트리 ↔ 물체 body 트리)에서 front (cam1) · side (cam2)를 두 물체 xy를 맞바꿔 한 번 더 그린다 (높이 · 회전 유지, 시험관 이름표는 시험관과 같이). LIBERO 쌍둥이와 같은 방식: 그릴 때의 세계 좌표 (xpos · geom_xpos · site_xpos · cam_xpos · light_xpos)에서 두 물체의 body 트리만 xy로 옮겨 그리고 곧바로 되돌림. 손목 (cam3)은 늘 실제 이미지. 조건 = VIS_CONDS를 VLABench 영역으로 (third = cam1 + cam2, 손목 = cam3, frzWA = cam3 ← cam1 · cam2 edge 고정) + vis_front · vis_side.
  - 검사 (매 swap): 시뮬레이션 상태 mj_getState(mjSTATE_INTEGRATION) 가 swap 전후 bit 단위로 같음, 세계 좌표 배열도 그대로 복원됨. segmentation 렌더로 물체 X의 swap 뒤 화면 중심 vs 실제 화면에서 Y의 중심 (px)을 기록. vis_all = a_S를 매 frame 기록.
  - NVIDIA EGL 렌더가 일부 VLABench 장면에서 bit 단위로 결정적이지 않음을 발견: chemistry 장면은 같은 상태를 다시 그리면 약 100개 값이 ±1 바뀜 (세 카메라 모두, 시험관 근처), poker 장면은 결정적. 그래서 복원 뒤 다시 그린 이미지는 ±1까지 허용하고, 다시 그리기만으로 생기는 action 변화 (a_R, 다시 그린 front · side 이미지로)를 frame마다 바닥으로 기록한다. (closed-loop VLABench 결과에는 이 정도 렌더 차이가 원래 들어 있음.)
  - 시험 (4쌍 × trial 10, scratchpad): add_condiment · chemistry · poker · book 모두 frame 4개, vis_all − a_S max 0, chemistry 호출 0에서 다시 그리기 바닥 ‖a_R − a_T‖ 0.068 (‖a_S − a_T‖ 2.08), 중심 오차 0.2–17 px (모양이 다른 병은 큼), 미리보기 그림에서 두 물체만 자리가 바뀜을 눈으로 확인. episode당 약 90 s.
  - 시험 중 발견: mujoco를 vlabench_common보다 먼저 import하면 EGL 장치 고정이 실패해 ("no unique EGL device") 다른 GPU/장치에서 그릴 수 있음 → import 순서를 고치고 고정이 안 되면 멈추게 함. 다른 run의 log에는 이 경고가 한 번도 없음 (영향 없음).
- 2026-12-26 사람 결정 (residual 확인 조건, E3r 결과 보기 전 — 이때 세 benchmark 모두 s-scan job 0개 끝):
  - 사용자 초안의 절차 ("ℓs를 위에서부터 찾고 → ℓs 고정 → ℓe 탐색")를 그대로 따르는 held-out e-scan을 더한다. 세 benchmark 모두 (같은 token 수 쌍: LIBERO 19 = Goal · Object 17 + Long 2, CALVIN 48, VLABench 28), benchmark마다 자기 결과로.
  - ℓs (본 실험 init / trial 10–19의 s-scan에서): res_instr_s{s}_e17의 B 비율 (쌍별 B 비율의 평균)이 res_instr_s0_e17의 0.8배 이상인 s (0…10) 가운데 가장 큰 값. 점추정으로 고름. s-scan job이 모두 끝나야 정함 (res-ho-plan이 확인). s0_e17의 B 비율이 0이면 비율이 정의되지 않으므로 e-scan을 하지 않고 그대로 보고.
  - held-out init / trial 20–29 (LIBERO init 20–29, CALVIN · VLABench trial 20–29 noise; 층을 고른 데이터와 분리): base_B · res_instr_s0_e17 · res_instr_s{ℓs}_e17 · res_instr_s{ℓs}_e{e} (e = 3 · 5 · 7 · 9 · 11 · 13 가운데 e ≥ ℓs).
  - ℓe: held-out에서 res_instr_s{ℓs}_e{e}의 B 비율이 held-out res_instr_s0_e17의 0.8배 이상인 e 가운데 가장 작은 값 (없으면 17). held-out 곡선 전체를 CI와 함께 보고한다 (ℓe 자체는 같은 데이터에서 고른 값임을 명시).
  - 코드: phase43_paper.py res-ho-plan / res-ho-run / res-ho-summary (--bench libero · calvin · vlabench), 결과 res_ho/<bench>_plan.json · _result.json. 가짜 데이터로 규칙 검사 (ℓs 6 · ℓe 9 기대 → 그대로), 조건 spec 검사 (s6_e7 = 6층 입력에 B residual, 8층 입력에서 A로 되돌림, text K/V는 A 고정).
  - 실행 시점: 각 benchmark의 E3r (본 실험 마지막 family)이 끝난 뒤. 예상 job 수 LIBERO ≤ 133 · CALVIN ≤ 336 · VLABench ≤ 196.
- 2026-12-27 00:05 (GPU 1 OOM, 실행 방식만 바뀜 — 조건 · 쌍 · seed는 그대로):
  - 22:00 · 23:21에 다른 세션 (VLA-activation-masking-train)의 process 2개 (합 21.4 GB)가 GPU 1에 올라왔고, 18:57에 GPU 1로 옮긴 VLABench 시각 실험 (12 GB)까지 겹쳐 GPU 1이 가득 참 → GPU 1에서 새로 시작한 LIBERO job이 model을 올리다 CUDA OOM으로 곧바로 실패 (main 48 · vis 11, 22:00–00:05). 다른 세션 process는 건드리지 않음.
  - 조치: VLABench 시각 실험을 멈춤 (254/480 group·trial에서; vis-run이 끝나면 그 GPU 1 slot에서 이어감). LIBERO main을 slots 1:3,4:3,5:3으로 다시 시작 (GPU 1 4 → 3). run_jobs에 (a) 시작 전 GPU 여유 메모리 13 GB 확인 (모자라면 1분마다 기다림, 같은 GPU 시작은 90 s 간격), (b) 실패한 job을 다시 queue에 넣기 (최대 3번; run_eval은 끝난 episode를 건너뜀)를 더하고 main · t105 · long · vis runner를 모두 다시 시작. 실패 job (그 전 15 · 3 · 2 포함)은 다시 시작한 runner가 같은 설정으로 채운다.
  - watchdog 버그 수정: 다시 채우는 job은 예전 run.log에 이어 쓰는데, 첫 버전은 그 log의 마지막 수정 시각만 보고 곧바로 죽였음 (00:07 base_B ga4b7 1번, 재시도됨). 이제 log 수정 시각과 process 시작 시각 가운데 늦은 쪽부터 잰다. 그 전에는 다시 채운 job이 없어 이 1번 외에 영향 없음.
- 2026-12-27 05:58: GPU 1에서 다른 세션이 서버를 띄웠다 내렸다 하면서 LIBERO main job이 실행 도중 CUDA OOM으로 31번 재시도됨 (모두 첫 재시도, 끝난 episode는 그대로). main을 GPU 1에서 뺌 (slots 4:3,5:3). GPU 1에는 이미 메모리를 잡은 VLB worker 2개만. LIBERO 화면 정보 closed-loop (vis-run) 195/195 job 끝 (실패 0, 재시도 5). VLABench 시각 실험은 02:57부터 GPU 4에서 이어서 진행.
- 2026-12-27 09:00: VLABench open-loop 화면 정보 실험 끝 (48쌍 · 24장면 · trial 10–19, 1879 frame, 오류 0, vis_all − a_S max 0, 다시 그리기 바닥 중앙값 0). 통계 = phase43_vis_open.py stats (pmed: 쌍별 frame 중앙값 → 묶음 평균 → 묶음 평균, 묶음 = VLABench 장면 / CALVIN 쌍, 10,000 bootstrap seed 105; wtd: Σ proj·d² / Σ d²; pmed_big: d > noise 바닥 frame만). swap 검사: 보이는 면적 비 2/3–3/2인 frame (front 1827 · side 1818)의 중심 오차 중앙값 0.7 · 0.4 px (95% 15 · 11 px), 면적이 크게 다른 frame (가림; 11 · 16개)만 10–68 px. 그 GPU 4 slot은 VLB 본 실험에 더함 (slots 1:2,5:1,4:1, 09:01).
- 2026-12-27 12:07: 다른 세션의 서버가 GPU 1에서 빠짐 (GPU 6 · 7로) → t105 runner에 GPU 1 slot 3개를 더함 (slots 4:2,1:3). GPU 1에는 약 40 GB를 비워 둠. 다른 세션이 돌아오면 run_jobs의 메모리 대기 · 재시도가 막아 줌.
- 2026-12-27 14:15: 다른 세션의 policy_server 1개가 GPU 1에 다시 올라옴 (12:50쯤, 11 GB) → t105 runner를 slots 4:2,1:2로 다시 시작 (GPU 1 3 → 2, 약 39 GB 비움, 서버 3개분). 멈춘 job 5개는 시작 0–6분째여서 손실이 작음. 09:00 이후 실패 · 재시도 · 메모리 대기 0. E3r s-scan은 세 벤치마크 모두 아직 0 (family 순서상 마지막) → res-ho는 그 뒤.
- 2026-12-27 16:32: 다른 세션의 policy_server가 GPU 1에 3개 (~32 GB)로 늘어 여유가 ~10 GB → t105 runner를 GPU 1에서 뺌 (slots 4:2). GPU 1에는 VLB worker 2개와 T106 (VLA-paper 세션 요청, agentview 위치 prior 충분성, phase44_posprior) open-loop 1 process (17:05 시작, ~12 GB)만 둠. E1 (LIBERO main, GPU 4 · 5)은 그대로.
12-28 00:17 run_eval.py + patch_hooks.py: T107 additions (SC_SCENE, SC_MOVE/SC_TWIN place(_by_init), --init-list, first_close nearest, SC_VIS, when ever_closed, kv log_cos); defaults unchanged, mock + real checks bit-identical
12-28 01:27 T106 closed-run (base,id_all,cam1,cam2,t_all,c_cam1; 510 ep) slots 1:2; T107 sel/hsel slots 7:3,6:1 (user: GPU 6·7 for Exp (1))
- 12-28 03:33 T107: sel/hsel 끝 (02:44). seed17 vs masking seed7 (PP-O 0–49, init별 paired): succ 0.166 vs 0.180 (diff −0.014 [−0.052,+0.014], McNemar p 0.32), reach 0.200 vs 0.212 (−0.012 [−0.046,+0.014]), partner 첫 close 0.694 vs 0.684. S 135 (t1 은 실패 없음). sets: S·R rng 분리 (R 이 hsel2 로 커져도 S 고정), N_HARM 12→25, hsel2 = inits 25–49 (park 성공 있는 t0,1,5,6,8,9), ceil_a/ceil_b (donor 장면을 물리에 둔 base) 추가. run --stage hsel2,suff (base,ceil_a,ceil_b,a/b_wV,a/b_rand,a/b_wrong) slots 6:3 PID 3544030. GPU7 비어 있어 A latency 먼저.
- 12-28 04:05 T107: hsel2 끝 → sets: S 그대로 (assert), R 83 (t0 25, t1 25, t5 1, t6 19, t8 8, t9 5; t2·3·4·7 은 partner 치워도 0/25). park 성공률 (target 첫 close 성공): t0 41/50, t1 50/50, t5 1/50, t6 19/50, t8 8/50, t9 5/50. A latency: latency.py measure GPU7 (완전히 빈 상태, 2 rounds × 100 query) 03:52 시작.
- 12-28 04:24 A latency 끝 (GPU7, 14 run 모두 다른 프로세스 없음) → /outputs/VLA-MI/paper_eval/latency/A_latency.md, README A 절, VLA-eval 에 전달. T107 run --stage harm,suff (h_*, a/b_wK, a/b_wKV, a/b_aV, a/b_text, a_all) slots 7:4 PID 3763201. commit 61c3d2a5 (phase43–45 코드 + latency.py + run_eval/patch_hooks).
- 12-28 05:4x T106 closed 끝 (05:12, 510 ep, 실패 0) → closed-summary (paired + pull_c), README, VLA-paper 답장. 결론: agentview KV (ID) 만으로는 closed-loop 행동 안 바뀜 (학습 위치 접근 −2.4 pp [−12.9,+7.1]), 손목 KV 는 id_all 과 같음 (+30.6 pp), agentview 입력만 ID 는 +23.5 pp (손목 등 다른 토큰 경유). GPU1 에는 이제 VLB worker 2개만. T107 summary 에 첫 close 때 EE 위치 지표 (train_app·near_train·near_target) 추가: 'other' 첫 close 는 빈 곳 집기를 포함하므로.
- 12-28 06:11 long 끝 (05:34, 199 ok, 0 fail). t105 runner 재시작: PGID 882523 종료 (진행 중 job 2개, 3 분·22 초째; episode 단위 resume) → libero-run --families E1b,E3,E3r --slots 4:3,5:1,1:2 PID 124825 (1598 jobs). GPU1 에는 VLB worker 2개만 (다른 세션 server 없음).
- 12-28 07:48 T107 끝 (184 job, 2762 ep, 실패 0) → summary (Holm, per_task), README, VLA-eval 에 최종 보고. GPU 6·7 비었음.
- 12-28 09:44–10:06 T108 (VLA-eval 후속 요청, 사용자 "확인실험 진행"; GPU 6·7 = Exp (1) 연장):
  - (i) T107 조건 추가 (phase45_pro_twin.py T108_SUFF / T108_HARM, Holm 은 T107 과 별도 family): suff a/b_aKV (agentview K+V L0–17), a/b_nw (agentview + text K+V L0–17 = 손목 외 전부); harm h_aKV_all · h_aKV_lo (L0–7) · h_nw. 54 job / 789 ep, slots 6:4,7:2, 09:44 시작.
  - (ii) phase46_kow_attn.py: S · R × base / ko_wall / kow_vg (VLA-eval configs.json 그대로, kvmask/guide_hooks.py · ko_hooks.py = VLA-eval 114d597e verbatim, sha256 검사) / mm_wall (손목 logit + log(Z_rest / Z_suffix): ko_wall 의 손목 질량, 제거 없음). attn_hooks.py (SC_ATTN): 호출 × step × expert 층별 영역 질량 · 손목 내 엔트로피 · target/partner 토큰 질량 (MuJoCo segmentation → 16×16 패치 coverage, run_eval SC_VIS "tok"). 60 job / 872 ep, slots 6:3,7:1, 10:06 시작.
  - 코드: common.py · libero_ckpt/openpi_libero.py 에 SC_GUIDE / SC_ATTN 연결 (env 없으면 동작 동일), run_eval.py token_coverage (+ 첫 호출 렌더 = obs raw 검사: 손목 0.002 / agentview 0.000, rot180 이면 65 / 58).
  - 스모크 (S t0 init 5): base 가 T107 base 와 같은 궤적 (성공 @231); ko_wall · kow_vg 에서 agentview · text 질량 0; 첫 호출 step 0 L0 손목 내 엔트로피 base = ko_wall (차이 0); mm_wall 실현 손목 질량 − 목표 평균 6e−5 (head 평균), head×row 최대 0.009 (bf16); 로거 벡터화 전후 기록 차이 ≤ 2e−7.
- 12-28 11:06 T108 (i) 끝 (54 job / 789 ep, 실패 0) → phase45 summary (T107 행 그대로 확인), phase45 README "T108 추가 조건", VLA-eval 에 (i) 보고. 11:08 (ii) runner 를 slots 6:6,7:2 로 다시 시작 (GPU 7 에 다른 process 가 있어 job 이 ~8배 느림; episode 단위 resume).
- 12-28 12:35 T108 (ii) 끝 (60 job / 872 ep, 실패 0) → summary (task→init bootstrap 을 벡터화한 boot_fast; loop 와 CI 차이 ≤ 0.003), tables.md, README. base 는 T107 과 S 135/135 · R 83/83 ep 같음. 결론: mm_wall 이 ko_wall 이득의 S 성공 0.78 [0.54, 1.00] · reach 0.84 · R 1.00 회복 (S mm − ko −6.7 pp, McNemar 0.035); 같은 관측에서 ko_wall 은 손목 안 분포를 안 바꿈 (엔트로피 −0.007, target 몫 +0.000). GPU 6·7 은 T108 job 없음.
- 12-29 04:30 진행 집계 수정: shard log 의 [ok] 줄 수를 재시작 때 job 수 (CALVIN 5022 · VLB 2773) 와 비교하면, log 에 재시작 전 줄이 남아 있어 남은 양이 적게 보였음. 이제 job 결과 파일 (calvin_done · vlb_done) 로 셈: 04:30 CALVIN 2088/5920 · VLB 711/3348 남음 (그 전 보고의 CALVIN ~20–25 h · VLB ~7 h 추정은 틀림). LIBERO 는 runner 자체 집계라 영향 없음.
- 12-29 08:32 CALVIN runner 다시 시작 (PGID 3776257 종료 → PID 2500885, slots 5:3,4:1 → 5:3,4:1,1:1): CALVIN 이 가장 늦음 (1966 남음, ~30 job/h). calvin_single 은 trial 단위로 이어 돌기 때문에 잃은 것은 진행 중이던 trial 4개뿐. GPU 1 에는 phase43 process 만 있었고 (VLB 2 · t105 2, ~45 GB), worker 1개 (11 GB) 만 더해 ~40 GB 를 다른 세션용으로 비워 둠. EGL 은 egl_device 가 GPU 1 → EGL 3 으로 맞춤 (GPU 4 → 6, 5 → 7 과 같은 방식). 08:30 남은 job: VLB 500 · CALVIN 1966 · LIBERO main ~682 · t105 ~663, s-scan 22/209 · 0/528 · 127/308, 실패 0.
- 12-29 20:31 VLB runner 다시 시작 (PGID 3590866 종료 → PID 543704, slots 그대로 1:2,5:1,4:1): GPU 1 shard 가 먼저 끝나 남은 133 job (모두 E3r res) 이 GPU 4·5 worker 1개씩에만 남아 있었음 → 다시 나눔 (gpu1 67 · gpu4 33 · gpu5 33). vlabench_single 은 trial 단위로 이어 돌아 잃은 것은 진행 중 trial 2개. GPU 1 은 ~43 GB 비어 있음. 20:30 남은 job: VLB 133 · CALVIN 703 (res 682) · LIBERO main ~307 · t105 ~243; s-scan libero 63/209 · calvin 124/528 · vlabench 246/308; 실패 0.
- 12-30 00:00 VLABench 본 실험 끝 (3348/3348 job, 실패 0; vlb_summary → vlabench_episodes.csv). res-ho-plan (main split trial 10–19, 28 쌍): B(s, e17) / B(s0, e17) = s0–s4 1.00–1.04, s5 0.071, s6–s10 0.026–0.068 → ℓs = 4 (B s0_e17 0.556). res-ho-run: base_B · s0_e17 · s4_e17 · s4_e{5,7,9,11,13} × 28 쌍 = 224 job, trial 20–29 (tag paper_ho), slots 1:2,5:1,4:1 (본 실험 VLB 와 같은 자리), 00:01 시작 PID 1205260. job 수가 PROTOCOL 예상 (≤ 196) 보다 많은 것은 ℓs = 4 에서 e 후보가 5개이기 때문 (규칙 변경 없음).
  - CALVIN: GPU 1 shard 는 끝남 (남은 job gpu4 93 / 1 worker · gpu5 333 / 3 workers 로 고름) → 다시 시작하지 않음. GPU 1 에는 다른 세션 policy_server 2개 (~22 GB) 가 다시 올라와 있어 CALVIN worker 를 더하지 않음 (GPU 1 74.6 GB 사용).
- 12-30 04:02 LIBERO E3r s-scan 끝 (209/209; t105 runner 는 마지막 job 만 남음). res-ho-plan (init 10–19, 19 쌍): B(s, e17) / B(s0, e17) = s0–s3 1.00–1.01, s4 0.925, s5 0.526, s6 0.474, s7 0.231, s8–s10 0 → ℓs = 4 (B s0_e17 0.911). res-ho-run: base_B · s0_e17 · s4_e17 · s4_e{5,7,9,11,13} × 19 쌍 = 152 job, init 20–29 (res_ho/libero), slots 4:3,5:1,1:2 (t105 runner 자리, --no-lock), PID 1886224. 처음엔 GPU 4 메모리 대기, 04:06 부터 job 시작. job 수가 예상 (≤ 133) 보다 많은 이유는 VLB 와 같음.
  - VLB res-ho 179/224 (04:00), CALVIN 남은 job 250 (gpu4 41 · gpu5 209; s-scan 491/528), LIBERO main ~101; 실패 0.
- 12-30 08:01 진행:
  - LIBERO 본 실험 끝: main runner "done: 2320 ok, 0 failed" (07:44), t105 runner "done: 1598 ok, 0 failed" (04:07); libero-list 6349/6349 done; libero_episodes.csv 갱신 (07:44).
  - VLB res-ho 끝 (224/224, 05:56, exit 0) → res-ho-summary: ℓs 4, ℓe 5 (held-out B: base_B 0.597, s0_e17 0.585, s4_e17 0.589, s4_e5 0.599, s4_e7 0.575, s4_e9 0.598, s4_e11 0.596, s4_e13 0.581) → res_ho/vlabench_result.json.
  - CALVIN E3r s-scan 끝 (528/528; 본 실험은 35 job 남음, gpu5) → res-ho-plan (48 쌍): s0–s4 1.00–1.01, s5 0.551, s6 0.466, s7 0.447, s8 0.252, s9 0.254, s10 0 → ℓs = 4 (B s0_e17 0.975). res-ho-run: 8 조건 × 48 쌍 = 384 job, trial 20–29 (tag paper_ho), slots 4:4 (LIBERO main 이 끝나 비어 있던 GPU 4), --no-lock, PID 2571919. 본 실험 CALVIN runner (tag paper) 와 파일이 겹치지 않음.
  - LIBERO res-ho 135/152.
  - 최종 통계 준비: phase43_stats.py 는 쌍 단위 bootstrap 만 있음 → VLABench 는 §VLB 결정대로 장면 단위 (두 방향 쌍 한 묶음) 로 재표집하는 옵션을 더해야 함; VLABench 물리 오류 episode 는 평가기처럼 제외 (vlabench_episodes.csv error 열).
- 12-30 10:00 진행 · 통계 코드:
  - LIBERO res-ho 끝 (152/152, "done: 152 ok, 0 failed", 08:27) → res-ho-summary: ℓs 4, ℓe 9 (held-out B: base_B 0.979, s0_e17 0.884, s4_e17 0.863, s4_e5 0.005, s4_e7 0.458, s4_e9 0.795, s4_e11 0.811, s4_e13 0.853; 기준 0.8 × 0.884 = 0.707).
  - CALVIN 본 실험 끝 (5920/5920, exit [0,0,0] 08:28; calvin_episodes.csv). CALVIN res-ho 167/384 (GPU 4, 4 workers). 비워진 GPU 1·4·5 에 다른 세션 (VLA-eval vlabench_track, masking) process 가 올라와 CALVIN res-ho 는 넓히지 않음.
  - phase43_stats.py 수정 (§3 · §VLABench 에 맞춤; scratchpad 복사본 → py_compile → 가짜 데이터 검사 → 원자적 mv):
    (a) --unit scene: 첫 단계 재표집 단위 = VLABench 장면 (<과제>__<episode>, 두 방향 쌍 한 묶음); 추정치는 그대로 쌍 평균, Wilcoxon 은 장면 평균 차이로.
    (b) error 열이 비어 있지 않은 episode (VLABench 물리 오류) 제외, 수를 stats_meta.json 에 기록 (VLB 313 / 33,480).
    (c) 정규화 효과의 CI (norm_lo · norm_hi; §3 "거의 충분" = norm_lo ≥ 0.8 판정에 필요했는데 점추정만 있었음). 재표집에서 base_B B 가 0 이 된 쌍은 그 draw 에서 뺌 (점추정 규칙과 같음).
    (d) VLB_EXTRA (kv_front · kv_side) 를 E1 비교 family 에 포함.
    (e) 쌍 안 episode 재표집을 Binomial(n, k/n)/n 으로 벡터화 (0/1 결과 n개 복원 추출과 같은 분포). 검사: 쌍 단위에서 원래 loop 와 CI 차이 ≤ 0.008 (4000 draw, MC 오차 수준), 장면당 1쌍이면 장면 단위 = 쌍 단위, 두 방향이 같은 장면이면 CI 폭 ×1.37, 오류 제외 · 재실행 동일.
  - 통계 실행: stats/libero (unit pair), stats/vlabench (unit scene), families E0,E1,E1b,E2,E3,E3r,E4, 10,000 draw, seed 105.
- 12-30 13:40 본 실험 · held-out 모두 끝, 보고:
  - CALVIN res-ho 끝 (384/384, exit 0, 13:37) → res-ho-summary: ℓs 4, ℓe 9 (held-out B: base_B 0.987, s0_e17 0.988, s4_e17 0.983, s4_e5 0.260, s4_e7 0.604, s4_e9 0.981, s4_e11 0.983, s4_e13 0.983). 세 benchmark 모두 ℓs 4; ℓe LIBERO 9 · CALVIN 9 · VLABench 5.
  - stats/calvin (unit pair), stats/vis_libero (vis_episodes.csv, B = 맞바꾼 물체를 처음 잡음) 실행. phase43_tables.py → tables.md · stats/res_curves.csv (E3r 곡선 본 실험 · held-out, s0_e17 대비 비율 CI는 같은 draw에서 단위를 함께 재표집) · stats/vlb_balanced.csv (과제 균형 평균, 과제 안 장면 층화 bootstrap) · stats/secondary.csv.
  - 보조 비교 (결과를 본 뒤 정함, README에 "보조" · "탐색"으로 표시): E3 조건을 같은 expert 읽기 집합의 조건과 비교 (frz_* − kv_cam2, frzT_* / openT_* − kv_img; §4의 읽기 집합대로이지만 §3은 기준을 base_B로만 적었음), 탐색 nec_cam1 − kv_cam2 (text K/V만 다름) · rs_cam2 − nec_cam2 (손목 C vs A). 짝지은 계층 bootstrap · Wilcoxon, (benchmark, 집합) 안 Holm; VLABench는 과제를 합친 장면 단위 비교도 (과제별은 3–5장면).
  - 보고하면서 발견: LIBERO Long 5쌍의 rs_* (20 job)는 C 후보 (_pool = phase30 self 쌍의 같은 suite 지시문) 에 LIBERO-10이 없어 "no resample instruction C"로 건너뛰어졌음 (long_run.log). §4는 "같은 suite의 학습 지시문"이라 Long의 C가 정의되지 않은 상태 → 결과표에 빠진 칸으로 적고 사람에게 물음. VLABench chemistry n090 장면 (2쌍) 도 후보가 둘뿐이라 rs 없음 (rs 46쌍).
  - 결과: /outputs/VLA-MI/circuit_tracing/phase43_paper/README.md.
- 2026-12-31 사람 결정 (Long rs_* 결과 보기 전, "돌리자"): LIBERO Long 쌍의 resample C = 그 LIBERO-10 과제 장면의 LIBERO-90 지시문 (long-specs가 B 후보로 나열한 것, pairs_all.csv의 long_90 행, keep 필터 전) 에서 A · B를 뺀 것. LIVING_ROOM_SCENE2에서는 "pick up the {alphabet soup, butter, milk, orange juice, tomato sauce} and put it in the basket" 가운데 4–5개. 고르는 규칙은 다른 집합과 같음 (alt_seed 105, episode마다 random.Random("105:<init>")). 코드 phase43_paper._pool_long (scratchpad 복사본 → py_compile → 검사: phase30 쌍의 E1b spec 808개 바뀌지 않음, Long rs spec 20개의 pool · init별 C 확인 → 원자적 mv). 주의: 후보가 한 물체 지시문이라, 일부 C는 A나 B 목표의 물체 하나를 가리킴 (예: la0_nat0의 A = soup + sauce, C = soup). 실행 libero-run --long --families E1b (끝난 kv_text_nb · kv_bos · rot_* 20 job은 건너뜀), GPU 4 · 5.
- 2026-12-31 01:42 Long rs_* 끝 (20 job · 200 ep, 실패 0; PID 1098819, GPU 5). libero-summary → libero_episodes.csv (본 실험 6,683 job), phase43_stats.py (stats/libero, unit pair, families E0,E1,E1b,E2,E3,E3r,E4) · phase43_tables.py 다시 실행. 결과 (B 비율): long_nat (2쌍) rs_img 0.55 · rs_cam2 0.75 · rs_cam1 0.95 · rs_text 0.95; long_90 (3쌍) 0.33 · 0.43 · 0.80 · 0.90. bootstrap은 한 난수열을 (집합, 조건) 순서로 쓰므로 조건이 늘면 다른 칸의 draw가 바뀜: 점추정은 그대로, CI 경계는 train · Object ±0.01 이내 · Long ±0.05 이내 (README에 인용한 수치 가운데 바뀐 것은 Object kv_img 정규화 CI 하한 0.80 → 0.81 하나, "거의 충분" 판정은 같음). README 표 · 한계 문단 갱신.
