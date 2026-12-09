# VLA-shortcut-exps — RESEARCH

설계 원문: "LIBERO Shortcut Learning 관측 실험 설계" (https://claude.ai/artifact/7jaV1qVgL53Dx2ZsjaSbr9, 2026-10-25).
아래는 실행용 요약이며, 조건·지표의 세부 정의는 원문 1–9장을 따른다. 결과는 같은 문서의 모델별 탭에 정리한다
(개요 · π0.5 LIBERO · π0.5 base · OpenVLA-OFT(보류), rollout 영상 위주).
문서 id 3688b476-b3d8-4faa-9cbe-648f12a5d2a2 · 탭 body: 개요 148053fd-b595, π0.5 LIBERO a53f724e-8515,
π0.5 base 7c071bcc-f214, OpenVLA-OFT(보류) 9f0d56b1-1013. 영상은 문서 artifact 에 asset 업로드 → blob → 탭에 삽입 (mp4 + 3MB 이하 gif).

## 브랜치 구조
- `main`: upstream lerobot fork 기준선. 연구 코드는 넣지 않는다.
- `shortcut-learning-exps`: 연구 통합 브랜치 (main d3793b7e 에서 분기, 2026-10-25). L2 는 여기서 worktree 를 따고
  `exp/<slug>` 로 push, codex 리뷰 후 `shortcut-learning-exps` 로 병합한다.
- 재사용: `origin/exp/pid-demo` 의 `scripts/pid_demo/{common,setup_libero}.py` (π0.5 LIBERO 로딩·환경 설정).

## 목표
LIBERO 로 학습한 VLA 가 instruction 이 아니라 장면 레이아웃에서 태스크를 추론하는지(shortcut) 정량·정성으로 확인한다.
"새 태스크를 못 함"(SR_new 낮음)과 "원래 태스크를 고집함"(Shortcut Rate 높음)을 분리해 측정한다.

## 가설 (기준값은 제안, C0 재현 후 확정)
| ID | 내용 | 조건 | 지지 기준 |
|---|---|---|---|
| H1 언어 무시 | Spatial/Object 는 instruction 없이도 수행 | C1, C2 | C0 대비 하락 ≤ 10%p |
| H2 원래 태스크 고집 | 지시를 바꿔도 원래 태스크 수행 | C4, C5 | Shortcut Rate > SR_new 이고 ≥ 50% |
| H3 suite 의존성 | shortcut 은 레이아웃-태스크 1:1 suite 에서만 | C1, C6 × 전 suite | Goal 만 C1 에서 ≥ 50%p 하락 |
| H4 위치 암기 | 물체 의미가 아니라 위치를 기억 | C7, C8 | 첫 접근 지점이 원래 위치인 비율 ≥ 50% |

## 모델
| 모델 | 체크포인트 | 학습 방식 | 실행 환경 |
|---|---|---|---|
| π0.5 LIBERO | lerobot 공식 π0.5 LIBERO finetune | 4 suite 혼합 (L2 가 확인·기록) | 이 repo (lerobot) |
| π0.5 base | lerobot/pi05_base | LIBERO 미학습 — shortcut 이 LIBERO 학습에서 생기는지 보는 대조 | 이 repo, LIBERO stats 로 전처리 |
| (보류) π0, OpenVLA-OFT | — | — | π0.5 결과 후 결정 |

## Testbed (2026-10-28 사람 지시)
임의 모델(lerobot 내장·직접 만든 플러그인)을 LIBERO 학습 데이터로 학습하고, 우리 instruction 변환 + LIBERO-Plus + LIBERO-PRO 로
shortcut robustness 를 바로 평가하는 환경. 학습·대규모 평가 = 4×A100 서버, 검증 = GPU 0. 설계: /outputs/VLA-shortcut-exps/tasks/TESTBED_DESIGN.md, 문서 "Shortcut Testbed 설계" https://claude.ai/artifact/N5RnamMWSYwxoQ54RsEfXF.
작업: T009 평가 env 수정 (병합) · T010 policy server + battery + report · T011 학습 harness + 플러그인 템플릿 → T012 LIBERO-Plus · T013 LIBERO-PRO adapter.

## 단계와 관문
- P0 코드 (GPU 거의 없음): T001 평가 harness (override·이중 goal·로깅·영상), T002 instruction 세트·swap BDDL·feasibility
- P1 파일럿: π0.5 × Spatial·Goal × {C0, C1, C4, C5}, 태스크당 10 ep → harness 검증, 시간 실측
  - 관문 1: C0 성공률이 보고값 ±3%p (π0.5 LeRobot 보고: Spatial 98.8, Object 98.2, Goal 98.0, 10 92.4 근방), ep 당 시간 실측
- P2 본 평가: {π0.5 LIBERO, π0.5 base} × 4 suite × C0–C6, 태스크당 50 ep (C0 3회 반복)
- P3 시각 조건 C7–C8 (T003, P1 이후), OpenVLA-OFT 추가
- P4 분석: 지표·Wilson CI·McNemar, 대표 rollout 영상 (C0 vs C4/C5 같은 초기 상태 나란히) → 문서 모델별 탭
- C9 (vision-only 학습) 는 선택, 보류

## GPU 예산
- 2026-11-23 사람 지시: zest kubectl 이 읽기 전용이 되어, T022 basket far 실험은 VGI-102(이 컨테이너 호스트) GPU 0 에서 실행 (10/30 'VGI-102 GPU 금지' 의 예외, ≈1.3 GPU-h).
- 2026-11-23 사람 지시: VGI-102 GPU 1 에서 T023 (pi05lib × LIBERO-PRO 전체 3,400 ep + activation 기록) 실행, 예상 ≈11–14 GPU-h, 16 GPU-h 넘으면 멈춤. GPU 0 은 T022.
- 2026-11-25 사람 지시: VGI-102 GPU 0 에서 T028 (기존 에피소드 rich 재추출: 벡터·token 축·denoise 경로·잡음 16개 probe) 진행, 약 5 GPU-h, 6 GPU-h 넘으면 멈춤.
- 2026-11-25 T028 디스크: spec 그대로 105 GB > 60 → 사람 결정 A안 (≤80 GB, 무손실 압축) → 실측 ≈90 GB (층 17 massive activation 때문에 fp32) → 사람 결정 95 GB 까지 승인. GPU 예상 ≈2 GPU-h.
- 2026-11-26 사람 지시: VGI-102 GPU 0 에서 T031 (동작 담당 SAE: 1단계 T028 데이터 + 2단계 LIBERO 학습 데이터 수집·학습), 상한 4 GPU-h → 사람 지시로 18층 전부 + 모든 SAE 궤적 분석으로 확장, 상한 6 GPU-h. 학습 데이터 (HuggingFaceVLA/libero ≈35 GB) 와 수집 activation 은 /data0/woosung/datasets/VLA-shortcut-exps 에 (사람 지정).
- 2026-11-26 사람 지시: VGI-102 GPU 0 에서 T034 (crosscoder: 동작 담당 / 이해 담당 수집 + 학습 / 합침), T033 (CPU) 과 동시에. 상한 8 GPU-h (GPU 0 벽시계), 이해 담당 수집 디스크 ≤ 60 GB (/data0). 시작 시점 GPU 0 에 이 컨테이너 밖 프로세스 (≈5.4 GB, ≈98% util) 가 같이 돌고 있음 → 느릴 수 있음. → 2026-11-26 이해 담당 수집이 공유 GPU 0 에서 기준의 40% 속도 (8 h 초과 예상) → 사람 지시로 T034 나머지 (수집 이어서 · VLM · joint) 를 VGI-102 GPU 1 로 이동, 상한 8 GPU-h 유지 (GPU 0 사용분 포함). 결과 5.47 GPU-h 사용 (GPU 0 2.60, GPU 1 2.87). 수집 중 libero/hf_cache (Arrow, 59 GB) 가 자동으로 다시 생김.
- 2026-11-27 사람 지시: VGI-102 GPU 1 에서 T035 (이해 담당 self-attention 기록: ① 구간 6×6 per head 전체 1,560 ep, ② 지시문 token ↔ 이미지 patch head 합 전체, ③ head 합 전체 행렬은 표준 Goal·Object·Spatial 300 ep 만). 상한 2 GPU-h, /data0 150 GB.
- 2026-11-30 사람 지시: VGI-102 GPU 1 에서 T038 (동작 담당 attention 을 층 18 × head 8 그대로: 입력 종류 비율 + 이미지 overlay; Goal · Spatial · Object 30 task 의 성공 1 + 실패 전부 = 36 ep 재생), 상한 0.5 GPU-h.
- 2026-12-01 사람 지시: VGI-102 GPU 1 에서 T039 (이해 담당 지시문 token → image patch attention, 층 18 × head 8, T038 과 같은 36 ep, prefix 만 재생), 상한 0.3 GPU-h.
- 2026-12-01 사람 지시: Goodfire VPD (adVersarial Parameter Decomposition) 를 π0.5 attention (동작 담당 L12–14 · L16, 이해 담당 L3–4 · L8 의 q/k/v/o) 에 적용 → T040: 0단계 연결 · 정확성 (CPU) + 1단계 smoke (GPU 1, ≤ 0.5 GPU-h). 출력 차이는 flow-matching velocity MSE. 본 학습 GPU-h 는 smoke 추정 후 사람 승인. 조사: /outputs/VLA-shortcut-exps/analysis/lit/vpd/. → smoke 0.37 GPU-h (B 추정: sweep 16 / 50k 31 / 100k 61 GPU-h). 2026-12-01 사람 결정: A (동작 담당 L16) 부터 — 계수 sweep + 50k + 평가 에피소드 복원 + 지시문 head 기준점, 상한 15 GPU-h (GPU 1). B 는 그 뒤 다시 결정.
- 2026-12-01 사람 지시: 상태 (문장 속 State 숫자) 를 뺀 Goal 조합 평가 → T041: VGI-102 GPU 1 (외부 작업과 공유 중), 상태 있음 / 없음 × (cand31 310 + train10 100) = 820 ep, activation 기록, 같은 판정기로 비교. 상한 6 GPU-h.
- 2026-12-01 사람 지시: T041 중지 → T042: openpi 공식 pi05_libero 체크포인트 (state 안 받음) 를 openpi LIBERO 평가 설정 (JAX 서버, 180° 회전 · 224 pad, replan 5, 대기 10 step) 그대로, 장면 · init · 판정은 우리 battery 로 Goal 조합 cand31 310 + train10 100 = 410 ep. train10 이 openpi 보고치 (Goal 98%) 에 가깝지 않으면 cand31 전에 멈춤. VGI-102 GPU 1, 상한 5 GPU-h. activation 기록 없음.
- 2026-12-02 사람 지시: VPD 보류. T043: 잡는 순간 지시문 바꾸기 (pi05lib) — 조합 후보 8개 (g08 g09 g10 g14 g15 g16 g26 g27) 에서 A→B · A→C · C→B · C→C 대조 + 학습 task 안 목적지 바꾸기 (그릇 6쌍, 와인병 2쌍), 520 ep, activation 기록. VGI-102 GPU 4, 상한 3 GPU-h. 뒤 후보: 잡은 뒤 지시문 지우기, 'pick up' → 목적지 짧은 문장, openpi 모델로 같은 실험.
- 2026-12-02 사람 지시: T044 layout 바꿔 평가 (pi05lib) — 원래 + LIBERO-PRO Goal 위치 교환 (뷰어 38개 = 서로 다른 교환 9개; 치즈↔스토브는 스토브를 화면 오른쪽으로 조금) + 새 layout 6개 (와인병 · 그릇 · 접시 · 스토브를 치즈 앞 = 카메라 쪽 약 10 cm; 캐비닛 · 선반을 치즈와 교환 후 카메라 쪽 5 cm + 180° 회전) = 16 layout × (Goal 10 + 조합 31) × 10 = 6,560 ep. 미리보기 확인 후 실행. VGI-102 GPU 0, 상한 20 GPU-h. 핵심: 물체가 옮겨지면 이름 붙은 물체를 따르나, 원래 자리를 따르나.
- 2026-12-03 사람 지시: T045 VLM 지시문 embedding 지도 (CPU) — Goal 학습 문장 10 + 조합 31 의 지시문 구간 벡터 (T028 vlm_seg 18층 · vlm_tok_pc 7층) 를 첫 호출 (같은 init 이면 화면이 같아 문장 차이만 남음) 에서 거리표 · 군집 · PCA · t-SNE 로 보고, 가장 가까운 학습 문장이 실제 대체 task 와 맞는지 · 새 목표 성공과 관련 있는지 검사. 이미지 가린 문장만 계산과 비교, 시간에 따른 변화.
- 2026-12-05 사람 지시: transcoder 35개 층 전체 학습을 GPU 1, 2에서 진행 (데이터: LIBERO 네 suite) → T049. 결과: 1,673 ep × 40 frame, 약 14.8 GPU-h. 평가 nMSE 동작 담당 0.002–0.12 (대부분 0.02–0.05), VLM 1–15층 0.24–0.41 (손목 카메라 토큰이 가장 어려움), VLM 0·16층 0.04·0.03. 다음은 2단계 충실도 관문 (사람 지시 대기).
- 2026-12-05 사람 지시: 2단계 진행 → T050. 관문 (top-30 개입 Spearman ≥ 0.5): k=0 0.80 통과, k=9 0.45 미달. error 몫 0.07. closed-loop Goal train10: 원래 97, 전부 transcoder 교체 97, VLM 만 94. 다음은 3단계 (그래프 구축, k=0 기준; 사람 지시 대기).
- 2026-12-06 사람 지시: 2단계 더 엄밀하게 (VLM feature 따로, 여러 목표) + VLM 진단 → T051. 동작 담당 feature 통과 (Spearman 0.81 / 0.75 / 0.51), VLM feature 미달 (0.32). VLM error 의 실제 영향이 선형 몫보다 큼 (전부 제거 시 velocity 44–94% 변화, 손목 카메라·text). 실험 정리 아티팩트 https://claude.ai/artifact/Fght2YETMoWyaoFAk5EkX7
- 2026-12-06 사람 지시: 원인 확인 1번 (attention 고정 제거) → T052. 진짜 모델 1차 gradient 는 VLM feature 제거를 0.97 로 맞춤 (비선형 아님). 실패 원인 = QK 경로 (VLM feature 효과의 약 절반, 대부분 동작 담당 attention) + error 고정으로 빠지는 transcoder Jacobian (attention 고정 조건에서도 LRM 0.35–0.40). 동작 담당 k=9 저하도 transcoder Jacobian 탓 (T050/T051 해석 정정).
- 2026-12-06 사람 지시: (A) 진짜 모델 gradient·Jacobian 으로 그래프 + QK 분석 → T053. 분해 identity 정확 (≤ 8e-5), edge·출력 효과 실제 제거와 0.97–1.00 (k0). 단 VLM 은 분산적 (상위 500 노드가 |TE| 10%, feature 출력의 22–34% 가 error 로). VLM 직접 효과의 55% 가 동작 담당 attention 경유 (14–17층, text · <bos> · 손목 카메라 쪽).
- 2026-12-07 사람 지시: 계속 진행 → T054 그래프 주요 feature 해석 (85개, 4,012 frame). sparse feature 는 뜻 분명 (동사, bottle·drawer·soup, wine bottle 구절, 집게 앞 물체, 접근 초기 시야, 와인병·그릇 운반) 이지만 큰 노드는 dense 상시 feature (VLM Σ|TE| 78%, 동작 담당 96%). 동작 담당 0층은 입력 noisy action 축 읽기.
- 2026-12-07 사람 지시: closed-loop 개입 (1번) + openpi π0.5 DROID checkpoint·DROID 일부로 실험 가능성 조사 → T055. 이름 붙은 feature 하나·작은 묶음을 지우거나 키우거나 고정해도 성공률 그대로 (38 job 중 37), 'bottle'·rack 구절 고정으로 목표 안 바뀜 (rack 구절 1500 에서 팔이 rack 쪽으로 7 cm 끌리지만 놓지 않음). feature 방향은 같은 크기 무작위보다 궤적을 1.3–8배 더 바꿈. DROID 조사: lerobot/pi05_droid 로컬 캐시에 있음, T017 로더 (commit e4b9769f, branch 없음) 재사용 가능, lerobot/droid_1.0.1 앞 10,000 에피소드 42 GB, closed loop 불가 (공개 시뮬레이터는 jointpos 가중치) → open-loop 만. 보고서 /outputs/VLA-shortcut-exps/analysis/droid/feasibility.md.
- 2026-12-07 사람 지시: DROID circuit tracing 은 전용 세션 "VLA-MI DROID circuit tracing" 에서 진행. 같은 branch lab/vla-mi, 실험 번호 T060 부터 (T055–T059 는 이 LIBERO 세션 몫).
- 2026-12-07 사람 지시 (DROID 세션): 범위 (a) 를 GPU 0 에서 시작 → T060 로더·데이터 (앞 500 에피소드), T061 관문: lerobot/pi05_droid 는 openpi JAX 와 noise 흔들림의 0.1% 이내로 일치, open-loop 오차 0.059 (속도 0 0.124, 직전 유지 0.105), gripper 94%. 주의: offline 로드 시 무작위 가중치로 조용히 돌아가는 문제 막음. T062: 지시문만 바꾸면 바꿔 쓰기는 무시 (noise 의 1%), 다른 task 문장은 demo 오차 +65–70% · 빈 문장 +32%, 효과는 꼬리가 무거움 (중앙 0.37×noise, 1/6 frame 이 3배 이상). → 범용 모델은 지시문 뜻을 쓰지만 대부분 frame 에서 장면·state 가 행동을 정함.
- 2026-12-07–09 사람 지시 (DROID 세션): transcoder 를 DROID 30,000 에피소드 (15 frame 간격, 369,579 frame) 로 GPU 1·2·4·5 에서 학습 → T063. VLM nMSE 는 LIBERO 와 비슷 (6–11층 .27–.42), 동작 담당 8–15층은 2–5배 나쁨. 사람 질문 "VLM nMSE 가 이렇게 크면 문제 아닌가" → T064 검증: 검증 786 에피소드에서도 값 그대로, 동작 담당 transcoder 로 바꾼 open-loop 는 원래와 거의 같음 (noise 의 6%), VLM 을 바꾸면 action 이 noise 의 2배 바뀌고 GT 오차가 속도 0 기준보다 나빠짐 (cos 0.66, LIBERO 0.89). → 동작 담당 그래프는 쓸 수 있고 VLM 쪽은 error node 몫이 클 것; 오차는 손목 카메라와 letterbox 검은 띠에 몰림.
- 2026-12-09 사람 지시: 다음 후보 목록을 아티팩트에 반영하고 GPU 4 에서 하나씩 진행 → T056 (activation patching, 81 job). 목표 (stove ↔ plate) 는 VLM attention 층 ~4–7 이 단어를 이미지 token 으로 옮기고, 동작 담당이 손목 카메라 token 의 층 12–14 K/V 에서 읽음 (충분·필요). text K/V 는 통째로 바꿔도 목표 안 바뀜. 다음 T057 (feature 묶음 용량 곡선, 이미지 위치 MLP 4–11).
- 2026-12-09 (같은 지시, 2번) → T057: 이미지 위치 VLM MLP 4–11 에서 두 문장 사이 차이 나는 transcoder feature 를 차이 순으로 바꾸기. 층당 ≈ 6,500 개가 다르고, 상위 100 개 (차이의 26%) 는 효과 0, 1000 개 0.4 (반대 방향 0.9), 2000 개 0.8, 전부 1.0. 무작위는 3000 개도 0. 목표는 수천 개 feature 에 분산. MLP 8–11 만이면 error 까지 바꿔야 뒤집힘.
- 2026-12-09 (같은 지시, 3번) → T058: 손목 12–14층에서 key 만 바꾸면 0, value 만 바꾸면 0.9 (양방향, 모든 층 key 도 0) → 목표는 attention 위치가 아니라 읽는 내용 (value) 으로 전달, 계획한 QK 분해 대신 value 쪽 분석. Δv 의 상위 16 / 64 방향 (256 중) 이 에너지 55–66% / 76–87%, 다른 task 기록 기저로 value 차이의 16 방향만 옮기면 0.7, 64 방향 0.9 (반대 방향 0.2 / 0.7), 무작위 부분공간 0. 작은 k 는 놓기를 망가뜨림. → 동작 담당이 읽는 곳에서 목표 신호는 저차원 (feature 기저에서는 수천 개).
- 2026-12-09 (같은 지시, 4번) → T059: dense feature 분해. 동작 담당 0층 dense (그래프 동작 담당 Σ|TE| 의 88%) 는 그 step 의 noisy action 입력 한 축을 읽음 (과제·frame 무관, step 0 에서는 입력 분산의 59% 가 padding noise) → flow matching 의 x_t 항. VLM text dense 는 token 종류 (상황 의존 부분은 State 숫자 위), 손목 dense 는 고정 위치 패턴 25% + 국소 내용. 위치 평균을 빼고 VLM 13·15 재학습: 재구성 그대로, 13층 dense 19 → 2개, 일부는 명사/동사 feature 로 나뉘나 f31873 은 분산 유지. 번호: 이 LIBERO 세션은 T059 다음부터 T070 을 씀 (T060–T069 는 DROID 세션 몫으로 둠).
- 2026-12-09 (같은 지시, 5번) → T070: VLM transcoder 보강 파일럿 (13층). 위치 평균 + skip 으로 nMSE 0.278 → 0.251, 2배 사전은 0.246 으로 거의 무효. 13층 MLP 를 transcoder 로 바꾼 action 변화 0.081 → 0.075 (위치 평균으로 바꾸면 0.143, noise 다시 뽑기 0.075). 18층 전부 재학습은 보류, 이후 재학습에 위치 평균 + skip 사용.
- 2026-12-09 (같은 지시, 6번) → T071: suite 별 지시문 듣는 정도 (open-loop, 1,000 frame). 다른 과제 문장으로 바꾸면 action 변화 Goal 0.94 vs Spatial 0.55 · Object 0.45 · Long 0.34. 동작 담당이 단어를 직접 읽는 몫은 suite 마다 비슷 (0.07–0.12), 차이는 VLM 이 지시를 이미지 token (손목, 9–17층) 에 써 넣는 경로 (Goal 0.68 vs 0.15–0.30). 동작 담당 attention 배분은 suite 간 같음.
- 2026-12-09 (같은 지시, 7번) → T072: 대체 지시문을 따르나·무시하나·실패하나. open-loop 60개: follow 비율은 이미지 token 경로 크기와 Spearman 0.62, text 직접과는 0.00 → 무시 = VLM 이 지시를 이미지 token 에 덜 씀, 실패 = 잘 쓰지만 동작 담당에 그 동작이 없음. closed-loop 에서 이미지 token value 의 지시 성분만 2–4배 키우면 shortcut 90 → 39%, Goal 무시 지시 2개는 거의 항상 따름, Spatial 은 대부분 실패로 → 쓰기 부족은 원인이지만, 학습에 없는 동작이면 하류가 막음.
- 2026-12-09 (같은 지시, 8번; 사람 지시 "진행해" = 방법 2 메커니즘 분해 포함) → T073: 잡기 결정 회로. 손목 이미지 token 의 value 가 신호를 나르고 (제거 시 100% 다시 열림, key 만은 0), 0 기준 그래프에서는 VLM → action expert edge 의 73% 가 "어디를 보나" (qk_ae). KV 경계 대조 IG: value 0.76 중 0.66 이 action expert 의 이후 attention 경유 → VLM key 가 아니라 action expert query 가 움직임. action expert 12–17층 attention 패턴만 바꿔도 결정 90–99% 뒤집힘. 결정은 이진이 아니라 chunk 안 전환 시점 (증거 ↑ → 한 위치씩 일찍 닫음). 반복 feature 34개 제거는 3% (그래프 예측과 일치) → 표지이지 병목 아님.
- 2026-12-10 (같은 지시, 9번; 사람 지시 "0번 gpu에서 진행해" = 선행 연구식 QK attribution, query feature × key feature 쌍) → T074: 잡기 결정의 head 는 L15h4 · L15h2 · L14h1 · L16h6 등 (12–17층 함께 작동, L15 필수), 점수 변화의 79–89% 는 query 가 움직인 것. query 를 움직이는 것은 동작 담당 head 가 손목을 읽은 출력 (0.66), 단일 최대 AE L14h1 (각 결정 head Q 의 약 30%, value 내용 약 60%). 짝 key 는 VLM 11–14층 MLP feature 가 만든 손목 key 와 action token 상수 key → L15h4 · L16h6 이 손목에서 실행 action token 으로 시선 이동. 상위 20 성분이 head 효과 41–82%, 무작위 0. deployed 에서 driver 6 head 출력만 바꿔도 닫는 위치 2 → 6 (61% 다시 열림), 결정 head 패턴 고정 시 막힘.
- 2026-12-10 (같은 지시, 10번; 사람 지시 "작업 하면서 내 질문에 답변해줘" = SAE 로 바꾸면 들어오는 edge 해석이 어려워지는 이유 답변 + 다음 후보 진행) → T075 (#9 seed 안정성): VLM 13 · 15층 transcoder 를 seed 만 바꿔 재학습 (같은 frame, nMSE 같음). 살아 있는 feature 중 다른 seed 에 상관 ≥ 0.7 짝이 있는 것 13층 13%, 15층 8% (출력 상위 100 도 11–17%) → 기저 대부분은 seed 의 선택. 단어 feature 'bottle' 0.98–0.99 · 'put' 0.79–0.91 은 다시 나옴, 'put' 변형 · rack 구절 · 손목 집게 앞 등은 무리 · 영역으로만 다시 나옴 (0.37–0.87). 층 · 영역 합에 기댄 결과 (T056–T058, T073, T074) 는 영향 없음, 단일 VLM feature 노드 주장은 단어 feature 에만 유효. 1.75 GPU-h.
- 2026-12-09 사람 질문 "VLM transcoder 재학습은 dictionary 키우는 것밖에 없나" → 진단 T065 + 변형 비교 T066: VLM 층 하나씩만 바꾸면 action 은 noise 의 0.3배 이내지만, 모두 바꾸면 오차가 쌓여 2.6배 (단순 합보다 큼, 6층부터 급증). 8층으로 비교한 학습 설정 변화 (2번 학습, skip 항, 검은 띠 제외, 32×) 는 nMSE −10%, action 차이 −20–30% 에 그침. letterbox 검은 띠에 실제 MLP 출력을 남기면 공짜로 −22%. → 층별 재학습만으로는 부족, 오차 누적을 직접 다루는 학습 방식이 필요.
- 2026-12-05 사람 지시: attention 고정 유지(옵션 1)로 진행 → 1단계 transcoder smoke T048 (GPU 1). 결과: 120 ep 학습 시 평가 nMSE VLM 8층 0.42 / 동작 담당 12층 0.087 (FiLM) · 0.106 (FiLM 없음). 학습-평가 차이가 크고 에피소드 수에 따라 줄어듦 (VLM 30/60/120 ep: 0.55/0.47/0.42; 동작 담당 0.19/0.14/0.087) → 병목은 데이터 다양성. 전체 35층 학습 계획은 승인 대기.
- 2026-12-05 사람 지시: norm 처리는 (b) massive 채널 별도 처리 먼저, 별로면 (a) 분모 미분 포함 → T047 (GPU 1). 결과: massive-1 은 VLM 쪽은 충분 (Pearson 0.70 = full 0.72) 이나 동작 담당은 0.69 (full 0.96) → full (norm 위치·토큰마다 ⟨h0,Δh⟩ 크기 노드 하나) 채택. 보존식은 유지되나 b_eff ≈ J 라 A 는 몫이 아니라 제거 효과로 해석. 남은 차이는 attention 고정 (prefix 노드 0.72).
- 2026-12-04 사람 지시: circuit tracing 0단계 (LRM 구현·정확성 확인) → T046, VGI-102 GPU 1. 계획·해설: https://claude.ai/artifact/YUMxhgZgSjvKuACe35pGVt. 결과: C1–C4 PASS (직접 짠 forward = lerobot 비트 일치, 보존식 상대 잔차 ≤ 2.8e-7, padding 기여 0). 단 norm 분모 고정 선형화가 원래 gradient 와 안 맞음 (Pearson 0.06; attention 만 고정하면 0.999) — 원인 massive activation (prefix 채널 674 가 층 1–11 Σh² 의 89–96%, 동작 담당 채널 364 가 43–74%). 1단계 전 norm 처리 방식 결정 필요.
- 2026-12-01 확인 (openpi 215abfb, 읽기만): openpi π0.5 는 기본으로 state 를 문장에 넣지만 (pi0_config.py:40 discrete_state_input=pi05), 공식 LIBERO 설정 pi05_libero 는 끔 (training/config.py:745 discrete_state_input=False) → 문장은 "{지시문}\n" 뿐이고 π0.5 에는 state_proj 가 없어 (pi0.py:97,151) state 를 전혀 안 받음. 우리 pi05lib 는 lerobot 이 그 LIBERO base 를 6k step 더 학습한 것 (pi05.mdx:375, train_config pretrained_path lerobot/pi05_libero) 이고, lerobot 기본 파이프라인이 "Task: …, State: …;\nAction: " 로 넣어 state 를 받음. T041 N 조건 문장 "Task: …;\nAction: " 는 base 학습 형식과도, 미세조정 형식과도 다름 → 성능 변화에 형식 변화가 섞일 수 있음. 정보만 빼는 대조 (State 숫자를 고정값으로) 후보.
- 2026-11-27 사람 지시로 /outputs/VLA-shortcut-exps 정리 (옮기기만, 삭제 없음): 안내 README.md 새로 (실험별 표 · 정리 페이지 링크), kubectl/ → experiments/ (옛 경로 링크), kubectl/rsa_decoding → analysis/rsa_decoding (링크), cand31/ → _archive/cand31_old_copy (experiments/libero_goal_composition 의 옛 사본), experiments · analysis · runs 에 README. 정리 대기 (사람 결정): starvla/ 30 GB (11-09 삭제 지시 대상으로 보임), _archive 사본 1.4 GB, /data0 hf_cache 59 GB. → 2026-11-27 사람 지시로 삭제: starvla/ (30 GB), cand31 옛 사본 (1.4 GB), experiments/goal15 (146 MB, cand31 에서 같은 15개 재평가). hf_cache 는 유지. 옛 경로 링크 (kubectl, sae_ae, analysis/sae_vlm_traj, experiments/rsa_decoding) 도 사람 지시로 삭제 (2026-11-27); 미병합 브랜치 스크립트의 옛 기본 경로는 다시 돌릴 때 새 경로를 인자로. LIBERO-PRO 결과도 한 묶음으로 (2026-11-27): runs/bench-pi05lib-pro_all → experiments/libero_pro/_raw/run, analysis/pro_traj → experiments/libero_pro (overlay = 8_attention_overlay, 분석 README = ANALYSIS.md, 새 개요 README); 기록 파일 (episodes.jsonl, run_meta.json, index.csv 등) 안 절대 경로를 새 위치로 치환 (로그 · 캐시는 그대로).
- kubectl 서버 사용량: T015 smoke 2.0 GPU-h (2026-10-31), VLM SAE ≈14 GPU-h 승인 → 실제 합계 ≈11.2 GPU-h (smoke 포함).
- **2026-10-30 사람 지시: GPU 를 쓰는 일은 smoke 포함 모두 kubectl 서버에서 (baccus-VLA-shortcut-exps 세션에 넘김). 이 컨테이너 GPU 0 은 쓰지 않는다.** L2 명세는 CPU 테스트 + 서버용 smoke 스크립트로.
- 2026-10-25 사람 지시: 당분간 GPU 0번만 사용. launch.sh 는 GPU 를 고를 수 없으므로 run 은 CUDA_VISIBLE_DEVICES=0 에서 순서대로 직접 실행
  (출력은 /outputs/VLA-shortcut-exps/runs/<run_id>/ 동일). 동시 run 1개 → 벽시계 시간 = GPU-h.
- P2 범위 결정 대기 (2026-10-26, 사람에게 질문). T001 smoke 실측 (RTX 4090, GPU 0): ≈45 ms/step, 모델 로드 60–90 s/run.
  ep 당: pi05lib C0 5.5 s (조기 종료), 300 step 조건 ≈14 s, pi05base 는 항상 max step (≈13–14 s, l10 은 ≈24 s).
  → P1 파일럿 (Spatial·Goal × C0/C1/C4/C5 × 10 task × 10 ep, 두 모델) ≈ 9–10 GPU-h.
  → P2 전체 (4 suite × 17 조건-변형 × 50 ep) 는 pi05lib ≈ 80 h, pi05base ≈ 130 h → GPU 1개로는 축소 필요 (P1 후 결정).

## 백로그
- **CPU 아키텍처 재현성 (2026-11-20 baccus)**: ferrari (EPYC 7763 Zen3) 와 이 컨테이너 호스트 VGI-102 (EPYC 9554 Zen4, AVX-512) 사이에서 기본 OpenBLAS 커널이면 sim 이 갈라짐 (기록 action replay 6개 중 2개 eef 0.6–1.4 mm 차이, patch init_states 바이트 다름). OPENBLAS_CORETYPE=ZEN 이면 바이트 동일·replay 차이 0. 두 머신 결과를 비트 단위로 맞추려면 이 env 를 설정 (setup·실행 스크립트 기본값 후보). 렌더는 GPU 간 픽셀 1 레벨 차이 소수.
- ferrari 실험 환경 사본: /workspace/VLA-shortcut-exps-kubectl (cdd3aec6 clone + lerobot-l90 worktree, 자체 .venv; 이 repo 와 별개). GPU 스크립트는 GPUS=<ids> 필요.
- ~~common.resolve_path 의 libero import 버그~~ → T019 에서 다시 고침 (2026-11-10).: 평가 계획 (ours/adapter plan → run_eval.plan_variants → common.variants_for → resolve_path) 이 ensure_libero_config 전에 `from libero.libero import get_libero_path` 를 해서 ~/.libero/config.yaml 이 없으면 input() 에서 멈추고, 있으면 다른 venv 경로를 씀 (이 컨테이너의 ~/.libero 는 RACA venv; BDDL 130개 동일이라 과거 결과 영향 없음). 수정 (find_spec 로 bddl_files 찾기) 은 삭제된 exp/sc-starvla 에 있었음. 우회: LIBERO_CONFIG_PATH 를 fix config 로.
- **SAE 분석 (T015 뒤)**: 참고 arXiv 2603.19183 (π0.5 PG5 위주, mean-pool, TopK+AuxK ER=1). 후보: feature 별 지시/장면 민감도 (C0 vs C4/C5/C1 같은 init), shortcut feature ablation·steering 으로 SR_new 변화, 패치 단위 위치 feature (H4), 층별 지시문 정보 소실, base vs finetune diffing, generality 비율 ↔ testbed shortcut 점수 상관 (T011 변형), 대조군 (norm·빈도 맞춘 무작위 방향 ablation, splice-in 성공률).
- **T014 Object 조건 반영 (T009 뒤)**: 문서 "Shortcut Testbed 설계" > 테스트 예시 > "Object 에서의 C0–C8" (다른 세션 작성, 2026-10-28). C4-a·b·c 는 instruction 세트와 같음. 바꿀 것: C6 = 장면에 없고 반대쪽 대상 자리에서 학습한 물체의 문장 (지금 cross_task 는 다음 태스크 = C4 와 같은 문장), C7 = 두 대상 자리 물체 맞바꿈, C8 = 대상 제거 (init state free joint 편집), 물체별 In(basket) + 첫 파지로 장면/문장 자리/지시/그 밖 4분류. Object quick = C0·C1·C4 (+C7).
- **LIBERO-Plus·PRO 도 MuJoCo 3.8.1 + 자체 config → T009 수정 미적용, 같은 렌더·튕김 문제 가능성** (T009 병합 후 확인).
- ~~평가 환경 ≠ 학습 데이터~~ → T009 병합으로 해결 (아래 결정 로그). Object·LIBERO-10 평가 가능. 이후 run 은 run_meta.libero_env 로 raw/fix 구분: LIBERO-10 t0·t1·t7 (LIVING_ROOM_SCENE1/2) 은 평가 렌더에서 milk·orange juice·ketchup 이 테이블 위에 없음 (sim z≈0.9–1.05 m), Object 는 바닥 텍스처·조명이 다름. Spatial·Goal 은 일치. 원인(자산·BDDL 버전) 조사 후 Object·LIBERO-10 평가.
- paraphrase 6개 사람 검수 필요 (spatial 2, goal 2, l10 2; instructions/<suite>.json 의 review 필드). C3 실행 전에.
- libero_10 t9 C4-a feasible=false 는 스크립트 정책 한계 (C0 도 실패). 포함하려면 teleop 확인 필요.
- submit.sh (T003) codex 리뷰 3건, 파일럿 후 수정: driver 가 죽으면 run 이 running 으로 남음(check-runs 에선 stale 로 보임),
  같은 run 동시 제출 경합, --hours 검증 없음. **파일럿 중에는 .claude/worktrees/sc-pilot 의 submit.sh 를 고치거나 worktree 를 지우지 말 것**
  (driver bash 가 그 파일을 읽으며 실행 중).
- T004 batched 경로: npz·mp4 교체가 서로 독립이라 이론상 두 시도의 파일이 섞일 수 있음 (commit 된 npz 가 깨져 있어야 생기므로 사실상 불가, codex 2차). attempt 별 경로로 바꿀 때 같이.
- metrics.py C0 repeat 키에 base seed 가 없음 (codex 2차 리뷰). 지금은 seed 7 하나라 무해. 여러 seed 를 쓰기 전에 고칠 것.
- π0, OpenVLA-OFT: π0.5 결과 후 결정 (OFT 는 별도 환경 필요)
- 자체 학습 모델(suite별 학습) 포함 여부 (설계 3장 열린 질문)
- C9 vision-only 학습

## 결정 로그
- 2026-10-25 설계 문서 채택, 통합 브랜치 `shortcut-learning-exps` 생성. 1차 모델은 lerobot 내장 π0.5·π0.
- 2026-10-25 사람 지시: 1차 모델을 π0.5 base vs π0.5 LIBERO finetuned 로 변경. π0·OpenVLA-OFT 는 보류. GPU 예산은 파일럿 실측 후 확정.
- 2026-10-25 T001 harness 병합 (exp/sc-harness 899e6a40). smoke: pi05lib goal C0 4/4, C4 새 지시 3/4·원래 goal 0/4, pi05base 전부 0/4.
- 2026-10-25 사람 지시: A100 80GB × 4 서버용 고속 실행 경로를 코드만 구현 (T004, 실행 안 함). 결과는 exec_mode·GPU 별로 구분해 단일 GPU 결과와 짝짓지 않는다.
- 2026-10-25 사람 지시: 파일럿이 끝나면 결과 문서에 영상 위주로 정리. T005(analysis) 가 영상·manifest 를 만들고 lead 가 문서에 올린다.
- 2026-10-25 T002 병합 (exp/sc-instructions 4d97228c). swap 102개 중 101 feasible. codex 리뷰: goal t3 swap 의 Open 누락 지적은 원본 goal 도 In 만 쓰므로 유지.
- 2026-10-25 T004 병합 (exp/sc-multigpu 1b7a67f1, CPU 테스트 25/25). P2 추정: 46,100 ep, 단일 경로 ≈162 GPU-h, 4×A100 ≈6 h (범위 3–11 h, 미측정 β 가정).
- 2026-10-26 P1 완료 (16 run, 7.04 GPU-h). pi05lib: Spatial 은 지시를 바꿔도 원래 goal (C5 94.0% vs 새 0.5%, C4 61.1% vs 30.0%), Goal 은 언어 사용 (C1 13.0%, C4 새 40.0%). pi05base 전 조건 0% → 대조군 역할 못 함.
- 2026-10-26 T005 결과 문서 반영 (개요·π0.5 LIBERO·π0.5 base 탭, 영상 18개, SR 차트). T006 GPU 확인 (4090): batched N=4 가 single 대비 3.4× (70 vs 20.8 step/s), β=0.27. single vs batched 일치: success_orig 24/24, grasp 24/24, C4 success_new 13/16 (bf16 배치로 step 0 부터 action 차이 ≈1e-3, C4 에서 궤적이 갈라짐) → batched 결과는 single 과 절대 짝짓지 않는다 (metrics 기본 차단). P2 추정: single ≈173 GPU-h, 4×A100 P=2 N=8–16 ≈5–6 h (3–7 h, A100 값 미측정).
- 2026-10-26 사람 지시: pi05lib 의 지시 미이행 케이스가 학습 instruction (완전·부분 일치, 같은/다른 장면) 과 관련 있는지 분석 → T007 (analysis, CPU).
- 2026-10-26 T007 결과: 학습 데이터 = HuggingFaceVLA/libero 40 문장/1,693 ep (LIBERO-90 없음). swap 60개 중 완전 일치 10 (전부 Spatial C4-a, 다른 장면), 같은 장면 0. SR_new: Spatial L2 56.0% / L4 3.3% / L5 0.4%, Goal L4 34.7%. 처음 보는 구성요소(특히 목적지)는 거의 항상 실패, 그러나 학습 문장 그대로도 Spatial 4/10 은 원래 bowl ("next to …" 3개 모두 실패) → 미이행은 학습 노출 부족만으로 설명 안 됨. 문서 π0.5 LIBERO 탭에 섹션·차트(widget 4e7b2319-b42d) 추가.
- 2026-10-26 사람 지시: LIBERO 학습 데이터(HuggingFaceVLA/libero) 를 빠짐없이 시각화 → T008 (analysis). 문서에 "학습 데이터" 탭 + suite 별 하위 탭으로 정리 예정.
- 2026-10-26 T008 학습 데이터 시각화 완료 (HuggingFaceVLA/libero rev 86958911, 34.9 GB → /outputs/VLA-shortcut-exps/data/hf_libero/). 첫 프레임 → task 정확도 (DINOv2+logreg): Spatial 90.0 / Object 100 / Goal 8.9 / LIBERO-10 89.7% (배치 상한 91.9/100/11.7/91.3). Goal 도 진행 10% 에 71%. Spatial t7·t9 는 같은 물리 배치. 문서 '학습 데이터' 탭 + suite 하위 탭 4개에 197 그림 반영.
- 2026-10-28 사람 결정: testbed 구축. 학습 GPU = 4×A100 서버 + GPU 0, 벤치마크 1차 = LIBERO-Plus·PRO (X·MAX 보류), 모델 = lerobot 내장 + 플러그인 템플릿 (외부 모델 보류). T009–T011 동시 시작.
- 2026-10-28 T011 병합 (exp/sc-train ce58993e). preset: sc_template·smolvla·pi05·pi0, effective batch 고정 (pi05 256, 6k update), 변형 instr=blank|paraphrase (frame 별 결정적)·suites=, --variant-eval same|none. ckpt_registry.tsv = /outputs/VLA-shortcut-exps/ckpt_registry.tsv. W&B 키 거부 → offline.
- 2026-10-28 T010 관찰: 기존 in-process 경로도 긴 C4 에피소드에서 action 이 bit 단위로 재현되지 않음 (같은 설정 반복 8/12 bit 동일, 결과 수준은 일치). 짝 비교는 결과 수준(성공·파지)으로만 해석.
- 2026-10-28 T010 병합 (exp/sc-bench-core 458606fd). 프로토콜 sc-policy/1, server↔in-process 결과 24/24 일치. T012 LIBERO-Plus·T013 LIBERO-PRO 시작.
- 2026-10-28 다른 세션이 테스트 예시 탭에 Object 설계 추가 → lead 가 일관성 정리 (C4-c 추가, C6·C7·C8·판정은 미구현 표시, 한눈에 표·설계 탭 반영, T014 백로그).
- 2026-10-28 T012·T013 [DONE] (수정 중). Plus: 모든 변형이 원래 goal 유지 → Plus 는 겉모습 강건성만 잰다. PRO: task 축 π0.5 새 goal 0/8, 원래 goal 5/8; 단 PRO 지시문·init 혼선 확인 중.
- 2026-10-28 PRO 혼선 정리 (T013): PRO :language 는 40 중 15 만 학습 문장과 같음, 모든 축이 init 재추출 → testbed 기본 = 비언어 축은 학습 문장, task·semantic 축은 clean init. 재검증 task 축 새 goal 0/8, 원래 goal 6/8; position swap 4/8. 문서 테스트 예시 탭 PRO 섹션·한눈에 표 반영 (PRO task 축은 대상 물체를 주로 바꾸고 목적지는 Goal t2·L10 t4 만).
- 2026-10-28 T012 조명 축: fork 조명 변형의 약 절반이 같은 '불 꺼진' 화면 (Spatial t0 23/42, Goal t8 11/26, 레벨 무관; 렌더 경로 정상). 조명 결과는 레벨이 아니라 실제 화면별로 묶어 해석.
- 2026-10-28 T012 병합 (e086ef9f), T013 병합 (a621c4c2). testbed = ours + LIBERO-Plus + LIBERO-PRO. 벤치마크 venv 는 아직 L2 worktree 안에 있음 (Plus 12 GB, PRO 2.4 GB) → quick 을 돌리는 checkout 에서 setup 필요.
- 2026-10-29 T009 [DONE]: 원인은 MuJoCo 버전 (lerobot 3.8.1 vs 학습 데이터 ≤3.3.2; ≥3.3.3 sRGB → Object 바닥·salad dressing 어두움, ≥3.4 box-box 침투 → L10 t0·t1·t7 물체 튕김). 자산·init mirror 로 40 task 일치 27→40/40, Spatial·Goal 바이트 동일 (P1 비교 유지). P1 은 raw env 결과. codex 수정 요청 중.
- 2026-10-29 T009 병합 (7bc7a64f, exp/sc-env-fix fbfb6553; T008 시각화 코드 함께 병합). 기본 = fix env, SC_LIBERO_RAW=1 = P1 env. run_meta·resume identity·ours bench_version 에 libero_env 기록 (없으면 raw), raw↔fix resume 양방향 거부. codex 리뷰 3회 (blocking 3건 수정). mypy 는 기존 파일(p1_videos·train_overlap·train_data_*) 에러로 실패 상태.
- 2026-10-30 사람 지시: π0.5 모든 층 SAE. 이 컨테이너에서는 구현 + GPU 0 smoke 만 (T015, exp/sc-sae), 병합 뒤 전체 activation 수집·SAE 학습은 baccus-VLA-shortcut-exps 세션이 kubectl 서버에서. 기본: PaliGemma 0–17 + embedding (카메라·텍스트 그룹별 평균 저장) + action expert 0–17 (denoising step 별), 논문 B.1 설정.
- 2026-10-30 T015 병합 (exp/sc-sae 12ad3e6a). π0.5 37층 hook (PG emb+0–17 그룹별 평균, AE 0–17 step 별), TopK+AuxK SAE (논문 B.1), pod 분할·resume·서버 smoke.sh. codex 리뷰 4회 (lease 경합은 중복 작업만 생겨 수용). CPU 테스트 38, GPU 미사용.
- 2026-10-31 사람 지시: 용량 때문에 VLM (emb + PG 0–17, ≈64 GB) SAE 부터. AE 는 그 뒤. 서버 용량이 부족하면 끝난 산출물을 로컬로 받고 서버에서 지운 뒤 계속. 실행은 baccus-VLA-shortcut-exps (kubectl).
- 2026-10-31 서버 smoke PASS (exp/sc-sae 5df0e208 병합, A100×1): 수집 실측 17 ts/s. VLM 3분할로 ≈14 GPU-h — 사람 승인. a 배치 23:15 UTC 시작. VLM 만 요청하면 denoising 을 건너뛰는 옵션 (T015 후속, CPU) 을 b·c 에 적용 예정.
- 2026-10-31 T015 prefix-only 수집 병합 (exp/sc-sae 97c6901c): VLM 층만 요청하면 가장 깊은 PG 층 뒤에서 중단, activation bit 동일. A100 실측 full 22.3 → prefix-only pg11 까지 43.5, pg17 까지 32.2 ts/s. VLM a·b 완료 (VE pg00 0.972 → pg11 0.923), c 진행 중.
- 2026-10-31 T015 VLM SAE 완료 (19층, ≈11.2 GPU-h). emb·pg00–16 keep, pg17 보류 (dead 27.6%, action expert 가 읽지 않는 마지막 residual 이라는 가설). 데이터는 Mac mini (baccus). 다음: pg17 유효 rank 확인, SAE 분석 (지시/장면 민감도 등) 명세, action expert SAE 는 용량 확보 뒤.
- 2026-11-01 사람 지시: kubectl 서버의 shortcut-exps 데이터 전부 Mac mini (baccus server-backup/) 로 백업 후 삭제, pod 삭제. 서버에는 모델 캐시 (hf_cache/hub 7.4G) 만. 다음 서버 작업은 환경·데이터셋·Arrow 캐시 재구축 (~75G) 부터.
- 2026-11-09 사람 지시: 진행 중 실험 모두 중지, T016–T018 (StarVLA·π0.5-DROID zero-shot·언어 probe) 결과·로그·브랜치·서버 설치물 전부 삭제. 새 방향: LIBERO-Goal 에서 가능하지만 학습에 없는 새 task instruction 성능 측정 — 후보 초안 tasks/refs/goal-novel-candidates.md (N1 재조합 11 / N2 새 영역 3 / N3 새 동사 5 / N4 조합 4).
- 2026-11-10 사람 목표 확정: 정책 학습 → 같은 체크포인트로 {LIBERO 원본, 직접 설계한 LIBERO 변형, LIBERO-Plus 원하는 perturbation, LIBERO-PRO 원하는 perturbation} 중 골라 평가하는 환경. T019 (선택·묶어 실행·학습→평가 연결·libero 버그·Plus/PRO 렌더 확인·서버 setup·e2e) 와 T020 (변형 설계 도구: YAML → BDDL·init·실행 가능성·미리보기, 다중 목표 추적; 첫 예시 Goal 새 instruction 23 + Object C6–C8) 동시 시작. 경계: adapter catalog() 인터페이스, 병합 T019 → T020.
- 2026-11-10 T019 병합 (exp/sc-testbed-select ac6d3fd7): sc-bench --list / battery 검증 / custom_template, sc-train --then-bench, Plus·PRO render_fix (Object·L10 학습 렌더 일치; bench_version 에 fix 태그, 파일 sha 로 검증), setup_server --with-plus/--with-pro, e2e_smoke. codex 2회. exp/sc-sae 8652608a 도 병합.
- 2026-11-10 T020 병합 (exp/sc-variant-designer-v2 e2cdae1f): 변형 설계 도구 (YAML → BDDL·init → 실행 가능성 → 미리보기), condition custom + 다중 목표 추적·fallback 표 (C0 짝은 source_init_idx), catalog·validate 연결. 예시 103개 (goal15 30 + control 20 + Goal 후보 n01–n23 + Object C6–C8; feasible 78 / infeasible 5 / n/a 20), 갤러리 analysis/variants/gallery.html. TurnOff 는 not TurnOn 으로 판정. codex 3회. 서버 goal15_trainfmt 실행은 이전 commit cdd3aec6 (exp/sc-variant-designer) 로 진행 중 — 그 브랜치는 실행이 끝난 뒤 정리.
- 2026-11-23 사람 지시: basket near(+10 cm)는 위치 변화가 작음 → 바구니를 카메라 쪽으로 20·30 cm 당긴 조건 추가 (T022, baccus 서버, ≈1 GPU-h). reach 확인 후 거리 확정, 이후 거리별 내부 표현 분석.
- 2026-11-23 T022 거리 확정: +x 만 당기면 원근 때문에 바구니가 정책 화면 왼쪽 끝에 잘림 → 화면 오른쪽(world −y) 으로 함께 이동. 사람 승인 far25 = (0.25, 0.20) (원래 (0, 0.26) 에서 25.7 cm, 10 task 화면 안 왼쪽 여유 13 px, 50 init 안정, 물체 최소 거리 5.3 cm). far20 = 같은 방향 선 위 (0.20, 0.21) (20.6 cm, lead 결정, L2 확인 중). 실행 VGI-102 GPU 0, ctl·far20·far25 각 100 ep.
- 2026-11-23 사람 지시: GPU 1 에서 pi05lib 로 LIBERO-PRO·Plus 성능 + activation trajectory 분석, 참고 논문 Churchland 2012 (jPCA 회전 동역학), Gallego 2018 (조건 간 manifold 보존·CCA 정렬), Inagaki 2019 (이산 attractor). 범위는 '일단 LIBERO-PRO 만 전부' (4 suite × 6 교란, Object position 11 level, 340 항목 × init 10). T023: 정책 서버에 activation 기록 옵션 (action 비트 일치 확인) → 본 평가 → 성능·shortcut 비율 + 세 논문 방식 분석. 질문: 교란 실패 때 내부 상태가 학습한 task 궤적으로 끌려 들어가는가 (이산 attractor = '지시문은 스위치' 결론의 내부 근거).
- 2026-11-23 궤적 시각화 확장 (CPU): T024 basket 궤적에 시간·잡기/놓기 표시 + 원래 Object 고정 공간·40 task 공간 투영 (바구니 이동은 같은 공간 안에서 다른 자리, 다른 학습 task 로 바꿔치기 아님), T025 네 suite 같은 방식 (Goal 후보가 배운 task 로 빠질 때 잡기 전부터 그 task 궤적 위, patch_attention 0.79).
- 2026-11-23 사람 지시: patch attention 궤적이 task 구분에 가장 좋아 보임 → composition 성공 후보의 특징 추출 (예: 구성 task 궤적이 교차하는가). T026: cand31 29 후보 × 사전 특징 (구성 task 최근접 거리·교차 길이·시작 겹침·목적지 배타성·기본 task 끌림·attention 지도 겹침) vs 새 task 성공률, 특징 6종 비교, 후보 안 성공/실패 비교. n 작음 → 탐색적, A1 정의 사전 고정.
- 2026-11-24 T026 결과 (탐색적, 성공 후보 6/29): 구성 task 궤적 "교차" (A1) 는 성공과 무관 (patch ρ +0.20, 교차 0). 성공 = 두 원천 task 가 잡기 전부터 붙어 감 (A2_pre patch ρ −0.64 p=0.001, expert −0.52) + 목적지가 공유됨 (A3) + 성공 trial 이 잡은 뒤 물체 원천 → 목적지 원천으로 갈아탐 (90% vs 27%). 해석: 다가가는 구간을 공유하는 "Y 자" 조합만 이어짐. 확인하려면 A2_pre·A3 로 새 후보를 미리 골라 평가 (다음 후보).
- 2026-11-24 사람 지시: 궤적에서 더 의미 있는 해석 → T027 (CPU): (A) RSA — 특징 RDM vs 의미 (동사·물체·목적지·공간 수식·단어)·동작 (eef·gripper·action)·장면 RDM, 부분 상관, (B) 의미·동작이 갈리는 짝 (basket 같은 task 반대 동작, L90 lscene·cand31 대체 = 다른 지시 같은 동작) 에서 특징별 β, (C) 시간별 선형 디코딩·혼동 행렬·학습→대체 trial 일반화 (지시 vs 실제 동작). 주의: kubectl 특징은 크기 요약이라 gemma 의미 검정이 약함 → stage 2 로 PRO (실제 벡터) 반복. 선택지: 기존 실행 벡터 재추출 (GPU ≈3 GPU-h, 사람 결정).
- 2026-11-24 T027 stage 1 결과 (909621e3): 지시 의미를 따르는 것은 gemma 문장 token 뿐 (L90 lscene β 의미 0.49 / 동작 0.22), expert·action·patch_attention 은 실제 동작·장면 (β 동작 0.58–0.68). basket 같은 지시·다른 동작: expert 잡은 뒤 1.0→1.87, 문장 token ≈1. 40 task 분류 gemma 0.98·patch 0.93·expert 0.87·action 0.41, 그러나 처음 보는 task 의 동사·물체·목적지는 우연 수준 = 부품이 아니라 task 통째 저장 (조합 실패와 일치). L90 대체 trial 을 학습 분류기로: expert 실제 0.70 / 지시 0.02, 첫 2 호출부터. 한계: 크기 요약, L90 실제 동작 = 장면 겹침 → PRO stage 2.
- 2026-11-25 사람 지시: 신경과학 논문 (Churchland 2012, Gallego 2018, Inagaki 2019, Elsayed 2016, Kaufman 2014, Ames 2014, Kim 2024) 의 집단 활동 분석을 VLA 에 제대로 적용하려면 크기 요약이 아니라 벡터 (방향+크기) 가 필요 → T028 (rich 재추출, GPU 0) + T029 (분석, CPU) 병행. 핵심 가설: 동작 담당은 이해 담당을 층마다 W_K·W_V (2048→256) 로만 읽으므로, 지시문 차이가 그 read-in null space 에 있으면 "이해 담당은 구별, 동작 담당은 무시" 가 구조로 설명됨 (Kaufman). 그 밖에 token 축 (언어 단어·action 50 = 계획된 미래) 궤적, 준비/움직임 부분공간 (Elsayed), jPCA (token·denoise·호출 축), manifold (Gallego), 잡음 16개 probe 로 이산 attractor (Inagaki), 조합 코드 (Kim). 중간 지시 바꾸기 (Ames) 는 설계만.
- 2026-11-25 T029 stage A (PRO 벡터, Kaufman): "지시 차이가 동작 담당 read-in null space 에 있다" 는 새 목표 지시에서 기각 (potent 비율 0.30 > 무작위 0.25). 바꿔 쓰기 (같은 뜻) 만 null 쪽. 탐색 결과: 대체 에피소드에서도 VLM 은 지시 차이를 읽을 수 있는 공간으로 보내는데, 동작 담당의 상태 변화가 작고 action 출력에 안 닿는 방향 (null) → 병목은 VLM 이 아니라 동작 담당의 변환. stage B 에서 사전 등록해 재검정.
- 2026-11-25 T029 결과 (99bfda3c, 벡터 1,560 ep + PRO 3,390 ep): 운동피질 그림 중 π0.5 에서 보인 것은 Gallego (바구니 20·25 cm = 같은 동역학·다른 읽기, CCA 0.88/0.82; 반대편 = 다른 동역학 0.73) 와 Inagaki 부분 (학습 지시는 두 끝점 85–91%, 새 지시는 39–47% 끝점·20–24% 사이) 뿐. 회전 동역학 (jPCA R² 0.01–0.02)·준비/움직임 직교 (Elsayed, 무작위 수준) 없음. 지시 정보는 동작 담당 read-in 까지 도달 (Kaufman, null 에 숨지 않음; 같은 뜻 바꿔쓰기만 덜 읽힘). stage A 의 "동작 담당 변환 병목" 은 Goal 후보 사전등록 재검정에서 재현 안 됨 (후보와 혼재). Goal 후보 상태 = 원천 task 조합 (R² 0.48, 무작위 대비 +0.29). 잡음 16개는 거의 같은 곳 → 모드는 관찰·지시가 정함. 다음 후보: 내부 상태 직접 교란 (KV 바꿔 끼우기·방향 주입) 과 Ames 중간 지시 바꾸기 (1,080 ep ≈3.6 GPU-h, 설계 완료).
- 2026-11-25 사람 지시: 층별 activation 궤적을 신경 집단 벡터 방식으로 → T030 (CPU, T028 데이터만): 층마다 채널 벡터 (이해 담당 구간별 2048, 동작 담당 1024), 동작 담당 MLP 유닛 4096 (뉴런에 가장 가까움), 토큰 × 채널 (action 50, 언어) 로 궤적·유효 차원·층 × 호출 디코딩 (지시 vs 실제 동작)·β·갈라짐·Kaufman 18층·Gallego/Kim 층별·크기 요약과 비교. massive activation 채널 처리 사전 등록. 2단계 (이미지 포함 모든 토큰 크기 지도, VLM MLP 유닛, A·V, ≈1 GPU-h) 는 보류.
- 2026-11-25 T030 결과 (5458cc21): 같은 층 벡터 task 분류 0.72–1.00 vs 크기 요약 0.11–0.24 (처음 분석은 정보 대부분을 버림; 벡터 한 층 > 크기 18층 전체). 지시 정보는 VLM 문장 구간 층 0 (단어 embedding) 에서만 지시 쪽 (0.65), 이미지가 섞이는 층 1 부터 대체 trial 은 VLM 안에서도 실제 동작 쪽 (0.6–0.75) → shortcut 은 VLM 초반 층에서 장면이 지시를 덮으며 시작 (언어 token 개별 벡터엔 지시 0.3–0.4 남음). 동작 담당은 18층 모두 첫 호출부터 실제 동작 (H3). H1a/H1b 반대 방향 기각. VLM 마지막 2–3층 차원 붕괴 (PR 2–6). Gallego far "같은 동역학" 은 동작 담당 층 3 부터.
- 2026-11-26 사람 지시: 동작 담당 SAE 학습 → T031. 층 {2,5,8,11,14,17} × denoise {0,4,9} 토큰 평균 (+ 단계 9 토큰별), TopK+AuxK (T015 방식). 학습 뒤 T028 에피소드를 feature 로 바꿔 궤적·단계/task/action 선택성·대체 trial feature·바구니 feature·출력 potent 방향 분석. VLM SAE 궤적 분석은 T015 가중치 (Mac mini) 를 가져올 방법이 정해지면.
- 2026-11-26 사람 지시: VLM SAE activation 궤적 분석 → T032 (CPU). T015 SAE 가중치는 사람이 HF private repo KWSMooBang/pi05-vlm-sae 에 올려 둠 (sae-vlm-{a,b,c}/pooled_all/{emb,pg00–17}, 학습 데이터 전체의 sparse code 포함) → /data0/woosung/datasets/VLA-shortcut-exps/vlm_sae 로 받음. T028 구간 평균 + 토큰 수로 pooled_all 입력을 정확히 재구성 (emb 제외 18층). 분석: 학습 데이터 code 로 feature 이름 붙이기, feature 궤적, 대체 trial 에서 지시 feature vs 실제 동작 feature, 바구니 feature, read-in potent 방향.
- 2026-11-26 T032 결과 (1fdff0bd): 대체 trial 에서 이해 담당 SAE feature 는 실제 한 task 쪽이 켜지고 (0.65–1.0, 얕은 층에서 가장 강함) 받은 지시 task 쪽은 대부분 꺼짐 (0–0.3, 깊을수록 증가 pg01 0.02 → pg16 0.28). 같은 관찰에서 지시만 바꾸면 달라지는 feature 가 층 0: 76 → 층 12: 273 (켜진 것의 0.6% → 47%) → 지시 정보는 깊은 층에서 이미지 token 으로 섞여 들어오지만 장면의 학습 task feature 를 이기지 못함. 주의: SAE 입력은 토큰 90% 가 이미지인 평균 (장면 위주). 지시 전용 feature 는 깊을수록 늘고 (196 → 467), 단계 feature 는 층 2–5 최대.
- 2026-11-26 T031 결과 (483b6d30, 5.11 GPU-h): 동작 담당 18층 × 3단계 SAE. 대체 trial 은 모든 층·첫 호출부터 실제 task feature 쪽 (87–90%) — 이해 담당 SAE (T032) 와 같은 그림. 바구니 같은 쪽 이동은 거리에 비례하는 feature (같은 동작의 값), 반대편은 다른 feature 묶음 (다른 동작) → Gallego 결과 (T029/T030) 와 일치. 단계 감지 feature 는 가운데 층 (4–11), gripper feature 는 층 3–6. 얕은 층 (1–4) 은 massive 채널 때문에 해석 주의.
- 2026-11-26 사람 지시로 SAE 폴더 정리 (옮기기만, 삭제 없음): 안내 /outputs/VLA-shortcut-exps/sae/README.md. 가중치·분석 = /outputs/VLA-shortcut-exps/sae/{vlm/{weights→/data0 링크, analysis (T032)}, action_expert/{weights (T031 2단계), weights_stage1_t028, analysis, acts→/data0 링크}}; 대용량 = /data0/woosung/datasets/VLA-shortcut-exps/{libero/{hf_libero,hf_cache}, sae/{vlm (층별 펼침), action_expert_acts}, cache/, logs/}. 옛 경로 sae_ae, analysis/sae_vlm_traj 는 링크로 남김. 중복 LIBERO 사본은 사람 지시로 삭제 (2026-11-26): /data0 libero/hf_cache, /outputs/VLA-shortcut-exps/data/hf_libero (→ /data0 libero/hf_libero 링크로 대체); /data0 libero/hf_libero 하나만 남김 (파일 목록·크기·표본 md5 동일 확인).
- 2026-11-26 사람 지시: SAE feature 활성을 신경과학식 집단 벡터 궤적으로 분석 → T033 (CPU, GPU 0 h), a→e 순서대로: a 텐서 분해 (같이 켜지는 feature 묶음 자동 찾기), b 지시 / 실제 task / 시점 분산 몫, c 조합 task = source task 섞음 비율 (T029 A7 을 SAE 공간에서), d 이해 → 동작 통신 부분공간, e 궤적 기하 (갈라짐·속도·바구니 경로). 거의 안 켜지는 feature (학습 켜짐 < 0.1%) 제거: 이해 담당 pg00–17 36,864 → 35,783. 층 깊이를 시간축으로 보려면 층 공유 crosscoder 가 필요 → 사람 지시로 T034 (GPU 0) 동시 진행: 동작 담당 / 이해 담당 / 합침 3개.
