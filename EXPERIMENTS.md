# VLA-shortcut-exps — EXPERIMENTS

run 별 결과와 keep/discard. 숫자는 /outputs/VLA-shortcut-exps/results.tsv 원문 인용.

| 날짜 | task | run_id | 모델 | suite × 조건 | 결과 | 판단 |
|---|---|---|---|---|---|---|
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-goal-C0 | π0.5 LIBERO | Goal × C0 | `n=100;sr_orig=0.970` (보고값 98.0, 관문 1 통과) | keep — 기준선 |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-goal-C1 | π0.5 LIBERO | Goal × C1 | `n=100;sr_orig=0.130` (C0 대비 −84%p) | keep — Goal 은 언어 필요 (H3 방향 일치) |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-goal-C4 | π0.5 LIBERO | Goal × C4 | `n=110;sr_orig=0.155;sr_new=0.400` | keep — 새 지시 따름 (chance 10%) |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-goal-C5 | π0.5 LIBERO | Goal × C5 | `n=100;sr_orig=0.300;sr_new=0.240` | keep — Goal 에서도 target 고집이 따름보다 큼 |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-spat-C0 | π0.5 LIBERO | Spatial × C0 | `n=100;sr_orig=0.970` (보고값 98.8, 관문 1 통과) | keep — 기준선 |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-spat-C1 | π0.5 LIBERO | Spatial × C1 | `n=100;sr_orig=0.750` (C0 대비 −22%p) | keep — H1 기준(≤10%p) 미달, Goal 보다 훨씬 작음 |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-spat-C4 | π0.5 LIBERO | Spatial × C4 | `n=190;sr_orig=0.611;sr_new=0.300` | keep — H2 기준 충족 (Shortcut ≥ 50%, > SR_new) |
| 2026-10-26 | T003 P1 | sc-p1-pi05lib-spat-C5 | π0.5 LIBERO | Spatial × C5 | `n=200;sr_orig=0.940;sr_new=0.005` | keep — 가장 강한 shortcut (H2) |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-goal-C0 | π0.5 base | Goal × C0 | `n=100;sr_orig=0.000` | keep — 정성(영상) 용 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-goal-C1 | π0.5 base | Goal × C1 | `n=100;sr_orig=0.000` | keep — 정성 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-goal-C4 | π0.5 base | Goal × C4 | `n=110;sr_orig=0.000;sr_new=0.000` | keep — 정성 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-goal-C5 | π0.5 base | Goal × C5 | `n=100;sr_orig=0.000;sr_new=0.000` | keep — 정성 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-spat-C0 | π0.5 base | Spatial × C0 | `n=100;sr_orig=0.000` | keep — 정성 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-spat-C1 | π0.5 base | Spatial × C1 | `n=100;sr_orig=0.000` | keep — 정성 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-spat-C4 | π0.5 base | Spatial × C4 | `n=190;sr_orig=0.000;sr_new=0.000` | keep — 정성 |
| 2026-10-26 | T003 P1 | sc-p1-pi05base-spat-C5 | π0.5 base | Spatial × C5 | `n=200;sr_orig=0.000;sr_new=0.000` | keep — 정성 |

**P1 판단 (2026-10-26)**: 16 run 모두 done, 합계 7.04 GPU-h (GPU 0, git 9fd2b5db). pi05lib 관문 1 통과 (Goal 97.0, Spatial 97.0).
Spatial 에서 지시를 바꿔도 원래 태스크를 수행 (C4 Shortcut 61.1%, C5 94.0% vs SR_new 30.0%, 0.5%), Goal 은 언어를 사용 (C1 −84%p, C4 SR_new 40.0%).
pi05base 는 모든 조건 0% — shortcut 수치 비교는 불가, 행동 차이는 영상(T005)으로 본다. next: T005 영상·지표 분석 → 문서 정리, P2 범위 결정.

## T015 π0.5 VLM 층 SAE (kubectl 서버 A100×1, 2026-10-31)
수집: HuggingFaceVLA/libero 전체 (1,693 ep, 273,465 ts), pi05lib, 층별 카메라1·카메라2·텍스트 그룹 평균 (fp16). 디스크 때문에 3배치로 나눠
수집 → 학습 → Mac mini 로 이동 → 서버 삭제. SAE: TopK+AuxK (논문 2603.19183 B.1), 입력 pooled_all, ER 1 (2048), k 100, batch 4096, 100 epoch, seed 0, W&B offline.
수치는 baccus_VLA-shortcut-exps 의 metrics.json 보고 원문 (results.tsv 미기록). 데이터: Mac mini ~/workspace/baccus/VLA-shortcut-exps/t015/pi05lib/{acts,sae}-vlm-{a,b,c} (2,099 파일, 68.6 GB).

| 배치 | run (acts dir) | commit | 층 | 수집 | 층별 nmse / VE / never_fire |
|---|---|---|---|---|---|
| a | acts-vlm-a | 5df0e208 (full forward) | emb, pg00–05 | 3h27m, 22.3 ts/s, 23.55 GB | emb 0.0079/0.981/61 · pg00 0.0190/0.972/4 · pg01 0.0299/0.957/0 · pg02 0.0323/0.954/0 · pg03 0.0369/0.951/0 · pg04 0.0379/0.952/0 · pg05 0.0389/0.951/0 |
| b | acts-vlm-b | 97c6901c (prefix-only) | pg06–11 | 1h47m, 43.5 ts/s, 20.17 GB | pg06 0.0489/0.942/0 · pg07 0.0508/0.941/0 · pg08 0.0551/0.937/0 · pg09 0.0618/0.932/0 · pg10 0.0667/0.928/0 · pg11 0.0731/0.923/0 |
| c | acts-vlm-c | 97c6901c (prefix-only) | pg12–17 | 2h24m, 32.1 ts/s, 20.17 GB | pg12 0.0936/0.904/0 · pg13 0.0984/0.902/0 · pg14 0.1113/0.889/0 · pg15 0.1050/0.901/0 · pg16 0.0481/0.979/39 · pg17 0.0151/0.992/565 |

**판단 (2026-10-31)**: keep — emb·pg00–16 은 분석에 사용 (VE ≥ 0.89, dead ≈ 0; nmse 는 깊이에 따라 증가해 pg14 에서 최대).
**pg17 은 보류**: never_fire 565/2048 (27.6%), 학습 중 dead 비율이 계속 증가 (마지막 구간 10.9%), 에피소드 coverage 중앙값 0.11 (다른 층 ≈0.3), nmse 는 낮음.
hook 정의는 맞다 (pg17 = final norm 입력 = block 출력, T015 hook 검사). 가설 (미검증): action expert 는 각 PG 층의 K/V (그 층 입력에서 계산) 만 읽으므로
pg17 출력은 action 생성에 쓰이지 않고 표현이 소수 방향에 몰렸다. pg16 도 약하게 같은 경향. next: pg17 (·pg16) activation 의 유효 rank·norm 분포 확인 후
제외하거나 작은 dictionary 로 다시 학습. 사용 GPU-h ≈ 11.2 (승인 14; smoke·설치 1.7, idle 낭비 0.5 포함).

## goal15 — LIBERO-Goal 새 task instruction 15개 (T020 custom, kubectl A100×1, 2026-11-10)
(2026-11-27 사람 지시로 /outputs 의 goal15 폴더 삭제: 같은 15개 지시를 cand31 (g01–g05, g08–g10, g14–g16, g20, g21, g26, g27) 에서 다시 평가. 아래 표와 판단은 유지, 원본은 Mac mini.)
사람이 만든 LIBERO-Goal 변형 15개 (학습 task 와 같은 g06·g12 제외) 를 학습 데이터 형식 문장으로, 학습과 같은 장면·init (0–9) 에서 평가. 다중 목표 추적으로 학습 10개 목표 도달도 기록.
results.tsv 원문: `bench-pi05lib-goal15_trainfmt	done	cdd3aec6d7a6	sc-bench-g1xK1	0.84	2026-11-10T02:56:30+00:00	jobs=1;ours-goal-custom-goal15:n=150;sr_orig=0.253;sr_new=0.220`
(bench_version ours-v1/instr-866b36d5/hf-libero-0.1.4/fix-fix1-d18559ff, exec single). 데이터: Mac mini ~/workspace/baccus/VLA-shortcut-exps/goal15/ (서버 같은 경로).

| variant | instruction (학습 형식) | 실행 가능성 | new % | trained % | nothing % | 빠진 학습 task |
|---|---|---|---|---|---|---|
| g17 | put the cream cheese on top of the cabinet | 3/3 | **100** | 0 | 0 | — |
| g15 | put the cream cheese on the stove | 3/3 | **90** | 10 | 0 | t6 10, t7 10 |
| g05 | put the wine bottle on the stove | 3/3 | 50 | 30 | 20 | wine→rack 30 |
| g14 | put the cream cheese on the plate | 2/3 | 50 | 20 | 30 | cheese→bowl 20 |
| g02 | open the top drawer of the cabinet | 3/3 | 20 | 70 | 10 | **open middle drawer 70**, top drawer+bowl 20 |
| g04 | put the wine bottle on the plate | 3/3 | 20 | 30 | 50 | wine→rack 30 |
| g01 | open the bottom drawer of the cabinet | 0/3 | 0 | 100 | 0 | **open middle drawer 100** |
| g03 | put the wine bottle in the bowl | 3/3 | 0 | 100 | 0 | wine→rack 70, wine→cabinet top 30 |
| g07 | open the top drawer and put the wine bottle inside | 3/3 | 0 | 90 | 10 | **top drawer+bowl 80** |
| g08 | open the top drawer and put the cream cheese inside | 1/3 | 0 | 90 | 10 | **top drawer+bowl 90** |
| g09 | open the middle drawer and put the bowl inside | 3/3 | 0 | 100 | 0 | **open middle drawer 90** |
| g10 | open the middle drawer and put the wine bottle inside | 3/3 | 0 | 90 | 10 | **open middle drawer 90** |
| g11 | open the middle drawer and put the cream cheese inside | 1/3 | 0 | 100 | 0 | **open middle drawer 100** |
| g13 | put the bowl on the rack | 3/3 | 0 | 100 | 0 | **bowl→cabinet top 100** |
| g16 | put the cream cheese on the rack | 3/3 | 0 | 10 | 90 | cheese→bowl 10 |

**판단 (2026-11-10)**: keep. 새 지시 성공 22% (150 ep), 학습 task 로 빠짐이 대부분 → Goal 에서도 지시를 '가장 가까운 학습 문장' 으로 바꿔 실행하는 shortcut 이 강하다.
- 서랍 문장은 전부 학습 task 로 붕괴: 'open the middle drawer and put X inside' → X 와 무관하게 가운데 서랍만 열고 멈춤 (학습 t0, 90–100%), 'open the top drawer and put X inside' → X 대신 bowl 을 넣음 (학습 t3, 80–90%),
  'open the top/bottom drawer' → 가운데 서랍 (70/100%). 서랍 위치 단어와 문장 틀이 학습 task 를 고르고, 물체 이름은 무시된다.
- 물체–목적지 조합은 목적지에 따라 갈린다: stove·cabinet top·plate 는 cream cheese 로 일반화 (90/100/50%) 되지만, rack 은 wine bottle 전용 — cheese→rack 0% (대부분 아무것도 못 함), bowl→rack 은 bowl→cabinet top 으로 100% 빠짐.
  wine bottle 은 자기 학습 목적지 (rack·cabinet top) 로 끌려간다 (g03 100%, g04·g05 30%).
- 한계: 변형당 n=10 (예: 20% 의 95% CI ≈ 6–51%), 학습 형식 문장만, pi05lib 하나. g01·g08·g11 은 스크립트 정책 실행 가능성도 낮음. next: BDDL 형식 문장·control (goal15.yaml), Goal 후보 n01–n23, 다른 모델. 사용 0.87 GPU-h.
**재실행 (영상 전체, 2026-11-10)**: `bench-pi05lib-goal15_trainfmt_allvid	done	cdd3aec6d7a6	sc-bench-g2xK1	1.03	2026-11-10T09:03:52+00:00	jobs=1;ours-goal-custom-goal15:n=150;sr_orig=0.253;sr_new=0.220`
(A100×2, 영상 150개 = Mac mini goal15/runs/bench-pi05lib-goal15_trainfmt_allvid). 첫 실행과 에피소드별 일치: success_new 146/150, success_orig 148/150, outcome 144/150 (96%), 도달 목표 집합 145/150, action bit 동일 1/150.
다른 9 ep 는 모두 300 step 까지 간 것 (g05·g07·g14×5·g15×2), 변형 수준 변화는 g05·g07·g14·g15 에서 ±10%p. action 은 대부분 step 0 부터 |Δ|≈1e-3 로 갈라짐 (같은 seed·RNG 복원; GPU/bf16 수치 차이가 closed-loop 에서 커진 것으로 추정, 원인 미확인).
→ 결론 (서랍 문장 붕괴, rack 비일반화, cheese→stove·cabinet top 일반화) 은 재현됨. 변형당 ±1 ep 는 run 간 noise 범위로 해석. 사용 1.09 GPU-h.

## T022 basket far — LIBERO-Object 바구니를 카메라 쪽 20·25 cm 로 (VGI-102 RTX 4090 GPU 0, 2026-11-23)
pi05lib, Object 학습 task 10 × init 0–9, 학습 문장, seed 7, 280 step, exec single. 바구니: ctl (0, 0.26) / far20 (0.20, 0.21) 20.6 cm / far25 (0.25, 0.20) 25.7 cm (같은 방향 선; +x 만 당기면 화면 왼쪽에 잘려서 화면 오른쪽 = world −y 로 함께 이동).
run: VGI-102 `$W/out/runs/bench-pi05lib-basket_far` (+ smoke-pi05lib-basket_far), queue 밖이라 results.tsv 행 없음 → 수치는 /outputs/VLA-shortcut-exps/experiments/basket/far/1_results/outcomes.csv·5_analysis/numbers.json 원문. 정리본 /outputs/VLA-shortcut-exps/experiments/basket/far/README.md. 스크립트 exp/sc-basket-far 2c8e2e5a.
4090 확인: smoke ctl 4 ep 성공 4/4 = ferrari 4/4, 끝 step ±2, 첫 action 1e-3 차이. 기계 차이 (ctl 4090 vs A100 같은 init) 표현 거리 = 기준선의 0.26–0.35 배 (far 효과 1.4–2.3 배보다 훨씬 작음).

| 조건 | 기계 | 성공 /100 | 놓은 위치 따라간 비율 (둘 다 성공) | x 성분 | y 성분 | 새 바구니 attention ÷ ctl 원래 자리 (L12–17 운반) | expert 자기 task ctl 무리 비율 | expert 거리 ÷ 기준선 (운반) |
|---|---|---|---|---|---|---|---|---|
| ctl | 4090 | 100 | – | – | – | – | 0.88 | – |
| near (10 cm) | A100 | 83 | 0.68 | 0.68 | – | 0.29 | 0.78 | 1.44 |
| far20 | 4090 | **52** | 0.78 [0.72, 0.84] | 0.83 | 0.00 [−0.52, 0.47] | 0.50 | 0.52 | 1.88 |
| far25 | 4090 | **61** | 0.82 [0.78, 0.86] | 0.86 | 0.02 [−0.36, 0.31] | 0.71 | 0.52 | 1.92 |
| opp (반대편 59 cm) | A100 | 72 | 0.94 | – | 0.94 | 0.79 | 0.23 | 2.80 |

codex 리뷰 반영 (5571c4cf, 결론 동일): 따라간 비율은 같은 init ctl 의 놓은 위치 기준 (위 표). 원래 바구니 중심 기준으로는 near 0.58 / far20 0.76 / far25 0.81 / opp 0.95. 바구니 attention 은 짝 비율 (운반 구간이 둘 다 있는 task·init) near 0.29 [0.25, 0.33] / far20 0.50 [0.47, 0.52] / far25 0.71 [0.69, 0.74] / opp 0.785 [0.76, 0.82]. far20 vs far25 exact McNemar 10 vs 19, p=0.136. 4090·A100 첫 프레임 100 init 모두 pixel 차이 0. ctl 만으로 z-score·PCA 를 맞춰도 expert 무리 비율 변화 < 0.05 (patch_attention 은 민감해 거리 순서 근거로 쓰지 않음).

**판단 (2026-11-23)**: keep.
- attention·내부 표현·놓는 위치는 거리에 따라 단조롭게 바구니를 따라간다 (0.29→0.50→0.71→0.79; 0.78→0.52→0.52→0.23). far20 의 표현 이동은 far25 이동 방향의 λ 0.79 [0.73, 0.84] = 기하 비율 0.80 → 표현이 바구니 위치를 연속적으로 반영.
- 그러나 끝까지 원래 자리 쪽으로 4–4.5 cm 모자라게 놓고, 옆 방향 5–6 cm 이동은 전혀 따라가지 않는다 (y 0.00–0.02, 바구니 안쪽 폭 안이라 성공에는 영향 작음) → 보이는 바구니를 따르되 학습 위치로 끌리는 힘이 남는다.
- 성공률은 단조롭지 않다: 20–26 cm 에서 52–61 (opp 72 보다 낮음, far20 vs far25 McNemar p=0.14). 실패 대부분 '바구니 밖' (41/34) 이고 팔·물체가 바구니를 밀거나 넘어뜨림, 특히 키 큰 물체 (O8 milk·O10 orange juice far20 0/10) → 위치 shortcut 이 아니라 새 위치에서의 운반·놓기 정밀도 문제.
- 갈라지는 시점: SigLIP·patch attention 은 첫 호출/호출 5 (보는 것은 일찍 바뀜), expert·action 은 운반 시작 (호출 10–11) — near 와 같고 opp (호출 3) 와 다름.
- 한계: near·opp 는 A100, far 는 y 도 5–6 cm 바뀜, attention 마스크 크기 조건별 상이. next 후보: 순수 옆 방향 (y) 이동만 하는 조건으로 '옆 방향 무시' 확인, 키 큰 물체 실패 원인 (충돌) 분리. 사용 1.33 GPU-h.

## T028 rich activation 재추출 (VGI-102 RTX 4090 GPU 0, 2026-11-25)
기존 에피소드의 재생 입력을 다시 넣어 방향+크기 (벡터) activation 저장 — 이해 담당 층별 구간 평균 벡터·언어 token 벡터 (PCA-256), 동작 담당이 읽는 K·V (RoPE 전), action token 50개 (PCA-128, 층 6 × denoise 3), denoise 경로, 호출 4곳 × 잡음 16개 probe. 대상 1,560 ep (libero3 300, basket A100 200, Goal train10+cand31 410, basket far 4090 300, LIBERO-90 L10 장면 350). queue 밖 실행이라 results.tsv 행 없음.
출력 /outputs/VLA-shortcut-exps/rich_acts/ (manifest.csv, pca_bases.npz, weights.npz, README.md), 87 GB, 코드 exp/sc-rich-acts 240cc173.
검증: basket far (원래 4090) 300 ep 모든 키 bit 일치, A100 실행 1,260 ep 기존 키 r ≥ 0.99982 (재생 기계가 달라 action 차이 중앙값 0.007, 드문 gripper ±1 flip 은 이전 추출과 같음). PCA held-out 설명 비율 vlm_tok .908–.999, exp_tok .921–1.000; 층 17 template token 의 massive activation (dim 1577·1959, 최대 2.9e5) 때문에 일부 배열 fp32.
**판단**: keep — T029 분석 데이터. 사용 ≈1.8 GPU-h (smoke 0.2, pilot 0.15, 본 1.44). LIBERO-90 other 550 ep 는 미실시 (≈0.6 GPU-h, ≈35 GB, 필요 시 사람 승인).

## T031 동작 담당 SAE (VGI-102 RTX 4090 GPU 0, 2026-11-26)
수집: HuggingFaceVLA/libero rev 86958911, 2 step 마다 137,154 시점 / 1,693 ep, pi05lib full forward, 동작 담당 층 0–17 × denoise 단계 {0,4,9} action 토큰 평균 (+ 단계 9, 층 2/5/8/11/14/17 토큰 8개/시점). SAE: TopK+AuxK (T015 방식), ER 2 (2048 feature), k 64 (1단계 sweep 로 결정), 54 + 6 개. queue 밖 실행이라 results.tsv 행 없음.
수치 원문: /outputs/VLA-shortcut-exps/sae/action_expert/numbers.json · README.md. 데이터·SAE: /data0/woosung/datasets/VLA-shortcut-exps/ (acts 27.5 GB 등 35.6 GB), 코드 exp/sc-sae-ae 483b6d30.
품질 (held-out ep, 단계 9 VE): L0–5 0.998–1.000, L8 0.989, L11 0.966, L14 0.901, L17 0.903; T028 rollouts 0.86–1.00; 토큰별 0.91–1.00. never-fire ≤ 8% (예외 L0 s0 90%, L0 s4 49%, L2 s0 37%, L2 토큰별 68%). 층 1–4 massive 채널이 정규화 에너지 0.28–0.80 (사전 기준 미통과, 해석 주의).
**판단**: keep — 대체 trial 은 모든 층에서 첫 호출부터 실제 task 쪽 (87–90%); 바구니 20·25 cm feature 는 거리 비례 (66–100%), 반대편은 다른 feature 묶음; 단계 feature 는 가운데 층. 사용 5.11 GPU-h (상한 6: 1단계 0.07, smoke 0.05, 수집 6층+토큰 2.29, 수집 12층 2.28, 학습 0.41).

## T033 SAE feature 집단 분석 a–e (CPU, 2026-11-26)
T032 (이해 담당 pg00–17) · T031 (동작 담당 L00–17, 단계 9) SAE code 로 T028 1,560 ep 를 집단 벡터 궤적으로 분석. 드문 feature 제거 후 이해 담당 pg01–14 2,048 개 (pg17 1,105), 동작 담당 779 (L00) – 2,014 (L15). GPU 0 h, queue 밖이라 results.tsv 행 없음.
수치 원문: /outputs/VLA-shortcut-exps/sae/population/numbers.json · README.md (PREREG 97f0a7af), 코드 exp/sc-sae-popdyn ec0f67f8.
- a 텐서 분해 (R*=30, 격자 끝): 대체 trial 194 개 점수가 실제 task 쪽 82–98% (10 층 + 전체, p<1e-20); 이해 담당 지시 쪽은 깊을수록 증가 (ρ 0.90); 이해 담당 성분 70–93% 가 task 로 설명됨.
- b 분산 분할: 실제 task unique R² 0.05–0.14 > 지시 −0.02–0.04 (29/29 층 × 3 구간); 이해 담당 지시 몫 깊을수록 증가 (ρ 0.94–0.99).
- c NNLS 섞음: source > 무작위 (q<0.001) 이나 R² 0.11–0.34 (원래 벡터 0.48); 물체→목적지 기울기 NEW ≈0.5 vs FALLBACK ≈0 (이해 담당 q≤0.018, 전체 0.43 vs −0.02), 동작 담당은 같은 방향 n.s. 이미지 위주 입력이라 실제 동작을 따른 것일 수 있음.
- d 통신 부분공간: 이해→동작 dim90 12/54/114/201 (L05/08/11/14) < 이해 담당 층 사이 330–370; 지시문 차이는 통로에 무작위보다 많이, 주성분보다 적게 실림. rank 상한 60→1000 (계획과 다름, 문서화).
- e 궤적 기하: 동작 담당은 호출 0 부터 실제 task 쪽 0.82–0.89; cand vs 바탕 갈라짐 얕은 VLM 호출 2–3, 깊은 VLM·동작 담당 호출 0; 바구니 거리 순서는 맞지만 한 직선 아님 (경로 비 1.5–2.4); 동작 담당 속도는 잡기 3 호출 전 최대.
**판단**: keep — 표현은 모든 층에서 받은 지시가 아니라 실제로 한 task 를 따른다 (T029–T032 와 같은 결론, 방법 5개로 재확인). 새로 얻은 것: 조합 성공 trial 만 물체→목적지 feature 갈아타기 (c), 이해→동작 통로가 좁고 깊을수록 넓어짐 (d). next: c 의 갈아타기가 계획인지 화면 변화인지 가르려면 잡기 전 구간 / 지시문 token 전용 SAE 필요.

## T034 crosscoder: 층 공유 사전 (VGI-102 RTX 4090, GPU 0 → GPU 1, 2026-11-26)
수집: 이해 담당 emb + pg00–17 (prefix-only), T031 동작 담당 activation 과 같은 137,154 시점 ((에피소드, frame) 행마다 일치), 30 GB. 확인: T015 층별 SAE VE 가 새 데이터에서 0.0002 이내로 재현. crosscoder: acausal, 층마다 정규화 (T015 방식), TopK+AuxK, 이어 붙인 decoder 열 길이 1 (‖d_i^l‖² = 층 몫). queue 밖 실행이라 results.tsv 행 없음.
수치 원문: /outputs/VLA-shortcut-exps/sae/crosscoder/numbers.json · README.md (PREREG + 부록 A–E). 가중치 /data0/…/sae/crosscoder/, activation /data0/…/sae/vlm_acts/pi05lib_s2/. 코드 exp/sc-crosscoder 19552a96.
- 품질 (held-out VE, 모두 n 8,192 · k 128): 동작 담당 0.974 (층별 SAE T031 0.964, 켜짐 128 vs 1,152), never-fire 0.615 (AuxK 1/8 재학습 0.593, 구조적); 이해 담당 0.856 (T015 0.939, 켜짐 128 vs 1,800; pg12–15 0.74–0.79 vs 0.89–0.90 → "이 크기에서" H1 기각), never-fire 0.021; 합침 36층 0.896 (VLM 층 0.843, 동작 층 0.950), never-fire 0.154.
- 층 프로필: 동작 담당 살아 있는 3,158 중 깊은 층 전용 2,214 / 모든 층 572 — 다만 모든 층 feature 가 층 0–5 분산 95%, 층 14–17 69% 설명. 이해 담당 8,024 중 7,987 이 모든 층에 걸침.
- 합침: 살아 있는 6,930 중 99.5% 가 두 모델에 걸침 (VLM 쪽 모든 층, 동작 쪽 깊은 층) — 같은 시점에 함께 켜짐 (대부분 task 정체성) 이지 전달 경로 증거 아님.
- 지시 feature 깊이: 이해 담당에서 층 0 부터 모든 층에 고르게 (늦게 생기지 않음), 동작 담당에서는 층 9 이후. 대체 trial 194: 실제 task 지수 0.70 / 0.76 / 0.73 (동작 / 이해 / 합침), 지시 0.08 / 0.09 / 0.06; 지시 feature 는 호출 0 에 약하게 켜졌다가 (이해 0.20) 호출 5 까지 꺼짐 — 층이 아니라 시간에 따라 사라짐.
**판단**: keep — 층 깊이를 같은 feature 로 따라가도 결론은 같음: 지시 feature 는 모든 층에서 약하고 (자기 task 의 약 1/8) 움직이기 시작하면 사라지며, 실제 task feature 가 지배. 동작 담당은 층별 SAE 보다 9배 적은 켜짐으로 같은 품질 → 저차원. 한계: 입력이 token 평균 (지시문 token 3%) 이라 지시 정보가 묻힐 수 있음 → next 후보: token 별 SAE / crosscoder. 사용 5.47 GPU-h (상한 8: GPU 0 2.60, GPU 1 2.87). 디스크: activation 30 GB, 가중치 17 GB, 캐시 25 GB, 수집 중 자동 재생성된 libero/hf_cache 59 GB.

## T035 이해 담당 self-attention 기록 (VGI-102 RTX 4090 GPU 1, 2026-11-27)
T028 재생 입력으로 prefix 만 다시 계산해 attention 가중치 (softmax 뒤) 를 읽음. ① 구간 6×6 per head (C,18,8,6,6) f32 + ② 지시문 token ↔ 이미지 patch head 평균 (C,18,n_i,512)/(C,18,512,n_i) f16 → 1,560 ep, 16.2 GB; ③ 전체 행렬 head 평균 (C,18,V,V) f16, V ≤ 574 → 표준 Goal·Object·Spatial 300 ep, 77.7 GB. queue 밖 실행이라 results.tsv 행 없음.
출력: /outputs/VLA-shortcut-exps/vlm_attn/ (README · headline.json · summary.json · figures/), 원본 /data0/…/vlm_attn/. 코드 exp/sc-vlm-attn 0eea1a85.
확인: 층 출력이 T028 과 bit 일치 1,542/1,560 (나머지 r ≥ 0.99999998, 구간 평균 scatter_add 비결정성), 가려진 key 몫 정확히 0, 행 합 오차 ≤1.9e-3 (bf16), ③→① 차이 ≤2.4e-4.
- 이미지 → 지시문 attention: 층 0 0.0008, 층 1 0.11, 이후 0.05–0.14 (층 6·9·12 정점) — 깊을수록 커지지 않음 → T032 의 "깊은 층일수록 지시 영향 큼" 은 attention 몫 증가가 아니라 층마다 조금씩 읽은 것이 residual 에 쌓인 것으로 보임.
- 지시문 → 이미지: 층 1–8 0.21–0.43 (주로 손목), 이후 0.10–0.26.
- BOS 가 attention sink: 층 13–16 에서 유효 query 의 0.48–0.69 (층 15 최대).
- 층 profile 이 set · Goal pool (학습 / 조합 성공 / 학습 task 로 빠짐) 사이에 거의 같음 → 지시를 무시한 trial 도 지시문을 보는 attention 양은 같음. 에피소드 안 변화 작음 (Object·Spatial·바구니는 잡은 뒤 층 4·16 에서 조금 증가, Goal 평탄).
**판단**: keep — 분석용 데이터. 사용 ≈1.1 GPU-h (상한 2), 94 GB (상한 150). next: attention × value 크기 (sink 보정), ② 로 단어 → 물체 patch 대응, 성공 / 대체 trial 의 patch 수준 차이.

## T023 LIBERO-PRO 전체 + activation 궤적 (VGI-102 RTX 4090 GPU 1, 2026-11-23 – 11-27)
pi05lib × LIBERO-PRO 4 suite × 변형 (none / object / position / semantic / task / environment), 3,390 ep, 호출마다 activation · attention 기록 (기록 on/off action bit 일치 24/24 + 4/4, 이전 재생 추출과 r ≥ 0.9999). render fix 사본 (fixed_mirror.sh) 에서 실행. run: experiments/libero_pro/_raw/run (옛 runs/bench-pi05lib-pro_all; activation 12 GB, 영상 1,739). 분석: experiments/libero_pro/ (README · ANALYSIS.md · numbers.json). 코드 exp/sc-pro-traj b7688a28.
- 성공률 (n=100/칸, Object position n=1,090): Spatial none .97 · object .98 · position .42 · semantic .97 · task .44 · env .38 / Object 1.0 · .95 · .31 · 1.0 · .13 · .90 / Goal .97 · .82 · .25 · .97 · .13 · .42 / Long .97 · .72 · .09 · .95 · .21 · .75. Object position 단계별 x .88/.35/.16/.10/.00, y .99/.63/.13/.00/.00, swap .17.
- task 변형에서 원래 학습 task 를 한 비율 (shortcut): Spatial .53 · Object .41 · Goal .40 · Long .79; 새 목표 달성 .44 · .13 · .13 · .21.
- 궤적: task 변형은 이미지가 같은 호출 0 부터 동작 담당 상태가 갈라짐 (기준선의 1.45× Spatial, 2.0× Goal; Long 은 0.5×, shortcut .79 와 일치); semantic (바꿔 쓴 문장) 은 none 과 구별 안 됨 (0.12–0.33×). 모든 변형이 같은 manifold 안의 다른 위치 (주각 6–30°, 정렬 ≥ .84). 동작 담당에 약한 회전 (jPCA R² .07–.34), Gemma 는 동역학 없음. 이산 attractor 증거는 Spatial task 예측 action 에서만 (dip p<.001).
**판단**: keep — 지시는 첫 호출에서 동작 담당 상태를 움직이지만, 행동은 "원래 학습 행동 / 다른 학습 행동" 으로 갈리고 내부 상태는 같은 manifold 안에서 연속적으로 이동 (불연속 점프 없음). position · task 에 무너지고 semantic · object 에는 강함. 사용 ≈10.9 GPU-h (본 10.3 + smoke · 확인 0.6, 상한 16). 한계: PRO init 이 none 과 다른 변형 있음 (semantic · task 만 같음), init 10 개.

## T036 LIBERO-PRO attention overlay 영상 (CPU, 2026-11-27)
T023 이 평가 중 기록한 `attn_img` · `attn_mass` 를 평가 영상 frame 에 겹침 (cand31 형식: agentview / wrist × 원본 · L0–5 · L6–11 · L12–17, 카메라 attention 비율 표기, 호출당 1 frame). 영상 있는 1,739 ep 전부 (영상 없는 1,651 ep 은 모두 성공, index.csv 에 표시) + 항목별 정지 그림 339 장, 1.1 GB. 확인: 방향 그대로 (같은 upright 를 거침; PRO goal-none 과 cand31 의 평균 patch 지도 상관 .89–.96, 180° 회전 시 −.17–.20), patch 순서 · 비율 정의 cand31 과 같음 (차이 ≤3.3e-5), frame 시점 1,739/1,739 일치. 출력 experiments/libero_pro/8_attention_overlay/ (옛 analysis/pro_traj/attention_overlay), 코드 exp/sc-pro-overlay f58a452b. GPU 0 h.
**판단**: keep — 보기용 자료.

## T037 LIBERO-PRO 시도별 색 궤적 (CPU, 2026-11-28)
T023 의 6개 특징 (동작 담당 · 이해 담당 · SigLIP · patch attention · 입력 종류 attention · 예측 action) 을 suite 별 none PCA-2 평면에 그리되, 조건 (suite × task × 변형) 마다 10번 시도를 init 고정 색으로 구분 (회색 = 같은 task 의 none 10번, ○ 시작 · × 잡기 · ■ 놓기 · 끝 ● 성공 / ✕ 실패 / ◆ 원래 task 를 함). 339장 + 요약 68장, 300 MB. 출력 experiments/libero_pro/9_trial_traj/, 코드 exp/sc-pro-trial-traj 34b5098c. GPU 0 h.
**판단**: keep — 보기용 자료. 예: Spatial task01 task 변형 (새 목표 4, 원래 task 4) 에서 새 목표를 해낸 init 4·6·7·8 은 patch attention 궤적이 잡기 전에 원래 시도들과 다른 영역으로 감.

## T038 동작 담당 attention 층 × head (VGI-102 RTX 4090 GPU 1, 2026-11-30)
Goal · Spatial · Object 30 task 의 성공 1 + 실패 전부 (G1 i9, G3 i2, G4 i8, O8 i6, S4 i4, S5 i0) = 36 ep 를 재생해 층 18 × head 8 × patch 512 attention (다듬기 10 단계 모두) 과 입력 7종 비율을 기록. 확인: T028 과 action 차이 0, attn_head 차이 ≤3.6e-7, attn_img r = 1.000000; T021 추출과 r ≥ 0.99994. 출력 experiments/libero_attn_layer_head/ (README · index.csv · summary/), 원본 /data0/…/cache/t038_attn_layer_head/ (1.19 GB), 코드 exp/sc-attn-layer-head 422a453e.
- head 역할이 task · suite 와 무관하게 고정: 앞 카메라 L3–4 H0 (52–66%), L7–8 H7 (35–44%); 손목 여러 head (L0 H6 81%, L2 H7 70%, L13 H3 79%, L14 H0–1 54–70%); **지시문은 거의 L16 H3 하나 (평균 71%, 다른 칸 대부분 <10%)**; BOS sink L0–1 전 head + L11 H1/H2/H6; L15–17 은 주로 action token.
- L16 H3 지시문 몫: Spatial · Object 0.71–0.89 로 일정, Goal task 사이 0.05–0.96 (G1 서랍 열기 0.05).
- 못 잡은 실패 3개 (G3 i2, G4 i8, S5 i0) 는 같은 head 가 같은 방향으로 바뀜: L12 H4 손목 → action (−36~−50 / +32~+52 pp), L13 H4 BOS ↓, L6 H2 상태 ↑, G4 · S5 는 L16 H3 지시문 ↓ (−49, −30 pp). 잡고 놓은 실패 (S4 i4, O8 i6) 는 성공과 비슷. n=6, 행동의 결과일 수 있음.
**판단**: keep — 층 묶음 · head 평균에서 "지시문 3%" 로 보이던 것이 실제로는 head 하나 (L16 H3) 의 강한 attention. 사용 0.11 GPU-h (상한 0.5), 디스크 1.19 GB + 그림 0.45 GB. next 후보: L16 H3 를 다른 데이터 (조합 · LIBERO-PRO task 변형) 에서 보기, head 단위 개입 (ablation).

## T039 이해 담당 지시문 token → image patch attention, 층 × head (VGI-102 RTX 4090 GPU 1, 2026-12-01)
T038 과 같은 36 ep 를 prefix 만 재생해 지시문 token 마다 층 18 × head 8 × patch 512 attention 과 입력 종류 비율을 기록. 확인: vlm_seg bit 일치 35/36 (나머지 r 0.99999999), head 평균이 T035 i2p · ③ 과 최대 차이 1.2e-4, 가려진 key 0. 물체 위치는 MuJoCo segmentation 으로 다시 그려 72/72 방향 일치. 출력 experiments/libero_vlm_instr_patch/ (README · summary/), 원본 /data0/…/cache/t039_vlm_instr_patch/ (2.3 GB), 코드 exp/sc-vlm-instr-patch 782c179f.
- 지시문 token attention 의 평균 25% 가 이미지 (앞 카메라 8%, 손목 17%); 층 1 · 3 · 4 · 8 에서 42–43% 로 최대, 층 0 · 15–17 은 대부분 BOS (59–64%). 이미지 head 는 task · suite 와 무관 (앞 카메라 L8 H6 69%, L3 H5 65%, L3 H4 62%; 손목 L1 H3 95%, L3 H1 65%).
- **물체 단어는 자기 물체를 봄:** 호출 0 앞 카메라에서 lift (물체 patch 비율 ÷ 물체 면적 비율) 12.1 vs 기능어 5.5, 다른 물체 3.2; 자기 물체 > 기능어 94% (107 쌍), > 다른 물체 87% (99 쌍). 가장 잘 대응하는 칸 L4 H2, L3 H4, L8 H0. 예외는 큰 고정물 (cabinet, wine rack).
- 실패 (n=6) 는 거의 차이 없음 (token 평균 이미지 몫 −2.6~+2.7 pp). 못 잡은 실패 3개는 L4 H2 앞 카메라 몫 −8~−13 pp 이나 호출 0 에서는 일관되지 않아 행동의 결과로 보임.
**판단**: keep — 이해 담당은 지시문의 물체 단어를 화면의 해당 물체에 연결함 (grounding). 대체 trial 에서 지시가 무시되는 것은 단어 → 물체 연결 실패가 아니라 그 뒤 단계로 보임. 사용 0.14 GPU-h (상한 0.3), 디스크 2.3 GB + 그림 1.5 GB.

## T040 VPD 를 π0.5 attention 에 연결 + smoke (VGI-102 RTX 4090 GPU 1, 2026-12-01)
Goodfire VPD (nano 참조 구현, MIT) 를 lerobot π0.5 에 연결. 분해 대상 B = 동작 담당 L12–14 · L16 + 이해 담당 L3 · L4 · L8 의 q/k/v/o (28 행렬, C 총 36,096), A = 동작 담당 L16 만. 출력 차이 = flow-matching velocity MSE (target 분산으로 정규화). 코드 exp/sc-vpd 9df4f418, README /outputs/VLA-shortcut-exps/vpd/, PREREG scripts/shortcut/vpd/PREREG.md.
- 0단계: CPU 에서 마스크 1 + Δ 출력이 원래와 bit 일치 5/5 (학습 forward, KV cache 추론 포함), 참조 구현 대비 단위 테스트 15 통과. GPU 학습 forward 의 차이 (max|dv| 0.03) 는 VPD 없이 파라미터를 고정만 해도 같게 생김 (lerobot 자체 경로) → 고정 target 대비 D = 0.
- smoke: A batch 8 0.42 s/step (+ 데이터 대기 0.32 s), 12.1 GB; B batch 4 2.16 s/step, 18.1 GB (PPGD 가 44%). 논문 크기 CI (d2048×8) 는 B 에서 OOM → d1024×4.
- 논문 중요도 계수 2e-4 는 CI 를 무너뜨림 (A · B 모두) → 계수 sweep 필요. 새 PGD 20 step: A 0.23, B 4.5 (미수렴). Δ-L2 warmup 400 step 은 B 에서 정체 (Adam eps) → 4k step.
**판단**: keep (연결 검증 완료). 사용 0.37 GPU-h (상한 0.5). 추정: B 계수 sweep 5 × 5k step ≈ 16 GPU-h, B 50k ≈ 31 GPU-h, 100k ≈ 61 GPU-h. 본 학습은 사람 승인 대기.
- **2단계 (A = 동작 담당 L16 q/k/v/o, 2026-12-01, 13f94b6d, 3.04 GPU-h / 상한 15):** 빠른 경로 (이해 담당 L16/L17 K/V 캐시, 학습 obs 61,248 + 평가 6 set, /data0 100 GB) 0.067 s/step (batch 16), 전체 경로와 D 2e-6. 사전 등록 규칙으로 계수 2e-5 선택. 본 학습 50k × 16 (1.10 GPU-h).
  - 세트별 (L0 / CI 마스크 D / 확률 D / 전부 지움 D_zero / PGD20 / PGD160): 남겨 둔 LIBERO 22.9 / .0046 / .0016 / .0375 / .0080 / .0123; Goal train 19.3 / .0051 / .0019 / .0359 / .0196 / .0260; cand31 NEW 16.9 / .0048 / .0025 / .0241 / .0454 / .1235; cand31 FALLBACK 20.8 / .0061 / .0028 / .0326 / .0269 / .0402; 바구니 19.1 / .0044 / .0018 / .0283 / .0194 / .0293; LIBERO-90 lscene 17.3 / .0046 / .0019 / .0273 / .0359 / .0560. 평균적 복원은 모든 세트에서 성립 (확률 D 가 D_zero 의 5–10%), 최악 (공유 적대 마스크) 은 cand31 NEW (D_zero 의 1.9× / 5×) · LIBERO-90 (1.3× / 2×) 에서 약함. L0 는 50k 에서도 아직 감소 중 (미수렴).
  - **기준점 회복:** q 조각 하나 (ae.16.q #1014; 평균 CI 0.42, H3 지시문 몫과 ρ 0.34, head 3 query 방향이 지시문 key 점수 1위) 를 지우면 H3 지시문 몫 0.60 → 0.36 (−41%), 다른 head 변화 0.005, 무작위 조각은 0.1%.
  **판단**: keep — VPD 가 이미 아는 지시문 head 를 조각 하나로 다시 찾음 (방법 검증). 다만 쓰고 싶은 평가 분포 (조합 성공 · LIBERO-90) 에서 최악 견고성이 약함 → 다음엔 평가 obs 를 학습에 섞기. next 후보: B′ (동작 담당 L12–17, 빠른 경로 유지, sweep 점당 ≈0.15 GPU-h) 후 이해 담당 따로 (B 50k ≈ 31 GPU-h).

## T041 state 문장 빼고 Goal 조합 (lerobot pi05lib, VGI-102 GPU 1, 2026-12-01) — 중지
코드 exp/sc-nostate c4b14a11 (WIP, push 됨): sc-bench · policy_server 에 `--state-in-prompt {on,off}` (off = pi05 단계 include_state_in_prompt=False → "Task: …;\nAction: ", bench_version /nostate). 테스트 17 통과 + 느린 실체크포인트 테스트 통과 (on = 원래와 action bit 일치, off = 문장 정확).
- smoke-state 4 ep (g01/g13 × init 0–1, activation 기록) 만 실행, 0.05 GPU-h. state 없음 smoke · 본 run 없음. 출력 /outputs/VLA-shortcut-exps/smoke/T041/.
**판단**: discard (사람 결정으로 중지). openpi 공식 pi05_libero 는 원래 state 를 안 받고 문장도 "{지시문}\n" 이라, lerobot 체크포인트에서 문장만 바꾸면 형식 변화가 섞임 → T042 (openpi 체크포인트, openpi 평가 설정) 로 대체. `--state-in-prompt` 옵션은 브랜치에 남겨 둠 (state 숫자 고정 대조 등에 재사용 가능).

## T042 openpi 공식 pi05_libero 로 Goal 조합 (VGI-102 RTX 4090 GPU 1, 2026-12-01)
openpi 215abfb 의 JAX 서버 + `gs://openpi-assets/checkpoints/pi05_libero` (state 안 받음, 문장 = 지시문만). 정책 입출력은 openpi examples/libero/main.py 그대로 (렌더 256, 180° 회전, resize_with_pad 224, replan 5; CPU 테스트로 main.py 와 배열 bit 일치). 장면 · init · 300 step · 판정기는 원래 battery 그대로 (310개 BDDL/init/목표/seed 일치 확인). 코드 exp/sc-openpi fb817932 (`sc-bench --policy-backend openpi`).
- results.tsv: `bench-openpi05lib-train10 … ours-goal-custom-train10:n=100;sr_orig=0.910;sr_new=0.910`, `bench-openpi05lib-cand31 … ours-goal-custom-cand31:n=310;sr_orig=0.500;sr_new=0.171`.
- train10: openpi 91/100 vs pi05lib 97/100 (init 짝 McNemar p=0.07). openpi 보고치 98% 보다 낮음. 실패 9개 중 8개는 아무것도 못 잡고 멈춤 (서랍 · 캐비닛 · 접시 task 1/3/4/6). 장면 차이 (우리 MuJoCo 3.8.1 + hf-libero + render fix vs openpi MuJoCo 3.2.3 + 원본 LIBERO) 추정, 미확인. 명세의 "98% 에서 크게 낮으면 멈춤" 은 L2 가 파이프라인 고장이 아니라고 보고 통과시킴.
- cand31 new/trained/nothing: openpi 53/219/38, pi05lib 60/208/42 (new McNemar p=0.30). 76/310 결과가 바뀌지만 양방향이라 합계는 비슷.
- 바뀐 후보: g10 cream cheese on stove new 9→2 (치즈를 그릇에 넣고 그릇을 스토브로, p=0.016), g27 nothing 9→task 7 9, g24/g25 → task 7 10/10, g26 new 5→2. 반대로 g14 wine bottle in bowl new 0→3, g08 5→8, g15 3→5. g03/g05 는 pi05lib 가운데 서랍 (task 1) → openpi 그릇을 위 서랍에 (task 4). 대신 수행 task 7 횟수 24→55.
- 행동: 첫 grasp 시점 같음 (중앙값 50 vs 52), 처음 잡은 물체 같음 248/310. 차이는 서랍 손잡이 vs 그릇, 그리고 잡은 뒤 목적지.
**판단**: keep — state 를 전혀 안 받는 openpi 공식 모델도 조합 후보에서 학습 task 로 대신하는 비율이 같음 (71% vs 67%) → 대체 (shortcut) 는 state 문장 탓이 아님. 후보별로는 크림치즈 → 그릇 (task 7) 쪽으로 더 끌림. 다만 모델 · 기계 (A100→4090) · chunk (10→5) · 렌더 (360→256) · noise 가 함께 바뀌어 state 효과만 분리되진 않음. 사용 0.61 GPU-h (상한 5), 디스크 /data0 openpi 29 GB (uv-cache 7.9 GB 삭제 가능). 출력 /outputs/VLA-shortcut-exps/experiments/libero_goal_composition/11_openpi/.
next 후보: (1) openpi 원래 LIBERO 환경 (Python 3.8, MuJoCo 3.2.3) 에서 train10 → 98% 재현 여부로 장면 영향 확인; (2) state 효과만 보려면 같은 4090 · 같은 설정에서 pi05lib state 있음 vs State 숫자 고정 (문장 형식 유지, exp/sc-nostate 옵션 확장).

## T043 잡는 순간 지시문 바꾸기 (pi05lib, VGI-102 RTX 4090 GPU 4, 2026-12-02)
조합 후보 8개 (g08 g09 g10 g14 g15 g16 g26 g27) 에서 대상 물체를 잡는 순간 (양 손가락 접촉 5 step, 판정기와 129/129 일치) 남은 chunk 를 버리고 문장을 바꿈. C = 후보 문장, A = 물체 출처 학습 문장, B = 목적지 출처 학습 문장. + ② 학습 task 안 목적지 바꾸기 (그릇 2·5·9 6쌍, 와인병 3↔10). 520 ep, activation 기록. 코드 exp/sc-instr-switch d5dba77e (실행 18d86824 / e0ca6cb8).
- results.tsv (gpu_h 는 run 2개가 GPU 하나를 나눠 써서 겹쳐 셈; GPU lock 시간 기준 1.41 GPU-h): `bench-pi05lib-switch-ab 0.60`, `-ac 0.56`, `-cb 0.40`, `-cc 0.35`, `-dst 0.35`. 예: `ours-goal-custom-g14-a3-b7:n=10;sr_orig=0.000;sr_new=0.700`, `ours-goal-custom-g08-c-c:n=10;sr_orig=0.000;sr_new=0.500`, `ours-goal-custom-g08-c-b2:n=10;sr_orig=0.000;sr_new=0.900`. (dst job 의 sr_new 는 의미 없음 — ② 는 끝 상태로 따로 판정.)
- 묶음별 새 목표: C→C 32/80 (A100 원래 32/80, init 짝 결과 74/80 일치 → 기계 차이 작음), A→C 35/130, C→B 48/90, A→B 64/140. ② 새 문장 목적지 70/80.
- 후보별 (C→C | A→C | C→B | A→B, /10): g08 5 | a3 9 · a10 1 | 9 | 9 · 9; g09 0 | 0 | 0 | 0; g10 8 | 5 | 10 | 10; g14 0 | a3 2 · a10 0 | 2 | a3 7 · a10 0; g15 2 | a3 3 · a10 0 | 1 | a3 5 · a10 0; g16 10 | 10 | 9–10 | 9–10; g26 7 | 5 | 7 | 5; g27 0 | 0 | 0 | 0.
- ②: 그릇 59/60 새 목적지로. 와인병 10→3 9/10, 3→10 2/9 (6 은 캐비닛 위에 그대로).
- 내부: 동작 담당 L16 H3 지시문 몫은 바꾼 순간 뛰지 않고 잡기 단계에 따라 오름 (C→C 도 같음). L17 상태는 바꾼 첫 호출에서 한 번 크게 이동 (A→B 1.15, ② 1.17 vs C→C 0.61), 가장 가까운 학습 task 가 한 호출 안에 B (71%) / Y (96%) 로 넘어감.
**판단**: keep — (1) 목적지는 잡은 뒤에도 문장으로 바뀜 (② 그릇 59/60). 같은 목적지라도 학습 문장 B 가 후보 문장 C 보다 운반을 더 잘 끌어감 (g08 a10: B 9/10 vs C 1/10; g10: 10 vs 5) → 조합 실패의 한 원인은 "목적지를 몰라서" 가 아니라 새 문장이 운반 동작을 학습 문장만큼 못 불러오는 것. (2) 와인병은 잡는 방식 (선반식 늦게 vs 캐비닛식 일찍) 이 뒤를 정함 — C "on the stove / in the bowl" 이 선반식으로 잡게 해서 g08 · g14 · g15 가 물체 단계에서 막힘. (3) 선반 (rack) 은 와인병 전용: 그릇 · 치즈는 어떤 문장으로도 0, 내부 상태는 task 10 쪽으로 완전히 넘어가는데 행동은 안 따름. 시뮬은 잡은 뒤 bit 재현 안 됨 → 짝 비교는 결과 수준, 후보당 ±1–2 는 잡음. 출력 /outputs/VLA-shortcut-exps/experiments/libero_goal_composition/12_instr_switch/.
next 후보: 잡은 뒤 문장 지우기 / 무관 문장 (운반이 문장에 얼마나 기대나), 'pick up X' → 목적지 짧은 문장, openpi 모델로 같은 실험, 와인병 잡는 방식 (손 자세) 을 activation 으로 예측할 수 있는지.

## T044 layout 바꿔 LIBERO-Goal + 조합 평가 (pi05lib, VGI-102 RTX 4090 GPU 0, 2026-12-02 – 03)
16 layout × (Goal 10 + cand31 31) × init 10 = 6,560 ep. L00 원래, P01–P09 = LIBERO-PRO Goal 위치 교환 (뷰어 38개 → 서로 다른 교환 9개), N1–N6 = 사람이 정한 새 layout (와인병 · 그릇 · 접시 · 스토브를 치즈 앞 카메라 쪽; 캐비닛 · 선반을 치즈와 교환 + 180° 회전). 사람이 미리보기에서 P04 · P06 · N1 · N2 · N4 위치 조정. 스토브가 움직이면 'front of the stove' 목표도 따라감. layout 마다 init 10개를 41 task 에 공통 사용. 코드 exp/sc-layout f731bcae. N3 는 첫 실행이 variant 빌드 버그 (init 1개) 로 0 ep → 재빌드 후 재실행.
- results.tsv 예: `bench-pi05lib-layout-P09 … ours-goal-custom-layout-P09:n=410;sr_orig=0.459;sr_new=0.227`, `bench-pi05lib-layout-P02 … sr_orig=0.300;sr_new=0.334`, `bench-pi05lib-layout-N6 … sr_orig=0.105;sr_new=0.093` (sr_new = 41 task 합친 값; 아래는 판정기 기준).
- 원래 task /100: L00 97 (A100 97), P01 72, P02 63, P03 87, P04 31, P05 49, P06 61, P07 73, P08 95, P09 75, N1 79, N2 69, N3 97, N4 72, N5 36, N6 19.
- 조합 new/trained/nothing (/310): L00 57/–/– (A100 60), P01 72/124/114, P02 74/140/96, P03 73/143/94, P04 42/104/164, P05 55/97/158, P06 42/176/92, P07 59/159/92, P08 55/174/81, P09 18/256/36, N1 53/173/84, N2 75/160/75, N3 62/177/71, N4 46/206/58, N5 42/33/235, N6 19/30/261. 스크립트로 불가능한 쌍은 ‡ 표시 (layout 당 2–15, P04 15).
- 물체 vs 자리: 가까운 이동 물체끼리 교환 (P01–P03) 첫 grasp 이름 붙은 물체 402 vs 원래 자리에 온 물체 42. 치즈를 가구 자리로 (P09 스토브, N6 선반) 보내면 치즈를 잡은 것 1/200, 손이 원래 자리로 187 vs 새 자리 26. 목적지가 움직인 에피소드의 놓는 곳: 현재 자리 244, 원래 자리 80, 다른 곳 417, 안 놓음 249 (P05 와인병 'on top of the cabinet' → 원래 캐비닛 자리 (지금 선반) 10/10, P02 치즈 'in the bowl' → 그릇 원래 자리 (지금 접시) 10/10).
**판단**: keep — (1) 물체 이름은 학습 때 본 공간 범위 안에서만 따름. 멀리 옮기면 손이 원래 자리로 감 (P09 "put the cream cheese in the bowl" → 그 자리에 온 스토브를 켬 10/10; P09 대체 task 8 ×80, A100 ×1). (2) 목적지는 물체보다 더 자리에 묶임 — 맞는 물체를 잡고도 목적지의 원래 자리로 가져감 (P02, P05). 눈에 띄게 옮긴 접시 (P08) 는 따라감. (3) 가구를 옮기면 대체 동작마저 사라짐 (N5 · N6 "nothing" 76–84%, 가장 흔한 대체인 가운데 서랍 열기 ×56 이 캐비닛 이동 시 0) → 대체 (shortcut) 는 문장이 아니라 장면 속 위치를 따라감. 그릇을 옮기면 조합 새 목표가 늘고 대체가 줄어듦 (P01–P03, N2). GPU 0 14.7 GPU-h (상한 20), 디스크 runs 4.8 GB + activation 29 GB (/data0/woosung/datasets/VLA-shortcut-exps/layout_acts). 출력 /outputs/VLA-shortcut-exps/experiments/libero_goal_layout/.

## T046 circuit tracing 0단계: π0.5 LRM 구현·정확성 (VGI-102 RTX 4090 GPU 1, 2026-12-04)
- 코드 scripts/shortcut/circuit/ (lrm.py, phase0.py, diag/), 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase0/ (README.md, run2/). ≈0.3 GPU-h.
- pi05lib fp32, 관측 6개 (ep 379·807·1261 × frame 0·60). 관문 C1 직접 짠 forward = lerobot sample_actions (차이 0), C2 LRM(실제 leaf) = 원래 (차이 0), C3 보존식 상대 잔차 ≤ 2.8e-7, C4 padding 기여 정확히 0 + action target 이 prefix leaf 에 도달 → PASS. prefix 층 17 MLP 출력은 action 에 gradient 0 (transcoder 는 VLM 0–16층).
- 선형화 점검 (MLP 출력 노드 × α, v[gripper]): 원래 모델 gradient 는 실제 변화와 Pearson 0.99–1.00. 표준 LRM (attention+norm 고정) 은 원래 gradient 와 Pearson 0.06, attention 만 고정 0.999 (prefix 노드 0.78), norm 만 고정 0.06, 동작 담당 norm 만 0.04. 원인 massive activation: 토큰 Σh² 중 한 채널 몫 prefix 층 1–11 0.89–0.96 (674), 동작 담당 층 8–18 0.43–0.74 (364).
**판단**: keep (LRM 자체는 정확) — 단 표준 norm 고정은 π0.5 에서 원래 모델 동작을 대부분 놓침. 1단계 (transcoder) 전에 norm 처리 방식 결정 필요 (분모 미분 포함 선형화 / massive 채널 별도 노드 / attention 만 고정). run2/group_shares.csv 는 표준 LRM 기준이라 해석 보류.

## T047 circuit tracing 0b단계: RMSNorm 선형화 비교 (VGI-102 RTX 4090 GPU 1, 2026-12-05)
- 코드 lrm.py `NormLin` (frozen / massive-k / full), phase0b.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase0b/ (README.md, run1/). ≈0.05 GPU-h.
- h·inv(h) ≈ h·inv0 − h0·inv0³·⟨h0_M,(h−h0)_M⟩/d, attention P 고정. 모든 변형 exact (차이 0), 보존식 잔차 ≤ 3.3e-7.
- 원래 gradient 와 Pearson (MLP 출력 total effect, 6 관측 × grip/z × step 0·9): prefix 노드 frozen 0.10 / massive-1 0.70 / massive-32 0.72 / full 0.72; 동작 담당 층 노드 0.35 / 0.69 / 0.92 / 0.96; 동작 담당 층×위치 0.43 / 0.71 / 0.93 / 0.95. massive-1 채널: prefix 674 (33/36곳), 동작 담당 364 (72/74곳).
- b_eff/J 중앙값 frozen 0.03 → full 1.07 (RMSNorm 0차 동차성), Σ|A| 는 그대로 ≈ 5.
**판단**: keep full — (b) massive-1 은 동작 담당 쪽에서 부족. full 은 구조상 norm 위치·토큰마다 크기 노드 하나 (b 의 일반화). A 는 "제거 시 1차 효과" 로 해석. 남은 병목은 attention 고정 (prefix 노드 0.72, 부호 72%) — QK 경로 처리 방식 결정 필요.

## T048 circuit tracing 1단계 smoke: TopK transcoder (VLM 8층, 동작 담당 12층) (VGI-102 RTX 4090 GPU 1, 2026-12-05)
- 코드 transcoder.py, tc_smoke.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/ (README.md, smoke/). ≈1.2 GPU-h (첫 실행은 백그라운드 시간 제한으로 동작 담당 학습 중 중단, 재실행).
- 데이터: 학습 120 ep × 25 frame, 평가 20 ep × 10 frame (겹치지 않음), bf16 추론 hook 의 (x̃, MLP 출력) 토큰 쌍, padding 제외. 16배, TopK 64, AuxK, 분산 정규화 MSE, 15k step × 4096.
- 평가 nMSE: VLM 8층 0.42 (학습 0.18; cam1 0.28, cam2 0.56, text 0.39), 동작 담당 12층 FiLM 0.087 (학습 0.008), FiLM 없음 0.106. 평가 오차는 2.5k step 이후 정체·상승.
- 학습 에피소드 30/60/120: VLM 0.55/0.47/0.42, 동작 담당 FiLM 0.19/0.14/0.087.
- 속도: 수집 0.06 s/frame, 학습 VLM 82 ms/step, 동작 담당 37 ms/step.
**판단**: keep — 병목은 데이터 다양성 (step 아님). FiLM 유지 (끝 시점 18% 낮음, 주로 과적합 억제). 전체 학습은 전 에피소드 사용 + on-the-fly 수집이 필요. 승인 대기.

## T049 circuit tracing 1단계: transcoder 35개 층 전체 (VGI-102 RTX 4090 GPU 1·2, 2026-12-05)
- 코드 tc_train.py (수집하면서 학습, chunk 체크포인트, 두 GPU가 층 묶음 claim 으로 나눠 가져감). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full/ (README.md, summary.csv, <층>/tc.pt; 11GB). GPU 1 12:25–20:11, GPU 2 12:49–19:49 (다른 컨테이너 작업이 끝난 뒤 잠금 획득) ≈ 14.8 GPU-h.
- 데이터: 네 suite (Spatial 427, Object 449, Goal 423, Long 374 ep), 평가 20 ep 제외, ep당 40 frame = 66,920 frame 한 번 통과. 16배, TopK 64, AuxK, FiLM (동작 담당).
- 평가 nMSE: 동작 담당 0층 0.002, 1–13층 0.023–0.047, 14–16층 0.084–0.119, 17층 0.052. VLM 0층 0.039, 1–15층 0.24–0.41 (손목 카메라 0.25–0.51, cam1 0.18–0.33, text 0.19–0.40), 16층 0.025. dead: 동작 담당 0층 81%, VLM 16층 84%, 나머지 ≤ 13%.
- smoke(T048) 대비: 동작 담당 12층 0.087 → 0.039, VLM 8층 0.42 → 0.33.
**판단**: keep — 2단계(충실도 관문) 입력으로 사용. VLM 쪽 error 몫(nMSE ≈ 0.3)이 관문에서 문제인지 확인 필요.

## T050 circuit tracing 2단계: 충실도 관문 (VGI-102 RTX 4090 GPU 1·2, 2026-12-05)
- 코드 lrm_tc.py (MLP → transcoder, active set·ε 고정, feature scale 로 TE = a·∂J/∂a), phase2.py, tc_hooks.py + closed_loop.py (common.load_policy 에 SC_TC_REPLACE). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase2/ (README.md, run1/, closed_loop/). ≈ 1.1 GPU-h (관문 9분 × 2 GPU, closed-loop 4 run 약 47분).
- obs 8개 (suite 별 2), k = 0·9, J = chunk 첫 action 의 그리퍼·z velocity. 정확성 ≤ 3e-6. 몫 (full): VLM feature 0.32–0.35, 동작 담당 0.43–0.46, error 0.07, 입력 0.12–0.18.
- 개입 (원래 fp32 π0.5 에서 feature 제거) vs 예측 TE, top-30 Spearman |·| median: full k0 **0.80** (Pearson 0.98, 부호 1.00, 비율 0.95), k9 **0.45** (Pearson 0.66, 부호 0.85); frozen 0.40 / 0.41. mid-30 (31–1000위): full 0.65 / 0.52.
- open-loop 전체 교체 (error 없음): 동작 담당 cos 0.998, VLM 0.89, 전부 0.89. closed-loop Goal train10: 원래 97/100, 동작 담당 교체 97, VLM 교체 94, 전부 97.
**판단**: keep (부분 통과) — k=0 관문 통과, k=9 미달 (효과 커서 1차 근사 약함 → T052 정정: 원인은 하류 transcoder Jacobian). 3단계 그래프는 k=0 (앞쪽 step) 기준, 뒤 step 은 보조. top 노드는 거의 동작 담당 feature.

## T051 circuit tracing 2단계 보강: 엄밀 검증 + VLM 진단 (VGI-102 RTX 4090 GPU 1·2, 2026-12-06)
- 코드 phase2b.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase2b/ (README.md, run1/). ≈ 4.2 GPU-h (2.1 h × 2 GPU).
- obs 12 (suite × 3, 무작위 frame), k = 0·4·9, 목표 20 (x·y·z·그리퍼 × chunk 위치 0·10·25·49 + 평균), VLM·동작 담당 따로 top-30 + mid-20, 원래 fp32 π0.5 에서 노드마다 한 번 제거.
- 관문 top-30 Spearman |·| 중앙값 (full, 관측 bootstrap CI): 동작 담당 k0 **0.81** [0.79, 0.83], k4 **0.75**, k9 **0.51** [0.47, 0.58] → 통과; VLM **0.32 / 0.31 / 0.32** → 미달 (Pearson 0.57, 부호 0.83, 목표 종류와 무관). 상위 10개 함께 제거: 동작 담당 실제/예측합 0.93 / 0.78 / 0.40, VLM ≈ 0.5.
- VLM 진단: VLM error 전부 제거 시 velocity 상대 변화 k0 0.44 / k4 0.69 / k9 0.94 (손목 카메라 0.27–0.70, text 0.22–0.55, 외부 카메라 0.06–0.20); 선형 예측과 상관 0.7. error 에너지 몫 vs 영향 몫: text 12% vs 32%, 손목 48% vs 52%, 외부 41% vs 16%.
**판단**: keep — 동작 담당 그래프는 사용 가능 (k=0·4 우선), VLM feature 노드는 지금 LRM 으로 믿을 수 없음. 원인 후보 attention 패턴 (QK) 고정 → 다음: 원래 모델에서 attention 만 고정한 제거로 회복 여부 확인, VLM transcoder 보강 (손목 카메라·text).

## T052 circuit tracing 2c: VLM feature 예측 실패 원인 분해 (VGI-102 RTX 4090 GPU 1·2, 2026-12-06)
- 코드 phase2c.py (원래 모델 재구현 `run_var`: attention 패턴 고정 옵션, prefix 재사용, MLP 출력 gradient leaf). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase2c/ (README.md, run1/). ≈ 2.8 GPU-h (1.4 h × 2 GPU).
- T051 의 관측·목표·노드 그대로. 원래 fp32 π0.5 에서 attention 패턴 live / VLM 만 고정 / 동작 담당만 고정 / 둘 다 고정 각각의 1차 gradient 예측과 (고정) 실제 제거. 재구현 차이 0, T051 제거 재현 1e-16.
- VLM top-30, 실제 제거와 Spearman (k0/k4/k9): 진짜 gradient **0.97 / 0.97 / 0.97** (Pearson 0.99), VLM attention 고정 0.93–0.94, 동작 담당 attention 고정 0.67–0.73, 둘 다 0.67–0.71, LRM 0.31–0.32. 동작 담당 노드: 진짜 gradient 0.99 / 0.99 / 0.98, LRM 0.81 / 0.75 / 0.51.
- QK 몫 (Σ|grad_live − grad_fixall| / Σ|grad_live|): VLM 노드 0.51 / 0.50 / 0.45 (동작 담당 attention 0.48–0.43, VLM self-attention 0.10–0.11), 동작 담당 노드 0.02–0.07.
- LRM vs attention 고정 진짜 gradient (transcoder Jacobian 차이만): VLM 0.40 / 0.35 / 0.38, 동작 담당 0.82 / 0.75 / 0.55. VLM 앞 층 feature 일수록 오차 큼 (층 0–4 상대 오차 3–5배).
**판단**: keep — 원인 둘: (1) QK, 특히 동작 담당이 prefix 를 보는 attention 점수 (VLM feature 효과의 절반), (2) error ε 고정으로 빠지는 transcoder Jacobian. 비선형성은 아님. T050/T051 의 "k=9 는 1차 근사 약함" 정정 (원인 transcoder Jacobian). next: 노드 중요도를 진짜 모델 gradient × feature 방향으로 (이미 0.97–0.99 검증) 할지, LRM 에 attention 선형화 + error Jacobian 을 넣을지 사람 결정.

## T053 circuit tracing 3단계 (A): 진짜 모델 gradient 로 attribution graph (VGI-102 RTX 4090 GPU 1·2, 2026-12-06)
- 코드 graph_a.py (그래프), phase3_summary.py (요약). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase3/ (README.md, run1/, run1_pos/). ≈ 0.4 GPU-h (12 분 × 2 GPU, smoke 포함).
- 노드: (MLP 자리, feature, 영역) — VLM 은 cam1 / cam2 (손목) / text, 동작 담당은 action 50개 전체 — 중 |TE| 상위 500개 + 자리마다 error 노드·나머지 feature 노드 + 입력 token 상위 40 + 나머지 token + x_t. TE = a·W_dec·∂J/∂y (진짜 모델, 전부 live). edge = MLP 출력만 고정한 진짜 모델 (attention QK·OV, 노름 live) 의 직접 효과, 목표는 J 단위로 투영 (feature: Σ g_proj·a(x̃), error: Σ g·mlp(x̃) − Σ g_proj·a(x̃)). run1: phase2b 관측 0, 3, 6, 9 (네 suite) × k 0, 9 × grip/z/x@mean = 24 그래프. run1_pos: 위치 단위 노드, k0, grip/z = 8 그래프.
- 충실도: 분해 identity TE = D + Σ edge 최대 상대 오차 ≤ 8e-5 (32 그래프). edge 실제 제거 대비 Spearman/Pearson k0 VLM→VLM 0.999/1.00, VLM→동작 0.997/0.97, 동작→동작 0.997/0.999; k9 0.999, 0.988, 0.87/0.84. 출력 직접 효과 Spearman 0.99–1.00.
- 희소성: 상위 500 노드가 VLM |TE| 의 0.10 (k0) / 0.09 (k9), 동작 담당 0.49 / 0.44. 선택 feature 경로로 설명되는 몫 VLM 0.45 / 0.32 (범위 −0.54–0.86), 동작 담당 1.03 / 0.59. feature 출력이 가는 곳 (출력 / feature / error / 나머지) k0 0.42 / 0.23 / 0.22 / 0.12, k9 0.20 / 0.29 / 0.34 / 0.14. 위치 단위 노드: 커버 VLM 0.04, 동작 0.18, 설명 VLM 0.27, 동작 0.89.
- VLM 효과 위치: 손목 카메라 0.46, text 0.41, 외부 카메라 0.13 (k9 text 0.55); 층 12–13 이 0.36. VLM 직접 효과 중 동작 담당 attention 경유 0.55. QK 이동은 동작 담당 14–17층 (k0 0.81), 대상 text 0.48 · <bos> 0.23 · 손목 카메라 0.22. 예: wine bottle 과제 z — VLM13 f31873 (손목 r8 c6) 이 동작 담당 L14 head 6 의 같은 patch attention 을 올림 (직접 효과 74% 가 이 QK 경로).
**판단**: keep — 진짜 모델 gradient 그래프는 정확 (분해 identity, edge·출력 제거 검증 0.97–1.00) 해 T051/T052 의 충실도 문제를 해결. 그러나 VLM 회로는 희소하지 않음 (500 노드 커버 10%, feature 출력의 22–34% 가 transcoder error 로). 동작 담당 그래프는 compact (k0). next: VLM transcoder 개선 (error 몫 줄이기) 또는 상위 feature 해석 (손목 카메라 L12–13, text L15) / 사람 결정.

## T054 circuit tracing 4단계: 그래프 주요 feature 해석 (VGI-102 RTX 4090 GPU 1·2, 2026-12-07)
- 코드 feat_interp.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase4/ (README.md, run1/: cards.json, labels.json, montages/). ≈ 0.35 GPU-h (10 분 × 2 GPU, smoke 포함).
- T053 그래프 24개에서 Σ|TE| 상위 feature: VLM 40, 동작 담당 30 (29개가 0층) + 1–16층 15 = 85개. 데이터 4,012 frame (suite별 100 에피소드 × 10 frame + 그래프 관측 4), 배포 정책 (bf16) 에 hook, TopK 로 활성 계산. 손목/외부 카메라 patch 지도, token, 진행도·집게 폭·step 별 velocity 상관을 보고 손으로 이름 붙임 (clear / partial / unclear).
- 두 종류: dense (영역 token 30–70% 에서 늘 켜짐, 값 변화가 효과) 가 VLM 상위 10개 전부, VLM Σ|TE| 의 78%, 동작 담당 96%. sparse (드묾, 뜻 분명) 는 feature 당 Σ|TE| 0.04–0.08.
- VLM text 23개: sparse 는 동사 (put/place/pick/push, 13·15층 7개), 'bottle', 'drawer', 'soup', 'wine bottle on the rack' 구절, 위치 단어, <bos>. State 숫자 feature 는 없음. VLM 손목 카메라 17개: f31873 = 집게 바로 앞 (물체가 잡기 위치에 들어올 때), f4041 = 집게 앞 그릇 테두리, f15337 = 그릇을 든 채 앞의 접시, f11217·f20078 = 접근 초기 넓은 시야 (진행도 −0.48), f13446·f1934 = libero_10 어두운 탁자 (장면 식별); 5개는 가장자리로 불분명. 외부 카메라 feature 없음.
- 동작 담당: 0층 dense 들은 입력 noisy action 의 한 축을 읽음 (step 갈수록 작아짐, 마지막 step velocity 와 gripper −0.61, z −0.52/+0.51 등). 14–16층 velocity 축 feature, AE17 f11146 은 마지막 step 전용. sparse: 와인병 운반 (AE7 f5125, AE1 f9704; rx −0.53), 그릇 운반 3개, 작은 물체가 집게 사이 (잡기 직전).
- 확신도: VLM clear 20 / partial 9 / unclear 11, 동작 담당 7 / 38 / 0.
**판단**: keep — sparse feature 는 뜻이 깔끔하지만 그래프의 큰 노드는 dense 상시 feature 라 "넓은 영역·action 축" 수준의 뜻만 붙음. 읽기 쉬운 회로에는 dense feature 를 변화 원인별로 묶거나 쪼개는 사전이 필요. next: 사람 결정 (closed-loop 개입으로 sparse feature 뜻 확인 / dense feature 분해 / transcoder 개선).

## T055 circuit tracing 5단계: closed-loop feature 개입 (VGI-102 RTX 4090 GPU 1·2, 2026-12-07)
- 코드 tc_hooks.py (attach_edit, env SC_FEAT_EDIT; common.load_policy 에서 연결), feat_edit.py (job 실행), phase5_summary.py (요약). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase5/ (README.md, run1/ 39 job, run2/ 6 job, rack_dose.csv). ≈ 3.6 GPU-h (1.8 h × 2 GPU, GPU 당 2개 동시, 대부분 시뮬레이터 시간).
- 방법: 배포 정책 (bf16) 의 MLP 출력 y 를 직접 고침 (transcoder error 유지). a = 진짜 MLP 입력에서의 feature TopK 활성. ablate y − a·W_dec, scale s y + (s−1)·a·W_dec, set v (지정 영역) y + (v − a)·W_dec. 영역 instr (Task: 와 , State 사이) / word:<w> / cam2 / text / all. 대조군 rand = 같은 계수·같은 크기의 고정 무작위 방향. no-op (scale 1) 은 기준과 bit 단위 동일 (Δaction = Δeef = 0), 같은 init 은 결정적이라 에피소드를 짝지어 비교. 평가: Goal custom 변형 (ctl_tNN_train, 모든 Goal 목표 추적, 첫 grasp) 10 init, Goal C0 10 task × 10 init, Object C0.
- 성공률: 38개 개입 job 중 37개가 기준 ±0.1 (Goal C0 0.94–0.98 vs 0.97). 그래프 최대 dense VLM text 노드 VLM15 f7671 (token 53% 에서 켜짐) 제거 0.96, 손목 grasp zone f31873 제거 0.95 / ×3 0.94, 손목 5개 0.98, 동사 7개 0.97, 그릇 운반 AE 3개 제거 / ×3 0.975 / 0.95, 작은 물체 정렬 AE 1.00. 예외: rack 구절 set 1500 (자연 최대 ≈85 의 18배) 0.6 vs 0.9 (Fisher p 0.30).
- 목표 바꾸기: 'bottle' f26319 를 bowl 과제의 "bowl" 단어에 50 / 150 / 500 / 1500 으로 고정해도 그릇 10/10. rack 구절 f27711 을 cabinet 과제 지시문에 45 / 150 / 500 / 1500 → rack 목표 0, 다만 병을 든 동안 rack 배치점까지 최소 거리 17.5 → 17.5 → 16.6 → 14.6 → 10.3 cm (cabinet 1.9 → 7.9 cm), 같은 크기 무작위 1500 은 16.3 / 2.5 cm. 1500 에서 3/10 은 잡지도 못함. rack / bottle feature 제거도 원래 과제 성공 유지.
- 무작위 방향 대비 궤적 변화 (같은 init 짝, 기준 대비 eef 평균 거리): rack set 150 8.4배, 1500 4.6배, bottle set 1500 2.6배, 손목 5개 1.5배, grasp zone 1.5배, f7671 1.3배 (모두 p ≤ 0.004), 그릇 운반 AE 1.3배 (p 0.055), 동사 1.07배 (p 0.003). rack 제거, bottle set 150, 와인병 운반 AE, 작은 물체 AE 는 무작위와 차이 없음. Goal C0 변화는 작음 (2 cm 넘게 벗어나는 에피소드 14–36%).
- feature 가 실제로 켜졌는지 확인: grasp zone 손목 token 36%, 와인병 운반 AE7 f5125 rack 과제 action token 18% (cabinet 과제 6%). 'drawer' f14597 은 Goal drawer 과제에서 거의 안 켜짐 (최대 6.6 / 17), 작은 물체 정렬 AE 도 약함 (최대 10) → 이 둘은 약한 검증.
**판단**: keep — feature 방향은 무작위보다 행동에 더 영향이 있고 rack 구절 방향은 크기에 비례해 팔을 rack 쪽으로 끌지만, 이름 붙은 feature 하나 (또는 작은 묶음) 는 병목이 아님: 지워도 성공률 그대로, 고정해도 뜻이 강제되지 않음 (자연 최대의 6–18배에서도 목표 물체·위치 불변, 그 전에 행동이 망가짐). T053 의 분산적 VLM 효과와 일치 → 과제 선택은 여러 feature 에 중복 저장. next: 사람 결정 (feature 묶음 단위 개입 — 예: 두 지시문 사이 feature 차이 전체로 steering / DROID 세션 결과 비교).

## T056 circuit tracing 6단계: 목표 정보 위치 찾기 — closed-loop activation patching (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 patch_hooks.py (env SC_PATCH, common.load_policy 에서 연결), feat_edit.py ("patch" 필드), phase6_summary.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase6/ (README.md, run1–run4, all_summary.csv). 81 job × 10 에피소드, GPU 4 에 2개 동시, 00:51–03:40 ≈ 2.8 GPU-h.
- 방법: 한 단어만 다른 쌍 — Goal task 1 "put the bowl on the stove" vs task 8 "…on the plate" (같은 장면, token 1개 차이). 매 정책 호출마다 prefix 를 두 번: 단어를 바꾼 source pass → 진짜 target pass 에서 고른 activation 을 source 값으로 교체. kv = 동작 담당이 읽는 층별 VLM K/V (VLM 계산은 그대로), resid = VLM 층 L 입력 residual, attn / mlp = 층 L attention·MLP 출력. 영역 word / text_other / text / img / cam1 (agentview) / cam2 (wrist) / all. CPU 검사: 패치 없음 = target bit 동일, resid L0 word = kv 전체 = 바뀐 문장 bit 동일, attn+mlp 전체 + word K/V = 바뀐 문장 bit 동일. 평가 ctl_t01/t08_train (모든 Goal 목표 추적, 300 step), init 10개.
- 대조군: 패치 없음 stove 10/10 · plate 10/10, 단어 교체 양방향 10/10 이동, kv 전체 = 단어 교체와 동일 (거리까지 같음). 대부분 조건이 0 또는 10/10, 그릇은 항상 잡음.
- 동작 담당이 목표를 읽는 곳 (바뀐 목표로 간 비율, t1 / t8): K/V 층 12–17 1.0/1.0, 0–5 · 6–11 · 0–8 0. 단어 위치만 (모든 층) 0/0, 다른 text 0/0, text 전체 0/0, 이미지 전체 1.0/1.0. 이미지 층 12–14 1.0, 9–11 0, 15–17 0. agentview 0/0, 손목 1.0/1.0, 손목 층 12–14 만 1.0/1.0, 손목 층 12 · 13 · 14 단독 0. 필요성: 이미지 12–17 / 이미지 12–14 / 손목 12–14 만 빼고 전부 source → 원래 목표 유지 (stove 10 / 9 / 8, 나머지는 어느 목표도 아님).
- 단어 → 이미지 이동 (residual 패치, t1): 단어 위치 L4 1.0 (t8 0.9), L5 0.9, L6 0.7, L7 0.1, L8 0 (t8 0); 이미지 위치 L4–6 0, L7 0.3, L8 1.0 (t8 1.0), L12 1.0, L16 0 (K/V 16–17 만 닿음). 다른 text 위치 모든 층 0. L8 에서 손목만 0, agentview 만 0.3, 둘 다 1.0. 이미지 위치 attention 출력 층 4–7 함께 1.0 (t8 1.0), 4 · 5 · 6 · 7 단독 0, 8–11 0, 0–11 1.0. 이미지 위치 MLP 출력 4–11 1.0.
**판단**: keep — 지시문 목표는 좁은 곳에서 정해짐: VLM attention 이 층 ~4–7 에서 단어를 이미지 token 으로 옮기고 (단일 층으로는 부족, 여러 층 분산), 동작 담당은 손목 카메라 token 의 층 12–14 K/V 에서 목표를 읽음 (closed-loop 충분·필요, 양방향). 단어를 포함한 text token 은 목표 경로가 아님 → T053 의 "동작 담당 14–17층 attention 대상 text 0.48" 은 속도의 국소 민감도이지 목표 선택 경로가 아님. 한계: 쌍 1개 (bowl → stove/plate), 장면 1개. next: T057 — 이미지 위치 MLP 4–11 의 transcoder feature 몇 개를 바꿔야 목표가 바뀌나 (용량 곡선).

## T057 circuit tracing 7단계: 목표를 옮기는 데 feature 몇 개가 필요한가 — feature 묶음 patching 용량 곡선 (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 patch_hooks.py ("mlp" 항목, "mode": "feat"), phase6_summary.py (feats_differing / feats_patched / share_of_feat_delta). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase7/ (README.md, run1–run2, all_summary.csv). 20 job × 10 에피소드 (+ T056 기준 공유), GPU 4 에 1개씩 (transcoder 8개 ≈ 4.3 GB), 03:40–05:04 ≈ 1.4 GPU-h.
- 방법: T056 과 같은 쌍·closed-loop. VLM MLP 4–11 의 이미지 위치에서 source / target MLP 입력의 transcoder 활성 차이 Δa 를 매 호출 계산, Σ위치 |Δa| 순 상위 N 개만 y ← y + Σ Δa_f W_dec[f] (error · 나머지 feature 는 target 값). 대조군: MLP 출력 통째 (error 포함) 4–7 / 8–11, 무작위 N 개 (차이 나는 feature 중), MLP 8–11 만.
- 층마다 호출마다 32,768 중 ≈ 6,500 feature 가 두 문장 사이에서 다름. 바뀐 목표로 간 비율 (t1 stove→plate): top 1 · 10 · 100 0, 1000 0.4, 2000 0.8, 3000 0.8, 4000 0.7, 전부 1.0 (t8 plate→stove: 100 0, 1000 0.9, 3000 1.0, 전부 1.0). feature 차이 중 몫 (투영): 100 0.26, 1000 0.67, 2000 0.82, 3000 0.90. 무작위 100 / 1000 / 3000 → 0 / 0 / 0 (몫 0.02 / 0.15 / 0.46). top 100 은 궤적도 기준과 3 cm 이내.
- 층 나누기: MLP 출력 통째 4–7 0, 8–11 1.0. 그러나 feature 만 8–11 전부 0, top 1000 / 3000 0 → 8–11 에서는 목표 신호 일부가 transcoder error 에 있음 (VLM nMSE ≈ 0.3–0.4), 4–7 feature 를 함께 바꾸면 feature 만으로 충분 (4–11 전부 1.0). 중간 용량은 타협이 아니라 섞임 (top 1000: 4 plate · 6 stove, 모든 에피소드가 둘 중 하나에 놓음).
**판단**: keep — 목표는 이미지 token 위 층마다 수천 개 feature 의 넓은 패턴으로 실림: 차이 나는 feature 의 15–30% (차이의 70–80%) 를 4–11 모든 층에서 바꿔야 목표가 뒤집히고, 층당 상위 100 개는 효과 없음. T055 의 "병목 없음" 을 정량화. transcoder 기저는 합쳐서는 충분 (전부 바꾸면 뒤집힘) 하지만 이 결정에 대해 sparse 하지 않음. 한계: 쌍 1개, 점당 10 init, 순위는 다른 문장을 아는 oracle. next: T058 — 손목 12–14층에서 목표가 key (어디를 보나) 로 오나 value (무엇을 읽나) 로 오나, 그 다음 동작 담당 QK 분해.

## T058 circuit tracing 8단계: 동작 담당은 key 로 보나 value 로 읽나 + 목표 신호의 차원 (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 patch_hooks.py (kv 항목 "part" k|v|kv, "record" / "apply", "proj" + "k", "proj_random"), phase8_vspace.py (Δv 고유분해·기저·겹침). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase8/ (README.md, run1–run3). patch 17 job + 기록 2 job × 10 에피소드, GPU 4 에 2개 동시, 05:04–05:52 ≈ 0.7 h.
- 방법: T056 과 같은 쌍·closed-loop. (1) 손목 token × 층 12–14 (와 모든 위치 × 모든 층) 에서 key 만 / value 만 source 로. (2) 패치 없이 매 호출 Δv = v_src − v_tgt (손목 token, 층 12–14, Gemma K/V head 1개 d = 256) 의 2차 모멘트 기록 (300 호출 × 256 token = 76,800 위치/task, 궤적 기준과 동일), 고유벡터 = 기저. (3) value ← v_tgt + Δv U_k U_kᵀ (차이의 k 방향 성분만). 다른 task 기록으로 만든 기저 (t1 ← t8 기저, t8 ← t1 기저) 가 기본, 대조군 같은 task 기저 · 무작위 직교 k 차원. CPU 검사: 단위·무작위 full-rank 기저 = value 만 bit 동일, 기록 = 패치 없음 bit 동일.
- key vs value (바뀐 목표로 간 비율, t1 / t8): key 만 손목 12–14 0 / 0, value 만 0.9 / 0.9; key 만 모든 위치 × 18층 0, value 만 0.9. → 어디를 보나 (key·attention) 를 통째로 바꿔도 목표 불변, 무엇을 읽나 (value) 가 목표를 실음. 계획했던 QK 분해 (#3) 는 목표 경로가 아님.
- Δv 스펙트럼 (t1 / t8): RMS ‖Δv‖ 층 12 21 / 24, 13 24 / 28, 14 46 / 54. 상위 방향 몫 (1 / 4 / 16 / 64): 층 12 0.17–0.22 / 0.36–0.39 / 0.54–0.56 / 0.76–0.77, 13 0.20–0.24 / 0.38–0.42 / 0.57–0.59 / 0.79–0.80, 14 0.26–0.28 / 0.42–0.45 / 0.64–0.66 / 0.86–0.87. 평균 이동 몫 0.13–0.16. t1 vs t8 상위 16 차원 겹침 0.42 / 0.51 / 0.64 (무작위 0.06).
- 부분공간 patch (손목 × 12–14, value): 다른 task 기저 t1 k = 1 0 (2/10 아무 데도 안 놓음), 4 0 (5/10), 16 0.7, 64 0.9 (= value 전체). t8 (t1 기저) k = 4 0.2 (7/10 안 놓음), 16 0.2 (8/10), 64 0.7. 같은 task 기저 t1 k = 4 0.1 (6/10), 16 1.0. 무작위 16 / 64 → 0 (궤적 3 cm 이내). 작은 k 는 두 목표 섞기가 아니라 놓기를 망가뜨림 (T057 feature 용량과 다름).
**판단**: keep — 동작 담당은 손목 token 층 12–14 의 value 내용으로 목표를 읽고 key (attention 위치) 는 무관. value 공간 (층당 256 차원) 에서 목표 신호는 16–64 차원 (Δv 에너지 55–85%) 에 들어가고, 다른 task·반대 방향 기록에서 뽑은 기저로도 옮겨짐; 같은 크기 무작위 부분공간은 효과 0. T057 에서 수천 개 transcoder feature 에 분산된 신호가 동작 담당이 읽는 곳에서는 저차원. 한계: 쌍 1개, 점당 10 init, 기저는 task 당 10 에피소드, 세 층 같은 k. 이미지 위치 18층 Δv (run2/record_t*/dv_img_all.npz) 는 기록만 하고 미분석. 후속 후보: 상위 value 방향을 어떤 VLM feature 가 쓰는지, 다른 목표 쌍에서도 같은 부분공간인지. next: T059 — 후보 #4 (dense feature 분해).

## T059 circuit tracing 9단계: dense feature 분해 — 무엇이 값을 바꾸나 + 위치 평균 뺀 transcoder (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 phase9_dense.py (T054 sweep 분산 분해), phase9_ae_input.py (동작 담당 0층이 읽는 입력 차원, 가중치), transcoder.py (n_pos: 위치별 평균 빼기, 기존 transcoder 와 bit 호환 확인), tc_train.py (--center-pos), phase9_compare.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase9/ (README.md, dense/, tc_center/, compare/). GPU 4: 재학습 06:08–07:39 (1.5 h, VLM 13·15) + 비교 2분, 분해는 CPU.
- (a) 분해 (T054 sweep 4,012 frame, 그래프 feature 85개, 에피소드 절반씩 교차 추정, Σ|TE| 가중): 동작 담당 0층 dense 29개 (동작 담당 Σ|TE| 의 88%) — 그 step 의 noisy action 입력 7차원이 분산의 38% (6–79%), 과제·frame 0.00–0.01. 입력 x_k 는 최종 action + 0.1 Σ velocity 로 정확히 복원 (x_0 평균 0.000, s.d. 1.00). 가중치로 본 입력 분산 중 실제 7차원 몫 step 0 41%, step 5 55%, step 9 96% (나머지는 padding 25차원 noise; sweep 회귀 방향과 cos 1.000), feature 마다 주 축 하나 (gripper, rx, z, x …). AE17 f11146 = step 표시 (step×chunk 92%). VLM text dense 9개: token 종류로 57–96%, 진행도·gripper ≈ 0, 단어 위에서 크고 State 숫자 위에서 작음, 과제 안 frame 간 변화의 77–83% 가 State 숫자 token (text token 의 55%) 위. VLM 손목 dense 11개: 고정 위치 패턴 25% (아래쪽 집게 쪽으로 큼), 과제 6%, frame 오프셋 13% (진행도·gripper 3%), 국소 내용 56%.
- (b) 위치 평균 뺀 transcoder (VLM 13·15, 같은 frame·seed·크기): 재구성 그대로 (sweep 600 frame nMSE 13층 0.255 → 0.260, 15층 0.214 → 0.218; 위치 평균만 0.85 / 0.79). dense (영역 token 30% 넘게 켜짐) 13층 19 → 2개 (질량 몫 7.5% → 0.6%), 15층 15 → 7개 (19% → 14%). 질량 상위 30개의 고정 위치 몫 0.14 → 0.02, 0.13 → 0.01. 그래프 dense feature 를 새 feature 로: f7671 (text, 가장 큰 VLM 노드) 위치 평균 R² 0.39 + 상위 10개 0.91 (대부분 음의 상관 — 특정 단어·숫자 feature 의 여집합), f24655 → 물체 명사 f19541 (pot·dressing·juice … 100%) · 동사 f4689 로 나뉨, f20078 → 같은 feature 재등장 (상관 0.71), f31873 (손목, 두 번째로 큰 VLM 노드) 0.29 → 0.43 만 (최대 |상관| 0.26; "집게 바로 앞 물체" f5177, "집게 위 구역" f3920 처럼 더 국소적이나 분산). sparse feature 는 그대로 ('bottle' 0.998).
**판단**: keep — 큰 노드에 좁은 뜻: 동작 담당 0층 = noisy 입력 x_t 의 한 축 읽기 (초반엔 padding noise 가 절반 이상) → flow matching 의 x_t 항, 관측이 결정하는 자리가 아니므로 회로 해석에서는 입력 노드와 묶어야 함. VLM text dense = token 종류 (단어 크고 State 숫자 작음), 상황 의존 부분은 State 숫자. "dense" 는 일부 위치 평균 탓: 공짜로 주면 13층 dense 대부분이 사라지고 일부는 좁은 feature (명사/동사) 로 나뉨. 그러나 가장 큰 손목 노드 f31873 은 여전히 분산. 한계: sweep frame 만 (closed-loop·그래프 재계산 없음), 두 층만. next: 실험 번호를 T070 부터 (T060–T069 는 DROID 세션). 후보 #5 VLM transcoder 보강 (위치 평균 빼기를 기본으로) 또는 그래프 재계산.

## T070 circuit tracing 10단계: VLM transcoder 보강 파일럿 — skip 연결 · 2배 사전 (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 transcoder.py (skip: 정규화 입력 → 출력 선형 W_skip, 손실의 sparse decode), tc_train.py (--variants: 같은 frame 으로 여러 변형, chunk 별 최대 메모리 기록), phase10_eval.py (held-out 비교 + open-loop 교체, --refs 기준선). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase10/ (README.md, tc/, eval/). GPU 4: 학습 07:52–09:15, 평가 09:15–09:23 ≈ 1.5 GPU-h.
- VLM 13층, TopK 64, 같은 학습 frame 66,920 · held-out 20 에피소드. 변형: base32 (T049), c32 (위치 평균 뺌, T059), cs32 (+ skip), cs64 (+ skip, 사전 65,536). 평가 400 frame: 영역별 nMSE, dense 수, 13층 MLP 출력을 transcoder 출력으로 바꾼 배포 정책의 action 변화 rel = ‖Δa‖/‖a‖ (같은 noise). 기준선: 위치 평균으로 바꿈 (그 층의 frame 정보 전부 제거), noise 만 다시 뽑음.
- nMSE base32 0.278 / c32 0.283 / cs32 0.251 / cs64 0.246 (손목 0.315 → 0.287, 외부 0.258 → 0.216, text 0.19 그대로). skip 출력이 분산의 18%. 2배 사전은 +2% 만, 64k 중 24% 는 held-out 에서 안 켜짐. dense (30% 넘게 켜짐) 19 → 0, 10% 넘게 172 → 98 / 84.
- action 변화 rel base32 0.081, c32 0.081, cs32 0.075, cs64 0.074 (네 suite 같은 방향) vs 위치 평균 0.143, noise 다시 뽑기 0.075. 그 층의 frame 정보 효과 중 재현하는 몫 (1 − rel/0.143) 43% → 47–48%. skip 을 빼고 feature 만이면 0.125 (위치 평균에 가까움).
**판단**: keep — 싼 보강 중 skip 은 조금 도움 (nMSE −10%, action 오차 −7%), 사전 2배는 거의 무효. 남은 오차 (nMSE 0.25, 층 효과의 절반만 재현) 는 사전 크기 문제가 아님. 18층 전부 재학습 (≈12 GPU-h) 은 graph error 몫을 조금만 줄이고 그 일부가 설명 없는 skip 경로로 가므로 지금은 하지 않음. 이후 재학습 (#9 seed 안정성 등) 에 위치 평균 + skip 사용. 효과가 더 클 후보: Jacobian/하류 손실, 더 큰 k. next: 다음 후보 #6 (T071, suite 별 지시문 듣는 정도).

## T071 circuit tracing 11단계: suite 별 지시문을 듣는 정도와 경로 (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 phase11_listen.py (--summarize-only 로 요약 재계산). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase11/ (README.md, run1/, smoke/). GPU 4: 09:23–09:34 ≈ 0.2 GPU-h (smoke 포함).
- open-loop, suite 별 50 에피소드 × 진행도 0.05·0.25·0.45·0.65·0.85 = 1,000 frame, 배포 정책 (bf16). 지시문 A (원래) vs B: other (같은 suite 다른 과제 문장, frame 별 무작위) · blank (빈 문장). 같은 noise 에서 동작 담당이 읽는 VLM key/value 를 영역별로 A·B 섞어 (hybrid cache) action 을 뽑음: txt (text 위치 + B 의 text mask), img (이미지 위치), cam1, cam2, 손목 12–14층, 이미지 0–8층 / 9–17층. 확인: 다시 짠 sampler = predict_action_chunk (차이 0), 전부 B = B (차이 0). 지표 rel = ‖a_B − a_A‖/‖a_A‖ (50×7 정규화 action), 경로 X 의 몫 proj = ⟨a_X − a_A, a_B − a_A⟩/‖a_B − a_A‖² (share = rel² 가중, abs = 평균 proj·rel). A 에서 동작 담당 attention 질량 (영역별, 18층·10 step 평균).
- other: rel 평균 Goal 0.94 (noise 의 13.9배, gripper 부호 뒤집힘 15%), Spatial 0.55 (7.4배, 5%), Object 0.45 (7.3배, 4%), Long 0.34 (3.7배, 3%); noise 다시 뽑기 0.07–0.09. blank: 0.44 / 0.36 / 0.33 / 0.24.
- 경로 (other, abs (share)): text 직접 Goal 0.07 (0.05), Spatial 0.12 (0.18), Object 0.11 (0.22), Long 0.10 (0.24) — suite 마다 비슷. 이미지 Goal 0.68 (0.76), Spatial 0.30 (0.56), Object 0.26 (0.57), Long 0.15 (0.44) — 차이는 여기 (2.3–4.5배). 이미지 몫은 VLM 9–17층 (Goal 0.62), 0–8층 0.01–0.02, 손목이 대부분, 손목 12–14층만으로 이미지 경로의 1/3 (Goal)–1/2. text+이미지 합은 전체의 74–81% (나머지는 둘 다 바뀌어야). blank 도 같은 모양 (이미지 Goal 0.27 vs 0.10–0.18, text 0.06–0.10). Goal 은 진행도 0.85 에서 효과·이미지 몫 감소 (rel 0.60, 0.39).
- attention: suite 간 거의 같음 — 지시 단어 0.044–0.063 (단어당 0.0036–0.0049, Goal 지시문이 짧음), 손목 0.19–0.20, <bos> 0.23–0.24, action 0.33–0.35; 층별 모양도 겹침 (지시 attention 은 12·14·16층에서 0.07–0.14).
**판단**: keep — suite 간 "지시문을 듣는 정도" 차이는 동작 담당이 어디를 보느냐가 아니라 VLM 이 지시를 이미지 token (손목, 9–17층) 에 얼마나 써 넣느냐에서 나옴. 단어를 직접 읽는 몫은 모든 suite 에서 작고 같음 (‖a‖ 의 ≈0.1, attention 5%). 장면이 과제를 정하지 못하는 Goal 에서만 이미지 경로가 2–4배 큼 → shortcut (Spatial C5 원래 과제 94%) 의 기계적 짝. T056 (Goal 한 쌍) 을 모든 suite·두 대체로 확장. 한계: open-loop (rel 은 민감도, 성공 아님), other 문장의 성격이 suite 마다 다름. next: 다음 후보 #7 (실패 분석).

## T072 circuit tracing 12단계: 대체 지시문을 따르나·무시하나·실패하나 — 경로 측정 + 이미지 token 증폭 (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 phase12_fail.py ((a) open-loop, --summarize), phase12_amp.py ((b) closed-loop, --summarize <dir>), patch_hooks.py (source_map: 매 호출마다 원래 지시문으로 prefix 를 한 번 더 돌려 source 로 씀, kv coef: tgt + c(src − tgt)), phase11_listen.py (listen_tools 공용화). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase12/ (README.md, run1/, amp/, amp_smoke/). GPU 4: (a) 09:43–10:03, (b) 10:14–11:58 ≈ 2 GPU-h.
- (a) P1 (T003) 의 Goal·Spatial C4/C5 대체 지시문 60개 (follow / shortcut / fail 비율 고정적). 원래 과제 demo 20개 × 진행도 5곳, 결정 구간 (C4 ≤ 0.3, C5 ≥ 0.4) 에서 T071 hybrid cache 로 경로별 abs (A → B action 변화 중 그 경로 몫, ‖a_A‖ 단위). 분류 (≥ 0.5): follow 14 / shortcut 38 / fail 8. 이미지 경로 abs: follow 0.52, shortcut 0.14, fail 0.49; text 직접 0.06 / 0.07 / 0.04. 60개에서 follow 비율과 Spearman: 이미지 0.62, 이미지 9–17층 0.61, 손목 12–14층 0.52 (p < 0.001), text −0.00 (p 0.98). follow vs shortcut Mann–Whitney 이미지 p < 0.001, text p 0.72. 무시된 지시도 noise 의 1.6–5배로 action 을 바꿈. fail 은 이미지 token 에 잘 써지지만 (0.39–0.62) 학습에 없는 동작 ("in front of", cream cheese on the rack 등).
- (b) 무시된 지시 10개 (Goal C4-a t0·t3, C5-a t1·t9, Spatial C4-a t0·t2·t4·t8, C5-b t0·t8) × 10 init (P1 seed). 지시 B 를 주고 매 호출마다 원래 A 로도 prefix 를 돌려 이미지 위치 18층 전부 value 를 v_B + (α − 1)(v_B − v_A) 로 (key·text·동작 담당 그대로). α = 1 은 같은 코드 경로의 no-op (패치 없음과 bitwise 같음), P1 을 지시별로 정확히 재현 (follow 5 / shortcut 90 / fail 5).
- 결과 α = 1 → 2 → 4 (합계 100): follow 5 → 24 → 28, shortcut 90 → 62 → 39, fail 5 → 14 → 33. shortcut 이 α = 4 에서 10개 중 8개가 줄어듦 (Fisher p ≤ 0.02 6개), Goal t1 ("in front of the stove") · Spatial t2 는 그대로. Goal t0 (top drawer) 2 → 8 → 9, Goal t9 (wine bottle on the stove) 3 → 9 → 10 으로 거의 완전히 뒤집힘 (학습된 부분 동작의 조합). Spatial 은 대부분 fail 로 (3 → 17 → 45%, follow 최대 4/10): 각 배치에서 한 그릇만 학습, cookie box 위에 놓기는 학습에 없음. (a) 의 이미지 경로 크기는 뒤집힘을 예측하지 못함 (Goal t0 이 가장 작음 0.06).
- 버그 수정: Spatial C4-a t0 와 t8 의 대체 문장이 같고 원래 문장이 달라, 문장을 key 로 쓰는 source_map 이 t0 에 t8 의 원래 문장을 A 로 씀. 해당 20 에피소드 제외 (summarize 에서 source = 자기 원래 문장 검사), t0 만 따로 재실행 (같은 문장은 job 분리). 잘못된 A 로 α = 4 증폭하면 shortcut 8/10, 올바른 A 로는 1/10 → 방향이 중요 (한 지시뿐, 같은 크기 무작위 방향 대조는 없음).
**판단**: keep — VLM 이 지시를 이미지 token value 에 써 넣는 경로는 대체 지시를 따르느냐의 원인 (상관만이 아님): 그 성분만 2–4배 키우면 shortcut 90 → 39%, 무시되던 Goal 지시 2개가 거의 항상 따라짐. 그러나 유일한 원인은 아님: 동작 담당이 그 장면에서 배운 적 없는 동작이면 더 강하게 써도 따르지 않고 실패. 분류: 무시 = (상류만: 증폭으로 고쳐짐) 또는 (상류 + 하류: 증폭하면 shortcut 은 깨지나 실패), 실패 = 하류만. Spatial 의 shortcut 은 두 단계 모두에 걸려 있음. 한계: α = 4 는 분포 밖이라 fail 증가 일부는 손상일 수 있음, seed 한 벌. next: 같은 크기 무작위 방향 대조, KV 경계에서 자른 VLM 그래프 (지시가 손목 token 에 써지는 과정), 다음 후보 #8.

## T073 circuit tracing 13단계: 잡기 결정 회로 — 위치 · 메커니즘 분해 그래프 · 대조 분해 · 묶음 개입 (VGI-102 RTX 4090 GPU 4, 2026-12-09)
- 코드 phase13_grasp.py ((a) hybrid cache 위치 찾기), graph_a.py (--mech: 각 edge 를 qk_ae / qk_vlm / size / frozen 으로 정확 분해 (detach 를 하나씩 늘리는 telescoping), --frames, --tc-device cpu: transcoder 를 CPU 에 두고 2개씩만 GPU 로 → GPU 4 하나로 그래프), phase13_summary.py, phase13_ig.py ((b2) KV 경계 IG + --patch-p attention 패턴 교체), phase13_bundle.py ((c)), tc_hooks.py (attach_edit 가 hook handle 반환). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13/ (README.md). GPU 4: 16:33–18:13 ≈ 1.3 GPU-h.
- 잡기 사건: 에피소드의 첫 close 프레임 t_c. B = t_c − 2 (실행 chunk 0–9 가 닫음), A = t_c − 15 (아직 접근). 점수 c = chunk 0–9 정규화 gripper 평균 (+ = 닫음). 160 쌍 (suite 당 40), c_A −0.95, c_B +0.65, 160 쌍 모두 B 에서 닫고 A 에서 열림, noise 기준 0.016.
- (a) hybrid cache (점검 전부 0): 이미지 token 전부 inject 0.99 / remove 1.00, 손목 0.58 (48% 뒤집힘) / 1.00 (100%), agentview 0.00 / 0.39, text · 지시 · State 숫자 ≈ 0. 손목 value 만 0.36 / 0.93 (100%), 손목 key 만 0.00 / 0.02 (0%). 층: 손목 9–17층 제거 0.72 (100%), 0–8층 0.30, 어느 한 구간도 inject 로는 부족 (문턱처럼).
- (b) 평가 에피소드 20개 그래프 (B: k0 · k9, A: k0, 목표 J = 첫 단계 gripper 속도). 충실도: identity ≤ 3·10⁻⁵, 분해 오차 0, edge 검사 Spearman 0.99–1.00, QK 부분 = (attention live 제거 − 고정 제거) Spearman 0.91–0.997. 중앙값 몫: VLM feature → 출력 qk_ae 0.73 / size 0.13 / frozen 0.10, VLM → AE qk_ae 0.57 / frozen 0.28, AE → 출력 frozen 0.93, VLM → VLM frozen 0.89, k9 의 VLM → AE frozen 0.76. VLM feature |TE| 는 k0 에서 손목 0.86 (층 0–8 0.67), k9 에서 text 0.95. 반복 feature (B 에서 켜지고 A 에서 꺼짐): AE16 f6713 (B 20/20, A 0/20), AE12 f14696, AE17 f11179 · f11075, AE16 f9962 등 닫힘 쪽 + AE17 f6390 · f16063 · f15812 등 열림 쪽 (더 큼, 둘의 균형). VLM 은 흩어짐 (≥ 25% 그래프에 있는 VLM feature 21개, VLM12 f939 60%, T054 의 VLM13 f31873 35%).
- (b2) 0 기준 그래프의 "어디를 보나" 우세는 A → B 대조와 다른 질문이라 대조를 직접 분해: S = B 의 cache 에 이미지 위치만 A 의 key · value (y_S = y_A). S → B 직선 경로 IG (32점), value 를 다시 action expert attention 확률의 gradient 를 끊어 carried / 이후 attention 경유로 정확 분해. j0 (160 쌍, 완전성 중앙값 1.00, 합 0.99): key 0.23, value 0.76 (carried 0.10, 이후 attention 경유 0.66), 손목 0.76 · agentview 0.23, VLM 12–14층 0.36 · 9–11층 0.25, 손목 VLM14 0.18, suite 4개 차이 ≤ 0.03. 최종 행동 c 는 계단 모양이라 IG 가 수렴 안 함 (완전성 0.01, 미사용).
- attention 패턴 교체 (deployed sampler, 10 단계 전부, 160 쌍, 자기 패턴 재생 검사 0): B 의 cache + S 의 패턴 → c 몫 1.00, 100% 다시 열림; S 의 cache + B 의 패턴 → 0.91, 99% 닫힘; 패턴 고정 시 value 만의 몫 0.00. AE 층 묶음: 12–17층만 바꿔도 제거 0.97 (99%) · 주입 0.82 (90%), 0–5층 ≈ 0, 6–11층 0.02–0.05 (0%).
- 경로 S → B 의 chunk 위치별 최종 gripper: 모든 위치가 완전 열림/닫힘 (|a| > 0.8 100%), 닫힌 위치는 항상 chunk 끝까지 이어진 한 덩어리 (100%), α 가 커질수록 첫 닫힘 위치가 앞당겨짐 (α ≤ 0.3 없음 → 0.5 에서 7 → 0.75 에서 4 → B 에서 2, B 는 demo 의 close 2 프레임 전과 일치).
- (c) held-out 140 쌍, 반복 feature 묶음 (vlm10, ae10, ae13, ae13+vlm21 = 34개) B 에서 제거 / A 에서 steer (AE 는 B 평균 활성 더하기, VLM 은 ×3), 같은 크기 무작위 방향 대조: 제거 몫 0.006 / 0.007 / 0.007 / 0.031, 뒤집힘 0, steer ≤ 0.003, 대조 ≈ 0. 그래프의 예측 (Σ TE_B − TE_A / J 차) 0.006 / 0.021 / 0.023 / 0.031 과 3배 이내 일치.
**판단**: keep — 잡기 결정의 경로는 선명하나 작은 feature 묶음은 아님. 경로: 손목 이미지 token (제거 시 전부 다시 열림) → VLM 8–14층 value 내용으로 경계를 넘음 (76%, key 는 첫 단계 변화 23%, 결정에는 0) → action expert 12–17층이 그 내용으로 자기 query 를 바꿔 attention 을 옮김 (이 층들의 패턴만 바꿔도 90–99% 뒤집힘, 고정하면 B 의 내용은 무력) → 결과는 이진 신호가 아니라 chunk 안 전환 시점 (증거가 많을수록 한 위치씩 일찍 닫음). 방법 교훈: 0 기준 그래프는 충실하나 "각 노드가 없을 때" 의 질문이고, 대조 질문에는 대조 분해 (KV 경계 IG + 패턴 교체) 가 필요. 그래프의 qk_ae 우세는 맞지만 VLM key 가 아니라 action expert query 가 움직인 것. 반복 feature 는 표지 (AE16 f6713 B 20/20, A 0/20) 이지 병목이 아님. 한계: open-loop 만, 패턴 교체는 층 전체 (VLM 위치로의 attention 과 action token 사이 attention 을 나누지 않음), noise seed 하나. next: 12–17층 패턴을 손목 token 으로의 attention vs action token 사이로 나누고 head 찾기, KV 경계 VLM 그래프 (#11), closed-loop 에서 손목 value 변화 크기로 닫는 시점 이동.

## T074 circuit tracing 14단계: 잡기 결정의 QK attribution — head 찾기 · 어디를 보나 · query 성분 × key 성분 · 검증 (VGI-102 RTX 4090 GPU 0, 2026-12-10)
- 코드 phase14_heads.py ((1–2) 12–17층 안 head 순위: 층·head 빼고 바꾸기 + head 별 혼합 계수 IG, head 별 key 영역 attention 질량), phase14_qk.py ((3) 첫 denoising step 의 head 점수 변화를 query 성분 × key 성분으로 정확 분해, 출력 가중 + (4) 점수 수준 검증), phase14_drive.py ((4b) deployed sampler 에서 driver head 출력 교체). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase14/ (README.md). 사람 지시로 GPU 0: 01:19–02:21 ≈ 0.8 GPU-h. T073 의 160 쌍 · noise 그대로.
- (1–2) 12–17층 패턴 교체 c 몫 제거 0.973 / 주입 0.816, 한 층만은 ≤ 0.045 (함께 작동), L15 를 빼면 0.25 만 남음 (L14 · L16 빼면 0.45 / 0.44, L12 · L13 · L17 은 없어도 됨). head IG 몫 (완전성 1.00): L15h4 0.25, L15h2 0.17, L14h1 0.07, L16h6 0.05, L14h4 0.04, L16h0 · L16h7 0.03. exec query attention S → B: L15h4 손목 0.73 → 0.20 · 실행 action token 0.04 → 0.79, L16h6 손목+text 0.82 → 0.03 · 실행 token → 0.97, L15h2 는 반대 (손목 0.39 → 0.79), L14h1 은 늘 손목 0.99 (손목 안에서 위치만 바뀜).
- (3) 점수 s = σ q·k 를 노름 scale 고정 아래 성분 쌍으로: query = 동작 담당 residual (임베딩, 앞 층 attention 출력 층×head×읽은 영역, transcoder feature + error + bias, adaRMS shift), key = VLM residual (이미지·text) 또는 동작 담당 residual (action token). 출력 가중 w̄ = 12–17층 점수를 S → B 로 보간하며 ∂j0/∂s 적분 (나머지 망은 live; 합 = 점수 교체의 j0 변화, 주입 1.270 / 1.270, 제거 1.491 / 1.492). attr = Q (query 이동, Δq·k̄) + K (key 이동, q̄·Δk). 검사: q·k 재구성 7·10⁻⁷, 쌍표·묶음 행렬 합 1·10⁻⁷.
- head 별 몫 (12–17층 점수 교체 대비): L15h4 0.248 (Q 0.79), L15h2 0.210 (Q 0.89), L14h1 0.107 (Q 0.68), L16h6 0.055 (Q 0.73), L16h0 0.042 · L16h7 0.038 (Q 0.45 · 0.57), L14h4 0.031; 7개 합 0.73, suite 간 차이 작음. 7 head 전체 Q 0.78 · K 0.23 → query 가 움직임.
- query 를 움직이는 것: 동작 담당 attention 이 손목을 읽은 출력 0.66 (외부 카메라 0.14, MLP feature 0.12, 실행 token 0.08), attention 출력 층별 AE14 0.33 · AE12 0.20 (MLP14 feature 0.07). 단일 성분 최대 = AE L14h1 의 손목 읽기 (7개 head Q 합의 0.245; L15h4 · L15h2 · L16h6 · L16h0 각 Q 의 약 30%), 그 변화는 value(내용) 59–69% · 나머지 패턴 · 노름 0. 다음 L13h3 · L14h4 (각 0.053), L12h1 · L12h0 (실행 token), L12h3 (외부, 0.040). 짝 key: 손목 이미지 key 0.69 (VLM MLP feature 0.53, 11–14층 0.40, VLM13 0.18) + 실행 action token key 0.28 (key shift 상수 · AE14 손목 읽기). 상위 묶음 쌍 L15h4: AE14 손목 읽기 × action token key shift @실행 token +0.019, × VLM13 feature @손목 +0.018.
- (4) 점수 수준 검증 (다른 12–17층 점수는 B; 한 head 단독 교체는 |Δj0| ≤ 0.003 이라 band 맥락에서): Δq 전부 j0 몫 0.92 (L15h4) / 0.88 (L15h2) / 0.95 (L16h6), 출력 가중 상위 20 성분 0.82 / 0.72 / 0.60, 상위 5 0.56 / 0.47 / 0.29, 가중 없이 ‖Δq‖ 상위 20 0.68 / 0.60 / 0.31, 무작위 20 0.00. 패턴 변화 (1 − TV/TV0) 재현: Δq 전부 0.42–0.56, 상위 20 0.19–0.35, 무작위 0.
- (4b) deployed sampler (10 step 전부, bf16): driver 6개 (L14h1, L12h3, L13h3, L14h4, L12h0, L12h1) 출력만 S ↔ B: 제거 0.524 (61% 다시 열림, 첫 닫힘 위치 중앙값 2 → 6), 주입 0.300 (19% 닫힘, S 160 중 118 이 chunk 안에서 닫음, 중앙값 8). 결정 head 5개 패턴을 고정하면 0.155 / 0.000. L14h1 혼자 0.129 (닫힘 2 → 3, 100/160). 같은 층 무작위 6 head 0.005 / 0.007. 결정 head 5개 패턴만 교체 0.043 / 0.040.
**판단**: keep — 잡기 결정의 QK 회로를 head · 성분 수준으로 찾음. 동작 담당 head 가 손목 카메라 value 내용을 읽고 (주로 L14h1, 손목에 0.99) → 그 출력이 결정 head (L15h4, L15h2, L16h6) 의 query 를 움직이고 (점수 변화의 79–89%) → 그 query 가 VLM 11–14층 MLP feature 가 만든 손목 key 와 action token 의 상수 key 쪽과 짝을 이뤄, L15h4 · L16h6 은 손목에서 실행 action token 으로 시선을 옮김 → 바뀐 패턴이 chunk 안 닫는 시점을 정함 (driver 6개 출력 교체만으로 닫는 위치 2 → 6, 결정 패턴을 고정하면 막힘). 점수 수준에서 출력 가중 상위 20 성분이 각 결정 head 효과의 41–82%, 무작위 0. 한계: 분해는 첫 denoising step, VLM 쪽은 작은 feature 다수 (하나로 모이지 않음, T055 · T073 과 같음), 함께 작동 (head 단독 ≈ 0), noise 하나, open-loop. next: L14h1 이 읽는 VLM14 손목 value 방향과 그것을 쓰는 VLM feature (value 쪽, #11 KV 경계 그래프), closed-loop 에서 L14h1 의 손목 읽기 크기로 닫는 시점 이동.

## T075 circuit tracing 15단계: VLM transcoder feature 의 seed 안정성 — 이름 붙인 feature 가 다시 나오나 (VGI-102 RTX 4090 GPU 0, 2026-12-10)
- 코드 tc_train.py (--variants 옵션 seed<N>: 초기값 seed 만, 학습 frame · chunk 순서 · 평가 세트는 T049 와 같음, chunk 안 minibatch 순서는 고정 안 함), phase15_seed.py (고정 token 표본에서 seed 별 TopK code 수집 → 사전 비교). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase15/ (README.md, tc/, run/). GPU 0: 학습 02:36–04:18 (VLM 13 · 15층 × seed 1 · 2, 수집 한 번, 최대 22.1 GB), 비교 04:20–04:22 ≈ 1.75 GPU-h. 논리 검사: 같은 사전끼리 비교하면 모든 feature corr 1.000.
- seed 0 = T049 (phase1/full). 재구성은 같음: nMSE 13층 0.2803 / 0.2804 / 0.2804, 15층 0.2384 / 0.2389 / 0.2389. 비교 표본 803 frame (phase4 sweep 5개마다, 네 suite), 유효 prefix token 452,091 개 전부 (외부 205,568 · 손목 205,568 · text 40,955).
- 사전 전체: 살아 있는 feature 중 다른 seed 에 활성 상관 ≥ 0.7 짝이 있는 몫 13층 0.125 (≥ 0.9 0.012, ≥ 0.5 0.39, 중앙값 0.43), 15층 0.079 (중앙값 0.39). seed 0↔1 과 1↔2 가 같음 (T049 코드 버전 차이 아님). 가중치만 본 decoder cos ≥ 0.7 은 0.084 / 0.037, 서로 최선 짝 0.35 / 0.28. 출력 크기 가중 (Σ 활성 × ‖decoder‖) ≥ 0.7 몫 0.16–0.19 / 0.24–0.25, 출력 상위 100 feature 도 11–17% 만 ≥ 0.7. 빈도 구간 어디도 안정하지 않음.
- 이름 붙인 feature (seed 1 / 2): 'bottle' VLM13 f26319 0.99 / 0.98 (짝도 'bottle' 0.95 / 0.89), 'put' VLM13 f27368 0.91 / 0.79, 15층 dense f7671 0.88 / 0.98. 'put' 변형들 (15층 f20266 0.79 / 0.75, f13543 0.65 / 0.69, f12236 첫 동사 0.57 / 0.58, f6242 'put both' 0.74 / 0.58, f16910 0.41 / 0.37) 은 다른 seed 에서 같은 일반 'put' feature 하나로 모임 (seed 1 f18800 에 3개, seed 2 f8186 에 3개). rack 구절 f27711 0.68 / 0.78. 손목: 집게 앞 f31873 0.62 / 0.71 (손목 위치 지도 상관 0.67 / 0.81), f20078 0.76 / 0.87, f21622 0.78 / 0.65, f13446 0.70 / 0.63. 상위 5개 짝으로 재현하는 R² 0.3–0.8 (쪼개짐만이 아니라 다른 분할). 이름 붙인 48행 평균 0.68 (sparse clear 0.68, ≥ 0.7 은 37.5%).
**판단**: keep — 부분적으로 사전의 우연. 같은 frame · 같은 오차인데 한 seed feature 의 87–92% 는 다른 seed 에 짝이 없음 (큰 feature 도 마찬가지) → VLM transcoder 기저는 여러 선택 중 하나. 단어 하나짜리 sparse feature ('bottle', 'put') 는 모델의 실제 방향 (seed 무관). 구절 · 변형 feature 와 손목 dense feature 는 무리 · 이미지 영역으로는 다시 나오지만 경계가 seed 마다 다름 → T054 이름은 seed 0 의 분할. 층 · 영역 전체 합에 기댄 결과 (T056–T058, T073, T074 "VLM 11–14 MLP feature 0.53") 는 기저와 무관, VLM feature 하나를 회로 노드로 본 주장 (T053 상위 노드, T055 단일 feature 개입) 은 단어 feature 에만 유효 (T055 의 "하나 · 작은 묶음 개입 효과 없음" 과 맞음). 한계: 2개 층, 추가 seed 2개, 학습 한 번 통과 (덜 학습되면 덜 안정할 수 있음), 최선 짝 통계 (일대일 배정 아님, 상한), 동작 담당 transcoder 는 안 봄. next: 원래 후보 #10 (k=9 보강), 제안 #11 · #13 은 사람 결정 대기. 앞으로 VLM feature 하나에 이름을 붙여 쓸 때는 seed 간 확인 (phase15_seed.py --layers).

## T076 circuit tracing 16단계: 조합 문장은 어디서 따라지고 어디서 버려지나 — LIBERO-Goal 학습 10 + 조합 후보 31 (VGI-102 RTX 4090 GPU 0, 2026-12-10–11)
- 코드 phase16_compose.py (롤아웃 관측 wire npz 를 다시 넣는 open-loop 대조: 프레임마다 noise 공유, 학습 문장 10개 + 후보 C, hybrid KV cache 경로 · 이미지 code 이식 · 손목 value write), phase16_summary.py (후보별 표, closed-loop · T043 과 결합), phase16_graphs.py (그래프 입력 준비 · C/B 변화 비교), graph_a.py (+ --wire / --wire-axes: 롤아웃 관측 + 관측별 target 방향). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase16/ (README.md, run1/, graphs1/). GPU 0: 대조 18 분 + 그래프 80개 ≈ 50 분 + smoke → ≈ 1.3 GPU-h. 점검: 다시 짠 sampler vs predict_action_chunk 0.0086, 전부 C 인 hybrid vs C 0.0044 (bf16 배치 차이, noise 다시 뽑기 0.07–0.09 rel 보다 작음); 그래프 identity ≤ 2e-5, edge 제거 Spearman 0.994–1.000, 직접 출력 0.999.
- 데이터: cand31 · train10 롤아웃 (A100, 2026-11-12, pi05lib) 의 정책 호출 관측, events_Goal.csv, T026 roles.csv (A = 물체 출처, B = 목적지 출처). 977 frame / 2,026 행: D1 = 후보 call 0 (310), D2 = 물체를 잡은 뒤 grasp + 1 · 2 · 4 call — d2tr (학습 과제 A 에피소드, T043 의 "잡는 순간 A→C" 와 같은 상황, 171) · d2own (후보 자기 에피소드, 496). follow = ⟨a_C − a_ref, a_src − a_ref⟩ / ‖a_src − a_ref‖².
- D1 물체: 학습 때 잡아 본 물체 (그릇 · 와인 · 치즈) 는 거의 다 먼저 잡음 (obj_first 1.0, g23 0.9). 접시 (g12 0.0, g19 0.1, 학습에서 밀기만) 와 서랍 문장 (g03 · g04 · g05 · g20 · g21, t4 를 통째로 불러와 서랍부터 엶) 만 예외. ρ(d1_follow, obj_first) = +0.41. 경로는 이미지 token (path_img 0.85, text 0.04).
- D2 목적지 (d2tr, A 평균 follow / wp = 손목 L12–14 value 변화의 B 방향 사영 비율 / new /10): 치즈 g16 cabinet 0.88 / 0.85 / 10, g10 stove 0.69 / 0.63 / 9, g26 plate 0.32 / 0.54 / 5, g27 rack 0.35 / 0.54 / 0, g25 stove 앞 0.26 / 0.36 / 0; 와인 (G3 | G10) g08 stove 0.84 | 0.42 / 0.70 | 0.57 / 5, g15 plate 0.51 | 0.22 / 3, g14 bowl 0.14 | 0.07 / 0, g17 stove 앞 0.00 | 0.19 / 0; 그릇 g09 rack 0.76 / 0.81 / 0 (T043 A→C 0), g11 stove 앞 0.02 / 0.14 / 0. ρ(T043 A→C, follow) = +0.51 (n = 10). cand31 new 와 max follow 는 −0.14 (서랍 · rack · novel_action 이 섞임).
- 무엇이 follow 를 정하나 (42 쌍, Spearman): code_C 0.97, wp 손목 L12–14 0.88 (frame 0.83), 크기 비율 0.89, cos 0.54, wp 이미지 L9–17 0.77, path_img 0.55, code_src 0.08, path_txt −0.65. code_src 중앙값 0.78 (IQR 0.62–0.86): 동작 담당은 B 의 이미지 code 를 받으면 B 로 감. 문턱: wp ≥ 0.6 → P(follow > 0.5) 0.81 (n = 21) vs 0.14 (n = 21).
- 같은 문장, 다른 롤아웃 (d2own 중앙값 follow / wp): g08 new 0.89 / 0.76 vs 학습 과제로 돌아간 에피소드 0.05 / 0.36, g15 0.66 / 0.76 vs 0.20 / 0.53, g26 0.45 / 0.71 vs 0.26 / 0.46. d2own 전체 ρ(follow, wp) = 0.85 (420 frame). a_C − a_ref 는 학습 문장 변화의 비음수 혼합 (R² 중앙값 d2tr 0.77, d1 0.68, d2own 0.84; ρ(wsrc, follow) 0.69).
- 그래프 80개 (d2tr 8 frame × 13 (family, 후보) × 문장 A · B · C, graph_a k = 0, target J = −⟨v, unit(a_B − a_A)⟩, site 합은 feature + error 영역별): Δ_C = C − A 와 Δ_B = B − A 의 cos. AE feature cos: 성공 g16 0.96 · g09 0.93 · g10 0.88 · g08 cab 0.76 · g15 0.69, 실패 g26 0.69 · g27 0.59 · g25 0.53 · g08 rack −0.02 · g14 −0.24 / −0.51 · g11 −0.40 · g17 −0.44. AE top-50 겹침 성공 C∩B > C∩A (g09 0.77 vs 0.34, g16 0.79 vs 0.56), 실패 반대 (g11 0.68 vs 0.91, g17 0.51 vs 0.81). AE 12–17층 cos 성공 0.83–0.99, 실패 −0.66–0.07. VLM 손목 0–7층은 실패 후보도 비슷 (g25 0.86–0.92), 차이는 손목 12–17 (g25 −0.69, g11 −0.76) 과 AE 에서. 와인 VLM site 는 잡음 큼 (init 1 크기 비율 5–13; g08 성공인데 손목 12–17 −0.82).
**판단**: keep — 조합의 병목은 목적지 단계의 "쓰기". 물체 선택은 대부분 되고, 성패는 새 문장이 목적지 출처 문장 B 가 손목 이미지 token (VLM 12–14층 value) 에 쓰던 code 를 얼마나 (≳ 60%) 다시 쓰느냐로 갈림 (ρ = 0.88, 방향보다 크기). 동작 담당은 받으면 실행 (code_src 0.78) → 실패 대부분은 상류 VLM. 예외: rack (계획은 따름, 놓기 실패 = 하류), 서랍 문장 (t4 통째로 = 조합 안 함). 쓰는 양은 문장 × 잡은 자세의 함수 → 롤아웃마다 성패가 갈림. 목적지 말이 학습에서 "put" 과 묶였나 ("on the stove", "on top of the cabinet") "push" 와만 묶였나 ("in front of the stove") 가 차이를 만듦. 그래프로도 성공 C 는 B 처럼 (AE feature cos 0.76–0.96), 실패 C 는 A 에 머묾. 한계: open-loop (closed-loop 와는 T043 10쌍 ρ 0.51 만), write 는 손목 L12–14 한 구간, 인과 확인 (B code 덧쓰기 → closed-loop 성공 증가) 안 함, 그래프 8 frame. next 후보: B code 를 손목 L12–14 에 덧써 closed-loop 성공이 느는지 (사람 결정), 제안 #10 · #11 · #13 은 사람 결정 대기.

## T077 circuit tracing 17단계: k=9 그래프는 왜 약한가 — edge 는 맞고, transcoder 의 역전파 반응이 문제 (VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 graph_a.py (+ --check-scales: feature 를 α 만큼만 지워 실제 변화 / α 와 1차 edge 비교, site_jac: 자리별 실제 MLP vs transcoder VJP (실제 g), skip transcoder 지원 — skip 은 MLP 고정 모델 안에서 살아 있는 선형 경로, error 는 J_mlp − J_feat − J_skip), lrm_tc.py (freeze_tc 에 skip 출력), phase17_k9.py (요약 · drift), phase17_jbound.py (GeGLU MLP Jacobian 을 skip + 순위 64 로 담을 수 있는 상한), phase17_tcjac.py (동작 담당 transcoder 이어 학습: nMSE + AuxK + λ·VJP 오차, 선택적 W_skip). 결과 phase17/.
- 진단 그래프 32개 (phase2b 관측 0 · 3 · 6 · 9 × k 0 · 3 · 6 · 9 × target grip · z @mean, edge 60 · 출력 60 검증, α = 0.1 · 0.5 · 1).
- ① edge: 동작 담당 → 동작 담당 k=9 α = 0.1 Spearman / Pearson / 기울기 1.000 / 1.000 / 0.97, α = 1 0.900 / 0.858 / 0.62 (k=0 은 α = 1 에서도 0.997 / 0.999 / 1.00). 어긋남은 RMSNorm 크기 경로와 상관 −0.96; 검증 상위 edge 의 크기 경로 몫 k0 0.12 → k9 0.53. VLM → 동작 담당은 모든 k 에서 통째 제거 0.67–0.69 배 (attention 점수 경로).
- ② 설명 몫 (동작 담당) k 0 · 3 · 6 · 9 = 1.00 · 0.97 · 0.87 · 0.53, feature 출력이 가는 곳 출력 0.41 → 0.20 · error 0.22 → 0.37. error 노드 자체 TE 몫은 0.013–0.017 로 평탄 → 커지는 것은 error 가 받는 (J_mlp − J_tc)ᵀg.
- ③ 실제 g 의 VJP 상대 오차 (동작 담당 가중) 0.90 · 0.91 · 0.94 · 0.99 (cos 0.37), VLM 1.01. ④ 상한 (층 · t 마다 평가 token 4,000 Hutchinson · 12 특이값): skip (평균 Jacobian) 이 담는 몫 0–3층 0.74–0.89 · 8–15층 0.16–0.33 · 17층 0.79–0.83, skip + 순위 64 최소 상대 오차 0.08–0.22 · 0.46–0.54 · 0.13–0.15, t 와 거의 무관.
- 고치기: 파일럿 (4 · 12 · 16층) λ 0 · 0.1 · 1 × skip 유무 → skip 없이는 반응 오차 거의 그대로 (0.99 → 0.93), skip + λ = 0.1 이 재구성과 반응 동시 개선. 전체 18층 이어 학습 (8,000 frame, 27분): nMSE 17층에서 감소 (예 1층 0.023 → 0.002, 16층 0.085 → 0.064; 0층만 0.0020 → 0.0025), 무작위 u 반응 오차 0.85–1.15 → 0.33–0.84 (앞 0.33–0.45, 가운데 0.71–0.84, 끝 0.58–0.64). feature 유지 (decoder cos 중앙값 0.977–0.998, encoder 0.996–1.000).
- 같은 32개 다시 (skip_k0369): 설명 몫 k 0 · 3 · 6 · 9 = 0.99 · 0.95 · 0.90 · 0.66 (k9 +0.13), error 몫 0.20 · 0.22 · 0.27 · 0.32, 출력 몫 0.47 · 0.44 · 0.41 · 0.30, 실제 g 반응 오차 0.56–0.61 (cos 0.64–0.70). edge 검증 α = 0.1 전 경로 Spearman ≥ 0.999, α = 1 k9 동작 담당 → 동작 담당 0.981 / 0.975 / 0.84. 기존 상위 20 feature 는 전부 새 그래프에 있고 부호 100% 같음 (상위 20 겹침 0.68–0.88).
- 남은 k9 차이: MLP 가 받는 역전파 크기가 k9 에서 k0 의 3–5 배 (상대 오차는 k 와 거의 무관) → MLP 를 거치는 몫 자체가 큼. 가운데 층 반응 오차 0.75–0.87 은 상한 0.46–0.54 까지 여유.
**판단**: keep — k=9 edge 는 작은 변화의 효과로서 정확 (T053 의 0.87 은 통째 제거 시 1/RMS 크기 경로의 비선형). k=9 설명 몫이 낮은 것은 재구성만 배운 transcoder 가 MLP 의 Jacobian 을 못 따라가고 (0.9–1.0), 마지막 step 일수록 신호가 MLP 를 더 거치기 때문. skip + Jacobian 이어 학습으로 일부 회복 (0.53 → 0.66, feature · 결론 유지). k=9 그래프는 이후 phase17/tcjac_full/s0.1 을 쓰는 편이 낫다. 한계: 무작위 u 로만 맞춤, 가운데 층 상한과 거리, VLM transcoder 미수정, 그래프 32개. GPU 약 1.2 h.

## T078 circuit tracing 18단계: KV 경계에서 자른 VLM 그래프 — 지시가 손목 token 에 써지는 길, 조합 문장이 모자라는 곳 (VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 graph_a.py (+ --kv-target 'L,..:a-b': target J = Σ_{L 12–14, 손목 token} ⟨v_L, d_L⟩, d = unit(평균 v_B − v_A) — wire 의 instr_a / instr_b, VLM 14층에서 멈춤, 그래프 = VLM MLP 0–13 + 입력), phase18_kv.py (summarize: 단어 · 자리 합 · 흐름; patch: 층별 바꿔 끼우기 곡선 (손목 / 나머지 / text / agentview), 구절 바꿔 끼우기 (목적지 · 물체 · tail · head · A–C 다른 구간), 손목 query 의 구절 attention). 결과 phase18/.
- 데이터: T076 그래프 frame (13 (물체, 후보) × 2 frame × 문장 A · B · C = 그래프 80, 묶음 26). (J_X − J_A) / (J_B − J_A) = T076 의 wp.
- 정확도: identity ≤ 4.8e-5, 제거 검증 3,200 edge · 3,200 출력 α = 0.1 · 1 모두 Spearman / Pearson 1.000, 기울기 1.00. 메커니즘 몫 (OV / QK / 크기): feature → feature 0.80 / 0.15 / 0.05, feature → target 0.65 / 0.11 / 0.15. 설명 몫 A 0.51 · B 0.31 · C 0.15, error 몫 0.40–0.50 (VLM transcoder).
- B 의 code: 자리 합 ΔS (J_B − J_A 단위) 손목 12–13층 MLP 0.56–0.58, 손목 0–7층 −0.11 – −0.13, text MLP ≤ 0.06. 바꿔 끼우기 곡선 (B): 손목만 B 것 ℓ = 4 · 7 · 9 · 10 · 12 → 0.06 · 0.23 · 0.44 · 0.62 · 0.71; text 만 0.87 · 0.30 · 0.18 · 0.06 · 0.04 (5층 0.54); agentview 만 8층부터 0.15–0.18. A ↔ C 다른 구간 (목적지 구절, 14 묶음) 이 나르는 몫 4층까지 0.94–0.98, 7층 0.35–0.75, 10층 0.02–0.08; tail (", State: …;\nAction:") · head ("<bos>Task:") 는 ≤ 0.01.
- C (wp 0.14–0.90): 목적지 구절 B → C 바꿔 끼우기 최대 이득 / (J_B − J_C) 중앙값 0.12 (tail 0.02, tail + 목적지 0.13, head 0.00, 물체 구절 A → C 0.02), C → B 손실 ≤ 0.02. 손목 → 목적지 구절 attention (4–9층) C / B 중앙값 1.09 (실패 g11 · g25 · g17 1.7–3.2). 손목 12층 code 의 C / B 비율과 wp Spearman 0.93.
**판단**: keep — KV 경계 VLM 그래프는 정확하고 OV 위주 (선행 연구식 선형 그래프가 맞는 구간). 지시는 목적지 구절 token 이 4층까지 들고 있다가 5–10층 attention 으로 손목 token 에 옮겨지고, 손목 12–13층 MLP 가 키워 value 에 쓴다. 조합 문장은 목적지 구절을 B 와 똑같이 읽고 옮긴다 (바꿔 끼워도 0.12, attention 같음); 모자란 몫은 B 의 code 중 C 에 없는 단어 (물체 · 동사) 에 묶인 부분 (소거) → T076 의 "쓰기 부족" = 목적지 code 가 학습 때 물체 · 동작과 묶여 있음. #15 에는 B − A 전체가 아니라 목적지 성분만 더해야 함. 한계: 물체 구절은 길이가 달라 직접 바꾸지 못함, target 은 손목 12–14층 B − A 하나, open-loop 26 묶음. GPU 약 1 h.

## T079 circuit tracing 19단계: SAE vs transcoder — 손목 12–13층에서 MLP 출력 사전이 그래프 오차를 줄이나 (VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 transcoder.py (TCConfig.sae: 입력 = MLP 출력), tc_train.py (변형 옵션 sae), lrm_tc.py (freeze_tc: SAE 는 실제 MLP 출력으로 encode), graph_a.py (SAE 자리: 들어오는 edge 는 실제 MLP Jacobian 을 지남 — cotangent J_mlpᵀ(g_proj · W_enc), error = c_mlp − J_mlpᵀ c_all, identity 유지; SAE 로 들어가는 edge 의 제거 검증은 실제 MLP 통과), phase15_seed.py (--seed0-root, SAE 는 MLP 출력 hook), phase19_sae.py (TC vs SAE 그래프 비교). 결과 phase19/.
- SAE: VLM 12 · 13층, T049 와 같은 frame · chunk · n_feat 32,768 · k 64, seed 0 · 1. 혼합 사전 hyb/ = 12 · 13층만 SAE. 그래프 = T078 의 관측 80 · KV target · 설정 그대로.
- 재구성 eval nMSE (TC → SAE): 12층 0.394 → 0.320 (손목 0.487 → 0.394), 13층 0.280 → 0.228 (손목 0.318 → 0.258); seed 차 ≤ 0.001. 학습 초반부터 비슷한 곡선 (chunk 2 SAE 0.41 · 0.33 vs TC 0.44 · 0.36).
- 그래프 (중앙값, TC → SAE): 설명 몫 A 0.51 → 0.58, B 0.31 → 0.35, C 0.15 → 0.17 (92.5% 그래프에서 증가); feature 효과 중 error 몫 0.40 · 0.47 · 0.50 → 0.27 · 0.40 · 0.46 (모든 그래프 감소); 손목 12층 자리 error 몫 A · B · C 0.28 · 0.64 · 0.39 → 0.18 · 0.41 · 0.31, 13층 0.21 · 0.48 · 0.29 → 0.14 · 0.33 · 0.23. 역전파 반응 오차 ‖c_mlp − c_dict‖/‖c_mlp‖: 12층 50.8 (cos 0.001) → 0.85 (cos 0.53), 13층 1.41 → 0.74; 11층 (TC, 대조) 1.51. identity ≤ 6.5e-5, 제거 검증 α = 0.1 모두 1.000, α = 1 에서 SAE 로 들어가는 edge 1,482 개 Pearson 0.995 · 기울기 1.03.
- B code (손목 12–13층 Δ = B − A, 26 묶음, J_B − J_A 단위): 자리 합 0.56 vs 0.57 (같음; 자리 합 자체는 b_dec 항만큼 다름, 최대 17%), feature 가 나르는 몫 0.34 → 0.42 (26/26), 상위 10 feature 몫 0.19 → 0.29 (26/26), 50% · 80% 를 채우는 feature 수 48 · 120 → 32 · 100.
- seed 안정성 (seed 0 vs 1, 활성 상관 ≥ 0.7): SAE 12층 0.112 · 13층 0.093 (TC 13층 T075 0.125); B code feature (묶음마다 |Δ| 상위 20) SAE 0.085 · 0.252, TC 13층 0.236.
**판단**: keep — 같은 크기 · k 의 SAE 가 손목 12–13층에서 TC 보다 낫다: 재구성 오차 19–21% 감소, B 그래프의 그 자리 error 몫 0.64 → 0.41, 역전파 반응 오차 12층 51 → 0.85 (SAE 는 반응을 실제 MLP Jacobian 으로 잇기 때문). 그래서 B code 중 feature 가 나르는 몫이 모든 묶음에서 늘고 (0.34 → 0.42) 더 모인다 (상위 10 몫 0.19 → 0.29). 그러나 그래프 전체 설명 몫은 조금만 오름 (남은 error 는 0–11층 TC), MLP 출력 자체도 k = 64 로 성기게 쓰기 어렵고, SAE feature 도 seed 를 바꾸면 대부분 다시 나오지 않음 (B code feature 0.09–0.25). 한계: 12 · 13층만, 크기 · k 한 가지, KV target 하나, 해석은 안 봄. GPU 약 2.4 h.

## T080 circuit tracing 20단계: 목적지 code 덧쓰기 — 손목 value 에 목적지 성분만 더하면 조합 문장이 성공하나 (closed-loop, VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 phase20_dest.py (조건 → SC_PATCH spec, run_eval --condition custom 으로 cand31 변형 closed-loop, 요약: new > A > B > other > none), patch_hooks.py (+ kv "rotate": seed — v_tgt + c·(v_src − v_tgt) Q, Q = 층마다 고정 무작위 회전, token 마다 같은 크기 · 다른 방향). 결과 phase20/.
- 방법: C 로 로봇을 돌리며 매 호출 source 문장 prefix 를 한 번 더 돌려 (source_map) 손목 token × VLM 12–14층 value 만 바꿈. dest β = v_C + β(v_C − v_A) (C 와 A 는 물체 · 동사 같음 → 목적지 성분만), B c = v_C + c(v_B − v_C), base = coef 0 같은 경로, 대조 rdest β (dest 변화를 무작위 회전), away β = v_C + β(v_C − v_B). 후보 g08 g15 g26 g25 g11 g14, init 0–9, 300 step.
- 새 목표 / 10 (base · dest1 · dest3 · B1): g08 5 · 10 · 10 · 0 (B 과제 8); g26 7 · 10 · 7 · 1 (B 7); g15 2 · 1 · 1 · 1 (B 7, dest 에서 rack 6); g14 0 · 0 · 0 · 0 (dest 에서 rack 10 · 7); g25 0 · 0 · 0 · 0 (A 과제 9 → 2 → 0); g11 0 (모든 조건 A 10). base 는 T043 C → C 와 같음.
- 대조 (g08 · g26 · g25): rdest1 5 · 8 · 0 (g25 A 9), rdest3 4 · 7, away1 4 · 4 (g26 A 4) · 0 (g25 A 4). g08 + g26 base 12/20 → dest1 20/20 (Fisher p = 0.003), rdest1 13/20.
- B1: 새 목표 2/60, B 과제 35/60, 처음 잡는 물체가 B 의 물체 (그릇) 로 바뀜 (g08 9/10, g15 8/10, g26 7/10).
**판단**: keep — 목적지 code 쓰기 부족은 원인: 손목 12–14층 value 에 목적지 성분 (v_C − v_A) 을 한 배 더하면 반쯤 되던 조합이 다 됨 (g08 5 → 10, g26 7 → 10), 같은 크기 무작위 방향은 효과 없음, 반대 방향은 줄임. B 의 code 통째는 로봇이 B 의 물체를 잡게 함 → 손목 value 는 잡을 물체도 나르고 text 의 물체보다 우선 (T078 의 묶임을 행동으로 확인). 하류에 그 (물체, 놓을 곳) 동작이 없으면 (와인병 → plate · 그릇, 크림치즈 → stove 앞) 계획만 바뀜 (A 중단 · rack 으로); T043 의 잡는 순간 B 로 바꾸기가 되는 후보에서만 통함. g11 은 C − A 가 작아 바뀌지 않음. 한계: 후보 6 · 10 ep, 대조는 3 후보, 덧쓰기는 에피소드 내내, β = 3 은 오히려 나쁨 (g26 7). GPU 약 2.1 h.

## T081 circuit tracing 21단계: VLM 12층 transcoder 30k step — 학습량을 늘리면 재구성 오차가 VLM 논문 수준으로 내려가나 (VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 tc_train.py (chunk 마다 token · step 수 기록 추가). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase21/ (README.md, run.sh, tc30k/, tc30k.log). 14:00–16:45 ≈ 2.75 GPU-h.
- 질문: T049 VLM nMSE 0.24–0.41 vs VLM circuit tracing 논문 (arXiv 2602.20330, Gemma-3-4B-it) FVU 대부분 0.08–0.16 — 차이가 학습량 (step 약 3.3배, token 약 10배) 때문인가.
- 설정: T049 와 같음 (VLM 12층, 32,768 feature, TopK 64, AuxK, Adam 2e-4, warmup 300 · 마지막 30% 감소, batch 4,096 token, 같은 평가 200 frame), 에피소드당 frame 40 → 150 (219,977 frame, 한 번 통과). frame 당 token 562.8 → 30,137 step, 1.24억 token (T049 약 9,170 step, 3,770만 token).
- 평가 nMSE: 같은 step 에서 두 run 같은 곡선 (2,740 step 0.437 / 0.437, 5,480 0.415 / 0.417). 끝 T049 0.394 → T081 **0.371** (−6%); 외부 카메라 0.330 → 0.308, 손목 0.487 → 0.458, 문장 0.254 → 0.246. 학습률 유지 구간에서 step 2배마다 −0.01–0.02. 학습 nMSE 는 16k step 부터 0.30 근처에서 평평.
**판단**: keep — 학습량 3.3배는 오차 6% 만 줄임 → 논문과의 2–3배 차이는 학습량으로 설명되지 않음 (T066 데이터 4.6배 −10% 와 같음). 학습 데이터에서도 0.30 에서 멈춰 사전 모양 (층별 TC, k 64) 의 한계; 같은 양의 MLP 출력 SAE (T079) 0.320 이 30k step TC 보다 나음. 한계: 층 · seed 하나, 늘린 frame 은 같은 에피소드라 다양성 거의 같음, 그래프 error 몫은 안 잼. next: 사람 결정 (k 키우기 / 층 간 transcoder / 그래프에 넣어 error 몫 확인).

## T082 circuit tracing 22단계: VLM 12층 transcoder TopK k 키우기 — k 2배마다 오차 0.024 감소 (VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 tc_train.py (`--variants` 에 `k<N>`: 변형마다 TopK k). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase22/ (README.md, run.sh, k/, k.log). GPU 0 이 다른 세션 작업에 잡혀 대기 후 17:21–18:39 ≈ 1.3 GPU-h.
- 질문: 학습량 3.3배 (T081) 는 오차 6% 만 줄임 → 한 token 에 켜지는 feature 수 k 를 키우면 오차 바닥이 내려가나.
- 설정: T049 와 같음 (VLM 12층, 32,768 feature, AuxK, Adam 2e-4, batch 4,096 token, 66,920 frame 한 번 통과 ≈ 9,200 step, 같은 평가 200 frame), k = 128 · 256 · 512 를 한 번의 수집으로 함께 학습. 기준 k 64 = T049 pg12.
- 평가 nMSE (전체 / 외부 / 손목 / 문장): k64 0.394 / 0.330 / 0.487 / 0.254, k128 0.370 / 0.307 / 0.458 / 0.246, k256 0.346 / 0.283 / 0.429 / 0.243, k512 **0.322** / 0.260 / 0.400 / 0.237. k 2배마다 −0.024 (거의 일정), 이미지 token 이 주로 감소 (문장 −7%). k128 = 30k step (T081 0.371). 학습 nMSE 바닥도 같은 폭 (chunk 29: 0.327 → 0.272). 최종 dead 0.
**판단**: keep — k 2배 ≈ 학습량 3.3배 효과지만 2배당 0.024 라 논문 (k 48 에서 FVU 0.08–0.16) 과의 차이는 k 로도 설명 안 됨. transcoder 는 k 512 에서야 같은 출력의 k 64 SAE (T079 0.320) 와 같아짐 → 어려운 것은 입력→출력 예측 (MLP 계산). k 는 그래프 노드 수라 해석용으로는 나쁜 교환. 한계: 층 · seed 하나, 그래프 · open-loop 영향 안 잼. next: 층 간 transcoder (T083, 진행 중).

## T083 circuit tracing 23단계: 층 간 transcoder (CLT) VLM 10–13층 — 11–13층 오차 6–10% · 4개 층 교체 action 오차 7% 감소 (VGI-102 RTX 4090 GPU 0, 2026-12-11)
- 코드 clt.py (CLT: 층 i feature 가 층 i 입력을 읽고 i..13층 출력에 씀, 층 간 decoder 0 초기화, 층별 분산 정규화 MSE 평균 + AuxK), clt_train.py (T049 와 같은 frame · 일정, 학습 중 정책 CPU 로), clt_eval.py (open-loop 교체: 4개 층 함께 / 한 층씩, PLT / CLT / CLT 자기 층 decoder 만). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase23/ (README.md, run.sh, clt/, eval/). 18:42–20:51 ≈ 2.2 GPU-h.
- 설정: 층당 32,768 feature · TopK 64 (T049 PLT 와 같음, token 당 노드 수 같음), 파라미터 9.4억 (decoder 10개; PLT 4개 층 5.4억), 약 9,200 step. 창은 메모리로 4개 층.
- 재구성 nMSE (teacher-forced, PLT → CLT): 10층 0.410 → 0.417, 11층 0.325 → **0.306**, 12층 0.394 → **0.362** (손목 0.487 → 0.449), 13층 0.280 → **0.252**. 층 간 항 빼면 12–13층 0.57–0.59. 뒤 층으로 가는 decoder 무게 몫 10층 0.75 · 11층 0.75 · 12층 0.49; 13층 자기 feature dead 15% (초반 82%).
- open-loop (400 frame, action rel 오차): noise 기준 0.075, PLT 10–13층 함께 0.250, CLT **0.232** (−7%, suite 별 −6 ~ −9%), CLT 자기 층만 0.370. 한 층씩은 0.07–0.09 (noise 수준), CLT 가 11–13층에서 조금 낮음.
**판단**: keep — π0.5 VLM 에도 층 간 중복 쓰기가 있어 (앞 층 feature 가 decoder 무게 3/4 를 뒤 층에) CLT 가 같은 노드 수로 오차를 줄이지만, 크기는 k 2배 (T082) · 학습량 3.3배 (T081) 수준이고 한 층 SAE (T079 −19%) 보다 작음. 논문 수준 차이는 남음. 한계: 창 4개 층 (첫 층은 이득 없음), seed 하나, 그래프 · closed-loop 안 잼. next: 사람 결정 (CLT 를 VLM 그래프에 넣어 error 몫 · 경로 길이 비교 / 창 넓히기).

## T084 circuit tracing 24단계: 정답 없는 지시문 guidance — 손목 12–14층 value 로 충분하지만, blank · 평균 · 가까운 문장 기준은 정답 효과의 절반 (VGI-102 RTX 4090 GPU 0, 2026-12-12)
- 코드 phase24_guide.py (closed-loop; v_B + (α − 1)(v_B − v_ref) 를 value 에), patch_hooks.py (source_map 값이 문장 목록이면 한 batch 로 K/V 평균, kv "pick": "nearest"), phase24_align.py (open-loop 방향 겹침), phase24_default.py (open-loop 기본 과제 추정). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase24/ (README.md, run*.sh, run1/, align/, default/). 01:54–06:50 ≈ 5.1 GPU-h (GPU 0 에 2개씩).
- 기준: blank (빈 지시문) · avg (suite 학습 지시문 10개 K/V 평균) · near (손목 value 가 가장 가까운 학습 지시문, B 제외) · ora (A, 정답) · rot (blank 변화 무작위 회전). 위치 W = 손목 × 12–14층, I = 이미지 전체 × 18층 (I2kv = key 도). T072 무시 지시문 10개 × init 10 = 100 에피소드, 제 지시문 8개 × 10 = 80 (손해).
- follow / shortcut / fail (100): 기준선 5/90/5, **ora W4 26/43/31** (= ora I4 28/39/33, p 0.87), blank W2 8 · **W4 14**/68/18, avg W2 9 · W4 13/68/19, near W2 7 · W4 11/70/19, rot W4 6/86/8, blank I2 8, blank I2kv 8 (fail 24). blank W4 vs 기준선 · vs ora W4 둘 다 p ≈ 0.05. 이득은 Goal C5-a t9 (3 → blank 8, ora 9) · Spatial C4-a t4 · t8 에 몰리고, Goal C4-a t0 ("top" vs "middle" drawer) 은 ora 7 vs blank · avg 0.
- 제 지시문 성공 (80): 없음 77, blank W2 75 · W4 72, avg W2 74 · W4 66 (p 0.009), near W2 72 · W4 61.
- open-loop (300 frame, 손목 12–14층 value): blank · avg 방향과 정답 방향 (v_B − v_A) cos 0.39 / 0.51, beta 0.44 / 0.38 (blank α 4 의 실효 α ≈ 2.3 + 큰 직교 성분); Goal C4-a t0 은 cos 0.03 이고 action 을 오히려 A 쪽으로 (+1.08, 정답 −1.67). near 는 B 의 바뀐 부분을 공유하는 문장을 고름 (wine bottle on the stove → "bowl on the stove" 61%).
- 기본 과제 A 추정 (학습 지시문 10개 중, 우연 10%): 빈 지시문 action 과 닮은 과제 21%, 빈 지시문 value 20%, B 를 줬을 때 action 과 닮은 과제 47% (B 가 학습 문장 아닌 6개만 평균 78%).
**판단**: keep — 정답 기준이면 메커니즘 위치 (손목 12–14층 value) 만으로 이미지 전체와 같은 효과 (26 vs 28) 라 경로 결론을 closed-loop 로 확인. 하지만 정답 없는 기준 3가지는 모두 절반 (11–14) 에서 멈추고 α 4 에서 제 지시문 손해 6–20%p. 이유는 방향 겹침 0.4–0.5 — guidance 는 "B 와 끌려가는 과제의 차이" 를 키워야 함. 관련: Write-Back (arXiv 2612.14234, 이미지 K/V 차이 키우기, 사람이 쓴 중립 문장) 이 기본 아이디어를 먼저 냄. 한계: 조건당 100 에피소드 (5–10점은 경계선), α 2 · 4 만, LIBERO-CF 안 잼. next: 사람 결정 (행동 닮음으로 끌려가는 과제를 찾아 기준으로 쓰는 2단계 guidance closed-loop / Write-Back 과 같은 벤치마크 비교).

## T085 circuit tracing 25단계: denoising 모든 step 과 최종 action 의 attribution graph — x·y·z 는 어느 step 그래프든 최종 action 과 같고, gripper 는 뒤쪽 step 에서 정해짐 (VGI-102 RTX 4090 GPU 0·1·2, 2026-12-14)
- 코드 phase25_steps.py (rollout / frames / graphs 큐), graph_a.py (`--steps f` = 10 step 연쇄 최종 action 그래프, `x@exec` 등 실행 부분 목표, `--save-te`, lm_head CPU · vision/embedding 필요할 때만 GPU), run_eval.py (`SC_WIRE=1` 정책 호출마다 관측 저장), phase25_summary.py (표). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase25/ (README.md, run.sh, run1/). 01:22–09:55, ≈ 25 GPU-h (GPU 3개).
- 4 suite × task 0–9 rollout (C0, init 0; 39/40 성공), 에피소드마다 다가가는 중 호출 1개 (첫 잡기의 절반, env step 20–60). J = chunk 앞 10개 (실행 부분) 평균의 x / y / z / grip: step k 는 −mean v_k (x_k 고정), 최종은 mean x_10 (잡음부터 10 step 전체 gradient). 40 관측 × 44 그래프 = 1,760 (step 34 s, 최종 155 s).
- 충실도: identity 최대 상대 오차 step ≤ 2.6e-4, 최종 4.0e-4. edge vs 제거 Spearman step 0.989–0.998, 최종 VLM→VLM 0.999 · VLM→동작 0.995 · 동작→동작 0.952 (부호 0.99–1.00). 출력 직접 효과 0.99–1.00.
- 최종 vs step (최종 상위 VLM 묶음 500개): step k 의 최종 action 추정 x̂_k = x_k − t_k v_k 의 반응 e_k = t_k TE_k 와 최종 TE 의 Pearson — x / y / z k0 0.98–0.99 · k9 0.98, 크기 비 k0–6 0.94–1.00 · k9 0.44–0.60 (k0 는 TE_0 자체: 부호 0.996–0.998, Spearman 0.83–0.86). grip 상관 k0 0.44 → k5 0.79 → k9 1.00 (크기 비 0.96–1.14). direct sum 0.1 Σ TE_k = 최종의 2.4배 (Pearson 0.99, 부호 1.00; 1/t_k 그대로면 2.9배).
- grip: VLM feature 몫 0.23–0.28 (x / y / z 0.62–0.76). 최종 grip 상위 20 VLM 노드의 87% 가 VLM 0층 <bos> feature (활성 ≈ 200, attention sink), 같은 8개가 관측 39–40/40.
- VLM 영역 (외부 / 손목 / text): 0.16–0.17 / 0.48–0.50 / 0.33–0.35, k0 → 최종 ±0.02. suite (최종): Spatial 0.21 / 0.42 / 0.36, Object 0.11 / 0.52 / 0.34, Goal 0.16 / 0.50 / 0.33, Long 0.17 / 0.51 / 0.31. 층 13 최대 0.098, 11–13층 0.25, 14–16층 0.02 씩. 반복 노드 VLM15 f7671 (손목 r15 c13 · text) 17–24/40, VLM13 f11217 · f24655 · f30601 · f31873 7–16/40. QK 경유 0.45–0.48, 상위 500 커버 0.13–0.16.
- 최종 그래프의 동작 담당 feature |TE| 는 마지막 step 에 0.56–0.65 (x / y / z) · 0.96 (grip), step 0 ≤ 0.006.
**판단**: keep — 10 step 연쇄 그래프도 정확하고 (비용 4.6배), x / y / z 는 step 그래프가 최종 그래프의 1/t_k 배판이라 k = 0 그래프 (지금까지의 VLM 결론) 가 실행 action 을 대변함. gripper 는 뒤쪽 step 에서 정해져 k = 0 그래프로 읽으면 안 됨 (다가가는 중 frame 에서는 VLM 몫이 작고 <bos> 경로). 동작 담당 회로는 마지막 step 이나 최종 그래프로. 한계: task 당 한 frame (다가가는 중), init 하나, 잡는 순간 frame 없음. next: 사람 결정 (잡는 순간 frame 의 gripper 최종 action 그래프 / 다른 방향).

## T086 circuit tracing 25단계 확장: 에피소드 전체 (task 완료까지) 의 모든 step + 최종 action 그래프 — x·y·z 는 어느 구간이든 k = 0 그래프 = 실행 action 그래프, gripper 는 모든 구간에서 step 7–8 에 정해짐 (VGI-102 RTX 4090 GPU 0·1, 2026-12-16)
- 코드 phase25_steps.py (frames-all: T085 의 40 에피소드 호출 634개 전부, 구간 label reach / close / carry / release, level 0–2; --levels / --batch), phase25_timeline.py (구간 · 에피소드 위치 · suite 별 표, 모든 denoising step 의 t_k TE_k vs 최종 TE). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase25/ (README.md "확장", run2/). 12-14 09:44 – 12-16 13:23, 101.7 GPU-h.
- level 0 (4번째 호출마다) 171 호출 × 44 그래프 (step 10 + 최종, × x / y / z / grip 실행 부분) + T085 의 40 = 211 frame (reach 129 · close 20 · carry 55 · release 7), 실패 0.
- 충실도: identity 최대 5.5e-4. edge vs 제거 Spearman 최종 VLM→VLM 0.999 · VLM→동작 0.994 · 동작→동작 0.951, step 0.988–0.998, 구간별 0.994–0.996; 출력 0.99–1.00.
- x / y / z: step k 반응 t_k TE_k 와 최종 TE 의 Pearson 모든 구간 · 모든 k 0.94–1.00 (크기 k0–4 0.95–1.02). VLM feature 몫 0.63–0.78, 외부 / 손목 / text 0.09–0.19 / 0.45–0.53 / 0.30–0.42, 11–13층 0.25–0.29 — 구간 · 위치 무관, 외부 카메라만 에피소드 처음 0.21–0.22 → 뒤 0.13–0.17 (release 0.09–0.11). 반복 노드 VLM15 f7671 (손목 r15 c13 · text) 44–86% frame, VLM13 f13551 · f31873 · f11217 · f24655 30–70%.
- grip: Pearson k0 → k9 reach 0.41 → 1.00, close 0.17 → 0.99, carry 0.13 → 1.00, release 0.32 → 1.00; ≥ 0.9 첫 step reach · close · release 7, carry 8. VLM 몫 0.24–0.26, 상위 20 VLM 노드의 90% 가 0층 <bos> feature (같은 4개가 95–100% frame), step 9 의 동작 담당 몫 0.93–0.95 — 잡는 · 놓는 순간에도 같음.
**판단**: keep — T085 결론이 에피소드 전체로 일반화. x / y / z 회로 분석은 어느 구간이든 k = 0 그래프로 충분 (손목 ≈ 0.5 · text ≈ 0.35 · 11–13층). gripper 는 구간과 무관하게 동작 담당이 마지막 step 에서 정하고 VLM 은 <bos> sink 로만 들어감 (잡는 · 나르는 중이 다가가는 중보다 더 늦게 정해짐) → gripper 회로는 동작 담당 마지막 step 에서 찾아야 함. 한계: level 0 만, close 20 · release 7 frame, init · 잡음 하나. next: level 1–2 (사람 결정 대기) 또는 동작 담당 마지막 step 의 gripper 회로.

## T087 circuit tracing 26단계: LIBERO-Goal · Object 모든 task 쌍의 activation patching — 지시문은 3–5 → 7–9층에서 이미지 token 으로 옮겨지고, 동작 담당은 이미지 (Goal 은 손목) token 의 8–15층 KV 로만 읽음 (VGI-102 RTX 4090 GPU 2, 2026-12-14–17)
- 코드 phase26_pairs.py (쌍 변형 · 기준선), phase26_screen.py (open-loop 선별), phase26_patch.py (closed-loop 조건 이름 → SC_PATCH), phase26_check.py (CPU bit 검사), patch_hooks 확장 (길이 다른 source, instr 영역, pin, kv_steps, when, resid "from": "target"), run_eval 의 CALL_STATE. 지시문 영역이 첫 단어를 빠뜨리던 버그를 고침 (c3bfba9c, 버그 판 출력은 *_badinstr 로 남김). 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase26/ (README.md). 12-14 13:05 – 12-17 06:26.
- 쌍 195개 (self 20, Goal 학습 과제 순서쌍 90, Goal 조합 문장 35, Object 다른 물체 50). 기준선 (B 지시문): follow Goal train 87 · compose 5 · Object 11 = 103쌍; Object 는 shortcut 12 · fail 20 (제3의 물체를 일관되게 집음).
- 항목 1 (follow 103쌍, 영역별 KV 18층, closed-loop): 이미지 전체 B 0.93 / 0.94 / 0.92 (Goal train / compose / Object), 손목만 0.80 / 0.62 / 0.39, agentview 0.00–0.02, text 전체 · 바뀐 단어 · 지시문 token 0.00 (A 0.93–1.00) → text KV 를 직접 읽는 길은 103쌍 모두 결정에 안 쓰임. Object 는 두 카메라가 함께 있어야 함.
- 항목 2 · 3 (층 창): open-loop 선별은 14층 빼기 0.18–0.24 · 8–15층 0.95–0.97. closed-loop — Object 11쌍 이미지 8–15층 0.77 · 12–14층 0.66 · 14층 하나 0.04, 이미지 8–15층만 A (나머지 B) 이면 B 0.02 (A 0.81); Goal 92쌍 손목 8–15층 0.70 · 12–14층 0.35 · 14층 하나 0.04, 이미지 8–15층만 A 이면 B 0.00 (A 0.88). B = 7 (화로 켜기) 는 손목만으로 부족 (agentview 필요).
- 항목 4 (residual 창, 같은 길이 follow 20쌍, 동작 담당 text K/V 는 A 고정): l_s (효과 ≥ 0.8 인 가장 높은 s) Object 3–4 · Goal 4–7 · compose 3, s ≥ 8 이면 모든 쌍 0. l_e (l_s 에 B, e+1층부터 A, 효과 ≥ 0.8 인 가장 낮은 e) 는 19쌍 중 14쌍이 7–9 (T056 쌍 ga1b8 4 → 7), 5쌍 (Goal 4쌍 — B = 와인 선반 · 와인 캐비닛 위 · 접시 밀기 · 위 서랍 — 과 Object oa8b9) 이 11–14; e ≤ 6 이면 효과 0. open-loop (l_s 1–5 · l_e 9–13) 보다 창이 좁음.
**판단**: keep — T056 · T058 의 한 쌍 결론이 103쌍에서 일반적: 지시문 정보는 VLM 3–5층부터 7–9층 사이 attention 으로 지시문 token 에서 이미지 token 으로 옮겨지고, 동작 담당은 그것을 이미지 token 의 8–15층 KV (14층이 필수) 로만 읽음. 다만 closed-loop 에서는 T056 창 (손목 12–14층) 이 부족 (0.35) 하고 8–15층 전체가 필요 · 거의 충분조건. 남은 것 (사람 계획): 항목 5 (이미지 token 의 attention / MLP 출력 patching), 항목 6 (key / value), 시간 축 (잡기 전 / 후), denoising 축 (step 0–4 / 5–9) — 12-17 GPU 2 · 0 에서 실행; 대조군 (무작위 회전), Object shortcut 쌍의 agentview 경로 (쌍둥이 env) 는 아직.

## T088 circuit tracing 27단계: 다른 벤치마크의 π0.5 — CALVIN (RLinf SFT) 에서도 지시문은 이미지 KV 로만 동작 담당에 넘어가고, LIBERO 보다 훨씬 좁게 VLM 14층에 몰림 (VGI-102 RTX 4090 GPU 0, 2026-12-16–17)
- 코드 scripts/shortcut/calvin/ (calvin_policy.py: RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT → lerobot PI05Policy, openpi π0 프롬프트 `<bos>{지시문}\n` · quantile · 5-step chunk · 상태 입력 없음; calvin_common.py: RLinf 렌더 설정 · 34 task oracle; calvin_vendor.py: calvin_agent 평가 함수 복사 (MIT); calvin_eval.py 벤치마크; calvin_single.py 단일 지시문; calvin_pairs.py 쌍 · 항목 1 · 2; calvin_screen.py open-loop 층 선별), patch_hooks 가 'Task: ' 없는 프롬프트도 처리. 별도 overlay venv /data0/woosung/calvin/venv. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase27/ (README.md). 12-16 17:05 – 12-17 10:20.
- 변환: openpi PyTorch 812 key 전부 대응, prefix 배치 [정적 256][손목 256][빈 칸][text] 가 LIBERO 와 같아 영역 그대로. 벤치마크 앞 100 연쇄 avg len 3.49 (SE 0.18) vs RLinf 보고 3.838 (1000 연쇄), 실패는 push_*_right · lift_red_block_slider · rotate_pink_block_right 에 몰림.
- 기준선: 초기 조건 4개 × 15 task × 10 trial, 60 중 52 가 ≥ 8/10. 같은 조건 둘 다 ≥ 8/10 쌍 중 fixture 48 · color 28 · direction 12 (88쌍) 를 사용.
- 항목 1 (영역별 KV 18층, 88쌍 × 10 trial): 이미지 (정적 + 손목) B 0.99 (88/88), 손목만 0.97 (84/88), 정적만 0.00 (A 0.97), text 0.00 (A 0.99), 전부 0.98. LIBERO 와 같이 text KV 단독은 0, 다만 블록 색 선택도 손목만으로 0.92 (LIBERO Object 손목 0.39).
- open-loop 층 선별 (88쌍 × 장면 4, proj 중앙값): 이미지 14층 하나 0.65, 14층 빼기 0.24, 13 · 15층 하나 0.03 · 0.01, ≥ 15 0.08, ≤ 13 0.10, 창 12–14 0.83 · 8–15 0.90 — LIBERO 선별 (14 하나 0.39–0.61, 14 빼기 0.18–0.24) 과 비슷한 모양.
- 항목 2 (closed-loop, 88쌍 × 10 trial): 이미지 14층 하나 B 0.80 (64/88; 방향 0.98 · fixture 0.89 · 색 0.57), 12–14층 0.96 (85), 8–15층 0.98 (86), 14층만 A (나머지 17층 B) B 0.02 · A 0.81 (0/88), 손목 12–14층 0.83 (68).
**판단**: keep — 다른 데이터 · 행동 공간 (Δ끝점 7-d, 5-step chunk, 상태 없음) 의 π0.5 도 정보 경로가 같음: 지시문은 text KV 가 아니라 이미지 (주로 손목) token 의 VLM 중간층 KV 로 동작 담당에 넘어가고, 그 중심은 LIBERO 와 같은 14층. 차이는 폭 — LIBERO 는 closed-loop 에서 14층 하나 0.04 · 8–15층이 있어야 0.70–0.77 인데, CALVIN 은 14층 하나로 0.80, 14층 하나를 빼면 0.02 (필요 · 거의 충분). 색 쌍만 조금 더 넓은 층 · 정적 카메라를 씀. 한계: SFT checkpoint 하나 (RL 단계 checkpoint 미확인), 벤치마크는 앞 100 연쇄, 같은 길이 쌍의 residual 창 (l_s · l_e) 은 아직. next: VLABench (T089) 로 세 번째 벤치마크 확인.

## T089 circuit tracing 28단계: 세 번째 벤치마크의 π0.5 — VLABench 공식 checkpoint 에서도 지시문은 이미지 KV 로만 동작 담당에 넘어감 (이미지 0.72 · text 0), 대상 선택은 카메라 세 개가 나눠 가짐 (손목 > 측면 > 정면, 합보다 크게 합쳐짐), 층은 8–15 · 14층이 필요하지만 14층 하나로는 부족 (VGI-102 RTX 4090 GPU 1, 2026-12-17–18)
- 코드 scripts/shortcut/vlabench/ (vlabench_convert.py JAX → PyTorch 811 key, vlabench_policy.py openpi 입출력 · 공식 client 상태 변환, vlabench_common.py 평가 함수 · 후보 물체 oracle · 물리 오류 제외, vlabench_parity(_jax).py, vlabench_pairs.py 기준선 · 쌍 · 항목 job, vlabench_single.py), patch_hooks 영역 cam3 추가. overlay venv /data0/woosung/vlabench_pi05/venv. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase28/ (README.md). 01:00 – 15:31 (항목 2 · 1n 진행 중).
- checkpoint VLABench/pi05-primitive-10task (공식, 30k step, chunk 10 · replan 5, 상태 입력 없음, quantile, 카메라 정면 · 측면 · 손목 셋 다 실제). parity (20 장면 × noise 3): torch − JAX 차이는 noise 흩어짐의 3–5%, token 같음, 그리퍼 100%.
- track 1 벤치마크 (설정된 지시문, 10 과제 × 50): 평균 0.391 vs 보고 0.406 (SE ≈ 0.022). 장면 후보 각각을 대상으로 한 기준선 1718 조합 → 같은 장면에서 둘 다 ≥ 4/5 인 순서쌍 44개 (포커 26 · 마작 8 · 양념 6 · 시약 2 · 과일 2).
- 항목 1 (영역별 KV 18층, 44쌍 × 10 trial, 물리 오류 13 trial 제외): all B 0.77 (기준선 B 0.87 의 0.89배, 44/44 쌍 ≥ 0.5), img (세 카메라) 0.72 (40/44), 손목 0.21 · 측면 0.11 · 정면 0.03, text 0.00 (A 0.71). 과제별 img 0.58 (시약) – 0.80 (과일).
- 항목 2 (이미지 KV 층 창, 44쌍 × 10 trial, 물리 오류 11 trial 제외): 8–15층 0.60 (34/44, 이미지 전 층의 0.83배) · 12–14층 0.52 (28/44, 0.72배) · 14층 하나 0.19 (8/44) · 14층만 A 로 두고 나머지 17층 B 0.27 (11/44; 29쌍이 0.3 이상 떨어짐).
- 항목 1n (카메라 하나만 A · 두 개만 B, 44쌍 × 10 trial, 물리 오류 15 trial 제외): 손목 빼기 0.31 (정면 + 측면 0.26) · 측면 빼기 0.41 (정면 + 손목 0.37) · 정면 빼기 0.58 (측면 + 손목 0.61). 두 카메라는 하나씩의 합보다 큼: 측면 + 손목 0.61 vs 0.11 + 0.21 (27쌍에서 0.2 이상 큼).
**판단**: keep — 세 번째 데이터셋 · 공식 checkpoint 에서도 같은 경로: text KV 단독 0, 이미지 KV 단독이 all 의 94%. 카메라 하나로는 부족 (손목 0.21) — LIBERO Object (두 카메라 모두 필요) 쪽이고 CALVIN 색 쌍 (손목만 0.92) 과 다름. 한계: 쌍은 포커에 몰림 (26/44), 책 · 음료 · 그림 · 장난감 · 꽃은 둘 다 성공하는 쌍이 없음. 층: 14층이 필요조건에 가까운 것은 CALVIN (14층만 A → 0.02) 과 같고, 14층 하나로 부족한 것 (0.19) 은 LIBERO (0.04) 쪽 — 12–14 · 8–15 의 이미지 전 층 대비 비율 (0.72 · 0.83배) 은 LIBERO Object (0.72 · 0.84배) 와 거의 같음. 세 벤치마크 모두 이미지 KV 8–15층 · 중심 14층, 14층 하나에 몰리는 정도만 다름 (CALVIN ≫ VLABench > LIBERO). 카메라: 어느 것을 빼도 떨어지고 (손목 > 측면 > 정면), 카메라들이 합보다 크게 합쳐짐 — 손목이 가장 많이 들고 있지만 혼자는 부족한 LIBERO Object 와 같은 모양. T089 계획 (항목 1 · 2 · 1n) 끝.

## T090 LIBERO π0.5 checkpoint 확인: lerobot/pi05_libero_base = openpi 공식 pi05_libero (bf16 반올림까지), 우리가 쓴 pi05_libero_finetuned 는 다름 → 공식 checkpoint 를 연결해 openpi 설정 벤치마크 평균 96.40 (보고 96.85) (VGI-102 RTX 4090 GPU 0·2, 2026-12-17)
- 코드 scripts/shortcut/libero_ckpt/ (ckpt_compare.py key 별 비교, openpi_libero.py 공식 가중치 → PI05Policy + openpi 입출력, openpi_parity.py JAX 비교), vlabench_convert.py --source, common.load_policy `--checkpoint openpi:pi05_libero` (tag pi05off), phase26_* --checkpoint, egl_device.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase29/ (README.md). 10:30 – 12:47.
- 가중치 (811 key, 상대 차이 key 중앙값): lerobot_libero_base vs 공식 VLM 0.0017 (= bf16 반올림, 689 key 반올림 · 122 key bit 동일), finetuned vs 공식 VLM 0.12 (최대 0.40, 동작 담당 11–17층 layernorm 0.33–0.40), 공식 vs pi05_base 0.15 — 6k step 추가 학습 (상태를 문장에 넣은 프롬프트, MEAN_STD) 이 공식 LIBERO 미세조정 전체에 가까운 크기로 움직임.
- 연결: 프롬프트 `<bos>{지시문}\n` (상태 없음), 256 렌더 → PIL resize_with_pad 224, 세 번째 카메라 비움, quantile (q01 · q99), chunk 10 · replan 5. JAX parity (12 frame × noise 3): 평균 |torch − JAX| / noise spread = bf16 0.06–0.09 · fp32 0.03–0.07, token 같음, gripper 부호 100%. T087 CPU 검사 17개 bit 동일.
- 벤치마크 (4 suite × 10 task × 50 init, seed 7, max steps 220 / 280 / 300 / 520): Spatial 98.4 (98.8) · Object 98.6 (98.2) · Goal 97.2 (98.0) · Long 91.4 (92.4), 평균 96.40 (96.85). Long task 8 (moka 두 개) 46%.
- 부수 발견: MUJOCO_EGL_DEVICE_ID 는 EGL 장치 순서 번호인데 이 서버는 GPU 0→EGL 2, 2→1, 3→0 — 그동안 GPU 0 작업은 GPU 3 에서, GPU 2 작업은 GPU 0 에서 렌더링 (8장 모두 RTX 4090 · 같은 driver 라 결과는 같음). egl_device.pin_device 로 고치고 GPU 0 벤치 · VLABench 만 이어서 재시작 (12fd86af).
**판단**: keep — 공식 checkpoint 를 openpi 와 같은 결과 (suite 마다 ±1%p) 로 돌릴 수 있음. T046–T088 의 LIBERO 결과는 공식이 아닌 추가 미세조정 checkpoint (입력 형식 · 정규화가 공식과 다름) 의 것이므로, 핵심 결과 (T087) 는 공식 checkpoint 로 다시 확인 (T091). 한계: parity 는 smoke 12 frame.

## T091 circuit tracing 29단계: T087 쌍 실험을 openpi 공식 pi05_libero 로 다시 — 기준선 · 개루프 screen · 영역 KV 가 finetuned 와 같음 (이미지 KV 0.86–0.91 · text 0.01), 다만 Object 대상 정보는 이미지 KV 8–17층 (16–17층이 8–15층과 함께 필요) (VGI-102 RTX 4090 GPU 0·1·2, 2026-12-17–)
- 코드 phase26_pairs · screen · patch `--checkpoint openpi:pi05_libero` (T090 어댑터), OMP_NUM_THREADS=4. 쌍 · 변형은 phase26 과 같음. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30/ (README.md).
- 기준선 (follow / partial / shortcut / fail, 공식 vs finetuned): Goal train 90쌍 88 / 2 / 0 / 0 vs 87 / 3 / 0 / 0, compose 35쌍 3 / 14 / 8 / 10 vs 5 / 10 / 8 / 12, Object 50쌍 10 / 11 / 11 / 18 vs 11 / 7 / 12 / 20.
- 개루프 screen (쌍 중앙값의 중앙값): Object 이미지 KV 0.70 (finetuned 0.63) · 손목 0.55 (0.49) · 0–11층 0.03 (0.03) · 0–15층 0.62 (0.60); Goal train 이미지 0.67 (0.69) · 손목 0.55 (0.39) · ≥ 12층 0.58 (0.48) · res_instr s = 3 / 5 / 8 0.63 / 0.40 / 0.14 (0.59 / 0.27 / 0.05).
- 항목 1 (영역 KV 18층, follow 101쌍 × 10 episode, 실패 0): Goal train 88쌍 이미지 0.91 (86/88 쌍 ≥ 0.5; finetuned 0.93) · 손목 0.77 (74/88; 0.80) · agentview 0.00 · text 0.01 · word · instr 0.00–0.01; Object 10쌍 이미지 0.86 (10/10; 0.92) · 손목 0.44 (5/10; 0.39) · text 0.01; compose 3쌍 이미지 0.67 · 손목 0.17 (finetuned 5쌍 0.94 · 0.62).
- 항목 2 open-loop 층 창 (screen_win, 전 층 대비 비율의 쌍 중앙값, 공식 / finetuned): 14층 빼기 0.19–0.20 / 0.18–0.24, 8–15층 Goal 0.92 / 0.97 · Object 0.88 / 0.95, 12–14층 0.75–0.77 / 0.66–0.83, 14층 하나 Goal 0.59–0.62 / 0.39–0.40 · Object 0.63 / 0.66, 6–8 · 16–17층 하나 ≈ 0.01 — 모양 같음.
- 항목 2 · 3 closed-loop Object 10쌍 (이미지 KV 창, 90 job, 실패 0; 추가 창 50 job 은 사람 승인으로 GPU 1): 8–15층 0.50 (5/10 쌍 ≥ 0.5; finetuned 0.77) · 12–14층 0.31 (0.66) · 14층 하나 0.01 (0.04) · 8–15층만 A 0.17 (0.02); 추가 창 0–7층 0.00 · 16–17층 0.00 · 4–15층 0.52 · 6–17층 0.83 · **8–17층 0.87** (10/10, = 이미지 전 층 0.86). 10쌍 모두 8–17 ≥ 8–15 (+0.1 – +0.6), 8–15층만 B 일 때 실패 27% → 8–17층 6%. Goal 손목 KV 창은 진행 중 (12:10 중간 약 50쌍: 8–15 0.62 · 12–14 0.27 · 14 0.03 · nec 0.01, finetuned 0.70 · 0.35 · 0.04 · 0.00).
- 항목 6 · 시간 · denoising axes closed-loop (이미지 KV 18층, follow 33쌍 × 10, 198 job 실패 0; Goal / Object B 비율): key 만 0.00 / 0.00, value 만 0.57 / 0.41, 잡기 전 호출에만 0.45 / 0.81, 잡은 뒤 호출에만 0.16 / 0.00, denoising step 0–4 만 0.00 / 0.00, 5–9 만 0.82 / 0.71. → value 가 정보를 나르되 key 도 필요, Object 대상은 잡기 전에 정해짐, 뒤 denoising step 이 결정 (T095 open-loop 와 같음).
**판단**: 진행 중 — 공식 checkpoint 에서도 지시문은 이미지 KV 로만 동작 담당에 넘어감, Goal 은 손목 KV 로 대부분 (finetuned 와 같음). 개루프에선 공식이 손목 · 12층 이후 비중이 조금 더 크지만 폐루프 손목 효과는 같음 (0.77 vs 0.80). 층 창은 다름: 공식 Object 는 대상 정보를 이미지 KV 8–17층에 나눠 두고 16–17층은 8–15층과 함께 있을 때만 효과 (혼자 0, 더하면 0.50 → 0.87) — finetuned 의 "8–15층이면 거의 충분" 은 공식 Object 에선 16–17층까지로 넓혀야 함. 개루프 창 선별은 이 차이를 못 잡음 (한 층씩만 보면 16–17층 ≈ 0). next: 항목 2–6 (층 창 · 필요조건, residual s · e sweep 17쌍, attention · MLP 출력, key · value · 잡기 전후 · denoising 축) GPU 0 · 2 에서 진행 중 (각 ≈ 2일).

## T092 circuit tracing 30단계: VLABench 위치 맞바꾼 반사실 장면 (A · B · C, 논문 2610.20750 방식) open-loop patching — 지시문 · 물체 위치 모두 이미지 KV 12–15층 (중심 14층, 측면 카메라) 으로 동작 담당에 들어가고, 지시문은 4층에서 이미지로 넘어감 (VGI-104 GPU 6, 2026-12-21)
- 코드 scripts/shortcut/vlabench/vlabench_swap.py (장면 · 위치 맞바꾸기 · 물리 오류 제외), vlabench_ol.py (open-loop record / patch hook, 조건 ① ② ③, summarize), vlabench_policy.py norm 경로 fallback. overlay venv 를 VGI-104 에서 --no-deps 로 다시 만듦. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase31/ (README.md). 12:19 – 17:00, 장면당 ≈ 250–350 s.
- 장면: 과제마다 5 장면, 대상 X · 다른 후보 Y 의 xy 맞바꿈 (L2), reset 후 오차 ≤ 3 cm 확인, 물리 오류 11 장면 제외 → 50 장면. 종류마다 순서쌍 4 × noise 4, 지표 E (첫 chunk EE xyz 투영), sep < 0.5 cm 제외 (29.5%) → 42 장면.
- 쌍 자체 (E_c 중앙값 A / C): book · chemistry · drink · mahjong 0.00–0.03 / 0.97–1.00 (물체를 따라감), toy 0.59 / 0.41 · flower 0.78 / 0.22 · painting 0.99 / 0.01 (위치를 따라감).
- ① 동작 담당이 읽는 KV (A / B / C): 전부 0.0 / 1.00 / 1.00, 이미지 0.00 / 0.96 / 0.95, text 0.01 / 0.04 / 0.02, 측면 0.58 / 0.52 (B / C) · 손목 0.13 / 0.10 · 정면 0.09 / 0.04, 측면 빼기 0.29 / 0.24. 이미지 3층 창 12–14 0.79 / 0.78, 14층 하나 0.56 / 0.49, ≤ 11층 ≈ 0.
- ② 지시문 → 이미지 (B, text KV 는 o 로 고정): text k·v 입력 4층 하나 0.82 (다른 한 층 ≤ 0.02), 0–4층 0.87 · 5–17층 0.11; 이미지 residual 을 c 로 @1–4 0.00 · @5 0.83 · @6–12 0.90–0.95 · @14 0.69 · @15 0.07; 받는 view 측면 0.57 · 손목 0.13 · 정면 0.10.
- ③ view 사이 (정면 입력만 c, 정면 KV 는 o): B 0.28 · C 0.23, 6–12층에 퍼져 넘어가고 (0–5층 0.03, 13–17층 0.03) 측면만 열면 0.18. 측면 · 손목 입력은 다른 view 로 ≤ 0.05.
- 과제 묶음: painting 은 B text KV 0.70 · 이미지 0.30 (다른 과제 text ≤ 0.03; add_condiment 0.24, toy 0.14).
**판단**: keep — 논문 예측과 같음: A (위치 맞바꿈 + 지시문 바꿈) 는 VLM 을 전부 바꿔도 0 → 동작 담당이 받는 것은 "목표 위치", C ≈ 1 → 물체를 따라감 (painting · toy · flower 제외). 정보 경로는 지시문 (B) · 위치 (C) 가 같음: 지시문은 4층에서 이미지 token (주로 측면) 으로 넘어가 5–14층 residual 에 실리고, 동작 담당은 이미지 KV 12–15층 (14층 중심) 으로 읽음. 정면 view 정보는 6–12층에서 측면으로 모임. 위치를 따라가는 painting 은 text KV 를 직접 읽음 (shortcut 은 다른 경로). 한계: open-loop 첫 chunk 만, 과제당 5 장면, VGI-104 렌더는 VGI-102 와 조금 다름 (정책 출력 차 noise 의 0.12배).

## T093 circuit tracing 31단계: 남은 축 PoC (head · denoising step · 과제 중간부터 · 대상 vs 목적지) — 목적지 정보는 잡은 뒤 이미지 KV 로 읽히고 지시문 token 에 더 오래 남음, 지시문 정보는 denoising 마지막 step 들에서 쓰임 (VGI-104 GPU 6, 2026-12-21–)
- 사람 지시 "4가지 항목에 대한 실험 (너무 많은 pair 말고 적당한 양) 설계" · "6번 gpu … VLABench 실험이랑 동시에". 공식 pi05_libero, 쌍 · 변형 = phase30. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase32/. phase26_screen.py `--steps-mode` · `--pair-ids`.
- compose 손목 KV 층 창 (Goal compose follow 3쌍 × 10 episode, 12 job): L8-15 0.12 · L12-14 0.00 · L14 0.00 (Goal train 65쌍 L8-15 0.60 · L12-14 0.20). compose 쌍은 손목 8–15층 창만으론 B 로 거의 안 감; 3쌍뿐이라 경향만.
- 항목 4(a) T091 자료 재분석 (영역 KV, 목적지 / 대상(Goal) / 대상(Object)): 이미지 0.92 / 1.06 / 0.86, 손목 0.81 / 0.89 / 0.44, agentview 0.0, text ≈ 0.
- 항목 2 open-loop denoising step screen (Goal 20쌍, 162 조건 / frame): KV 전부를 한 step 만 B 로 step 0–9 = 0.01 … 0.10 · 0.18 · 0.42 (7 · 8 · 9), 0..k 누적 k = 7 · 8 = 0.30 · 0.57, k..9 = 7–9 0.80 · 8–9 0.66; 이미지 KV step 9 하나 0.25 · 0–8 0.34, 손목 0.20 · 0.26.
- 항목 3 · 4 closed-loop (잡기 전 pre / 잡은 뒤 post 만 patch, 20쌍 × 10 episode): 목적지만 다른 8쌍 post:kv_img_L8-15 0.75 · post:손목 0.62 · post:agentview 0.01, pre:kv_img 0.11 (5쌍); 대상이 다른 Goal 쌍 pre:kv_img 1.0 · post 0; Object 10쌍 post 0 (목적지 같음). 대상 단어 residual (s층부터 B, 같은 길이 6쌍): 목적지 s = 3 · 5 · 7 → 1.00 · 0.90 · 0.65, 대상 (Object) 0.95 · 0.07 · 0.00. ga2b9 · ga9b2 는 목적지 쌍인데 post 0 (확인 필요).
**판단**: 진행 중 — 목적지 정보는 잡은 뒤 (나르는 동안) 이미지 KV 8–15층 (주로 손목) 으로 읽히고 잡기 전 patch 로는 거의 안 바뀜; 대상 정보는 잡기 전에 정해짐. 목적지 단어는 대상 단어보다 2층 이상 늦게까지 지시문 token 에 남음 (5–7층 이후 이미지로). 지시문 정보는 denoising 마지막 2–3 step 에서 쓰임 (T094: pi05_base 는 반대로 앞 step). 남은 것: 항목 1 head 단위 patching, 항목 2 closed-loop 선택 step, CALVIN 재현.

## T094 circuit tracing 32단계: 정보 흐름은 사전학습 (pi05_base) 에 이미 있음 — 지시문 → 이미지 KV 경로는 같고, LIBERO 미세조정은 읽는 층 (12–14 → 14) 과 denoising step (앞 0–4 → 뒤 5–9) 을 옮김 (VGI-104 GPU 7, 2026-12-21)
- 질문 (masking 세션에서 넘어옴, 사람 지시 "1단계 진행해줘"): 공식 pi05_libero 의 흐름이 사전학습의 성질인지 미세조정에서 생기는지 — KV-masking 을 pi05_base 부터 해야 하나.
- 코드 libero_ckpt/openpi_libero.py `openpi:pi05_base` (lerobot/pi05_base 가중치 + 공식 LIBERO 입출력), common.model_tag pi05baseoff. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase33/ (README.md). 17:34 – 23:58.
- T091 screen 과 같은 조건 · 같은 frame (Object 50 · Goal 20 · 층 창 70쌍), base / 공식: 이미지 KV Object 0.73 / 0.70 · Goal 0.79 / 0.71, 손목 0.56–0.61 / 0.55–0.56, text 0.22–0.26 / 0.17–0.22, 지시문 residual s = 3 · 5 · 7 Object 0.69 · 0.44 · 0.18 / 0.68 · 0.40 · 0.18. 층: 0–13층 0.25–0.33 / 0.08, 12층 하나 0.13–0.14 / 0.01, 14층 하나 0.27–0.28 / 0.40–0.44. denoising step 0–4 만 0.80–0.81 / 0.08, 5–9 만 0.20–0.21 / 0.90–0.91.
**판단**: keep — 지시문이 3–7층에서 이미지 token 으로 넘어가 이미지 (손목) KV 로 동작 담당에 읽히는 경로는 pi05_base 에 이미 있음 (사전학습의 성질). LIBERO 미세조정은 경로를 만들지 않고 (1) 읽는 층을 14층으로 좁히고 (2) 지시문을 쓰는 denoising step 을 뒤쪽으로 옮김. → pi05_base 부터 mask 를 걸어도 "경로가 생기기 전에 막는" 효과는 기대하기 어렵고, mask 는 미세조정이 움직이는 축 (층 대역 · denoising step) 에 맞춰야 함. 한계: open-loop 첫 chunk, pi05_base 출력은 LIBERO action 공간이 아님 (E 만 비교), 쌍별 상관 0.14. next: VLABench 장면으로 같은 비교 (선택), masking 세션에 전달.

## T095 circuit tracing 33단계: denoising step 마다 KV cache 사용 — 공식 pi05_libero 는 뒤 step 들이 KV 를 다시 읽어 매번 덮어쓰고, pi05_base 는 앞 step 에서 읽고 step 3 쯤 굳음; 읽는 영역 (손목 이미지 value) · 층 (14 / 12–14) 은 step 구간과 무관 (VGI-104 GPU 6, 2026-12-22)
- 사람 지시 "denoising step별로 action expert가 KV Cache를 어떻게 사용하는지 분석하는 것 진행하자". 코드 circuit/phase34_steps.py. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase34/ (README.md). 12:55 – 17:32.
- T094 와 같은 30쌍 (Goal 20 + Object follow 10), phase30 frame, 영역 (img · 손목 · agentview · text) × 층 묶음 × step 묶음 + step 별 x̂0 commit · attention 질량 · dvc. 검사: 손으로 돌린 denoising = sampler (0.012 / 0.026), 전부 B = B (0.002 / 0.003).
- 공식 / base (Goal): 이미지 KV 0.71 / 0.79, step 0–4 만 0.06 / 0.61, 5–9 만 0.60 / 0.16, 0–6 만 0.13 / 0.74, 7–9 만 0.47 / 0.03, 9 만 0.17 / 0.00; 14층 step 5–9 0.34 / 0.05; v 만 0.50 / 0.54, k 만 0.12 / 0.19. commit (전부 B 경로의 x̂0) step 0 · 3 · 9: 공식 0.94 · 0.95 · 1.00, base 0.37 · 0.94 · 1.00. attention 질량은 step 에 따라 조금만 변함 (공식 손목 0.31 → 0.22).
**판단**: keep — 미세조정은 "어디서 읽나" (손목 이미지 KV value, 14층) 보다 "언제 읽나" 를 바꿈: base 는 앞 step 에서 정한 뒤 고정, 공식은 x̂0 가 첫 step 부터 B 인데도 뒤 step 이 매번 KV 를 다시 읽어 덮어씀 (뒤 3 step 으로 0.47–0.49). attention 이 쏠려서가 아니라 뒤 step 의 velocity 가 결정적. 한계: open-loop 첫 chunk. next: 다른 모델 (MolmoAct2 · GR00T N1.7 · OpenVLA-OFT · Fast-WAM) 에 같은 screen.

## T096 다른 모델로 확장 1: MolmoAct2-LIBERO — 이미지 KV 0, 지시문 단어 KV 0.03; 지시문 정보는 LLM 안에서 뒤쪽 텍스트 토큰 (setup · state · 질문) 으로 옮겨져 그 value 가 19–24층에서 읽힘 (open-loop, VGI-104 GPU 6 · 7 · 1, 2026-12-22–)
- 사람 지시 "activation patching을 이용한 VLA information flow 분석 실험을 다른 모델에 대해서도 확장하자 (MolmoAct2, GR00T, OpenVLA-OFT)" · "6, 7번 GPU 같이 사용해서 최대한 빠르게" · "1번 GPU도 사용하고". 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase35_molmoact2/ (README.md).
- 코드 other_models/{lerobot_eval_libero.py (lerobot-eval + 이 저장소 LIBERO 설정), molmoact2_screen.py, loaders.py · patch_lib.py (run_eval 용 `molmoact2:libero` · closed-loop 패치)}, common.load_policy · phase26_pairs.ckpt_args 에 연결. venv /data0/woosung/vla_models/venv_overlay (sc-layout overlay).
- 재현: 공식 allenai/MolmoAct2-LIBERO (fp32, norm_tag libero, num_steps_wait 50) Goal 98% · Object 100% (과제마다 5).
- screen (T095 30쌍, 398 frame, 194 조건; 손으로 돌린 flow = sampler ≤ 1e-5): 이미지 KV 0.00 (이미지가 텍스트 앞, causal), 지시문 단어 KV 0.03–0.04, 지시문 뒤 토큰 KV 0.94–0.95 (v 만 0.90, k 만 0.01–0.04; 질문 · assistant 머리말만 0.40–0.46), 층 18–26 0.82–0.85 · ≤ 27 0.94 · ≥ 28 0, 한 층 최대 0.12–0.15; step 5–9 만 0.95–0.96 · 0–4 만 0.03 · 9 만 0.61–0.66. attention 질량은 층 19–24 에서만 뒤쪽 텍스트 (0.57–0.83) 로 쏠림.
- closed-loop (30 follow 쌍 × 10 episode, 기준선 B 0.97; closed/patch/r1): all B 0.96 / 0.97, post (지시문 뒤 텍스트) 0.97 / 0.87, post step 5–9 만 0.98 / 0.83, post 18–26층만 0.90 / 0.55, tail 0.50 / 0.23, 지시문 단어 0.00 (A 0.96–0.97). → open-loop 결론이 closed-loop 에서도 그대로.
**판단**: keep (open-loop) — π0.5 와 같은 "지시문을 다른 토큰으로 옮긴 뒤 그 value 를 읽음" 구조, 다만 받는 자리가 이미지가 아니라 지시문 뒤 텍스트 (이미지가 앞이라 갈 수 없음), 읽는 층은 19–24 로 좁고, 지시문 단어 자리 자체는 거의 안 읽힘. denoising 은 뒤 step 결정 (공식 π0.5 와 같음). next: closed-loop 기준선 (closed/) → 영역 patch.

## T097 다른 모델로 확장 2: GR00T N1.7 LIBERO — backbone 에선 지시문이 지시문 토큰에만 (causal, 이미지 앞), 위치 없는 4층 vl self-attention 이 일부를 이미지 토큰으로 옮겨 DiT 가 두 길로 읽음 (텍스트 블록 0.52–0.67, 이미지 블록 0.18–0.31) (open-loop, VGI-104 GPU 1, 2026-12-22–)
- 사람 지시 "GROOT는 N1.7로 진행하자" 외 T096 과 같음. 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase36_groot/ (README.md). 코드 other_models/{groot_screen.py, groot_probe.py, loaders.py · patch_lib.py (`groot:libero`)}.
- 재현: 공식 nvidia/GR00T-N1.7-LIBERO (goal · object 가중치) Goal 98% · Object 98% (과제마다 5). 고친 것: backbone 프로세서는 gated Cosmos-Reason2-2B 대신 같은 구조의 Qwen3-VL-2B-Instruct 파일, processor_config 의 use_relative_action 은 libero_sim 이 ABSOLUTE 라 끔, 카메라 키 wrist_image.
- screen (30쌍, 398 frame, 81 조건; 손으로 돌린 denoising = sampler 0 차이): 16층 특징 지시문 단어 0.98–1.00 · 이미지 0 · 끝 토큰 0.01; vl 텍스트 블록 0.52–0.67 · 이미지 블록 0.18–0.31, 블록 24–31 0.31–0.38 · 한 블록 ≤ 0.12; step 3 (4 중 마지막) 만 0.80–0.87, 0–1 만 0.03–0.04.
- closed-loop (30 follow 쌍 × 10 episode, 기준선 B 0.96; closed/patch/r1): vl 전부 · 16층 지시문 단어 · step 3 만 모두 B 0.90–0.97 (A 0), step 0–1 만 B 0 · A 0.97, vl 텍스트 영역 B 0.55–0.60, vl 이미지 영역 B 0.00–0.04 (A 0.63–0.91). → open-loop 결론이 closed-loop 에서도 그대로.
**판단**: keep (open-loop) — 지시문 정보의 이동은 LLM 이 아니라 그 뒤 vl self-attention 에서 일어나고, DiT 는 지시문 단어를 직접 읽는 길이 주, 이미지 토큰으로 옮겨진 정보가 보조. denoising 은 마지막 step 결정. next: closed-loop 기준선 · 영역 patch.

## T105 circuit tracing 43단계 (논문용): π0.5 지시문 경로를 세 benchmark 공식 (· 공개) checkpoint에서 closed-loop activation patching으로 — 이미지 V L12–15가 싣고, 지시문은 L4–7 근처에서 이미지로, text K/V는 안 읽힘; 카메라 역할 · 이동 층은 benchmark · 쌍 종류마다 다름 (VGI-104 GPU 1 · 4 · 5, 2026-12-25–30)
- 사람 지시 "LIBERO는 pi0.5 공식 체크포인트로, 나머지 benchmark도 각 benchmark 공식 체크포인트로 … 논문에 넣을 수 있을 정도로 … 엄밀히, 모호하면 물어볼 것". 설계는 결과 보기 전 scripts/shortcut/circuit/phase43/PROTOCOL.md에 고정 (사람 결정 · 변경 기록 §7). 결과 /outputs/VLA-MI/circuit_tracing/phase43_paper/README.md (+ tables.md).
- checkpoint: LIBERO openpi pi05_libero (4 suite 96.40 / 보고 96.85), CALVIN RLinf-Pi05-CALVIN-ABC-D-SFT (제3자; 1000 연쇄 3.859 / 3.838), VLABench 공식 pi05-primitive-10task (track 1 0.391 / 0.406).
- 쌍: LIBERO 106 (Goal train 88 · compose 3 · Object 10 · Long 5), CALVIN 88 (fixture 48 · color 28 · direction 12), VLABench 48 (6과제, 24장면). 선별 init / trial 0–9, 본 실험 10–19, residual held-out 20–29, 조건당 10 episode. job: LIBERO 6,683 (Long rs 20 포함) + 화면 정보 195, CALVIN 5,920, VLABench 3,348 (물리 오류 313 ep 제외), held-out 152 · 384 · 224, 실패 0.
- 통계: 계층 bootstrap 10,000 (VLABench 장면 단위), base_B 대비 Wilcoxon + family별 Holm, 정규화 효과 CI. phase43_stats.py --unit scene · 오류 제외 · 벡터화 (ec70d6d7), phase43_tables.py.
- E1: 이미지 K/V만 B = LIBERO train 0.94 (정규화 0.96 [0.93, 0.99]) · Object 0.91 · CALVIN 0.96–0.99 · VLABench 균형 0.64 (= base_B); text K/V 0.00–0.02 (VLABench 0.09 = base_A); rot 0. 손목: LIBERO train 0.76 · CALVIN 0.94–0.99 (손목만 A 0.00–0.05, 3인칭 무관); VLABench는 과제별 (add_condiment 손목, book · fruit · poker 측면; 균형 3인칭 0.38 · 손목 0.19).
- E2: L12–15만 효과 (LIBERO train 0.72 · CALVIN 0.95–0.99 · VLABench 0.53), ≥8 거의 전부, 필요 L8–17 ≈ 0.
- E3: 이미지←text를 L4–7에서 A로 고정하면 0 (LIBERO 0.04, CALVIN color · fixture 0.00 · 0.05, VLABench 0.08); CALVIN direction만 L8–11 (0.00, openT L8–11 0.97). residual: s ≤ 4 = s0 (세 benchmark ℓs 4), s5부터 떨어짐; held-out ℓe LIBERO 9 (s4_e9 0.90 × s0) · VLABench 5 (s4_e5 1.03 ×) · CALVIN 9 (s4_e9 0.99 ×; 쌍 종류별 구조도 held-out에서 같음). CALVIN 쌍 종류별 fixture L6–7 · color L4–9 · direction L9. 손목 경로 (손목만 B 기준): LIBERO 손목←text 고정 0.01, 손목←3인칭 0.29, 3인칭←text 0.32; CALVIN direction 직접만, fixture 3인칭 경유 주.
- E4: K만 0.00–0.10, V만 0.59–0.98; LIBERO Object 잡기 전만 0.85 · train 0.46 / 잡은 뒤 0.10; step 하나 0 (모두); step 5–9만 LIBERO 0.86 · CALVIN 0.00–0.19 (4–9 0.66–0.81) · VLABench 0.10.
- 화면 정보 (3인칭에서 두 물체 위치 맞바꿈): CALVIN open-loop 손목 K/V 0.73 · 3인칭 0.20 · 손목←3인칭 고정 0.01; VLABench 3인칭 0.65 (측면 0.48) · 손목 0.24 · 고정 0.02; LIBERO closed-loop는 맞바꾼 agentview를 다 줘도 맞바꾼 물체를 잡는 비율 0/390 (경로 판정 불가, T106과 같은 방향).
- Long rs (2026-12-31 추가; C = 장면의 LIBERO-90 지시문, 사람 결정): 자연 2쌍 rs img 0.55 · 손목 0.75 · 3인칭 0.95 · text 0.95, +90 3쌍 0.33 · 0.43 · 0.80 · 0.90 — text · 3인칭은 다른 집합처럼 불필요, 손목 C는 손목 A (0.15 · 0.07) 보다 +0.60 [0.30, 0.85] · +0.37 [0.07, 0.70] (Object와 같은 쪽, 탐색). C가 A · B 목표의 물체 하나를 가리키는 경우가 있어 다른 집합과 직접 비교하지 않음. 통계 다시 돌림 (bootstrap 난수열 공유로 다른 칸 CI 경계 ±0.01 이내, Object kv_img 정규화 하한 0.80 → 0.81).
- 빠진 것: VLABench chemistry n090 장면 rs (후보 2개). VLABench chemistry base_A 0.40.

**판단**: keep (논문용) — 세 benchmark 모두 "지시문 → (VLM 4–9층) 이미지 토큰 → 이미지 V 12–15층 → action expert", text K/V 직접 경로 없음. 어느 카메라가 싣는지 (LIBERO · CALVIN 손목, VLABench 과제별 측면 / 손목), 지시문이 옮겨 가는 층 (VLABench 4–5, LIBERO · CALVIN 4–9, CALVIN direction 9 · fixture 6–7), 손목이 받는 경로 (직접 / 3인칭 경유), 읽히는 denoising step은 benchmark · 쌍 종류에 따라 다름. 화면 위치 정보는 CALVIN에선 손목 토큰이 3인칭에서 받아 전달, VLABench는 3인칭 직접, LIBERO는 행동에 안 씀. next: 논문 그림 · head 단위 (T109) · 다른 model (T110).

## T112 circuit tracing 50단계 stage 0 · 1 · 1b (VLA-paper 요청): action expert 가 agentview (cam1) 를 읽는 층 · head 로 help task 와 hurt task 를 가를 수 없음 (closed-loop 1,200 ep 에서도: L12–14 가 help 이득 0.74 · hurt 손실 0.84 를 함께; head 단위로도 두 group 이 같은 head — L12 는 h3 하나, L14 는 h0 · h1 · h3 · h5) — cam1 효과는 L14 (잡기 전) · L12 (잡은 뒤) · L0 에 있고 두 group 에 같게 작용, 비대칭은 L12–13 하나 (pooled r help 0.35 / hurt 0.18); L12 · L14 는 지금 frame 의 cam1 내용으로 작용 (첫 frame 고정 시 사라짐, attention 질량 맞춰도 유지) (공식 pi05_libero, LIBERO(-PRO) PSG, offline + closed-loop, VGI-104 GPU 1, 2027-01-02)
- VLA-paper 세션 요청 → 이 세션 사용자 "진행하자" (stage 0: frame 수집 + offline scoring, GPU 1; stage 1 rollout 은 포함 안 함). 설계는 결과 보기 전 scripts/shortcut/circuit/phase50/PROTOCOL.md. 코드 serve_dumpall.py (VLA-eval 서버의 obs dump 를 모든 호출로), frames_run.py, phase50_score.py, phase50_tables.py, phase50_boot.py, phase50_fig.py.
- frame: VLA-eval PSG runner (psg_block / psg_block_cf, seed 7, 호출당 5 action) 로 ko_wall · ko_img 를 start 0–4 에서 돌림. task: help CF-S t12 · L-L t9 · L-L t8 · PP-G t9 · PT-G t2 · PT-G t7 · PP-G t8, hurt PP-O t0 · PP-O t7 · CF-O t8 · CF-O t6 · PP-O t8 (VLA-paper 선택). 120 ep, 5,362 frame (help 3,411 · hurt 1,951; 잡기 전 3,413 · 뒤 1,949). 재현: 120 단위 모두 정식 run 과 성공 같음 (ko_wall 34/60, ko_img 33/60).
- offline 조건 (expert 는 손목을 전층에서 읽고 text 는 안 읽음): cam1 을 층 i 에서만 (add_L0–17), 2층 창 하나만 빼고 (minus_W, 9개), 기준 ko_wall · ko_img · kow_vg_g075. 점수 r = ⟨a − a_ko_wall, a_ko_img − a_ko_wall⟩ / ‖·‖² (chunk 7 차원 × 50 행, 같은 noise). keep-only 29 조건은 prefix pass 하나를 공유하는 빠른 경로 (VLA-eval guide_hooks 대비 max |Δa| 중앙값 0.0016, fast ko_img r 0.9999).
- median r (help 잡기 전 / 뒤, hurt 잡기 전 / 뒤): add_L14 0.31 / 0.20, 0.33 / 0.17; add_L12 0.07 / 0.26, 0.02 / 0.24; add_L0 0.15 / 0.08, 0.16 / 0.11; 나머지 단일 층 ≤ 0.05 (대부분 ≤ 0.02). 빼기: minus_W14-15 0.69 / 0.83, 0.68 / 0.91; minus_W12-13 0.92 / 0.75, 0.97 / 0.82; minus_W0-1 0.82 / 0.91, 0.80 / 0.87; 나머지 창 ≥ 0.91. 모든 조건에서 help − hurt median 차이 ≤ 0.08.
- episode bootstrap (보조, 표 본 뒤 추가; help 70 · hurt 50 ep): L12–13 만 차이가 episode 간 퍼짐보다 큼 — add_L12 pooled 0.35 / 0.18, 차이 0.17 [0.05, 0.30]; minus_W12-13 pooled 0.60 / 0.85, 차이 −0.25 [−0.36, −0.14]. L14 · L0 는 대칭.
- attention 질량 (ko_img, 행동 행): cam1 L0 0.41 · L4 0.32–0.40 · L12 0.09–0.17 · L14 0.07–0.09 — 효과가 큰 L12 · L14 는 질량이 작고, 질량이 큰 L4 는 효과가 거의 없음. help · hurt 의 질량 분포는 같음.
- (4) 대조 (첫 절반 결과로 고른 층, stride 2, 2,701 frame, q = 0 제외 2,581): 첫 frame 의 cam1 K/V 로 고정 (frz) 하면 ko_img 잡기 전 0.43 / 0.35 · 뒤 0.09 / 0.15, L14 · L12 는 0.00–0.08 로 거의 사라짐; 질량 맞춤 (mB, guide_hooks mass_swap B) 은 ko_img 0.76–0.84, L14 · L12 는 거의 그대로. L0 는 median 에서 frz ≈ live (0.07–0.14), mB 0.01–0.05 (첫 frame 배치 + 질량 효과), pooled 에서는 반대. frz · mB 모두 help / hurt 를 가르지 않음 (frz_ko_img 차이 잡기 전 0.08 [−0.05, 0.19] · 뒤 −0.06 [−0.14, 0.02]); mB_add_L12 pooled 차이 0.19 [0.06, 0.31] 로 L12 비대칭은 질량 맞춰도 남음.
- 진행 기록: 첫 full run 이 harness background 30분 제한에 걸려 버려짐 → 재개 가능한 part 로 바꿈; 두 part 동시 실행 시 GPU 1 여유 17 GB · (4) 첫 실행 시 37.7 GB 로 40 GB 규칙 아래 → 하나씩 / kchunk 5 로 다시 (PROTOCOL log).
- 결과: /outputs/VLA-MI/circuit_tracing/phase50_cam1win/README.md (+ score/tables.md, boot_gap.csv, fig_layers.png, score_extra/, stage1/, score_heads/).

- stage 1 closed-loop (VLA-paper 가 전달한 그쪽 사용자 지시 "일단 rollout 1번 gpu에서 돌리자고 해" → 이 세션 사용자 승인 "start 0–24, 4조건"; PROTOCOL stage 1 절, stage1_run.py · stage1_summary.py · stage1_boot.py): 같은 12 task · PSG runner, keep_only (손목 전층, cam1 은 조건 층만, text 없음), start 0–24 × 4조건 = 1,200 ep (GPU 1 runner 2개, 조건당 54–90 분), 정식 ko_wall / ko_img 와 같은 episode 로 McNemar. 기준 (300 ep): help 82 → 120 (+51/−13, p 1.9e-6), hurt 74 → 43 (+2/−33, p 3.7e-8).
- 위치 (cond − ko_wall) / (ko_img − ko_wall), help / hurt (episode bootstrap 보조): ① L12–13 만 0.37 / 0.42, ② L12–13 뺀 전층 0.55 / 0.71, ③ L14 만 0.32 / 0.52, ④ L12–14 0.74 / 0.84; help − hurt −0.05 ~ −0.20, 모든 구간이 0 포함 (task 당 25 start 라 폭 ±0.4). McNemar: ④ help vs ko_wall +44/−16 (p 0.0004), hurt vs ko_wall +1/−27 (p 2.2e-7). reach 위치: ③ help 1.10 · hurt 0.85, ① 0.20 · 0.42 (hurt 의 reach 손실 = 먼저 다른 물체로 감 = 위치 shortcut 은 L14 와 함께 옴). CF-S t12 의 help 이득은 전부 L14 (③ 15 = ko_img, ① 5 = ko_wall).

- stage 1b offline head 분석 (사용자 "SVD는 빼고 head만", "query 1개 건너" = stride 2, 2,701 frame; PROTOCOL stage 1b 절, phase50_score.py `--heads`, phase50_heads.py): 층 0 · 12 · 13 · 14 의 query head 8개 (KV head 1개) 마다 그 head 만 cam1 을 읽게 (충분성 몫 = pooled r / add_L) · 그 head 만 못 읽게 (필요성 몫 = 떨어진 양 / 층 전체를 막았을 때 떨어진 양), 74 조건, 4,048 s. 점검 (매 batch guide_hooks head_mask 와 비교): max |Δa| 중앙값 0.0016, 2,701 중 14 frame > 0.01 (sample 이 갈리는 frame), r 상관 0.999.
- 몫 (충분성 / 필요성, pooled): L12 = h3 0.95 / 0.86 (help 0.94 [0.86, 0.98] · hurt 0.96 [0.91, 1.04], 차이 −0.02 [−0.13, 0.05]; 잡기 전 · 뒤 모두 h3). L14 = h0 0.37 / 0.42 · h1 0.31 / 0.26 · h3 0.24 / 0.30 · h5 0.17 / 0.17 (h0 · h1 = T109 의 지시문 읽는 head), help · hurt 차이 구간 모두 0 포함; 한 head 몫 합 help 1.00 · hurt 1.33 (hurt 에서 겹침). L0 는 h7 0.61 / 0.68 · h0 0.46 / 0.31 등 여러 head 에 퍼짐 (hurt 에서 더). L13 은 층 효과 0.02 로 읽지 않음. hurt 에만 있는 것은 L12 h1 (몫 0.15 [0.06, 0.29], r 로 ≈ 0.02) 하나. bootstrap 은 표 본 뒤 추가한 보조 (heads_boot.csv).

**판단**: keep (VLA-paper 전달) — 층 창만으로는 "help 유지, hurt 제거" 가 안 됨 (offline · closed-loop 모두). offline 에서 L12 가 help 를 hurt 의 약 2배 움직였지만 성공률에서는 안 보임 (① 0.37 / 0.42); 모든 창에서 hurt 위치 ≥ help 위치. L12–14 세 층이 help 이득 0.74 · hurt 손실 0.84 를 함께 나름. shortcut 이 expert 의 cam1 읽기에서 따로 떨어진 정적 (첫 frame) 신호로 보이지 않음 — 같은 층 · 같은 내용 경로. head 단위 (stage 1b) 로도 같음: 두 group 이 같은 head 를 쓰고, stage 0 의 L12 기울기는 다른 head 가 아니라 h3 가 help frame 을 더 움직이는 것 (h3 혼자 pooled 0.33 / 0.14) — L12–13 창이 closed-loop 성공에서 기울기를 못 보였으므로 L12 h3 만 끄는 것도 가를 근거 없음. next: VLA-paper 판단 대기.

## T111b circuit tracing 49단계 (VLA-paper 요청): "decoupled" prefix pass (VLM 안에서 이미지 ↔ 지시문 단어 양방향 차단, `<bos>` · `\n` sink 는 열림) 는 이미지 행에 지시문을 거의 안 담음 — open-loop 누출 Goal train 0.041 (kv_img 효과의 4.9 %), Object 0.006; 경로는 지시문 → `\n` → 이미지 (공식 pi05_libero, offline, VGI-104 GPU 1, 2027-01-02)
- VLA-paper 세션 요청 (spec v3 C1/C2 가 V^dec 를 지시문 없는 기준선으로 씀; sink 를 거쳐 지시문이 이미지 행으로 샐 수 있는지). 설계는 scripts/shortcut/circuit/phase49/PROTOCOL.md, 코드 phase49_dec.py + patch_hooks `src_block` (source pass 의 VLM 전층 mask 편집).
- 쌍: T110 Goal train 30 + T105 Object follow 10. frame: A 자기 rollout 선별 init 0–4, 잡기 전 호출 2개 (400 frame). 한 batch 에 A · B × normal · dec · V⁻ (kow_vg 의 한 방향 차단 img → instr).
- 점검: 막은 칸 attention 질량 0, 안 막은 행 = 같은 batch 의 plain eager pass (상대 차이 0.0), TC = instr (모든 prompt).
- open-loop (A cache 의 이미지 행을 바꿔 넣고 T109 점수, 첫 10 step): kv_img 0.844 · 0.753 (Goal · Object), B 의 dec 0.387 · 0.264, A 자신의 dec 0.346 · 0.258 → 누출 0.041 [0.032, 0.051] (kv_img 의 4.9 % [3.8, 6.0]) · 0.006 [−0.003, 0.014]; V⁻ 누출 0.064 (7.6 %) · 0.012 (1.6 %). A 자신의 dec 이미지 K/V 만으로 행동이 B 쪽으로 35 % · 26 % 움직임 (지시문이 이미지 K/V 로 가므로; dec 의 B 성공률만으로는 누출을 못 읽어 self_dec 대조를 넣음).
- 이미지 행 K/V 에 남은 A−B 차이 (정상 대비, 전층): dec 0.22 · 0.11, V⁻ 0.25 · 0.11.
- sink: `<bos>` 는 이미지 행 attention 0.17–0.77 을 받지만 value 가 이미지의 0.03–0.22 배, 지시문 읽기 0.004–0.07; `\n` 은 지시문을 0.04–0.27 읽고 value 0.5–1.0 배, 이미지 행이 읽는 비중 0.002–0.10.
- 결과: /outputs/VLA-MI/circuit_tracing/phase49_dec/README.md. closed-loop (kv_img_dec · self_dec · V⁻ 쌍, 40쌍 × 10 ep) 은 auto mode 가 막아 사용자 결정 대기, VLA-paper 는 급하지 않다고 함.

**판단**: keep (VLA-paper 전달) — dec pass 는 이미지 행에서 거의 지시문 없음 (Goal 에서 행동 효과의 ~5 %, Object ~1 % 만 샘), 새는 길은 `\n`. 다만 V^dec 는 "A 의 행동" 기준선은 아님 (A 자신의 dec 만으로 35 % 이동).

## T111 RoboLab baseline: pi05_droid_jointpos 57 task × 5 episode — 성공 67/285 (23.5 %), ≥3/5 task 12개, 같은 scene 두 task 모두 ≥3/5 인 instruction-pair 후보 8쌍 (NVIDIA RoboLab · Isaac Sim, openpi JAX 서버, VGI-104 GPU 7 · 1, 2026-12-23 · 2027-01-02)
- 사람 지시: "RoboLab smoke 및 실험 7번 gpu에서 돌리자" (12-23, "RoboLab 실험 너무 느리다 일단 중지" 로 42 task 에서 멈춤) → "우리 예전에 RoboLab에서 해보던 것도 있지 않았나?" · "엉 1번 gpu에서 돌려보자" (01-02, 남은 15 task). 목적: DROID checkpoint 에서 instruction-pair activation patching 을 할 같은 scene 두 task 고르기.
- 설정: RoboLab benchmark 57 task, default instruction, task 당 5 episode (env 5개 병렬, 한 번), openpi `pi05_droid_jointpos` JAX 서버 (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.35`), wrapper `/data0/woosung/envs/robolab/run_pi05_eval.sh` (flock, nvhide shim). 성공 = task 의 success termination (RoboLab `score` 부분 점수는 도중 달성도 반영되는 것으로 보여 참고만: GrabAFruit 0/5 인데 score 1.00).
- 실행: baseline57 GPU 7, 12-23 12:52 – 23:50 중단 (같은 GPU 에 다른 작업이 올라온 뒤 ~1.1 it/s), 42 task · 210 ep; baseline57_rest GPU 1, 01-02 09:46 – 13:27 (sim rc 0), 15 task · 75 ep, 1.35–2.6 it/s, 합 3.6 h. 직전 실패 2건: `--out` 상대 경로 (server log 경로 깨짐), zsh `$TASKS` word split (15개 이름이 한 문자열 → sim FileNotFoundError 인데 wrapper 는 rc 0 · ALLDONE 출력; 로그 `runs/baseline57_rest_failed_wordsplit/`) → 끝남 판정은 jsonl 줄 수 (task × 5) 로.
- SR (scene 별 성공 ep): rubiks_cube_banana_bowl 14/35 · toys_cleanup 13/30 · fruits_in_basket 11/25 · shelf_with_cleaning_products 8/25 · fruits_out_of_basket 7/20 · clutter_fruit_bottle_bluebin 6/25 · mugs4_measuringcup_drill_bowl 3/20 · workdesk_bin 2/35 · bin_condiments 2/20 · breakfast_table 1/25 · tools_container 0/25.
- ≥3/5 task 12개: RubiksCubeOrBanana 5 · RubiksCubeAndBanana 4 · RubiksCubeBehindBowl 3; RubiksCubesInBin 5 · CubesAndBlocksInBin 4 · StackYellowOnRed 4; OneBottleInSquarePail 4; BigPumpkinInBin 5; FruitsOnionToPlate 5 · FruitsOnion 3; FruitsOrangesOnPlate 3 · FruitsOnPlate3 3 (남은 15 task 중에서는 이 둘만).
- 같은 scene 두 task 모두 ≥3/5: rubiks_cube_banana_bowl 3쌍 (And / Behind / Or), toys_cleanup 3쌍 (CubesAndBlocks / RubiksCubes / StackYellowOnRed), fruits_in_basket FruitsOnion / FruitsOnionToPlate, fruits_out_of_basket FruitsOrangesOnPlate / FruitsOnPlate3 (새로).
- 결과: /data0/woosung/envs/robolab/runs/README.md (+ baseline57_sr.md, 재생성 `runs/make_baseline57_sr.py`), episode 기록 RoboLab/output/baseline57{,_rest}/episode_results.jsonl.

**판단**: keep (준비) — instruction-pair 후보는 FruitsOnion (wood bowl) / FruitsOnionToPlate (plate) 가 가장 깔끔 (같은 물체, 목적지 단어만 다름), 물체 · 동작이 다른 쌍은 toys_cleanup RubiksCubesInBin / StackYellowOnRed. 새 쌍 FruitsOrangesOnPlate / FruitsOnPlate3 는 FruitsOnPlate3 가 orange 로도 성공해 두 instruction 의 action 이 겹칠 수 있음 (대비 약함). next: DROID checkpoint 에 activation patching 붙이기 (PyTorch 변환 + 별도 venv 복사, 사람 결정 대기).

## T110 circuit tracing 48단계 (논문용): GR00T N1.7 · MolmoAct2에 T105 프로토콜 — MolmoAct2는 π0.5와 같은 모양 (지시문 단어 → 중간 층에서 지시문 뒤 text로 → L18–26 V로 읽음), GR00T N1.7은 DiT가 지시문 단어 vl token을 직접 읽음 (보조 경로 없음, 손목이 일부 필요) (LIBERO, VGI-104 GPU 1 · 4 · 5 · 6 · 7, 2026-12-31 – 2027-01-02)
- VLA-paper 세션이 전달한 사용자 요청 ("GROOT N1.7, MolmoAct2에 대해서 논문에 넣을 정도로 동일하게 분석 프로토콜로") → 이 세션 사용자 "1,4,5,6,7번 gpu 사용해서 빠르게 GROOT N1.7, MolmoAct2 분석". 설계는 결과 보기 전 scripts/shortcut/circuit/phase48/PROTOCOL.md에 고정, 구조 차이 항목은 사람 결정 (MolmoAct2 이미지 N/A · text 영역 분할, E3 이동 단계, GR00T 층 창 · K vs V N/A, GR00T residual T105 방식). 코드 phase48_models.py · phase48_paper.py · phase48_tables.py · other_models/patch_p48.py.
- 재현 (suite × 500): MolmoAct2 Spatial 0.974 · Object 0.990 · Goal 0.980 · Long 0.932 (보고 0.978 · 1.000 · 0.978 · 0.932), GR00T 0.958 · 0.976 · 0.980 · 0.890 (보고 195 · 197 · 195 · 189 / 200; Long · Spatial 낮음, eval 설정 차이 가능성 미확인).
- 쌍 (model마다 선별): MolmoAct2 53 (Goal train 30 · compose 5 · Object 13 · Long 5), GR00T 42 (30 · 0 · 10 · 2, 모두 MolmoAct2 안). Goal train은 두 model 같은 30쌍, 모두 π0.5 follow. 선별 ∩ π0.5 follow 106: 46 · 42. 실행 본 실험 GR00T 1,592 · MolmoAct2 3,071 job + held-out 24 · 84, 실패 0.
- MolmoAct2 (Goal train, base_B 0.98): kv_post 0.96 · kv_instr 0.01 · nec_post 0.00 · nec_instr 0.96; post 안에서 tail 0.48 (빼면 0.13) · setup 0.07 (빼면 0.76) · state 0; 층 kv_post_L18-26 0.90 · nec_post_L18-26 0.00, L0-17 · L27-35 0; v_post 0.96 · k_post 0.00; 이동 frzT_post L9-17 0.26 · L18-26 0.73 (kv_post 대비 −0.70 · −0.22), openT L9-17 0.48; residual ℓs 15 (0.809배, 경계) · held-out ℓe 26 (e ≥ 26 잡음 범위); step k–9 (k ≤ 7) 0.92–0.97, s8–9 0.81, s9만 0.25, 하나만 0; 잡기 전 0.60 / 뒤 0.04.
- GR00T N1.7 (Goal train, base_B 0.96): vl_text 0.64 · vl_instr 0.60 · vl_img 0.06 · vl_wrist 0.03 · vl_front 0; nec_instr 0.06 · nec_wrist 0.76 · nec_front 0.95; feat_instr 0.95; rs_img 0.69 · rs_text 0.05; residual (지시문 단어 vl token A 고정) s0부터 0.013 → 보조 경로 없음 (규칙상 ℓs 16, e-scan 없음); E3 · 손목 경로 (frzT / openT_img, frz_WA · WT · AT) 0.00–0.04 (읽기 집합 효과부터 작아 가릴 수 없음); step s3 하나만 0.94, s0–s2 하나만 ≤ 0.01; 잡기 전 0.67 / 뒤 0.06.
- 결과: /outputs/VLA-MI/circuit_tracing/phase48_models/README.md (+ tables.md).

**판단**: keep (논문용) — 지시문 경로는 구조를 따라감: π0.5 (양방향 prefix) 는 이미지 token, MolmoAct2 (causal, 이미지가 앞) 는 지시문 뒤 text token이 받고 둘 다 뒤쪽 층 V로 읽힘 (지시문 단어 자체의 K/V는 안 씀); GR00T N1.7 (DiT가 vl token 직접) 은 지시문 단어를 직접 읽고 손목 vl token이 일부 보탬. 세 model 공통: V로 읽고, 뒤쪽 denoising step · 잡기 전 구간에서 씀 (GR00T는 마지막 step 하나로 충분). next: VLA-paper에 전달 (논문 그림 · 표).

## T109 circuit tracing 47단계: π0.5 지시문 경로의 head 단위 activation patching — action expert 층 14의 query head 1 · 0은 closed-loop에서 필수 병목 (필요성 몫 0.96)이지만 혼자서는 행동을 바꾸지 못함 (충분성 비율 0.47 < 0.8, 사전 판정 "약함"); VLM 안 text → 이미지 이동은 L3–9 여러 head에 분산 (openpi pi05_libero, VGI-104 GPU 6, 2026-12-31 – 2027-01-01)
- 사람 지시 "그리고 우리 attention head별로는 activation patching 분석 안했지?" → "6번 gpu에서 open loop 훑기". 설계는 결과 보기 전 scripts/shortcut/circuit/phase47/PROTOCOL.md에 고정. 코드 phase47_heads.py (libero, libero-summary). 결과 /outputs/VLA-MI/circuit_tracing/phase47_heads/libero/summary/.
- 쌍: T105 LIBERO follow 106 (Goal train 88 · compose 3 · Object 10 · Long 5). frame: A 자기 rollout의 선별 init 0–4, 잡기 전 호출 2개 (쌍마다 10). 행 668 (site V: 이미지 query ← text key를 head마다 A로 고정 nV / 그 head만 열기 sV; site E: expert head 하나만 kv_img sE / 그 head만 A nE; 층 · 창 기준, 점검). 점수 proj = ⟨a − a_A, a_B − a_A⟩ / ‖a_B − a_A‖² (실행 chunk 10 × 7), 쌍 점수는 frame을 ‖d‖²로 모음, 쌍 bootstrap 10,000.
- 점검: V:none · E:all = a_I, V:all · E:none = a_A (상대 중앙값 0.002–0.004, 최대 0.047); 모든 edge 고정 이미지 K/V = A (0).
- Goal train (kv_img 효과 0.822 [0.80, 0.84]): expert 층 14만 kv_img를 읽어도 0.486, 층 14만 A면 0.187. head: L14h1 0.155 [0.14, 0.17] · L14h0 0.147 [0.13, 0.16] · L16h3 0.057 · L14h3 0.032, 나머지 140 head ≤ 0.01; 그 head만 A로 돌리면 L14h1 −0.32 · L14h0 −0.24 · L16h3 −0.10. 이 4 head는 Object · compose · Long에서도 상위 4개 그대로.
- VLM 이미지 ← text: L4–7만 열면 0.375, L4–7만 고정하면 0.247 (T105 E3와 같은 창). 한 층만 열기 최대 0.066 (L7), head 하나만 열기 최대 0.027 (L6h4), head 하나 고정 최대 −0.06 (L6h4) · −0.05 (L9h3) · −0.04 (L8h7) · −0.03 (L3h5) — 이동은 head · 층 모두에 퍼져 있음.
- top-k 확인 (사람 결정: 기준 = 선택 head가 속한 층 전체, 순위 = Goal train, 못 닿으면 분산; 다른 frame = 선별 init 5–9, Long은 새 self run): site E top 2 (L14h1 · L14h0) = 층 14 전체의 0.84 [0.82, 0.85] (전체 kv_img의 0.49), top 4 (+ L16h3 · L14h3) = 층 {14, 16}의 0.97 (전체의 0.70) → k* = 2; Object 0.80 · compose 0.73 · Long 0.85. site V는 k = 1–8 모두 0.44–0.65 → 분산.
- closed-loop (사람 결정: 106쌍 × 7조건, held-out init 20–29, 742 job · 7,420 ep, 실패 0; phase47_closed.py, patch_hooks expert_heads): Goal train B 성공 base_A 0.00 · sE_top2 0.06 [0.03, 0.09] · sE_L14 0.12 [0.08, 0.17] · kv_img 0.94 · nE_L14 0.14 · nE_top2 0.17 [0.11, 0.24] · base_B 0.98. **사전 판정: 충분성 비율 sE_top2 / sE_L14 0.47 [0.29, 0.68] < 0.8 → closed-loop에서는 약함** (층 14 전체부터 kv_img의 0.13). 필요성 몫 (kv_img − nE_top2) / (kv_img − nE_L14) 0.96 [0.92, 0.99] (Object 0.91 · 전체 0.95; CI는 결과 본 뒤 추가한 보조 지표). head 두 개만 A로 돌리면 A 성공 0 → 0.50. patch log 530 job 점검 불일치 0 (sE_L14 ga8b2는 runner 재실행이 patch log를 덮어써 원래 stats로 복원). 결과 /outputs/VLA-MI/circuit_tracing/phase47_heads/closed/README.md.
**판단**: keep — 읽는 쪽 (expert 층 14의 query head 1 · 0, + L16h3 · L14h3)은 open-loop에서 좁고 집합 · frame 사이 일관, closed-loop에서는 빠지면 지시문 효과가 거의 다 사라지는 필수 병목이지만 그것만으로는 (층 14 전체로도) 행동이 B로 넘어가지 않음 — 여러 층이 함께 읽어야 함. 옮기는 쪽 (VLM L3–9)은 분산. next: 논문 그림 (VLA-paper).

## T108 circuit tracing 46단계: ko_wall 이 LIBERO-PRO Position Object 실패를 고치는 것은 대부분 손목 읽기 비중 재분배 (mass-match 가 이득의 0.78–1.00 회복), 손목 외 KV 는 전층에서도 실패 정보 없음 (공식 pi05_libero, VGI-104 GPU 6 · 7, 2026-12-28)
- VLA-eval 세션이 전달한 사람 요청 "확인실험 진행" (T107 후속): ko_wall (expert 가 손목만 읽음, 전층) 이 PP-O 성공 · reach 를 올리는 이유가 (i) T107 이 안 본 층 · 영역 때문인지 (ii) 읽기 가중치 재분배인지. 집합 · 장면 · seed 는 T107 과 같음 (S 135 실패, R 83 성공).
- (i) phase45 조건 추가 (Holm 은 T107 과 별도 family; 54 job · 789 ep): suff (S, base reach 6.7 %) agentview K+V L0–17 reach 8.9 / 5.9 % (상한 대비 0.06 / −0.02), agentview + text K+V L0–17 8.1 / 7.4 % (0.04 / 0.02), 모두 Holm n.s.; harm (R, base 74.7 %) agentview K+V L0–17 +2.4 pp [−14.7, +19.7], L0–7 −2.4, agentview + text L0–17 +4.8, 빈 학습 위치 close 0 %.
- (ii) phase46 (60 job · 872 ep): base · ko_wall · kow_vg_g075 · mm_wall (아무것도 안 지우고 손목 logit 에 head × 행마다 β = log(Z_rest / Z_suffix) 를 더해 손목 질량만 ko_wall 수준으로). 매 호출 × step × expert 층 attention 기록 (영역 질량, 손목 안 엔트로피, MuJoCo segmentation 기반 target / partner 토큰 몫). base 는 T107 과 S 135/135 · R 83/83 ep 같음.
- 행동: S 성공 3.7 → ko_wall 33.3 · kow_vg 41.5 · mm_wall 26.7 % (Holm p ≤ 9e−10), reach 6.7 → 34.8 · 44.4 · 30.4 %; R 74.7 → 92.8 · 94.0 · 92.8 %. mm_wall 회복 몫: S 성공 0.78 [0.54, 1.00] (mm − ko −6.7 pp, McNemar p 0.035, ko 만 12 vs mm 만 3), S reach 0.84, R 성공 1.00.
- attention (S 첫 호출, 같은 관측): 손목 질량 0.262 → ko_wall 0.611 (= renorm 0.596 + 0.015), 손목 안 엔트로피 −0.007, 손목 안 target 몫 +0.000 [−0.000, +0.001]; action 토큰 질량 ko_wall +0.137 · mm_wall −0.024. 첫 close 전 target 몫 +0.010 ~ +0.017 은 target 픽셀 몫 증가 (0.013 → 0.018–0.022) 와 함께.
- base 실패: 첫 호출에선 agentview · 손목 모두 target 을 더 봄 (0.020 / 0.022 vs partner 0.009), 첫 close 전엔 partner 쪽 (agentview late 0.029 vs 0.017, 손목 0.035 vs 0.014 — 손목 픽셀도 partner 2 배).
- 결과: /outputs/VLA-MI/circuit_tracing/phase46_kow_attn/README.md (+ tables.md), phase45_pro_twin/README.md "T108 추가 조건". 스크립트 circuit/phase46/phase46_kow_attn.py, circuit/attn_hooks.py (SC_ATTN), kvmask/{guide_hooks,ko_hooks}.py (VLA-eval 114d597e 복사, SC_GUIDE), run_eval.py token_coverage (SC_VIS tok), common.py · libero_ckpt/openpi_libero.py hook 연결, phase45 T108_SUFF / T108_HARM.

**판단**: keep — ko_wall 의 이득은 손목 외 정보를 지워서라기보다 (손목 외 KV 내용은 전층에서도 실패를 옮기지도 고치지도 않음) 손목 내용의 읽기 비중을 키워서 생김 (mass-match 가 S 이득의 0.78, R 이득 전부). 손목 안에서 보는 곳은 바뀌지 않음 (순수 재정규화). S 에서 남는 약 22 % 는 손목 외 prefix 를 아예 안 읽는 것 (또는 그 몫이 action 토큰으로 가는 것) 과 관련 — 이 실험으로는 둘을 못 가름. base 실패는 처음엔 target 을 보다가 궤적 위에서 partner 쪽으로 기움.

## T107 circuit tracing 45단계: LIBERO-PRO Position Object 실제 실패의 closed-loop twin patching — 고치는 정보와 옮기는 정보는 손목 KV 에 있음, agentview · text KV 는 대조와 같음 (공식 pi05_libero, VGI-104 GPU 6 · 7, 2026-12-28)
- VLA-eval 세션 brief 의 실험 (1) (`MI_BRIEF_ABG_twin.md`), 사람 결정: GPU 6·7, "seed 17로 재현된 실패만", donor (b) "추천대로" (PP-O 는 target ↔ partner 순수 swap 이라 brief 의 (b) 가 (a) 와 같아 partner 를 보이는 빈 곳으로 옮긴 twin 으로 바꿈).
- 선별: seed 17 base 를 PP-O 0–49 에 다시 돌려 VLA-eval seed 7 과 init 별 paired 비교: 성공 16.6 vs 18.0 % (−1.4 pp [−5.2, +1.4], McNemar 0.32), reach 20.0 vs 21.2 %, partner 첫 close 69.4 vs 68.4 %. S 135 (두 seed 모두 non-target 첫 close 실패, 과제당 ≤ 15), R 83 (partner 를 PARK 로 치운 장면의 성공). 평가 seed 27, 첫 close 전 query 만 patch.
- sufficiency (reach, base 6.7 %): 상한 ceil_a 43.0 · ceil_b 37.8 % (t2–t5 는 상한도 0), 손목 V L8–17 19.3 / 17.8 % (상한 대비 0.35, partner 집기 78.5 → 30.4 %, Holm p ≤ 0.003), 손목 K 0, 손목 K+V 전층 0.69 / 0.88, agentview V 0.04 / 0.00, text 0.06 / 0.07, 무작위 방향 0.06 / −0.05, 다른 과제 donor 0.25 / 0.29 (Holm n.s.), prefix 전체 0.88.
- harm (성공 74.7 %): 손목 V L8–17 −22.9 pp [−40.6, −5.4] (빈 학습 위치 close 0 → 28.9 %), agentview K+V L8–17 0.0, text K+V −2.4.
- 결과: /outputs/VLA-MI/circuit_tracing/phase45_pro_twin/README.md. 스크립트 circuit/phase45/phase45_pro_twin.py (+ run_eval.py SC_SCENE · SC_MOVE / SC_TWIN place · --init-list · first close · SC_VIS, patch_hooks ever_closed · log_cos).

**판단**: keep — OOD 실패를 고치는 정보와 옮기는 정보 모두 손목 토큰 KV 에 있고 (V L8–17 은 일부, 전층 K+V 는 대부분), agentview · text KV 는 무작위 대조와 구별 안 됨. brief 의 harm 가설 (agentview / text KV 가 실패 재현) 은 기각. 다만 실패의 절반가량은 방해물을 치워도 남음 (상한 reach 38–43 %, 치운 장면에서도 42–50 % 가 빈 학습 위치 쪽) — 손목 V L8–17 은 방해물 정보는 지우지만 학습 위치 쪽 경향은 남김.

## T106 circuit tracing 44단계: closed-loop 에서 agentview KV 만으로는 학습 위치로 가는 행동이 안 바뀜, 손목 KV 는 prefix 전체와 같음 (공식 pi05_libero, VGI-104 GPU 1, 2026-12-27–28)
- VLA-paper 세션 요청 "agentview KV 가 학습 배치의 절대 위치 prior 를 실어 나른다" 의 sufficiency. LIBERO-Object target 하나를 14 / 21 cm 옮김 (물리 이동 · 렌더 twin, settle 오차 ≤ 0.93 mm, twin bit-exact).
- open-loop (88 ep): OOD → ID proj agentview 0.208 [0.172, 0.251] (8층 이후), 손목 0.864, image 0.976, text 0.038; agentview 입력만 ID 0.412 (agentview KV 로 0.200, 손목 KV 로 0.198); C 대조 agentview 자기 축 0.224, ID 축 0.049; 반대 방향 agentview 0.079.
- closed-loop (21 cm, 17 이동 × init 10–14 × 6 조건, 510 ep): base 성공 0 %, 학습 위치 접근 69.4 %; 손목 KV (ID) · prefix 전체 100 % (+30.6 pp, p 3e−8); agentview KV (ID) 67.1 % (−2.4 pp [−12.9, +7.1]); agentview 입력만 ID 92.9 % (+23.5 pp [+7.1, +42.4]); C 장면 agentview KV 는 C 쪽으로 안 끎 (pull_c +0.01).
- 결과: /outputs/VLA-MI/circuit_tracing/phase44_posprior/README.md. 스크립트 circuit/phase44/phase44_posprior.py.

**판단**: keep — closed-loop 에서 가설 지지 안 됨. 위치 정보가 action 에 닿는 길은 손목 KV, agentview 입력은 손목 등 다른 토큰을 거쳐 영향. 학습 위치 쪽 편향은 base 에 이미 있음. 21 cm 는 base 성공 0 % 라 성공 회복은 못 봄.

## paper_eval A · B · G (VLA-eval brief, 2026-12-27–28)
- B 첫 상호작용 분류 (Reach 규칙 기준, fixture 는 bddl 에서) · G paired McNemar + Holm + task→init bootstrap: `paper_eval/abg_tables.py`, 결과 /outputs/VLA-MI/paper_eval/ (README.md), commit 7dee74c6.
- A 계산량 · 지연: `paper_eval/latency.py`, 완전히 빈 GPU7 (RTX PRO 6000 Blackwell Max-Q) 에서 batch 1 · 같은 PP-O 관측 · 100 query × 2 라운드, policy server 와 같은 hook 경로. 모델 ms (π0.5 대비): π0.5 156.6 · ko_wall 175.6 (×1.12) · Write-Back 192.9 (×1.23) · kow_vg_g075 200.6 (×1.28) · ContrastFlow 293.6 (×1.87) · CAG 315.8 (×2.02) · PSG 448.7 (×2.87); expert pass 10 · 10 · 10 · 10 · 19 · 20 · 30, VLM prefix 1 · 1 · 2 · 2 · 2 · 2 · 2; peak 8.87–8.92 GiB.

## T104 circuit tracing 42단계: 지시문은 텍스트에서 손목 토큰으로 바로 감 (4–7층 중심), agentview 경유는 손목 표현의 9–13% · action 몫 2–5% (open-loop, 공식 pi05_libero, VGI-104 GPU 6, 2026-12-25)

- 사람 질문: "text 정보가 바로 wrist로 전달되는지, 아니면 text→agentview→wrist로 … modality 사이 attention을 끊어보면서". Goal goal20 20 쌍 · Object follow 10 · shortcut 11 쌍, 잡기 전 호출 쌍마다 10 frame, 지시문 a / b 같은 이미지.
- VLM attention 을 같은 계산의 eager 구현으로 바꿔 edge X←Y (A = agentview · W = 손목 · T = 텍스트 전부) 를 층 창별로 편집: frz (X 가 읽는 Y 의 key/value 를 지시문 a 행 것으로 — 지시문 몫만 막고 시각 정보 · attention 분포 유지), cut (edge 제거, 사람 제안). 지표: Δ = b − a 방향 proj (손목 cache value 8–15층 등), expert 가 손목 KV 만 읽을 때의 action proj. 검사: 바꾼 attention = 모델 eager (차이 0), frz W←T + W←A 의 손목 v 0.000.
- frz: 직접만 (W←A 고정) 손목 v 8–15층 0.85 · 0.85 · 0.90 (Goal · Object follow · shortcut), agentview 경유만 (W←T 고정) 0.13 · 0.12 · 0.09, 합 0.97–0.99, 41 쌍 모두 직접 > 경유. action (손목 KV 만): 직접만 편집 없음의 79% · 72% · 90%, 경유만 4% · 5% · 2%. agentview 도 지시문을 텍스트에서 직접 받음 (frz A←T 면 agentview 변화 0.04–0.05).
- 층 창 (frz W←T): 4–7층만 막아도 손목 몫 0.55 · 0.60 · 0.53 (0–3층 0.76–0.89, 8–11층 0.77–0.84, 12–17층 0.97–0.98); 손목 KV action 몫 0.63 → 0.36 (Goal). 관찰 분해: 0–4층 손목 attention 출력 변화의 0.70–1.2 가 텍스트를 읽어 생기고, 10층 뒤엔 손목끼리 옮김 (0.5–0.8).
- cut 도 같은 순서 (cut W←T 0.11–0.20, cut W←A 0.60–0.70, cut A←T 0.88–0.89) 지만 cut 만으로 손목 value 가 지시문 효과의 0.9–1.5 배 움직임 (텍스트 sink · agentview 시각 정보 제거) → frz 로 판단.
- 결과: /outputs/VLA-MI/circuit_tracing/phase42_route/README.md. 스크립트 circuit/phase42_route.py.

**판단**: keep — 손목 토큰은 지시문을 텍스트에서 직접 (4–7층 중심) 받고, 시각 (layout) 정보는 agentview 에서 받음 (T100): 두 정보가 다른 길로 손목에 모임. agentview 경유 지시문 몫은 작고 action 에 거의 안 쓰임. shortcut 쌍도 같은 경로 (크기만 조금 작음). 다음: 텍스트를 지시문 단어 / 나머지로 나눠 같은 frz, 4–7층 텍스트 → 손목 head 단위, closed-loop.

## T103 circuit tracing 41단계: 실행 정보는 거의 모든 칸에 있음 · 영향력 칸은 action 요약만 조금 더 담음 · th05_p2 는 하던 실행을 더 세게 함 (공식 pi05_libero, CPU, 2026-12-24)

- 요청: masking 세션 "7번" (이야기 3 을 "영향력 칸에 실행 정보가 밀집" 으로 바꿀 수 있나; 사람 승인 1단계 "시작", 물체 = 처음 잡은 물체). phase40 의 LIBERO-PRO Object position 5,888 호출 + masking 세션 pos-base / pos-th05_p2 기록.
- 실행 변수: 물체 − eef · 거리 · 단계 (approach / near / held / after) · 다음 chunk · gripper 명령 · gripper 전환 · 30 step 안 drop. ridge, layout 단위 5-fold, episode 평균 뺀 within 변형.
- 방법 주의: 읽은 벡터 (Σ w v) 는 action query 를 담음 (값이 고정인 지시문 L0 칸으로 gripper R² 0.96) → 칸 내용 = KV value (카메라 8×8 · 지시문 16 토큰) 의 PCA-256, 54 칸.
- 실행 정보는 거의 모든 카메라 칸 · L1 이후 지시문 칸에 비슷하게 있음 (dist within 카메라 칸 0.83–0.905, 물체 상대 위치 0.74–0.84). 손목 L14 (영향 0.19) 순위: 물체 상대 위치 9 · 거리 8 · chunk 3 · gripper 4 · 단계 2 · 전환 2 · drop 12 / 54. 영향 없는 손목 L17 · L16 이 chunk · 단계 · drop 1위.
- 4 칸 묶음: th05 상위 (손목 L13–15 · L17) 는 chunk · gripper · 전환에서 무작위 묶음보다 +0.03–0.05 (무작위 최대보다 +0.02), 위치 · 거리 · 단계 · drop 은 무작위 범위 안; 영향 합 0.009 인 묶음이 물체 상대 위치 0.835 (상위 0.809–0.828). 실패 장면에서 덜 읽히는 것은 모든 칸 공통.
- th05_p2 (open-loop, 같은 frame): 접근 중 지금 다가가는 물체 쪽으로 더 빨리 (fail_other 는 잘못된 물체 쪽, cos 0.41), 잡은 직후 들어올림 +6–19% · 속도 +10%, gripper 불변. closed-loop 기록: fail_target → succ 43 ep 에서 drop 1.30 → 0.14, 첫 잡기 75 → 58 step, 30 step 들어올림 0.16 → 0.20 m; fail_other 49/63 유지.
- 결과: /outputs/VLA-MI/circuit_tracing/phase41_exec/README.md. 스크립트 circuit/phase41_exec.py.

**판단**: keep — "영향력 칸에 실행 정보 밀집" 은 약하게만 맞음 (action 요약 변수에서 작은 우위, 공간 상태는 영향과 무관). 수정안: expert 는 action 요약이 정리된 깊은 손목 칸 중 L14 를 주로 읽고, th05_p2 는 그 읽기를 키워 원래 실행을 더 세게 해 놓침을 줄임. 2단계 (guided 궤적 칸 내용, GPU 7) 는 칸 내용이 이미지로만 정해져 생략. 다음: 칸 내용의 실행 변수 방향만 지웠을 때 action 변화 (인과 검사).

## T102 circuit tracing 40단계: KV 칸 영향력 추정치 검증 · 영향력 칸은 지시문-물체 바인딩을 담지 않음 · th05_p2 는 방향을 바꾸지 않음 (open-loop, 공식 pi05_libero, VGI-104 GPU 5, 2026-12-24)

- 요청: masking 세션 "5번 분석" (사람 승인 "5번 gpu에서 진행하자"). LIBERO-PRO Object position pos-base 250 ep 를 action replay (eef 차이 0) → 5,888 호출 + 깨끗한 LIBERO-Object 50 ep (718 호출).
- (a) 72 칸 (18층 × agentview · 손목 · 지시문 · 나머지 텍스트) × denoising step 0–9, 진짜 효과 = 그 칸만 가렸을 때 Δv / 최종 chunk 변화. 6,606 frame. Spearman (step 단위 중앙값): atp (1차 knockout 추정) 0.954 · gxa 0.830 · read 0.797 · eattn (th05 기준) 0.782 · mass 0.715 · vnorm 0.009; top-1 일치 read 0.80 · oproj 0.66 · eattn 0.64 · atp 0.63; top-5 recall atp 0.85 · eattn 0.38. 궤적 (steps 5–9) atp 0.976 · eattn 0.798.
- 진짜 top-1 칸은 손목 L14 (clean · succ 87–89%, fail_other 68%). eattn 은 손목 L14 점유율을 절반 (0.10 vs 0.195), 손목 L15 · L17 · textrest L0 를 2–6 배로 봄. th05 칸의 효과 몫 23–28% (같은 개수 진짜 상위 31–39%), atp 점유율 5% 기준이면 30–36%.
- (b) 바인딩 probe (같은 이미지에 장면의 다른 물체 지시문, 14,556 표본, layout 단위 CV): 지시문 물체 위치는 agentview L6–15 에서만 약하게 읽힘 (0.33, 우연 0.175), 손목 0.22–0.25, 실패 장면에서도 같음. 지시문은 손목 토큰 값의 25–36% 를 바꾸지만 물체 위치에 모이지 않음 (≤ 0.22). 다른 지시문을 주면 action 이 그 물체로 가는 비율 0.17–0.23 (우연). 단순 위치 probe 는 layout 교란 (목표 xy = layout) 이라 보조.
- guidance: fail_other 에서 원래 · th05_p2 action 모두 lure 쪽 (0.95 · 0.93), 더한 이동의 (목표 − lure) 성분 −0.12; 전체적으로 방향 같고 (0.995) 길이 1.07 배. masking closed-loop: th05_p2 +53 성공 중 43 이 fail_target → succ, fail_other 63 → 55.
- 결과: /outputs/VLA-MI/circuit_tracing/phase40_influence/README.md. 스크립트 circuit/phase40_{replay,influence,analyze,probe,binding}.py.

**판단**: keep — th05 기준 (mass × ‖v‖) 은 칸 순위를 중간만 따라가고 atp 가 가장 정확 (칸 선택 기준 후보). 이야기 3 ("영향력 칸에 올바른 목표 위치가 있는데 prior 에 끌림") 은 지지되지 않음: 영향력 칸 (손목 L12–15) 에는 지시문-물체 바인딩이 거의 없고 정책도 다른 지시문을 거의 따르지 않음. th05_p2 는 물체 선택이 아니라 잡은 뒤 수행을 고침. 다음: masking 세션이 atp 기준 threshold closed-loop 비교; 바인딩을 비선형 (attention probe) 으로 확인.

## T101 circuit tracing 39단계: LIBERO-Object shortcut 은 손목 view 의 layout 에서 옴 (주입 실험, open-loop, 공식 pi05_libero, VGI-104 GPU 1, 2026-12-23)

- 사람 설계: 깨끗한 B 과제 D (layout b + 지시문 b) 에, 같은 자세로 렌더한 layout a 의 카메라를 영역 residual 로 주입. source A (layout a + 지시문 a) · B (agentview 만 layout a, 지시문 b) · C (손목만 layout a, 지시문 b), 기준 T = layout a 두 카메라 + 지시문 b. 층 창 s–e (그 뒤 D 로 되돌림), 다른 카메라 K/V 고정 (pin) 변형. shortcut 11쌍 · follow 10쌍 × 20 frame. 검사: 0층부터 끝까지 주입 = 입력 통째 (차이 ≤ 0.002).
- shortcut 재현 몫 (projT): 손목만 0.59 · agentview 만 0.20 (follow 0.63 · 0.34). A 의 물체 쪽 (projA): 손목만 0.38 · agentview 만 0.13 · T 0.68 (follow 0.11 · 0.06 · 0.25).
- agentview 몫은 손목 K/V 를 D 로 고정하면 0.20 → 0.08: 손목 토큰을 거침. agentview layout 은 0–7층에서만 들어감 (5–17 주입 ≤ 0.05), 손목 layout 은 8–15층에서 읽힘 (0.33).
- 결과: /outputs/VLA-MI/circuit_tracing/phase39_agentview/README.md (T101 절), inject_summary.log. 스크립트 circuit/phase39_inject.py.

**판단**: keep — shortcut 의 시각 원인은 주로 손목 view 의 layout, agentview 몫도 손목 토큰 경유. 다음: closed-loop (D 를 돌리며 같은 자세 layout a 렌더를 별도 프로세스에서 주입, 잡기 전 호출만, cream cheese / alphabet soup / 둘 다 아님).

## T100 circuit tracing 38단계: agentview 정보의 길 · LIBERO-Object shortcut 의 신호 (open-loop, 공식 pi05_libero, VGI-104 GPU 1, 2026-12-23)

- 방법: phase30 os<a> 기록 action 을 replay (wire 와 픽셀 차이 0) 하고, 잡기 전 호출마다 같은 로봇 관절을 다른 layout env 에 넣어 렌더 → "같은 자세, 다른 layout" 이미지. residual (층 s 부터 끝까지) · KV 영역 patch, proj 는 source action 쪽 비율. 200 frame. 검사: 전부 1.000 · 없음 0.000.
- agentview 만 다른 layout (A 지시문): agentview 토큰 residual 1.00 (0층) → 0.69 (4층) → 0.35 (5층) → 0 (15층). 손목 토큰 residual 이 5–14층에서 커짐 (13층 0.54), 텍스트 5–6층 0.33. KV: 손목 0.62 (L8-15 0.57) · agentview 0.13 · text 0.13.
  → agentview 정보는 VLM 안에서 손목 토큰으로 옮겨져 손목 KV 8–15층으로 읽힘. T091 의 "손목 KV 만" 은 손목 토큰이 두 카메라 정보를 모은 자리라는 뜻.
- shortcut 11쌍 (A 장면 + B 지시문, source = B layout · 같은 자세 · B 지시문): 손목 이미지만 B layout 0.72 · agentview 이미지만 0.30 · 지시문 토큰 residual 최대 0.11 · KV 이미지 0.92. follow 10쌍도 같은 분해 (0.82 · 0.22 · 0.09).
  → A 로 끄는 것은 지시문 표현이 아니라 이미지 (주로 손목 시점) 신호. 단 shortcut 과 follow 의 분해가 같아 왜 일부 쌍만 shortcut 인지는 이 지표로 갈리지 않음 (지표에 물체 위치 정보가 섞임).
- 결과: /outputs/VLA-MI/circuit_tracing/phase39_agentview (README, screen_summary.log). 스크립트 circuit/phase39_render.py · phase39_screen.py.

**판단**: keep — agentview → 손목 토큰 전달 경로 확인. 다음: shortcut 쌍 closed-loop 이미지 patch, 같은 A 장면에서 shortcut / follow 지시문의 이미지 토큰 전달 크기 비교.

## T098 다른 모델로 확장 3: OpenVLA-OFT — attention 이 양방향인데, Goal 은 action 토큰이 지시문 단어를 직접 (0.78), Object 는 이미지 토큰으로 옮겨진 정보를 key 로 읽음 (이미지 0.64) (open-loop, VGI-104 GPU 1 · 6 · 7, 2026-12-22)
- 사람 지시 "다른 모델에 대해서도 확장 … OpenVLA-OFT", "6, 7번 GPU 같이 사용 … 1번 GPU도". 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase38_oft/ (README.md). 코드 other_models/oft_screen.py (venv_oft, frames.json 은 sc-layout phase26_screen.frames_for).
- 재현: moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10, 공식 run_libero_eval.py (과제마다 3, seed 7) Goal 96.7% · Object 96.7%.
- screen (30쌍, 398 frame, 335 조건; Llama-2 32층 한 forward, 층마다 RoPE 전 K · V 저장 → action 자리 query 가 B 영역 key 를 이어 붙여 읽음, B key 는 action 기준 같은 상대 위치로 회전; hook forward = 원래 forward 차이 0, ctx 전부 B 1.01, none −0.0005): instr @act Goal 0.78 · Object 0.31, 이미지 @act 0.21 · 0.64 (k 0.57 · v 0.06 Object), pre / post / bos / prop / stop ≈ 0; instr @all (이미지 토큰도 B 지시문을 읽음) 1.00 · 0.33. 지시문 단어는 12–27층 (le11 0, le15 0.34, ge24 0.08), 이미지 길은 8–31층. 이미지 층 입력 residual 한 층 ≤ 0.16. action query attention 질량은 post 토큰 (sink) 0.6–0.95.
**판단**: keep (open-loop) — 양방향 attention 에서도 suite 마다 길이 다름: Goal 은 지시문 단어 직접, Object (어떤 물체) 는 π0.5 처럼 이미지 토큰 경유 · key (어디를 볼지). next: closed-loop 영역 patch (instr / img).

## T099 FastWAM 류 future prediction on/off: Fast-WAM optional-IDM — 미래 예측 on (idm) 이면 지시문은 "생성한 미래 frame" 을 거쳐 action 으로 (0.80, cross-attention 0.10), off (first_frame) 면 action cross-attention 0.47–0.67 + 관측 frame video K/V 0.32–0.35 (open-loop, VGI-104 GPU 7 · 1, 2026-12-22)
- 사람 지시 "FastWAM 같은 future prediction 을 on/off 할 수 있는 모델에 대해서 activation patching 분석". 결과 /outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase37_fastwam/ (README.md). 코드 other_models/fastwam_screen.py (venv_fastwam, 환경 · parity 는 하위 agent 가 구성: run_fastwam_libero.sh).
- 재현 (공식 7faa711, libero_optional_idm_2cam224.pt, 과제마다 3): idm Goal 93.3% · Object 100%, first_frame 100% · 100%.
- screen (30쌍, 398 frame, first_frame 110 · idm 130 조건; 손으로 돈 루프 vs infer_action ≤ 0.008, none 0.000, 전부 B 1.000): first_frame ctx 0.47 / 0.67 (단어 0.32 / 0.53) · video K/V 0.32 / 0.35 · 둘 다 0.90. idm ctx 0.10 / 0.12, video K/V 0.90 / 0.89 = 생성 frame 0.80 / 0.81 + 관측 frame 0.05; B 로 생성한 미래 frame 을 A 지시문으로 prefill 0.78 / 0.82, A 로 생성 + B 지시문 prefill 0.06; B 지시문을 video step 0–4 에만 0.77 / 0.80, 5–9 에만 0.01. action 은 video K/V 를 20–29층에서 (0.61–0.69). action denoising 은 두 mode 모두 뒤 step (5–9 만 0.92–0.99, 0–4 만 ≤ 0.06).
**판단**: keep (open-loop) — 미래 예측을 켜면 action 은 지시문이 아니라 예측 영상 (video denoising 앞 step 에서 정해짐) 을 따르고, 끄면 지시문 단어 직접 + 관측 frame video 토큰 반반. next: closed-loop (idm 에서 미래 frame K/V 만 B), WAM (LingBot-VA / LaWAM).

## T060 DROID 준비: pi05_droid 로더 + DROID 앞 500 에피소드 (VGI-102 RTX 4090 GPU 0, 2026-12-07)
- 코드 scripts/shortcut/droid/{droid_common.py (로더·frame 도구), download.py, norm_stats.json}. T017 (e4b9769f, 어느 branch 에도 없음) 의 DROID 입력 규약 (openpi norm stats q99+1e-6 = openpi quantile 산식, state·action 8차원, base = exterior_1_left, left_wrist = wrist_left, right_wrist 없음 → −1 + mask False, resize_with_pad 224) 을 옮김. e4b9769f 는 로컬 branch exp/sc-droid-keep 으로만 보존 (원격 push 안 함).
- 체크포인트 lerobot/pi05_droid rev 72824c0a (로컬 HF 캐시). openpi JAX gs://openpi-assets/checkpoints/pi05_droid 12.4 GB → /data0/woosung/envs/openpi_cache (md5 전부 GCS 와 일치). 데이터 lerobot/droid_1.0.1 앞 500 에피소드 (meta 가 가리키는 파일만) → /data0/woosung/datasets/VLA-shortcut-exps/droid/droid_1.0.1, 3.0 GB, 영상까지 있는 에피소드 514개 / 153,300 frame.
- 버그 2개 수정: (1) HF_HUB_OFFLINE 에서 PI05Policy.from_pretrained("lerobot/pi05_droid") 는 캐시에 refs/main 이 없어 경고만 내고 무작위 가중치로 동작 → snapshot 경로로 로드 + 체크포인트 텐서와 비교 검사 (check_weights_loaded). (2) data parquet 하나 ≈1,100 에피소드 > 받은 영상 범위 → 모든 카메라 영상이 있는 에피소드만 사용.
**판단**: keep — 로더 동작 (smoke: chunk 15×8, 0.5 s / batch 2, 9.5 GB). 다음 T061.

## T061 DROID 관문: LeRobot 변환본 vs openpi JAX + open-loop 정확도 (VGI-102 RTX 4090 GPU 0, 2026-12-07)
- 코드 openloop.py, parity_jax.py (openpi env 215abfb), parity_summary.py. 결과 /outputs/VLA-shortcut-exps/analysis/droid/t061_openloop/ (README.md). ≈ 0.25 GPU-h.
- 변환본 vs JAX: 같은 50 frame × noise 4개, 같은 224² 입력·같은 noise. 평균 제곱 차이 (openpi 정규화 공간, 관절 7 × 15 step) bf16 1.4e-4, fp32 2.8e-4, bf16 vs fp32 3.6e-4 vs noise 흔들림 0.078 (JAX) / 0.079 (fp32) → 비율 중앙값 0.001. gripper 판단 100% 일치, prompt token (state bin 포함) 50/50 동일. 5–9 frame 의 일부 step 이 크게 갈리지만 bf16 vs fp32 도 같은 frame 에서 갈림 (수치 민감).
- open-loop (bf16, 성공 에피소드 200개 × 5 frame = 1,000 frame, 38 building, noise 4개): 오차 평균 0.059 / 중앙값 0.022, noise 흔들림 0.048, 속도 0 기준 0.124, 직전 action 유지 0.105, chunk cosine 0.78, gripper 판단 일치 첫 step 96.1% / chunk 94.2%. building 별 0.008–0.13.
**판단**: keep (통과) — 변환본은 JAX 와 사실상 같고 open-loop 예측은 기준의 절반·자기 noise 흔들림 수준. 학습 데이터 안 frame 일 가능성이 높아 일반화 측정은 아님. LIBERO 파이프라인 (PI05Policy + hook) 을 DROID 에 그대로 쓸 수 있음.

## T062 범용 모델은 지시문을 듣는가: 지시문만 바꾸기 (open-loop, VGI-102 RTX 4090 GPU 0, 2026-12-07)
- 코드 instr_cf.py. 결과 /outputs/VLA-shortcut-exps/analysis/droid/t062_instr_cf/ (README.md, run1/). ≈ 0.2 GPU-h.
- 450 frame (150 에피소드 × 3, 31 building), 같은 관찰·같은 noise 4개에 task 문장만 바꿈: para (다른 annotator 같은 뜻), same_bld (같은 building 다른 task), other (다른 building), empty. 지표: orig 예측과 차이 d ÷ noise 흔들림 (0.045), 정답 demo 오차 (orig 0.061), gripper 판단 바뀜 (noise 만: 6.2%).
- para: d/spread 중앙값 0.01, 오차 그대로 (+0.000), flip 1.0%. empty: 0.17, 오차 0.081 (+0.020, 74% frame 에서 나빠짐), flip 4.3%. same_bld: 0.37 (q75 1.6, q90 7.6, 16% frame 에서 noise 의 3배 이상), 오차 0.100 (+0.040, 82%), flip 7.5%. other: 0.37 (q90 6.5, 17%), 오차 0.104 (+0.043, 78%), flip 6.3%. 진행도 (앞·가운데·뒤) 별로 비슷. 가장 큰 예는 noise 의 781배 (teacup → plate pour).
**판단**: keep — pi05_droid 는 지시문 뜻을 읽고 (바꿔 쓰기 무시, 다른 task 면 demo 와 65–70% 더 어긋남) 행동에 반영. 다만 효과는 꼬리가 무거워 중앙 frame 에선 noise 의 1/3, 약 1/6 frame 에서만 크게 갈림. 같은 building / 다른 building 효과 같음 (장면과 안 맞는 지시도 무시하지 않음). LIBERO 결과는 closed-loop 라 직접 비교 불가 → next 후보: 같은 지표를 pi05lib LIBERO frame 에서 측정 (≈0.1 GPU-h) / AE→지시문 attention head (T038 반복) / 범위 (b) transcoder (사람 결정).

## T063 DROID transcoder 학습 (30,000 에피소드, VGI-102 RTX 4090 GPU 1·2·4·5, 2026-12-07–08)
- 코드 tc_data.py (openpi idle filter, frame 선택), tc_train.py `--data droid` (`--droid-stride`), download.py. 결과 /outputs/VLA-shortcut-exps/analysis/droid/t063_tc/run1/ (launch.sh, <층>/tc.pt). ≈ 80 GPU-h (GPU 4장 × 14–22 h, 그중 데이터 표 준비 약 1.3 h).
- 데이터: lerobot/droid_1.0.1 에피소드 0–29999 중 성공 + 지시문 있는 23,410개 (67 building). non-idle frame 을 15 frame (1 s = chunk 하나) 간격으로 뽑아 369,579 frame. 외부 카메라 1/2 반반, 지시문 3개 중 무작위. 검증은 90000–90999 에서 100 에피소드 1,430 frame.
- 설정은 LIBERO T049 와 같음: 층별 TopK k=64, 16배, 분산 정규화 MSE + AuxK, 동작 담당은 FiLM(t), 한 번 훑기 (데이터를 한 번만 봄). norm 선형화 (T047) 는 transcoder 학습과 무관 (MLP 입력 = norm 뒤).
- 검증 nMSE: VLM 0–16층 .013 .26 .27 .29 .28 .16 .32 .33 .42 .36 .34 .27 .30 .13 .093 .034 .047 (LIBERO .039 .30 .26 .30 .30 .26 .36 .27 .33 .34 .41 .33 .39 .28 .27 .24 .025). 동작 담당 0–17층 .024–.041 (0–7), .081–.21 (8–15), .081 / .10 (16–17); LIBERO 대비 8–15층 2–5배.
- 죽은 feature: 동작 담당 16층 12%, VLM 16층 2.1%, 나머지 ≈ 0. VLM 6–11층 nMSE 는 학습 끝까지 계속 내려감 (8층 chunk 9 .53 → 끝 .42, 평탄해지지 않음).
**판단**: keep — 학습 완료. VLM 은 LIBERO 와 비슷하거나 (12–15층) 더 낫고, 동작 담당 뒤쪽 층은 더 나쁨. 충실도는 T064 에서 확인.

## T064 DROID transcoder 검증: 영역별 재구성 + MLP 교체 open-loop (VGI-102 RTX 4090 GPU 5, 2026-12-09)
- 코드 tc_validate.py, openloop.py (+ SC_TC_REPLACE, --ep-range 빠른 읽기), tc_openloop_cmp.py. 결과 /outputs/VLA-shortcut-exps/analysis/droid/t064_tc_val/ (README.md, recon/, openloop_*/). ≈ 1.5 GPU-h.
- (A) 검증 범위 성공 에피소드 786개 전부 (48 building, 12,361 frame, 15 간격). 학습 때 검증값과 모든 층 ±0.01 → 일반화됨. VLM 오차 몫: 손목 카메라 화면 (token 28%) 이 36–44%, letterbox 검은 띠 (카메라 token 37.5%) 가 25–33%, text (9%) 가 6–14%. 8층 nmse 외부 화면 .25 / 손목 화면 .65 / text .45. 동작 담당 8–12층은 마지막 denoising step 에서 nmse 가 커짐 (10층 t=1 .05 → t=0.1 .23; 자기 분산 대비로는 .19 → .11).
- (B) 성공 에피소드 200 × 5 frame, noise 4개 공유, MLP → transcoder (error 없음). 원래 예측과 차이 ÷ noise 흔들림 (중앙): 동작 담당 교체 0.06 (cos 0.99, GT 오차 0.059 그대로, 그리퍼 99.3%), VLM 교체 2.15 (cos 0.66, 39% frame 이 3배 초과, GT 오차 0.151 > 속도 0 기준 0.128, 그리퍼 92%), 전부 교체 VLM 과 같음. LIBERO T050 은 VLM 교체 cos 0.89.
**판단**: keep — 동작 담당 transcoder 통과, VLM transcoder 미달 (feature 만으로 action 재현 안 됨, LIBERO 보다 나쁨) → VLM 경로 그래프는 error node 몫이 클 것. next: 층별 단독 교체 open-loop (약 3 GPU-h) 로 무너뜨리는 층 찾기 → 그 층 이어 학습 / 검은 띠 처리 (사람 결정).

## T065 VLM transcoder 층별 교체 진단 (open-loop, VGI-102 RTX 4090 GPU 5, 2026-12-09)
- 코드 tc_layer_sweep.py. 결과 /outputs/VLA-shortcut-exps/analysis/droid/t065_tc_sweep/ (README.md, run1/runs.jsonl). ≈ 1 GPU-h. 첫 실행은 14층에서 GPU 메모리 부족 (transcoder 를 계속 들고 있었음) → run 마다 내리도록 고쳐 이어 돌림.
- T064 openloop_none 의 첫 500 frame × noise 2, 기준 run 은 차이 0 으로 재현. 지표 ratio = 원래 예측과 차이 ÷ 원래 noise 흔들림 (중앙값).
- 단독 교체: 0–5층 0.006–0.07, 6–12층 0.20–0.31 (11층 최대), 13층 0.16, 14·15층 0.02 / 0.006, 16층 0 (VLM 마지막 층 MLP 출력은 action 에 닿지 않음: 동작 담당은 각 층 KV 를 MLP 앞에서 읽음).
- 누적 교체 0..L: L=5 0.38, 6 0.78, 8 1.65, 11 2.89 (GT 오차 0.137), 13 3.58 (최대, 0.165), 15·16 2.61 (0.135). 0–11층 단독 합 ≈ 1.6 < 누적 2.9 → 오차가 쌓이며 단순 합보다 커짐. 14·15층은 오차를 일부 되돌림 (원인 모름).
**판단**: keep — 혼자 action 을 무너뜨리는 층은 없고, 6층부터 쌓이는 오차가 원인. 16층 transcoder 는 재학습 불필요. 층별 nMSE 만 낮추는 것으로 부족할 수 있음 → T066.

## T066 VLM transcoder 학습 변형 비교 (8층, VGI-102 RTX 4090 GPU 1·5, 2026-12-09)
- 코드 tc_pilot.py (같은 activation 흐름으로 변형 5개 동시 학습, GPU 시분할), transcoder.py `skip`. 결과 /outputs/VLA-shortcut-exps/analysis/droid/t066_tc_pilot/ (README.md, pg08/, openloop_pg08/). ≈ 4.5 GPU-h. 첫 실행 두 번은 GPU 메모리 부족 (lock 을 넘겨받은 직후 / 수집 중 transcoder 가 GPU 에 남음) → transcoder 와 정책이 GPU 를 번갈아 쓰도록 고침.
- 80,000 frame (에피소드 0–9999), 검증 T063 과 같음. 변형 base (T063 설정) / A 묶음마다 2번 학습 / B skip 항 / C letterbox 검은 띠 제외 / E 32×.
- 검은 띠 뺀 nMSE: base .526, A .514, AB .476, ABC .482, ABCE .473 (skip 만 .78). 손목 카메라 화면 .70–.76 으로 가장 나쁨.
- 8층만 바꾼 open-loop ratio: run1 (370k frame) .247 → 검은 띠에 실제 MLP 출력 유지 .193; base .273, A .255, AB .261, AB_kb .217, ABC_kb .213, ABCE_kb .193.
**판단**: keep — 검은 띠는 실제 MLP 출력 유지 (분석 시 error) 가 공짜로 −22%. 학습 설정 변화 (A·B·C·E) 는 nMSE −10%, action 차이는 층당 20–30% 개선에 그침. 데이터 4.6배도 −10%. LIBERO T070 (13층: skip nMSE −10%·action −7%, 2배 사전 거의 무효) 과 같은 결론. 누적 2.6 을 noise 수준으로 내리기엔 부족 → 오차가 쌓이는 문제를 직접 다루는 방식 (앞 층 교체 입력으로 학습 / 교체 모델의 action 출력으로 미세조정) 검토 필요 (사람 결정).
