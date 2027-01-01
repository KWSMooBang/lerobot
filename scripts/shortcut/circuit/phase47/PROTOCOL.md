# T109 head 단위 activation patching screen (open-loop) — 설계 기록

결과를 보기 전에 정한 설계. 조건 · 점수 · 집계는 `phase47_heads.py` docstring에 있다. 바꿀 때는 이 파일에 날짜와 이유를 적는다.

## 사람 결정
- 2026-12-31 "그리고 우리 attention head별로는 activation patching 분석 안했지?" → 제안 (VLM 이미지 ← 지시문 head, action expert가 이미지 K/V를 읽는 head; open-loop screen → 상위 head closed-loop 확인) → "6번 gpu에서 open loop 훑기".

## 설계 (2026-12-31 01:10, LIBERO 전체 run 전)
- 쌍: phase43 LIBERO follow 쌍 106개 (Goal train 88 · compose 3 · Object 10 · Long 5), openpi pi05_libero.
- frame: A 자기 rollout의 선별 init 0–4, init마다 잡기 전 호출 2개 (T104 방식; phase30 self baseline, Long은 frames_long/self = run_eval C0, 과제 0 · 1, init 0–4, wire 저장). 논문 본 실험 init 10–29는 쓰지 않는다.
- head = query head (Gemma MQA: query head 8개가 K/V head 1개를 나눔). 층 단위 정의는 phase43과 같다 (frzT_img / openT_img = 이미지 query ← text key, 읽기는 이미지 K/V는 그 pass, text는 A; kv_img_L / nec_img_L).
- 행: site V (nV / sV, 18층 × 8 head + 층 · 창 기준), site E (sE / nE, 18층 × 8 head + 층 · 창 기준), 점검 행 V:none · V:all · E:none · E:all. 모두 668행.
- 점수: proj = ⟨a_X − a_A, a_B − a_A⟩ / ‖a_B − a_A‖², 실행 chunk 10 × 7 (정규화 행동). 쌍 점수 = frame을 모은 Σ⟨e, d⟩ / Σ‖d‖². 쌍 평균 ± 쌍 bootstrap (10,000, seed 109), 집합별.
- 다음 단계 (closed-loop 확인용 head 고르기)는 이 screen 결과를 보고 정하지 않는다. 미리 정한 규칙: site마다 단일 head sV / sE 쌍 점수 상위 순으로 top-k (k = 1, 2, 4, 8) head를 함께 patch하는 행을 **다른 frame (선별 init 5–9)** 에서 open-loop로 재고, 층 단위 기준의 0.8배에 닿는 가장 작은 k를 closed-loop (held-out init 20–29)로 확인한다.

## 기록
- 12-31 01:06 smoke (ga0b1, frame 2개): 모든 head 고정 = A의 이미지 K/V bit 단위로 같음 (최대 차이 0.0). 점검 행 ‖a − 기준‖ / ‖d‖: V:none 0.003 · 0.026, V:all 0.003 · 0.013, E:none 0.002 · 0.006, E:all 0.002 · 0.006. frame당 27 s, GPU 14.9 GiB. 첫 smoke는 VLM 기본 attention이 sdpa라 mask dtype 오류 → 모든 prefix pass를 eager 계열 ("headV", 편집 없으면 원래 eager)로.
- 12-31 10:20 LIBERO screen 끝 (106쌍 × 10 frame, 668행, 실패 0; GPU 6 약 7시간). 점검 (pair마다 첫 frame, ‖a − 기준‖ / ‖a_B − a_A‖): V:none 중앙값 0.004 · 최대 0.047, V:all 0.003 · 0.026, E:none 0.002 · 0.015, E:all 0.002 · 0.018; 모든 edge 고정한 이미지 K/V = A (최대 차이 0). 기록된 Vnone_v_rel은 쓰지 않음 (층 0 이미지 value는 지시문과 무관해 분모 (B − A)가 0).
- 12-31 10:56 요약 (`phase47_heads.py libero-summary`, 설계대로 쌍 점수 = frame 모은 Σ⟨e, d⟩ / Σ‖d‖², 집합별 쌍 bootstrap 10,000 · seed 109, 한 난수열; 집합 train 88 · compose 3 · object 10 · long_nat 2 · long_90 3 + long 5 · all 106 (long · all은 보조)). 결과 /outputs/VLA-MI/circuit_tracing/phase47_heads/libero/summary/ (scores.csv, heads_{train,object,all}.png, summary.txt).
  - Goal train: kv_img 효과 proj_I 0.822 [0.80, 0.84]. site E (expert가 읽음): 층 14만 kv_img 0.486 [0.46, 0.51], 층 14만 A 0.187; head 하나만 kv_img L14h1 0.155 [0.14, 0.17] · L14h0 0.147 [0.13, 0.16] · L16h3 0.057 · L14h3 0.032, 그 밖은 ≤ 0.01; head 하나만 A L14h1 0.507 (−0.32) · L14h0 0.577 (−0.24) · L16h3 0.723 (−0.10). site V (VLM 이미지 ← text): L4–7만 열기 0.375 [0.34, 0.41], L4–7 고정 0.247; 한 층만 열기 최대 L7 0.066; head 하나만 열기 최대 L6h4 0.027, head 하나 고정 최대 L6h4 −0.06 · L9h3 −0.05 · L8h7 −0.04 · L3h5 −0.03 (모두 CI가 0을 안 지남).
  - 집합 사이: site E 상위 4 head는 모든 집합에서 같은 4개 {L14h0, L14h1, L16h3, L14h3} (순서만 다름: compose · long은 h0 > h1); site V 상위는 {L6h4, L3h5, L9h3, L6h1, L8h7, L7h1, L4h2}가 집합마다 섞여 나옴.
- 다음 단계 (top-k, 선별 init 5–9) 준비: Goal · Object frame은 phase30 baseline에 init 0–9가 있음. Long init 5–9 self run을 새로 (frames_long/self_i5_9, run_eval C0 과제 0 · 1, seed 7, SC_WIRE=1, GPU 6; 기존 self와 같은 설정에서 --init-start 5만 다름). 규칙에서 해석이 필요한 부분 ("층 단위 기준"이 무엇인지, 순위를 매길 집합, 어떤 k도 0.8배에 닿지 않을 때)은 사람에게 물음 — 답을 받기 전에는 top-k 행을 돌리지 않음.

## 사람 결정 (top-k 단계 해석, 12-31 11:00, 결과 보기 전 — screen 결과만 본 상태, init 5–9 frame은 아직 안 돌림)
- "층 단위 기준" = 선택된 top-k head가 속한 층 전체 (그 층들의 모든 head를 같은 방식으로 patch한 행; site E k = 1 · 2 → 층 {14}, k = 4 → {14, 16}, k = 8 → {8, 13, 14, 16, 17}; site V k = 1 → {6}, 2 → {3, 6}, 4 → {3, 6, 9}, 8 → {3, 6, 7, 8, 9, 10, 12}).
- 순위 집합 = Goal train 88쌍 (screen의 단일 head sV / sE 쌍 점수 평균). 다른 집합은 같은 head로 재기만.
- 어떤 k도 0.8배에 닿지 않는 site는 "분산"으로 보고 closed-loop를 생략 (k 곡선과 층 기준 대비 비율만 보고).
- 운용 (사람 결정을 따른 내 해석, 결과 보기 전 고정): "닿는다" = Goal train 쌍 평균의 비율 mean(top k) / mean(층 기준) ≥ 0.8 (점 추정; 쌍 bootstrap CI 하한도 함께 보고하고, 점 추정과 CI 하한의 판정이 다르면 사람에게 알림). 필요 쪽 (nV / nE top k)은 보조로 같은 방식의 몫 (기준 − top k) / (기준 − 층) 만 보고.
- 12-31 11:07 top-k 단계 시작 (phase47_heads.py libero --stage topk, GPU 6, PID 371540, logs/libero_topk.log): 106쌍 × 선별 init 5–9의 잡기 전 호출 2개 (Long은 frames_long/self_i5_9), 40행 (k = 1 · 2 · 4 · 8 × {s, n} × {top, lay} × {V, E} + sV / nV W4-7 · sE / nE L14 · 점검 4). 순위는 libero_topk/topk_rank.json. smoke (ga0b1, frame 2개): 점검 V:none 0.004 · 0.039, V:all 0.002 · 0.051, E:none 0.002 · 0.018, E:all 0.002 · 0.021 (‖d‖가 작은 frame 0.235에서 큼), frame당 약 5 s.
- 12-31 12:18 top-k 단계 끝 (106쌍 × 10 frame, 실패 0). 점검: V:none 중앙값 0.004 · 최대 0.016, V:all 0.004 · 0.023, E:none 0.002 · 0.013, E:all 0.002 · 0.012, 모든 edge 고정 이미지 K/V = A (0). 요약 `phase47_heads.py libero-topk-summary` → libero_topk/summary/ (scores.csv, decision.json).
  - 판정 (Goal train 88쌍, 사람 결정 규칙): site E k* = 2 (점 추정 · CI 하한 판정 같음) → closed-loop 대상; site V는 어떤 k도 0.8배에 못 닿음 → "분산", closed-loop 없음.
  - site E (순위 L14h1 · L14h0 · L16h3 · L14h3 · L13h2 · L13h3 · L17h1 · L8h2): top k / 그 head가 속한 층 = k1 0.152 / 0.480 (0.32 [0.29, 0.34]), k2 0.402 / 0.480 (0.84 [0.82, 0.85]), k4 0.576 / 0.592 (층 {14, 16}; 0.97 [0.97, 0.98]), k8 0.658 / 0.694 (0.95). 전체 kv_img 0.825 대비 top 2 = 0.49, top 4 = 0.70, top 8 = 0.80. 필요 쪽 몫 (E:all − nE:top k) / (E:all − nE:층) k2 0.90 · k4 0.98.
  - site V (순위 L6h4 · L3h5 · L9h3 · L6h1 · L8h7 · L7h1 · L10h0 · L12h1): 비율 k1 0.54 · k2 0.58 · k4 0.65 · k8 0.44 (top 8 0.294 / 층 7개 0.675); 필요 쪽 몫 0.56 · 0.64 · 0.73 · 0.62.
  - 다른 집합 (보조): site E k2 비율 Object 0.80 [0.76, 0.84] · compose 0.73 · Long 0.85, k4 0.98–1.00 — Goal train과 같은 모양. site V k4 비율 Object 0.82 [0.77, 0.86] · Long 0.79 (Goal train 0.65; 판정은 Goal train만, 탐색적 관찰로만 적음).
  - closed-loop (held-out init 20–29) 설계의 해석이 필요한 부분은 사람에게 물음.

## 사람 결정 (closed-loop 설계, 12-31 12:40, closed-loop 결과 보기 전)
- 조건 (쌍마다 7개 × 10 episode, held-out init 20–29): base_A, base_B, kv_img (모든 층 이미지 K/V ← B), sE_top2 (expert 층 14의 query head 1 · 0만 B의 이미지 K/V를 읽고 나머지는 A), sE_L14 (층 14의 모든 head가 B 이미지 K/V; 기준), nE_top2 (모든 층 이미지 K/V ← B, 다만 층 14의 head 1 · 0은 A를 읽음), nE_L14 (층 14 전체만 A; 필요 기준). 텍스트 K/V는 모두 A (T105 kv_img와 같음).
- 쌍: T105 LIBERO follow 106쌍 전부 (742 job · 7,420 episode).
- 확인 기준: Goal train에서 B 성공률 비율 sE_top2 / sE_L14 ≥ 0.8 (점 추정; T105와 같은 계층 bootstrap CI 함께 보고)이면 "closed-loop에서 확인됨", 못 미치면 "closed-loop에서는 약함"으로 보고. 필요 쪽은 보조 (몫 (kv_img − nE_top2) / (kv_img − nE_L14)).
- GPU: 6번에서 T110과 함께 (동시 2–3 job).
- 운용 (결과 보기 전 고정): 비율 = Goal train의 쌍 평균 B 성공률끼리의 비 mean_p B(sE_top2) / mean_p B(sE_L14) (open-loop 규칙과 같은 '평균의 비'; 쌍별 비율 평균은 10 episode에서 분모 0인 쌍이 생겨 쓰지 않음), CI는 T105와 같은 두 단계 bootstrap (쌍 재표집 → episode binomial, 10,000, seed 109). 점 추정과 CI 하한의 판정이 다르면 사람에게 알림.
- 구현 (12-31 12:41): patch_hooks "expert_heads" ([{layer, heads, read: patched | clean}]; expert의 eager attention을 감싸 고른 query head 출력만 다른 prefix cache로 다시 계산 = phase47 HeadPatcher site E와 같은 방식). 확인 (phase47_eh_check.py, ga0b1 · oa0b2 × frame 2, closed/eh_check.json): head 8개 patched = sE_L14, head 없음 = base_A, head 8개 clean = nE_L14 모두 max |Δ| 0; 층 14 attention 교체가 호출당 10번 (denoising step마다); closed-loop 경로의 첫 chunk가 open-loop 저장 행과 ‖Δ‖ / ‖d‖ 0.002–0.009 (‖d‖ 0.235인 frame 0.04) — 패치 없는 base_A도 같은 크기로 달라 batch 수치 차이. runner phase47_closed.py (T105 phase43_paper.run_jobs 재사용, 결과 closed/<cond>/<pair>/).
- 12-31 12:43 closed-loop 시작 (phase47_closed.py run --slots 6:3 --no-lock, logs/closed.log; 조건 순서 sE_top2 · sE_L14 먼저). 첫 job (sE_top2 ga0b1) patch log: 호출 600 = 층 14 head 설정 600, 층 14 attention 교체 6,000 (호출당 denoising 10번). job당 약 450 s → 742 job에 GPU 6 슬롯 3개로 약 30시간 (T110과 함께).
- 12-31 20:43 sE_L14 ga8b2가 GPU 6 메모리 경합 (T110과 함께)으로 rc=1 (retry 1) → runner가 큐 끝에 다시 넣음 (약 1/1 밤). 판정용 Goal train 88쌍을 채우려고 22:38에 같은 job을 단독으로 돌림 (scratchpad p47_one.py = phase43_paper.run_jobs에 이 job 하나만, 슬롯 6:1; logs/closed_one_ga8b2.log, 519 s, 10 ep). runner가 나중에 다시 실행하면 run_eval이 끝난 episode를 건너뜀 — 최종 요약 때 patch_log.json이 덮어써졌는지 확인.

## closed-loop 판정 (12-31 22:55, Goal train 88쌍의 sE_top2 · sE_L14가 모두 끝난 뒤; 나머지 5조건은 진행 중)
- patch log 점검: sE_top2 106 · sE_L14 106 job 모두 kv 층 14 호출 = source 호출 (> 0), diff_norm > 0; sE_top2는 층 14 head 설정 = 호출, attention 교체 = 호출 × 10, sE_L14에는 expert_heads 없음. 실패 0.
- Goal train (`phase47_closed.py summary --draws 10000`, 두 단계 bootstrap, seed 109; closed/rates.csv · decision.json): B 성공률 sE_top2 0.057 [0.032, 0.086] · sE_L14 0.122 [0.081, 0.167]; A 성공률 0.739 [0.68, 0.80] · 0.595 [0.52, 0.67]; 둘 다 아님 0.168 · 0.218.
- **판정: 비율 mean B(sE_top2) / mean B(sE_L14) = 0.467 [0.294, 0.674] < 0.8 → "closed-loop에서는 약함"** (점 추정 · CI 하한 판정 같음).
- 해석에 필요한 맥락 (판정을 바꾸지 않음): 기준인 층 14 전체 (sE_L14)부터 closed-loop B가 0.122로 낮음 (open-loop proj 0.48). 즉 비율은 작은 수끼리의 비 (B episode 수 50 vs 107 / 880). base_B는 현재 12쌍 0.975; kv_img (모든 층) · base_A · nE_*는 아직 → 층 14 전체가 kv_img의 몇 배인지, A 성공률 감소로 본 몫은 최종 요약에서 (A 쪽 지표는 사전 규칙 밖이라 탐색적으로만).
- 다른 집합 (보조): Object B 0.000 vs 0.020, compose 0 vs 0, Long (5쌍) 0.20 vs 0.22 (비율 0.91 [0.05, 2.0]) — 분모가 0에 가깝거나 쌍이 적어 판정에 쓰지 않음.

## closed-loop 최종 (01-01 20:51 runner 끝: 742 ok, 실패 0; 요약 01-01 21:50)
- 01-01 20:44 runner가 큐 끝의 sE_L14 ga8b2를 다시 실행 (108 s): run_eval이 끝난 10 ep를 건너뛰었지만 patch_log.json을 빈 stats로 덮어씀 (episodes.jsonl은 12-31 22:47 그대로, init 20–29). episode를 쓴 실행의 stats (12-31 22:5x에 읽어 둔 값: source 호출 600, kv L14-14 img 호출 600, diff_norm 4350927.67, n_pos 307200)로 patch_log.json을 복원하고 (note 필드에 경위), 덮어쓴 파일은 patch_log_rerun_skip.json으로 남김.
- patch log 점검을 phase47_closed.py check_logs로 옮김 (summary가 closed/checks.json을 씀): 패치 5조건 × 106 job 모두 kv 호출 = 패치 층 수 × source 호출 (> 0), diff_norm > 0, 층 14 포함 여부 (nE_L14만 빠짐), sE_top2 · nE_top2는 expert_heads = 층 14 · head [1, 0] · read patched / clean, head 설정 = 호출, attention 교체 = 호출 × 10; 다른 조건은 head 교체 없음; base_*는 patch log 없음. 불일치 0.
- 결과 본 뒤 추가한 것 (01-01 19:20, 해석을 돕는 보조 지표; 사전 판정은 바꾸지 않음): 필요성 몫의 CI (같은 두 단계 bootstrap, share_boot), 충분성 기준을 모든 층과 비교한 비율 sE_L14 / kv_img · sE_top2 / kv_img와 CI. 기존 수치가 바뀌지 않도록 난수열을 따로 (default_rng([109, 1])). 그림 (figure 명령, closed/outcomes_{train,all}.png: 조건별 B / A / 다른 학습 과제 / 아무것도 아님 몫).
- 최종 Goal train (10,000 draws): B 성공 base_A 0.002 · sE_top2 0.057 [0.032, 0.086] · sE_L14 0.122 [0.081, 0.167] · kv_img 0.936 [0.899, 0.967] · nE_L14 0.141 [0.085, 0.203] · nE_top2 0.174 [0.114, 0.239] · base_B 0.975; A 성공 0.978 · 0.739 · 0.595 · 0.003 · 0.590 · 0.495 · 0.000.
  - **판정 (사전 규칙) 그대로: 충분성 비율 0.467 [0.293, 0.680] < 0.8 → "closed-loop에서는 약함"** (CI는 조건이 더해져 난수 사용 순서가 바뀌면서 중간 값 [0.294, 0.674]에서 조금 달라짐, 점 추정 같음).
  - 필요성 몫 (kv_img − nE_top2) / (kv_img − nE_L14) = 0.959 [0.920, 0.995]; sE_L14 / kv_img 0.130 [0.087, 0.178], sE_top2 / kv_img 0.061 [0.034, 0.091].
  - 다른 집합 (보조): 필요성 몫 Object 0.91 [0.73, 1.10] · compose 1.00 [0.88, 1.14] · Long 0.87 [0.41, 2.67] · 전체 0.95 [0.91, 0.99]; 충분성은 Object · compose에서 sE_L14부터 B 0–0.02.
  - 해석: 층 14 head 1 · 0은 closed-loop에서 지시문 정보가 행동으로 가는 필수 통로 (빠지면 B 0.94 → 0.17)이지만, 혼자서는 (층 14 전체로도) 행동을 B로 바꾸지 못함 — 여러 층이 함께 B를 읽어야 함.
- 결과 /outputs/VLA-MI/circuit_tracing/phase47_heads/closed/README.md (+ phase47_heads/README.md 단계 색인).
