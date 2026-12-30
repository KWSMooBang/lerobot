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
