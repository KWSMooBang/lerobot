# GR00T N1.7 · MolmoAct2 정보 흐름 — 논문용 실험 프로토콜 (T110, 2026-12-31 고정)

T105 (phase43/PROTOCOL.md)와 같은 질문 · 판정 · 통계를 두 model에 적용한다. 결과를 보기 전에 정한 설계이고, 여기 없는 조건은 "탐색"으로 따로 표시한다. 바꿀 때는 §7에 날짜와 이유를 적는다 (git 기록이 사전 등록 증거).

## 0. 사람 결정
- 2026-12-31 00:57 VLA-paper 세션이 전달한 사용자 요청 "GROOT N1.7, MolmoAct2에 대해서 논문에 넣을 정도로 동일하게 분석 프로토콜로 분석해보자 VLA-MI 세션에 넘겨서 진행" → 이 세션 사용자: "1,4,5,6,7번 gpu 사용해서 빠르게 GROOT N1.7, MolmoAct2 분석".
- 01:20 규모: "Goal 과제당 3쌍 · 10 ep" (Goal train follow 쌍을 A 과제당 최대 3쌍, compose · Object · Long은 follow 전부, 조건당 10 episode).
- 01:20 GR00T processor: 사용자가 Cosmos-Reason2-2B 접근을 승인받음 → 비교 결과 §1.
- 01:20 git: 평소처럼 lab/vla-mi에 commit · push.
- 01:35 구조 차이 항목 (사용자 "모델 구조가 달라서 적용하기 어렵거나 적용 방향이 반대인거는 나한테 물어봐"):
  - MolmoAct2 이미지: "image 부분이 완전히 동일함으로 보이고 activation patching으로 text를 영역별로 나눠서 patching" → 이미지 영역은 N/A + bit 단위 확인, text를 instr / setup / state / tail로 나눠 충분 · 필요.
  - E3 이동 단계: MolmoAct2는 post query ← 지시문 쪽 key (LLM 창별), GR00T는 vl self-attention의 이미지 query ← text key만.
  - GR00T 층 창 · K vs V: "이 두 축은 GR00T N/A" (두 번 물음, 같은 답). DiT가 vl 출력 한 벌만 읽고 K/V도 DiT projection이라 VLM 쪽 대응이 없음.
  - GR00T residual scan: "T105와 같은 방식" (두 번 물음, 같은 답) — DiT가 읽는 지시문 단어 vl token은 A로 고정, B residual을 backbone 층 s부터. 주 경로 (지시문 단어 직접 읽기)를 막고 보조 경로 (tail · vl 이미지)로 넘어가는 지점만 잰다고 표에 적는다.
- GPU: 1 · 4 · 5 · 6 · 7. GPU 1은 40 GB를 비워 둔다 (π0.5 학습 대비), 다른 GPU는 15 GB 여유 (VLA-paper 요청).

## 1. model · 재현
| model | checkpoint | 입력 | chunk · replan | denoising |
|---|---|---|---|---|
| MolmoAct2 | allenai/MolmoAct2-LIBERO (4 suite 함께 학습한 하나, fp32, norm_tag libero) | 정면 · 손목 이미지 + "The task is to {지시문}. The setup is … state … Given these, …" | 10 (n_action_steps 10, T096) | 10 step |
| GR00T N1.7 | nvidia/GR00T-N1.7-LIBERO/{suite} (suite마다, rev 6585403) | agentview · wrist 이미지 + 지시문 (Qwen3-VL chat template) | 16 (T097) | 4 step |
- GR00T backbone processor: gated Cosmos-Reason2-2B (rev 9ce19a19) 대신 Qwen3-VL-2B-Instruct (rev 89644892) 파일을 쓴다. 2026-12-31 비교: tokenizer.json · vocab · merges · preprocessor_config · video_preprocessor_config · chat_template · tokenizer_config · config · generation_config 9개 파일이 sha256까지 같고, 같은 프롬프트와 이미지 2장에서 processor 출력 (템플릿 문자열, input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw)이 모두 같다 → 공식 입력과 같음.
- 보고 수치 (재현 표에 나란히 적을 것; 2026-12-31 조회):
  - GR00T N1.7: Isaac-GR00T examples/LIBERO/README.md 표 — Spatial 195/200 · Goal 195/200 · Object 197/200 · Long 189/200 (합 776/800 = 97.0%, 평균은 페이지에 없음 · 직접 계산). 페이지의 % (97.65 · 97.5 · 98.45 · 94.35) 는 자기 count와 맞지 않음 → count를 씀. suite별로 같은 설정으로 fine-tune (base nvidia/GR00T-N1.7-3B, 20K step, batch 640); 예시 eval은 n_action_steps 8 · max steps 720 (우리 T097 설정 16 · suite 기본과 다름). 표의 행이 HF nvidia/GR00T-N1.7-LIBERO의 어느 하위 폴더인지는 명시되지 않음 (예시는 libero_10). lerobot docs/source/groot.mdx의 95 / 100 / 98 / 93은 nvidia/gr00t17-lerobot-libero_*-640 (다른 checkpoint).
  - MolmoAct2: arXiv 2605.02881 PDF (13쪽짜리 파일, 본문 쪽 번호 21–22) Table 8 원문 — "MolmoAct2 97.8% 100.0% 97.8% 93.2% 97.2%" (Spatial · Object · Goal · Long · Average; Ai2 블로그 97.2와 같음). 같은 표의 "GR00T N1.7 (NVIDIA et al., 2025) 97.7% 97.5% 98.5% 94.4% 97.0%", "π0.5 98.8% 98.2% 98.0% 92.4% 96.9%". checkpoint (4.3.1절): "The MolmoAct2-LIBERO checkpoint is fine-tuned on the full LIBERO training mixture, combining the Spatial, Object, Goal, and Long suites … 10-step action chunk … best-performing checkpoint, which occurs at 40K updates". episode 수: 6.4절 "Averaged across all suites and 2,000 rollouts" (= suite당 500, 과제당 50으로 읽힘; 명시는 아님). depth gate는 Think 모델만 (우리 checkpoint는 depth gate 없음, 확인 depth_free).
- 재현: suite마다 10 과제 × 50 init (0–49), 과제 원래 지시문 (run_eval C0, seed 7, suite 기본 max steps), T090과 같다. 보고 수치와 나란히 적는다.

## 2. 쌍
- 후보: T105와 같은 것 — phase30 Goal train 90 · compose 35 · Object 50, LIBERO-Long 후보 18 (phase43 long_root/pairs.csv).
- 선별 (init 0–9): B 지시문만 A 장면에서. B ≥ 8/10이면 follow (phase26_pairs 분류). model마다 따로 선별하고, π0.5 집합과 겹치는 쌍 수를 보고한다.
- Goal train 상한: 90쌍을 고정된 무작위 순서 (random.Random(110).shuffle, 두 model 공통)로 늘어놓고, A 과제마다 그 순서에서 앞의 follow 3쌍을 쓴다 (3쌍 미만이면 전부). 두 model이 같은 순서를 써서 겹침이 최대가 되게 한다.
- 본 실험 init 10–19, residual held-out init 20–29. 모든 조건이 같은 init을 쓴다. 선별된 쌍은 결과와 무관하게 모두 보고한다.

## 3. 판정 · 지표 · 통계 (T105와 같음)
- episode 결과: B > A > 다른 학습 목표 > none. 주 지표: 쌍별 B 비율 (10 episode)의 쌍 평균, 집합별. base_A · base_B와 함께 보고. 보조: 정규화 효과 (÷ 그 쌍의 base_B B 비율).
- 쌍 → episode 계층 bootstrap 10,000, 95% percentile. base_B 대비 짝지은 Wilcoxon, family별 Holm. "효과 없음" = B 비율 CI 상한 < 0.05. "거의 충분" = 정규화 효과 CI 하한 ≥ 0.8. phase43_stats.py를 그대로 쓴다.

## 4. 영역 (patch 단위)
action 생성부의 cross-attention은 context 쪽에 위치가 없으므로, patch된 context = 기준 run의 영역 밖 token + 다른 run의 영역 안 token (길이가 달라도 됨, T096 / T097).
- MolmoAct2 (LLM 36층 K/V를 expert 36 block이 읽음): text (user turn 전체) = 지시문 앞 (user 머리말 · "The task is to", causal이라 A · B에서 같음) + instr (지시문 단어) + post (지시문 단어 뒤 전부: "." · setup 문장 · state · control mode 문장 · 질문 · assistant 머리말). post = setup (post에서 state · tail을 뺀 나머지, "." 포함) + state (state token) + tail ("Given these"부터 끝, 질문 + assistant 머리말). T096의 post는 "."을 뺀 것이었다 (1 token 차이). 이미지 (Image 1 정면 198, Image 2 손목 198)는 텍스트 앞이고 causal이라 A · B에서 K/V가 같다 → 이미지 영역은 N/A (모든 층에서 bit 단위로 같음을 확인하고 job은 돌리지 않는다; 사람 결정 01:35).
- GR00T (backbone L16 특징 → 4층 vl self-attention → DiT cross block 16개, 짝수 block; 0 · 4 · …는 비이미지 token, 2 · 6 · …는 이미지 token을 읽음): vl 단계의 img_front (agentview 64) · img_wrist (64) · img · instr · tail (<|im_end|>\n) · wrap · text (비이미지 전체). feat 단계 (L16 특징을 바꾼 뒤 vl self-attention을 다시 돌림): feat_instr · feat_text.

## 5. 조건 (model마다)
이름의 규칙은 T105와 같다: kv_<r> 충분 (나머지 A), nec_<r> 필요 (나머지 B, r만 A), rs_<r> resample (나머지 B, r은 지시문 C), rot_<r> 무작위 방향 (r = A + (B − A)Q, 고정 Q, seed 1), 창은 층 (MolmoAct2) · cross block (GR00T).
- resample C: Goal · Object는 suite의 다른 학습 지시문, Long은 그 장면의 LIBERO-90 지시문 (phase43 _pool / _pool_long), episode마다 random.Random("105:<init>").
- rot: 위치가 맞는 영역만 — 같은 token 수 쌍만 (MolmoAct2 post는 token 수가 같아도 지시문 길이가 다르면 RoPE 위치가 밀리므로 같은 token 수 쌍만; GR00T 이미지는 모든 쌍, text는 같은 token 수 쌍만).

### MolmoAct2
- E0: base_A, base_B
- E1: kv_text, kv_instr, kv_post, kv_setup, kv_state, kv_tail; nec_instr, nec_post, nec_setup, nec_state, nec_tail; rs_instr, rs_post; rot_post, rot_instr (같은 token 수 쌍)
- E2 (post, 모든 step): kv_post_L0-8 · L9-17 · L18-26 · L27-35 · L19-24 (T096 attention 띠) · ge18 · ge27; nec_post_L18-26 · L19-24 · L18-35
- E4: k_post, v_post, pre:kv_post, post:kv_post, kv_post@s{k}-{k} (k = 0…9), kv_post@s{k}-9 (k = 1…8)
- E3 (LLM 안의 이동, post query ← 지시문 쪽 text key = user turn에서 post 앞 token, A run의 K/V로 고정): frzT_post_{w}, openT_post_{w}, w = L0-8 · L9-17 · L18-26 · L27-35. 모든 층을 고정하면 post K/V가 A와 bit 단위로 같다 (확인만, job 없음).
- E3r (같은 token 수 쌍): 지시문 단어 residual을 B로 층 s 입력부터, e+1 입력에서 A로; expert가 읽는 지시문 단어 K/V는 A로 고정. s-scan res_instr_s{s}_e35, s = 0 · 3 · … · 30. ℓs = s0_e35 B 비율의 0.8배 이상인 가장 큰 s. held-out (init 20–29): base_B · s0_e35 · s{ℓs}_e35 · s{ℓs}_e{e}, e ∈ {6, 10, 14, 18, 22, 26, 30}, e ≥ ℓs. ℓe = held-out s0_e35의 0.8배 이상인 가장 작은 e.
- 손목 경로 (T105 exp 5): 이미지가 지시문을 실을 수 없으므로 N/A.

### GR00T N1.7
- E0: base_A, base_B
- E1: vl_img, vl_front, vl_wrist, vl_text, vl_instr, vl_tail, vl_wrap, nec_front, nec_wrist, nec_instr, rs_img, rs_text, rot_img, rot_text (같은 token 수 쌍), feat_instr, feat_text
- E2 (층 창) · K vs V: N/A (사람 결정 01:35). DiT cross block 16개가 vl 출력 한 벌을 읽고 K/V도 DiT projection이라, π0.5 · MolmoAct2의 "어느 VLM 층의 K/V를 읽나 / key와 value 중 무엇이 싣나"에 대응하는 것이 없다.
- E4: pre:vl_all, post:vl_all, vl_all@s{k}-{k} (k = 0…3), vl_all@s{k}-3 (k = 1, 2)
- E3 (vl self-attention 안의 이동, 이미지 query ← text key를 A로 고정): frzT_img_V{l}, openT_img_V{l}, l = 0…3. backbone은 causal이고 이미지가 앞이라 L16 이미지 특징이 A · B에서 같다 (bit 단위 확인). 모든 vl 층 고정 = vl 이미지 token이 A와 같음 (확인만).
- E3r (같은 token 수 쌍; 사람 결정 01:35 "T105와 같은 방식"): 지시문 단어 residual을 B로 backbone 층 s 입력부터 L16까지; DiT가 읽는 지시문 단어 vl token은 A로 고정 (그 밖의 token만 B 정보를 옮길 수 있음 = 보조 경로만 잼). s-scan s = 0 · 2 · … · 16 (16 = vl self-attention 입력에서만 B). ℓs · held-out e-scan 규칙은 MolmoAct2와 같고 e ∈ {2, 4, …, 14}.
- 손목 경로: E1에서 vl_img 또는 vl_wrist가 "효과 없음"이 아니면 vl self-attention 안의 frz_WA · frz_WT · frz_AT를 더한다 (그렇지 않으면 N/A).
  - 12-31 07:38 판정: train 25쌍에서 vl_img B 0.072 [0.004, 0.164], vl_wrist B 0.032 [0, 0.092] (쌍 단위 bootstrap 10k): 둘 다 CI 상한 ≥ .05라 "효과 없음"이 아님 → 더함 (E3, 쌍마다 3 job). 정의 (T105와 같음): vl 층 4개 모두에서 query 무리가 A run의 key 무리 K/V를 읽고 (그 밖의 key는 자기 run = B), DiT는 그 run의 손목 vl token을 읽는다 (나머지 A). frz_WA: 손목 ← front, frz_WT: 손목 ← text (이미지가 아닌 token 전부, frzT_img와 같은 정의), frz_AT: front ← text. frz_WTA는 돌리지 않음 (손목 vl token이 A와 같아짐: 아래 확인 0.003).

## 6. 확인 (bit 단위, 본 실험 전)
- 자기 자신 source patch (B := A) = 패치 없음 궤적.
- 모든 영역을 B에서 = base_B 궤적 (MolmoAct2: kv_all, GR00T: vl_all + feat_all).
- 영역의 합집합 = 전체 (token 위치 검사).
- Q = I 회전 = kv_<r>, C := B resample = 모든 영역 B.
- 구조상 0 (MolmoAct2 이미지 K/V, GR00T L16 이미지 특징)이 A · B에서 bit 단위로 같음.

- 구현 (other_models/patch_p48.py, loaders.py가 spec "p48": true일 때 씀): 각 model의 생성 경로를 그대로 돌리고, patch하는 denoising step에서 action 생성부가 읽는 context만 바꾼다 (GR00T: DiT forward를 감싸 vl token · image mask를 바꿈; MolmoAct2: action expert의 forward_with_context를 감싸 층별 K/V · mask를 바꿈). context는 token 집합 (기준 run의 영역 밖 + 원천 run의 영역 안). 원천 영역은 기준 run의 그 영역 자리에 같은 순서로 놓는다 (길이가 같으면 그 위치, 연속 조각 수가 같으면 조각마다 펼침) → 자기 자신 patch가 패치 없음과 bit 단위로 같다. rot의 Q: MolmoAct2는 층마다 key seed 1+10⁶ · value seed 1, token의 K / V 벡터 전체 (KV head 8개 × 128; expert의 context projection이 벡터 전체를 읽음); GR00T는 vl token 하나에 seed 1 (DiT가 K · V를 같은 token에서 만듦). 회전은 fp32 (autocast 끔).
- 확인 결과 (2026-12-31, 쌍 ga2b3 (지시문 token 9 / 9) · ga0b3 (7 / 9), policy 호출 2번씩, check/<model>_<pair>/patch_log.json):
  - GR00T: 패치 없음 = 원래 get_action, 자기 patch (front · wrist · instr), all ← B = base_B, base B 패치 없음 = base_B, img ∪ text = base_B, front ∪ wrist = vl_img, feat all ← B = base_B, steps 없음 = A, edges 없음의 E 이미지 = vl_img, C := B의 rs_text = base_B, resid s0–끝 = base_B, resid s16 = feat_instr: 모두 max|Δ| 0. L16 이미지 · wrap 특징 A = B (0). vl 층 4개 모두 고정한 E의 이미지 vl token은 A와 상대 0.003–0.004 (bf16 재계산 수준). Q = I rot = vl_instr: 0.0024 / 0 (fp32에서 a + (b − a)가 b와 1 ulp 다른 것이 bf16 DiT에서 커짐).
  - MolmoAct2 (sdpa, depth gate 없음): 패치 없음 = 원래 predict_action_chunk, 자기 patch (instr · setup · state · tail), base B = base_B, pre ∪ instr ∪ post = kv_text, setup ∪ state ∪ tail = kv_post, steps · layers 없음 = A, k만 자기 patch = A, edges 없음의 E post = kv_post, C := B의 rs_post = base_B, resid s0–끝 = base_B: max|Δ| 0. all ← B = base_B · img ∪ text = base_B는 같은 token 수 쌍 0, 다른 쌍 1.2e-7 (prompt가 padding으로 같은 길이 489라, 가려진 padding token 수가 달라짐). 자기 자신 K/V로 모든 층 edge 고정 = B (상대 6.6e-7). 이미지 K/V A vs B: 같은 token 수 쌍 0, 다른 쌍 최대 8.6e-4 abs (padding 위치가 달라 생기는 fp 차이; 상대값은 다음 확인부터 기록). Q = I rot = kv_instr: 1.2e-7.
- 손목 경로 edge 추가 뒤 확인 (12-31 07:36, 같은 두 쌍, check/groot_<pair>_frzW/): 앞의 확인 값 22개 (ga2b3) · 19개 (ga0b3)가 모두 같은 값 (edges 기본 경로가 그대로임). q img · k text를 명시 = 기본 edges: 0. 층 없는 손목 edge의 손목 = vl_wrist: 0. 손목 ← text ∪ front를 모든 층에서 고정한 손목 vl token vs A: 상대 0.0029–0.0032, front ← text ∪ 손목 고정한 front vs A: 0.0025–0.0029 (모든 이미지 고정 0.003–0.004와 같은 bf16 재계산 수준). 참고: 손목 ← text만 고정한 손목은 B와 상대 0.55–0.66, front ← text만 고정한 front는 A와 0.27–0.34 차이 (다른 카메라를 거쳐 지시문 정보가 들어올 수 있음).

## 7. 변경 · 진행 기록
- 12-31 01:04 선별 (두 model × 193 후보) + 재현 (두 model × 4 suite × 500) 시작: phase48_models.py run, slots 1:2,4:2,5:1,6:2,7:3. GR00T Spatial · Long 가중치 내려받는 중.
- 12-31 01:50 Goal train 상한의 순서 · 함수: scripts/shortcut/circuit/phase48/phase48_models.py:train_order (random.Random(110).shuffle, 정렬된 90개 id에서), 선별 규칙 phase48_paper.selected_pairs (import 가능; VLA-paper가 π0.5의 상한 적용 수치를 CPU에서 계산할 때 씀).
- 12-31 01:56 runner를 하나로 합쳐 다시 시작 (PGID 1367494 종료 → PID 1536931, run2.log): 우선순위 select → paper (선별이 끝난 쌍의 본 실험, 10분마다 다시 찾음) → repro → 상한 밖 Goal train 선별 (맨 끝). slots 1:2,4:3,5:3,6:2,7:3. 시작 시 남은 job select 315 · paper 2,103 (GR00T 24쌍 · MolmoAct2 25쌍까지) · repro 80. 지시문 token 수는 각 model tokenizer로 (MolmoAct2 " "+지시문, GR00T 지시문만) 셈 — patch_p48 영역과 같음 (ga2b3 9/9, ga0b3 7/9 확인).
- 12-31 02:00 runner 다시 시작 (PID 1557929, run3.log): feeder가 10분마다 phase48_paper를 다시 읽고, E3r held-out job (phase48_paper.res_plan · ho_jobs: 선별이 끝나고 같은 token 수 쌍의 s-scan이 모두 끝나면 ℓs를 정해 init 20–29의 base_B · s0_끝 · sℓs_끝 · sℓs_e{e}, e ≥ ℓs) 도 넣음. ℓs = 쌍 평균 B 비율이 s0의 0.8배 이상인 가장 큰 s (T105와 같음; s0이 0이면 e-scan 없음). GR00T ℓs = 16이면 (vl self-attention 입력에서만 B여도 s0 수준) e-scan 없음.
- 12-31 07:38 GR00T 손목 경로 (frz_WA · frz_WT · frz_AT) 추가 (§5 판정): patch_p48 edges에 q · k (영역 또는 영역 목록) 추가, phase48_paper GR00T E3에 세 조건. runner는 그대로 (feeder가 다시 읽음; 새 job은 이미 큐에 있는 paper job 뒤에 들어감). 같은 시점 처리량 시간당 약 133 job, 남은 job 약 4,150 (상한 밖 Goal train 선별 포함).
- 01-01 21:04 GR00T E3r s-scan 끝 (같은 token 수 8쌍 × s = 0 · 2 · … · 16, 본 실험 init 10–19): 쌍 평균 B 비율 s0 0.0125 (80 ep 중 1) · s2 0.0125 · s4 0 · s6 0.0125 · s8 0.0125 · s10 0 · s12 0 · s14 0.025 · s16 0.0125. 규칙대로 ℓs = 16 (0.8 × 0.0125 = 0.01 이상인 가장 큰 s) → "ℓs = 16이면 e-scan 없음". feeder가 held-out 24 job (8쌍 × base_B · res_instr_s0_e15 · res_instr_s16, init 20–29) 을 넣음. 참고: s0부터 거의 0이라 ℓs 자체는 잡음으로 정해진 값 — "s0이 0이면 e-scan 없음" 으로 읽어도 e-scan 없음은 같고, 차이는 held-out 24 job (s0 ≈ 0 확인) 이 더 돈다는 것뿐. 해석: DiT가 읽는 지시문 단어 vl token을 A로 두면 나머지 token (이미지 등) 은 B 지시문 정보를 거의 옮기지 않음 (vl_text 0.66 · vl_img 0.07과 맞음).
- 01-02 02:38 MolmoAct2 E3r s-scan 끝 (같은 token 수 12쌍): s0 0.783 · s3 0.808 · s6 0.783 · s9 0.750 · s12 0.742 · s15 0.633 (0.809배) · s18 0.075 · s21 0.050 · s24–30 0 → ℓs = 15 (0.8 경계). feeder가 held-out 84 job (12쌍 × base_B · s0_e35 · s15_e35 · s15_e{18, 22, 26, 30}) 을 넣음.
- 01-02 03:00 molmoact2 ga4b7 kv_post@s4-4 (12-31 GPU 6 메모리 경합 retry 1) 재실행 ok (GPU 5). 01-02 06:30 runner 끝: 5,162 ok, 실패 0 (run3.log; 선별 일부 · 재현은 stage1 · run2).
- GR00T frz_WA · frz_WT · frz_AT patch log 점검 (42쌍 × 3): 호출 = patched (> 0), spec edges = vl 층 0–3 · q / k가 정의대로 (WA: img_wrist ← img_front, WT: img_wrist ← text, AT: img_front ← text), patch = img_wrist ← E, context 길이가 vl_wrist와 같음, 10 ep. 불일치 0.
- 01-02 07:10 분석: phase48_paper.py summary · stats (두 model, 10,000 draws), phase48_models.py summary (재현 · 선별), 새 phase48_tables.py (재현 표 + Wilson, π0.5 T105 follow 106쌍과의 겹침, residual 곡선 · ℓe, E3 보조 비교 = 같은 읽기 집합 조건 대비 (GR00T frz_W* → vl_wrist, frzT / openT_img → vl_img; MolmoAct2 frzT / openT_post → kv_post; T105 secondary와 같은 방식), model × 집합별 표) → /outputs/VLA-MI/circuit_tracing/phase48_models/{README.md, tables.md}.
  - MolmoAct2 held-out (init 20–29): s0_e35 0.825, s15_e18 0.067 · e22 0.367 · e26 0.692 · e30 0.650 · e35 0.633 → 규칙 (held-out s15_e 이 s0_e35의 0.8배 이상인 가장 작은 e) 으로 ℓe = 26. 주의: held-out s15_e35부터 0.77배로 0.8 아래이고 e26 (0.84배) · e30 (0.79배) · e35 (0.77배) 가 잡음 범위 — README에 적음.
  - GR00T held-out: s0_e15 0.025 · s16 0.013 (base_B 0.90) — 보조 경로 없음 확인.
- 01-02 10:10 보조 (결과를 본 뒤): 두 model의 Goal train 30쌍 (모두 π0.5 T105 follow 88쌍 안)에서 π0.5 본 실험 (init 10–19) 값을 같은 통계 (쌍 → episode bootstrap 10,000, seed 105)로 다시 계산 → phase48_pi05_same_pairs.py, /outputs/VLA-MI/circuit_tracing/phase48_models/pi05_same_pairs.csv. kv_img 0.940 · 손목만 B 0.763 · 손목만 A 0.067 · kv_text 0.017 · L12–15 0.740 · V만 0.833 · 잡기 전 / 뒤 0.617 / 0.053 · step 5–9 0.893 · 8–9 0.097 · frzT L4–7 0.090. 88쌍 값과 거의 같고, 잡기 전만 0.46 → 0.62로 쌍 집합에 따라 달라짐. Notion 정리 페이지의 세 model 비교표에 씀.
