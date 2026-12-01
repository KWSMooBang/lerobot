# T039 이해 담당 (VLM) 지시문 token → image patch attention, 층 × head

T038 은 동작 담당 (action expert) 의 attention 을 층 18 × head 8 로 봤다. 이번에는 **이해 담당 (PaliGemma prefix)** 안에서
**지시문 token 하나하나** (예: ▁put ▁the ▁bowl ▁on ▁the ▁stove) 가 앞 카메라 · 손목 카메라의 patch 를 얼마나, 어디를 보는지를
층 18 × head 8 그대로 기록했다. 에피소드는 T038 과 같은 36 개다 (Goal · Spatial · Object 30 task 마다 성공 1 개, 그리고 실패 전부:
G1 i9, G3 i2, G4 i8, O8 i6, S4 i4, S5 i0).

- 코드: 브랜치 `exp/sc-vlm-instr-patch` (`exp/sc-vlm-attn` 에서 분기하고 T038 브랜치를 병합)
  - `scripts/shortcut/analysis/vlm_instr_patch.py`: 재생 (prefix 만) 과 확인
  - `vlm_instr_objmask.py`: 물체 mask (MuJoCo segmentation)
  - `vlm_instr_patch_figs.py`: 그림
- 원본 기록: `/data0/woosung/datasets/VLA-shortcut-exps/cache/t039_vlm_instr_patch/` (2.3 GB, 물체 mask 는 `objmask/`)
- 이 폴더: 1.5 GB (그림 2,687 장 + png 85 + 영상 72)

## 무엇을 기록했나
T035 의 prefix 재생 코드를 그대로 썼다. 입력 · batch 구성 · sub-batch 가 같고, eager attention 이며, hook 은 18 개 VLM 층에 건다.
denoising 은 없으므로 잡음도 없다. 각 호출 (policy call) 에서 다음을 기록했다.

| 이름 | 모양 | 뜻 |
|---|---|---|
| `i2p` | (호출, 18, 8, 지시문 token 수, 512) f16 | 지시문 token (query) → patch (key) attention (softmax 뒤). key 0–255 = 앞 카메라, 256–511 = 손목, 16 × 16 행 우선 |
| `mass` | (호출, 18, 8, token 수, 6) f32 | 그 token 의 attention 을 key 종류별로 더한 값: 앞 카메라 · 손목 · BOS · 지시문 · 상태 · 형식 (template). 합 = 1 |
| `p2i` | (호출, 18, 8, 512, token 수) f16 | 반대 방향: patch → 지시문 token (선택 항목, 저장만 함) |
| `instr_tok` / `instr_pos` / `instr_ids` | | token 문자열 · prefix 안 위치 · id |

## 확인 (`checks.json`, `objmask_check.json`)
- **층 출력이 T028 `vlm_seg` 와 같음**: bit 일치 35/36. 나머지 1 개도 r = 0.99999999 (최대 차이 0.03, f16 한 칸). T035 와 같은 원인으로, 구간 평균 scatter_add 가 비결정적이다.
- **head 평균이 T035 와 같음**: T035 `i2p` 와 최대 차이 1.2e-4 (r = 0.99999998), `p2i` 는 2.4e-4, T035 ③ 전체 행렬의 지시문 행과도 1.2e-4. 차이는 head 별 값을 f16 으로 저장한 반올림 오차다. token 문자열은 36/36 일치.
- **가려진 key 는 정확히 0**: 언어 padding 과 빈 세 번째 카메라 모두 최대 0.0. 행 합 오차는 ≤ 3.2e-3 (bf16 softmax).
- **물체 mask**: 36 개 모두 ctl 변형 (init "keep" = 원래 LIBERO task + 같은 init) 이라, 같은 장면을 다시 만들었다 (set_init_state + 10 step 대기).
  저장된 호출 0 frame 과 방향이 72/72 모두 180° 회전에서 맞았다 (평균 화소 차 Goal · Spatial 2–9). Object suite 는 조명만 달라
  차이가 37–40 이지만 물체 위치 · 모양은 같다 (`logs/objmask_object_lighting_O1.jpg`, `summary/objmask_check.png`).
- GPU: VGI-102 GPU 1 에서 본 실행 393 s + smoke 102 s (모델 load 포함) = **0.14 GPU-h** (상한 0.3). GPU 0 은 쓰지 않았다.
- 디스크: 원본 2.3 GB (/data0), 그림 1.5 GB (/outputs).

## 그림 읽는 법
폴더는 `<suite>/<task>/i<NN>_<결과>/` 이다 (예: `goal/G2/i00_success`). `index.csv` 에는 에피소드마다 지시문 · token · 핵심 호출 · 확인 값이 있다.

**핵심 호출 (key call)**: T038 과 같다. 잡기 (grasp) · 놓기 (release) 가 있으면 시작 · 잡기 직전 · 잡기 · 옮기는 중 · 놓기,
없으면 (G1 서랍 열기, 못 잡은 실패 등) 시작 · 25% · 50% · 75% · 끝이다. 파일 이름의 `cNN_<이름>` 이 호출 번호와 이름이다.

**overlay 칸 하나**: 그 칸 안에서만 색을 정규화한다 (97 백분위 patch = 가장 밝은 색). 그래서 attention 이 약한 칸도 밝게 보인다.
**왼쪽 위 % 를 꼭 같이 보자.** 이 값은 그 token 의 attention 중 이 카메라 256 patch 에 간 몫이다. 0.9% 칸이 밝게 보여도 실제로는 거의 안 보는 것이다.

1. `1_mass_token_layer_head.png`: token 마다 (행) 3 개의 열 지도 (앞 카메라 · 손목 · BOS). 각 지도는 행 = 층 0–17, 열 = head 0–7, 숫자 = % (호출 평균)이다. BOS 는 attention 이 버려지는 곳 (sink) 이다.
   `1b_mass_token_layer.png`: token × 층 요약 (head 평균). 첫 칸 "image" 가 두 카메라를 합친 몫이다.
2. `2_tokenlayer_<카메라>_cNN_<이름>.jpg`: 행 = 층, 열 = 지시문 token (위에 글자). 칸 = 그 token 의 head 평균 attention 을 그 카메라 frame 위에 겹친 것이다.
3. `3_tok<j>_<단어>_<카메라>_cNN_<이름>.jpg`: token 하나의 18 × 8 (층 × head) 칸으로, T038 그림과 같은 모양이다.
   내용 단어 (물체 · 목적지 · 동사 · middle/top 같은 위치어) 는 핵심 호출 5 개, 나머지 (the, on, of, it, up …) 는 호출 0 만 있다.
4. `4_tokenlayer_<카메라>.mp4`: 그림 2 를 호출마다 1 frame 씩 (3 fps) 보여 준다.
5. 실패 폴더에만 있는 그림:
   - `5_diff_vs_success.png`: 같은 task 성공과의 차이 (실패 − 성공, %p, 빨강 = 실패 쪽이 더 큼). token 마다 앞 카메라 · 손목 (전체 호출), 두 카메라 합 (처음 5 호출) 을 보여 준다.
   - `5_side_<카메라>_<j>_<이름>.jpg`: 그림 2 를 성공 (왼쪽) | 실패 (오른쪽) 로 같은 단계에 놓았다.
6. `summary/`
   - `mass_layer_head_mean.png`: key 종류별 몫을 층 × head 로 (36 ep 평균) 그렸다. 행 = 전체 / 명사 / 동사 / 기타 단어 / suite 별.
   - `image_share_std.png`: 두 카메라 몫의 평균과 에피소드 사이 표준편차.
   - `image_share_by_kind_layer.png`: 층별 image 몫 (명사 · 동사 · 기타, suite 별). 선 = 평균, 띠 = 사분위.
   - `grounding_layer_head.png`: **물체 단어가 자기 물체를 보는가** (방법은 아래). 칸마다 log2 lift 이고 0 = 우연 수준이다.
   - `grounding_examples.png`: 성공 30 개의 물체 단어마다, 호출 0 앞 카메라에서 물체 위 attention 이 가장 많은 층의 head 평균 지도. 초록 선 = 물체 mask.
     층을 그렇게 골랐으므로 가장 잘 된 경우를 보여 주는 그림이다.
   - `objmask_check.png`: 단어 → 물체 mask 대응을 저장된 frame 위에 그렸다 (대응이 맞는지 눈으로 확인).
   - `fail_minus_success_all.png`: 실패 6 개 − 성공 (token 평균, 층 × head).
   - `stats.json`: 아래 숫자의 원문.

### 물체를 보는지 재는 방법 (grounding)
- 물체 위치는 **장면 segmentation** 으로 얻었다 (T038 / T035 지도와 비교하는 방법은 쓰지 않았다). 호출 0 장면을 MuJoCo 로 다시 그려 물체마다 각 patch 를 덮는 비율을 구했다.
- 호출 0 에서만 계산했다. 물체 mask 가 정확한 시점이 호출 0 이기 때문이다. 이후에는 팔이 가리고 물체가 움직인다.
- 단어 → 물체 대응은 이름으로 정했다. 예: bowl → akita_black_bowl_1, wine/bottle → wine_bottle_1, bbq sauce → bbq_sauce_1 (tomato_sauce 는 제외).
  middle/top drawer → 그 서랍. 같은 물체가 여럿이면 (Spatial 의 검은 그릇 2 개) task goal 의 물체를 골랐다.
- **lift** = (token 의 카메라 attention 중 물체 patch 에 간 비율) ÷ (물체가 화면에서 차지하는 비율). 1 이면 우연 수준이다.
- 비교 기준은 두 가지다.
  - ① 같은 문장의 기능어 (the, on, …) 가 같은 물체를 보는 lift.
  - ② 같은 token 이 문장 안의 **다른** 물체 (예: "bowl" token 이 접시를) 보는 lift.
- 요약값은 head 마다의 카메라 몫으로 가중 평균했다. attention 을 거의 안 쓰는 head 의 큰 lift 가 결과를 좌우하지 않게 하기 위해서다.

## 결과
**1. 어느 층 × head 가 지시문 단어에게 그림을 보여 주나.**
- 지시문 token 의 attention 중 두 카메라로 가는 몫은 평균 25% 다 (앞 카메라 8%, 손목 17%).
- 층별로 보면 L1 · L3 · L4 · L8 에서 42–43% 로 높고, L9 · L11 · L13 에서 11–14% 로 낮다.
- L0 과 L15–17 에서는 59–64% 가 BOS 로 간다 (sink). 그래서 깊은 층의 지시문 token 은 그림을 거의 직접 보지 않는다.
- head 별로 보면:
  - 손목: L1 H3 (95%), L3 H1 (65%), L4 H7 (63%)
  - 앞 카메라: **L8 H6 (69%)**, L3 H5 (65%), L3 H4 (62%), L5 H4 (54%), L4 H2 (45%, 호출 0 물체 단어에서는 63%)
- 이 칸들은 task · suite 와 무관하게 거의 같다 (`image_share_std.png`).
- 단어 종류별 image 몫은 동사 29%, 명사 26%, 기타 23% 로 큰 차이가 없다.

**2. 물체 단어는 자기 물체를 본다.** 호출 0 에서 측정했다.

| | 앞 카메라 (n = 107) | 손목 (n = 98) |
|---|---|---|
| 물체 단어 → 자기 물체 lift | 12.1 | 4.6 |
| 기능어 → 같은 물체 | 5.5 | 2.3 |
| 같은 token → 다른 물체 | 3.2 | 1.5 |
| 자기 물체 > 기능어 비율 | 94% | 75% |
| 자기 물체 > 다른 물체 비율 | 87% (n = 99) | 74% (n = 89) |

- 이 차이가 가장 큰 칸은 앞 카메라 **L4 H2** (lift 28, 카메라 몫 63%), **L3 H4** (25, 70%), **L8 H0** (30, 49%) 이다.
  층별로는 L8 이 가장 크다 (가중 lift 22).
- `grounding_examples.png` 를 보면 bowl · plate · wine bottle · ketchup · basket 등이 거의 그 물체 patch 에만 모인다.
- 예외는 큰 고정물이다. cabinet (2.7, 오히려 다른 물체 쪽 8.6), wine rack (0.3), wooden, ramekin 이 그렇다.
- 기능어도 우연보다 물체를 많이 본다 (5.5). 일부는 "물체 일반" 을 보는 효과라는 뜻이다. 그래도 자기 물체를 보는 정도가 그 두 배 이상이다.

**3. 실패는 크게 다르지 않다 (n = 6).**
- token 평균 image 몫의 차이는 −2.6 ~ +2.7 %p 이다.
- 6 쌍 모두 같은 방향인 칸은 둘뿐이다: 손목 L15 H1 (+3 ~ +18 %p), BOS L8 H5 (−3 ~ −26 %p).
- 못 잡은 실패 3 개 (G3 i2, G4 i8, S5 i0; T038 에서 동작 담당이 바뀐 그 3 개) 에서 같은 방향인 칸:
  - 앞 카메라 L4 H2 −8 ~ −13 %p (물체를 가장 잘 짚는 head)
  - 지시문 L12 H1 +14 ~ +41 %p
  - 손목 L15 H4 +8 ~ +39 %p
- 하지만 L4 H2 의 차이는 호출 0 에서는 일정하지 않다 (실패/성공 77/77, 35/20, 89/84). 시간이 지나며 생긴 것이므로 원인보다는 행동의 결과로 보인다.

## 한계
- 36 개 에피소드, 실패 6 개뿐이다.
- grounding 은 호출 0 만 쟀다.
- attention 몫만 봤고 value 크기는 보지 않았다. BOS sink 가 큰 층에서는 attention 몫이 정보 흐름과 다를 수 있다 (T035 next 와 같은 한계).
- 단어 → 물체 대응은 이름 규칙으로 정했다 (`objmask_check.png` 로 확인).

## 다시 만들기
```bash
source /workspace/VLA-shortcut-exps-kubectl/env.sh   # $PY
cd <worktree exp/sc-vlm-instr-patch>
logs/run_gpu.sh 를 참고: CUDA_VISIBLE_DEVICES=1 flock /queue/locks/GPU-464336e4-….lock $PY scripts/shortcut/analysis/vlm_instr_patch.py extract
$PY scripts/shortcut/analysis/vlm_instr_patch.py check
OMP_NUM_THREADS=1 $PY scripts/shortcut/analysis/vlm_instr_objmask.py --workers 8
OMP_NUM_THREADS=1 $PY scripts/shortcut/analysis/vlm_instr_patch_figs.py --workers 8
```
