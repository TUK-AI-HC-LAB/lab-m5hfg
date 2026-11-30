# W49 Simple3D — 특징 집계 대표점 앞부분을 평활화에 재사용

## 질문과 가설

MiniShift `capsule`에서 특징 집계용 4,096점을 고른 결과 중 **앞 1,024점**을 점수 평활화용 대표점으로 재사용하면, 별도 평활화 FPS 호출을 없애면서 탐지 성능을 유지할 수 있는가?

**혼합 샘플러의 앞 1,024점을 Simple3D 평활화에 쓰는 C 조건은 우리 실험에서 정하고 검증한 적용 설정임.** 앞부분 재사용 원리 자체는 [FlashFPS의 FPS-Cache](https://arxiv.org/html/2604.17720#S3.SS3)에 이미 있음. FlashFPS는 같은 시작점·거리·동점 처리 규칙을 사용한 **정확한 FPS**가 계층적으로 재사용될 때 앞부분 일치를 이용함. 그러나 현재 Simple3D의 특징 집계 4,096점은 후보 25%에서 2,048점만 FPS로 고른 뒤 나머지를 채운 **혼합 샘플러** 결과임. 이 앞부분을 평활화에 쓰면 원본 점군에서 독립 실행한 FPS와 같은 점이 된다고 보장되지 않음. 따라서 C 조건은 **FlashFPS의 무손실 캐시 재현이 아니라 Simple3D의 평활화 대표점 선택을 바꾼 적용 실험**임.

## 실험 조건

- 데이터: MiniShift `capsule`, 정상 학습 54개, 테스트 정상 10개·불량 120개. 각 샘플은 50만 점.
- 고정: GPU KD-tree·FPFH·특징 집계용 혼합 샘플러·정상 메모리뱅크·12점 이웃 평균·점수 보간·최종 상위 80점 평균. 세 조건의 메모리뱅크 SHA-256은 `31572d549f27bda4a85e143e70b6bb220917954f9451f3a019766f8cfc65339b`로 같음.
- 변경: **평활화용 1,024점의 선택 방법만** 아래 A/B/C로 비교. A·B는 동일 세션의 이전 반복 비교 1회차이고 C는 새 실행. A/B의 두 번째 반복은 기존 [반복 비교 결과](../source/results/capsule_smoothing_repeated_ab_20261128/comparison.csv)에 따로 있음.

| 조건 | 평활화용 1,024점 | 별도 평활화 FPS |
|---|---|---|
| A. 기존 FPS | 원본 50만 점에서 PointNet2 FPS로 1,024점 | 있음 |
| B. 무작위 채움 | 동일 후보에서 256점 FPS + 768점 무작위 채움(시드 43) | 있음 |
| C. 앞부분 재사용 | 특징 집계용 혼합 4,096점 결과의 앞 1,024점 | **없음** |

### 먼저 확인한 앞부분 일치 조건

정상 0·4번과 불량 125·129번, 총 **4개 점군**에서 확인함.

| 비교 | 결과 |
|---|---|
| 원본 FPS 4,096점의 앞 1,024점 vs 원본 FPS 1,024점 | 4개 점군 모두 인덱스 순서 **완전 일치** |
| 혼합 샘플러 4,096점의 앞 1,024점 vs 원본 FPS 1,024점 | 4개 점군 모두 **불일치**. 동일 위치 인덱스 수는 각각 7·1·4·2개/1,024개 |

이 검사는 원본 FPS의 앞부분 재사용 가능성을 보이는 표본 검증이지 전체 입력에 대한 실행 검증은 아님. 현재 C가 A와 동일한 대표점을 쓰지 않는다는 사실은 분명함. [검증 원시 JSON](../source/results/capsule_smoothing_cache_20261129/prefix_check.json) · [검증 코드](../source/check_simple3d_fps_prefix.py)

## 캡슐 전체 결과

AUROC·AP는 %, 시간은 ms/샘플. 추론 시간은 특징 추출과 점수 계산을 포함하며 입력 로딩·결과 저장·평가 지표 계산은 제외함.

| 조건 | 물체 AUROC | 포인트 AUROC | 포인트 AP | 특징 집계 FPS | 평활화 FPS 또는 캐시 조회 | 평균 추론 |
|---|---:|---:|---:|---:|---:|---:|
| A. 기존 FPS | 93.167 | **81.843** | 22.302 | 124.02 | 241.17 | 2,396.87 |
| B. 무작위 채움 | 92.333 | **82.445** | 20.543 | 121.24 | 17.02 | 2,158.30 |
| C. 앞부분 재사용 | **95.417** | 81.445 | **23.369** | 111.00 | **0.17** | **1,871.23** |

- **C−A:** 물체 AUROC **+2.250%p**, 포인트 AUROC **−0.398%p**, 포인트 AP **+1.067%p**. 별도 평활화 FPS 계측은 **−241.00ms/샘플**, 평균 추론 계측은 **−525.64ms/샘플**.
- **C−B:** 물체 AUROC **+3.084%p**, 포인트 AUROC **−1.000%p**, 포인트 AP **+2.826%p**. 별도 평활화 FPS 계측은 **−16.85ms/샘플**, 평균 추론 계측은 **−287.07ms/샘플**.
- A/B와 C는 **서로 다른 실행 시점**이므로 평균 추론 차이 전체를 캐시 효과로 귀속하지 않음. 직접 확인된 것은 C에서 **두 번째 FPS를 실제로 호출하지 않아** 해당 단계가 약 0.17ms의 캐시 반환으로 바뀐 점임. GPU·CPU 상태와 다른 단계 시간은 세션 간 달라질 수 있음.
- `hard` 결함에서 물체 AUROC는 A/B **84.50%**, C **90.75%**였지만, `medium` 포인트 AUROC는 A **87.75%**, B **87.21%**, C **85.61%**였음. 평균만으로 모든 난이도에서 우수하다고 말하지 않음.

대표 사례의 물체 점수도 변함: 정상 4번 A/B/C **7.925/4.198/4.425**, 불량 125번 **12.651/8.679/15.657**, 불량 129번 **90.291/4.939/113.257**. 사례의 숫자만으로 결함점 위치가 더 잘 맞았다고 해석하지 않고, 포인트 지표와 점수맵을 함께 봐야 함.

## 해석과 한계

이번 결과는 **같은 정상 메모리뱅크 아래에서 평활화용 점을 재사용하는 C가 캡슐 한 범주에서 물체 AUROC와 AP를 높이고 별도 FPS 시간을 제거했다**는 근거임. 그러나 포인트 AUROC는 A/B보다 낮고, C는 원본 FPS와 선택점이 달라 *FlashFPS가 증명한 무손실 FPS-Cache*가 아님. 이 결과를 FlashFPS 논문의 동일 성능 보장이나 다른 제품으로 일반화하면 안 됨.

다음 검증은 (1) C와 A/B를 실행 순서가 바뀐 동일 세션에서 반복해 전체 시간 차이의 재현성을 확인하고, (2) 다른 MiniShift 카테고리에서 같은 메모리뱅크 고정 비교를 수행하며, (3) 낮아진 포인트 AUROC가 특정 결함 위치에서 발생하는지 점수맵으로 확인하는 것임. 연구 아이디어의 신규성은 별도로 선행연구와 비교해야 함.

## 재현 근거

- [새 실험 코드](../source/run_simple3d_smoothing_cache_prefix.py) · [캐시 어댑터](../source/simple3d_smoothing_cache_prefix.py) · [실행 스크립트](../source/run_simple3d_smoothing_cache_prefix.sh)
- [C 완료·소스 해시·조건 검증](../source/results/capsule_smoothing_cache_20261129/verification.json) · [C 요약](../source/results/capsule_smoothing_cache_20261129/gpu_kdtree/minishift/capsule/summary.json) · [C 단계별 시간](../source/results/capsule_smoothing_cache_20261129/gpu_kdtree/minishift/capsule/stage_summary.csv) · [C 샘플별 점수](../source/results/capsule_smoothing_cache_20261129/gpu_kdtree/minishift/capsule/test_timings.csv)
- [A 원시 결과](../source/results/capsule_smoothing_repeated_ab_20261128/round1/original/gpu_kdtree/minishift/capsule/summary.json) · [B 원시 결과](../source/results/capsule_smoothing_repeated_ab_20261128/round1/random/gpu_kdtree/minishift/capsule/summary.json) · [동일 메모리뱅크의 해시](../source/results/capsule_smoothing_repeated_ab_20261128/round1/original/gpu_kdtree/minishift/capsule/environment.json)
