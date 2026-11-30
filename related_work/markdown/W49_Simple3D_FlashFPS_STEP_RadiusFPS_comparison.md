# W49 Simple3D 캡슐: FlashFPS·STEP·RadiusFPS 조합 비교

## 비교 기준

MiniShift `capsule`의 정상 학습 54개, 테스트 130개, RTX 5080 결과임. 표의 추론 시간은 테스트 점군 **1개당 평균 ms**이며, 특징 추출과 이상 점수 계산을 포함하고 입력 로딩·결과 저장·지표 계산은 제외함. AUROC·AP는 %이고 높을수록 좋음. 별도 날짜에 실행한 행이 섞여 있으므로, 표의 시간 차이를 각 알고리즘 하나의 인과 효과로 해석하지 않음.

여기서 ‘공식 FlashFPS’는 공개 FPS-Prune 함수를 원본 입력 순서의 앞 25% 후보에 적용한 방식이고, ‘수정 혼합 FPS’는 **전체에서 무작위로 고른 25% 후보 → 2,048점 FPS → 나머지 2,048점 순서 채움** 방식임. 둘은 같은 알고리즘으로 취급하지 않음. STEP은 FPFH 이웃 탐색에, RadiusFPS는 평활화용 1,024점 선택에 적용함.

## 실행 완료 결과

| 조건                      | 특징용 대표점                   | FPFH 이웃 탐색             | 평활화용 대표점        | 평균 추론 (ms/점군) | 물체 AUROC (%) | 포인트 AUROC (%) | 포인트 AP (%) | 원시 결과                                                                                                                                    |
| ----------------------- | ------------------------- | ---------------------- | --------------- | ------------: | -----------: | ------------: | ---------: | ---------------------------------------------------------------------------------------------------------------------------------------- |
| 공식 FlashFPS만            | 공식 FlashFPS               | GPU KD-tree            | 공식 FlashFPS     |      1,923.76 |       62.833 |        66.814 |      4.376 | [결과](../../method12/source/results/capsule_gpu_kdtree_flashfps_20261109/gpu_kdtree/minishift/capsule/summary.json)                                   |
| 수정 혼합 FPS만              | 무작위 후보 혼합 FPS             | GPU KD-tree            | 기존 전체 점군 FPS    |      2,097.71 |       93.167 |        81.843 |     22.302 | [결과](../../method12/source/results/minishift_hybrid_fps_20261112/hybrid/gpu_kdtree/minishift/capsule/summary.json)                                   |
| 수정 혼합 FPS + STEP        | 무작위 후보 혼합 FPS             | STEP                   | 기존 전체 점군 FPS    |      1,608.19 |       93.167 |        81.818 |     22.301 | [결과](../../method12/source/results/capsule_step_flashfps_e2e_20261114/step/gpu_kdtree/minishift/capsule/summary.json)                                |
| 공식 FlashFPS + RadiusFPS | 공식 FlashFPS               | GPU KD-tree            | 자체 구현 RadiusFPS |      1,888.84 |       65.417 |        66.801 |      4.737 | [결과](../../method12/source/results/capsule_flash_feature_radius_smooth_20261130/gpu_kdtree/minishift/capsule/summary.json)                           |
| 수정 혼합 FPS + RadiusFPS   | 무작위 후보 혼합 FPS             | GPU KD-tree            | 자체 구현 RadiusFPS | **1,912.74**¹ |       93.167 |        81.843 |     22.302 | [교차 반복](../../method12/source/results/radiusfps_repeated_ab_capsule_20261130/summary.json)                                                           |
| 혼합 FPS + skip128 + Morton AABB·Radix STEP + 1차 인덱스 보간 | 무작위 후보 혼합 FPS + FPS 갱신 생략 | Morton AABB·Radix STEP | 기존 전체 점군 FPS + FPS 갱신 생략 | **1,153.98** | 93.167 | 81.818 | 22.301 | [결과](../../method12/source/results/indexed_interp_all_categories_20261125/capsule/skip/capsule/radix/step/gpu_kdtree/minishift/capsule/summary.json) |

**현재 기록 중 최단 고성능 구성의 정확한 조합:** (1) 특징용 4,096점은 원본 전체에서 무작위 25% 후보를 정한 뒤 FPS로 2,048점을 고르고 나머지 2,048점을 후보 인덱스 순서로 채우는 혼합 방식임. 이 FPS의 불필요한 거리 갱신은 `skip128`로 생략함. (2) FPFH의 40·80·120 이웃은 Morton AABB·Radix 기반 STEP으로 찾으며, Lloyd 갱신은 하지 않음. (3) 대표점마다 128개 이웃을 모으는 특징 집계와 정상 메모리뱅크 비교는 유지함. (4) **1차 점수 보간**은 인덱스로 후보 8개를 찾고 거리를 다시 계산해 가까운 3개를 사용하며, 경계·동점이 모호하면 기존 전체 비교로 돌아감. (5) **평활화용 1,024점**은 원본 점군 전체에서 기존 FPS로 고르되 `skip128`로 불필요한 거리 갱신만 생략함. 평활화 12-NN과 **2차 보간은 기존 방식**임. 이 조합에는 **RadiusFPS도 앞 1,024점 재사용(FPS-Cache)도 적용하지 않았음**. [단계별 코드·시간 비교](W49_Simple3D_hybrid_FPS_skip128_stage_comparison.md)

¹ `수정 혼합 FPS + RadiusFPS`는 기존 FPS→RadiusFPS→RadiusFPS→기존 FPS 순서의 전체 캡슐 평가 4회에서, RadiusFPS **2회 평균**임. 같은 교차 반복에서 기존 FPS 2회 평균은 **2,125.01ms/점군**이었고, 같은 정상 메모리뱅크·테스트 순서·설정·AUROC/AP를 검증함. 이 짝지은 비교에서 전체 추론은 RadiusFPS가 **212.27ms/점군(약 10.0%)** 짧았음. [실행별 원시 시간](../../method12/source/results/radiusfps_repeated_ab_capsule_20261130/runs.csv) · [반복 측정 설명](../../method12/markdown/W49_Simple3D_RadiusFPS_ABBA_runtime.md)

## 해석할 때 주의할 점

- 공식 FlashFPS와 수정 혼합 FPS의 성능 차이는 큼. 공식 함수가 후보를 입력 **앞 25%**로 제한하는 반면 수정판은 전체에서 무작위 25%를 후보로 고르고, 특징용 직접 FPS 점수도 1,024→2,048개로 늘림. 둘의 지표를 단순한 속도–정확도 조절 한 가지로 보지 않음.
- 표의 `+ STEP` 행은 **수정 혼합 FPS + STEP**임. 공식 FlashFPS FPS-Prune을 그대로 사용한 `공식 FlashFPS + STEP` 조합의 완료 결과는 없어 숫자를 만들지 않았음.
- `공식 FlashFPS + RadiusFPS`와 `수정 혼합 FPS + RadiusFPS`는 **특징 대표점과 정상 메모리뱅크가 서로 다름**. RadiusFPS만의 효과를 이 두 행의 차이로 계산하지 않음.
- `수정 혼합 FPS + STEP`의 별도 재실행은 **1,670.00ms/점군**이었음 ([재실행 결과](../../method12/source/results/all_step_flashfps_20261114_r2/step/gpu_kdtree/minishift/capsule/summary.json)). 1,608.19ms 단일 값이 항상 반복된다고 주장하지 않음.
- 1,153.98ms 행은 STEP뿐 아니라 **FPS 갱신 생략, Morton AABB·Radix, 1차 인덱스 보간**도 함께 적용됨. 이를 `FlashFPS+STEP` 하나의 변경 효과로 해석하지 않음. **이 행에 RadiusFPS는 적용하지 않았음.**
- RadiusFPS를 특징용 4,096점과 평활화용 1,024점 **양쪽에 적용한 실험은 수행하지 않았으므로 표에 넣지 않음.**

## 재현 경로

- commit: 로컬 실험 기록; 이 비교표를 위한 새 학습·평가 실행은 하지 않음
- 비교에 사용한 FPS 코드: [공식 FlashFPS 어댑터](../../method12/source/simple3d_flashfps.py) · [수정 혼합 FPS](../../method12/source/simple3d_shapenet_hybrid_fps.py) · [자체 RadiusFPS](../../method12/source/simple3d_radiusfps.py)
- 원시 근거: 각 행의 `summary.json`; 교차 반복의 [네 실행 표](../../method12/source/results/radiusfps_repeated_ab_capsule_20261130/runs.csv)
