# W50 Simple3D 평활화 후처리 유무 비교

## 핵심 질문과 결론

**질문:** 4,096개 특징 중심점의 이상 점수를 1차 보간해 전체 점에 부여한 뒤, 공식 코드의 점수 평활화 후처리를 추가하면 탐지 성능이 좋아지는가?

**결론:** 데이터셋과 평가 지표에 따라 다름. MiniShift에서는 평활화 후처리를 제거한 쪽이 물체 AUROC와 포인트 AP가 높았고, Anomaly-ShapeNet에서는 평활화를 유지한 쪽이 포인트 AUROC와 포인트 AP가 높았음. 따라서 평활화가 항상 필요하거나 항상 해롭다고 결론 낼 수 없음.

## 무엇을 비교했는가

두 조건 모두 **여기까지는 같음:** 4,096개 특징 중심점의 이상 점수 계산 → **1차 보간** → 원본 점 전체에 이상 점수 부여. 특징 추출과 정상 메모리뱅크도 동일함.

그다음 **1차 보간으로 만든 점수 지도를 어떻게 최종 결과로 쓸지**만 다르게 했음.

- **평활화 있음(공식 후처리):** 원본 점에서 1,024점을 다시 선택 → 각 선택점 주변 12개 점수의 평균 계산 → **2차 보간**으로 평균 점수를 전체 점에 퍼뜨림 → 이를 최종 점수 지도로 사용.

- **평활화 없음(조건 A):** 1,024점 선택·12점 평균·2차 보간을 **모두 생략** → 1차 보간 점수 지도를 그대로 최종 결과로 사용.

따라서 이 비교의 질문은 **“이미 전체 점에 점수가 있는데, 평균을 내서 다시 퍼뜨리는 후처리가 성능에 도움이 되는가?”**임. 아래 성능 차이는 **후처리 세 단계 전체의 효과**이지, 2차 보간 하나만의 효과가 아님. 공식 처리 순서는 [Simple3D 공식 코드](https://github.com/hustCYQ/MiniShift-Simple3D/blob/main/feature_extractors/features.py#L175-L213)에서 확인 가능함.

## 성능 비교

값은 각 데이터셋의 **카테고리별 지표를 산술평균**한 것임. Δ는 `평활화 있음 − 평활화 없음`이며, 성능 차이의 단위는 %p임. 양수는 평활화를 적용한 쪽이 높다는 뜻임.

| 데이터셋                 | 지표            | 평활화 있음 | 평활화 없음 |       Δ |
| -------------------- | ------------- | -----: | -----: | ------: |
| MiniShift 12개        | 물체 AUROC (%)  |  67.03 |  70.79 | −3.76%p |
| MiniShift 12개        | 포인트 AUROC (%) |  65.85 |  65.89 | −0.03%p |
| MiniShift 12개        | 포인트 AP (%)    |   6.60 |   8.88 | −2.28%p |
| Anomaly-ShapeNet 40개 | 물체 AUROC (%)  |  88.81 |  89.24 | −0.43%p |
| Anomaly-ShapeNet 40개 | 포인트 AUROC (%) |  93.84 |  92.72 | +1.12%p |
| Anomaly-ShapeNet 40개 | 포인트 AP (%)    |  52.24 |  49.28 | +2.96%p |

- **MiniShift:** 평활화 제거 시 물체 AUROC와 포인트 AP가 높아짐. 포인트 AUROC는 표시 자릿수 기준 거의 같음. 작은 결함의 높은 점수가 평균 과정에서 희석됐을 가능성은 있으나, 현재 표만으로 원인을 확정할 수 없음.
- **Anomaly-ShapeNet:** 평활화 유지 시 포인트 AUROC와 AP가 높아짐. 물체 AUROC는 제거 시 0.43%p 높음. 즉 결함 위치 평가와 물체 전체 평가의 방향도 다를 수 있음.

## 점수 지도에 임계값을 적용하면 어디를 이상으로 판정하는가

아래는 같은 샘플의 **정답 결함 위치 → 평활화 전 판정 → 평활화 후 판정**임. 원본 점수는 연속값이므로, 판정 위치를 표시하려고 **각 샘플의 평활화 전 점수 95번째 백분위수를 예시 임계값**으로 정하고 전후에 **동일한 숫자**를 적용함. 정답 마스크는 임계값 결정에 사용하지 않았음. **논문·공식 코드가 지정한 최종 이진 판정 임계값이 아니며, 실사용 임계값이나 공식 AUROC 결과로 해석하지 않음.**

- **초록(TP):** 실제 결함이고 이상으로 판정한 점. **주황(FP):** 정상인데 이상으로 판정한 점. **보라(FN):** 실제 결함인데 놓친 점. 회색은 정상으로 판정한 정상 점임. 왼쪽 정답 그림에서만 빨간색이 실제 결함을 뜻함.
- 그림은 3D 점을 X–Y 또는 X–Z 평면에 투영한 것이며, 아래 개수는 투영 그림의 픽셀이 아니라 **원본 3D 점 전체**를 센 값임.

### Anomaly-ShapeNet `tap0`: 카테고리 포인트 AUROC 증가 사례

![tap0 정답과 임계값 적용 전후 판정](../../method12/source/results/simple3d_scoremap_auroc_two_cases_20261202/shapenet_tap0_00016_thresholded_closeup.png)

임계값 51.2053. 이 샘플에서 맞게 찾은 결함 점은 **2,659 → 1,705개**, 정상 오탐은 **1,927 → 984개**로 둘 다 감소함. 즉 평활화 후 점수의 순위에 대한 포인트 AUROC가 개선된 사례라도, **이 고정 임계값에서 결함 검출 개수가 늘어났다는 뜻은 아님**.

### MiniShift `cube`: 카테고리 포인트 AUROC 감소 사례

![cube 정답과 임계값 적용 전후 판정](../../method12/source/results/simple3d_scoremap_auroc_two_cases_20261202/minishift_cube_00046_thresholded_closeup.png)

임계값 15.5700. 맞게 찾은 결함 점은 **2,027 → 1,243개**, 정상 오탐은 **22,973 → 19,861개**임. 결함도 오탐도 덜 표시되었으나, 이 임계값에서 놓친 결함이 늘었음.

- 그림 생성 코드: [임계값 적용 시각화](../../method12/source/plot_simple3d_thresholded_scoremap_cases.py)
- 그림의 원시 집계: [판정 개수 CSV](../../method12/source/results/simple3d_scoremap_auroc_two_cases_20261202/thresholded_decision_summary.csv), [설정·집계 JSON](../../method12/source/results/simple3d_scoremap_auroc_two_cases_20261202/thresholded_decision_summary.json)
- 전체 물체 투영: [tap0](../../method12/source/results/simple3d_scoremap_auroc_two_cases_20261202/shapenet_tap0_00016_thresholded_full.png), [cube](../../method12/source/results/simple3d_scoremap_auroc_two_cases_20261202/minishift_cube_00046_thresholded_full.png)

## 시간 비교와 해석 범위

| 데이터셋 | 평활화 있음 평균 추론 (ms/샘플) | 평활화 없음 평균 추론 (ms/샘플) | Δ = 있음 − 없음 |
|---|---:|---:|---:|
| MiniShift | 2,892.3 | 2,815.1 | +77.2 ms |
| Anomaly-ShapeNet | 509.6 | 388.0 | +121.6 ms |

## 결과 요약

- 1차 보간만으로 전체 점 평가가 가능함.
- MiniShift와 Anomaly-ShapeNet의 평활화 유무 결과가 다름.
- Anomaly-ShapeNet에서는 공식 후처리를 적용했을 때 포인트 AUROC·AP가 높았음.
- MiniShift에서는 후처리를 제거했을 때 물체 AUROC·포인트 AP가 높았음.

**다음 검증:** 같은 테스트 점수와 실행 조건에서 후처리 전후의 결함 내부·경계·정상 영역 점수 변화를 비교해야 평균에 의한 결함 희석인지 확인할 수 있음. 필요하면 12점 평균만, 2차 보간만의 효과를 분리하는 추가 조건을 설계함.

## 추가 실행: 2차 보간만 제거 (MiniShift capsule, 130장)

공식 흐름에서 **4,096점 → 전체 점 1차 보간**, **1,024점 FPS**, **12점 평균**을 수행하고 **2차 보간만 생략**함. 이때 1,024개 평균 점수는 전체 점으로 전달되지 않으므로 최종 출력에는 이미 계산된 1차 보간 지도를 사용함. 코드가 계산한 평균 점수는 출력에 반영되지 않음.

| 조건 | 물체 AUROC (%) | 포인트 AUROC (%) | 포인트 AP (%) |
|---|---:|---:|---:|
| 공식 후처리 포함 | 91.25 | 80.75 | 22.77 |
| 2차 보간만 제거; 1차 지도 출력 | 95.00 | 79.06 | 26.92 |
| 1,024점 FPS·12점 평균·2차 보간 모두 제거 | 95.00 | 79.06 | 26.92 |

130장 전체의 최종 점수 배열을 기존 **1차 보간만** 실행과 비교한 결과, **130/130장 완전 동일, 최대 절댓값 차이 0**이었고 평가 지표도 완전히 같았음. 이는 `2차 보간 제거`의 성능 효과를 별도로 측정한 것이 아님. **2차 보간이 빠지면 12점 평균이 결과에 도달하지 못한다**는 코드 경로를 실제 실행으로 확인한 것임. 같은 이유로 이 조건에서 FPS·평균 계산은 출력에 기여하지 않는 비용임.

평균 추론시간은 이번 실행 3,182.6 ms/샘플, 이전 1차 보간만 실행 2,725.8 ms/샘플이었음. 두 수치는 서로 다른 실행에서 측정됐으므로 그 차이를 FPS·평균만의 정확한 비용으로 주장하지 않음. 이 추가 실행은 MiniShift의 `capsule` **한 카테고리만** 재실행했으며, 전체 52개 카테고리를 새로 돌린 결과가 아님.

- 실행 코드: [2차 보간 생략 실험](../../method12/source/measure_simple3d_capsule_no_second_interpolation.py), [실행 스크립트](../../method12/source/run_simple3d_capsule_no_second_interpolation.sh)
- 원시 결과: [실험 요약 JSON](../../method12/source/results/capsule_gpu_kdtree_no_second_interpolation_20261202_retry/gpu_kdtree/minishift/capsule/summary.json)
- 배열 검증: [검증 코드](../../method12/source/verify_simple3d_no_second_vs_first_only.py), [검증 결과 JSON](../../method12/source/results/capsule_gpu_kdtree_no_second_interpolation_20261202_retry/gpu_kdtree/minishift/capsule/verification_vs_first_only.json)

## 재현 근거

- 원 실험 보고: [52개 카테고리 점수 후처리 비교](../../method12/markdown/W49_Simple3D_score_postprocessing_52_categories.md)
- MiniShift 카테고리별 결과: [비교 CSV](../../method12/source/results/minishift_score_postprocess_pair_20261201/category_comparison.csv), [평균 JSON](../../method12/source/results/minishift_score_postprocess_pair_20261201/macro_summary.json)
- Anomaly-ShapeNet 카테고리별 결과: [비교 CSV](../../method12/source/results/shapenet_score_postprocess_pair_20261201/category_comparison.csv), [평균 JSON](../../method12/source/results/shapenet_score_postprocess_pair_20261201/macro_summary.json)
- 실행: [MiniShift 스크립트](../../method12/source/run_simple3d_minishift_score_postprocess_pair.sh), [Anomaly-ShapeNet 스크립트](../../method12/source/run_simple3d_shapenet_score_postprocess_pair.sh)
- 기준 결과: [GPU KD-tree 카테고리별 CSV](../../method12/source/results/official_vs_gpu_kdtree_20261104/category_summary.csv)
- 기존 실험의 code/result commit: `2d5e2bf`. 이 문서 자체는 새 실험을 수행하거나 새 결과를 생성한 것이 아님.
