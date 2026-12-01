# W49 Simple3D 점수 후처리 비교 — MiniShift·Anomaly-ShapeNet

## 질문과 비교 조건

대표점 4,096개의 이상 점수를 원본 점군 전체에 전달하는 **1차 보간은 유지**하면서, 이후 점수 후처리의 두 부분을 구분해 비교함.

| 조건 | 특징 추출·정상 메모리뱅크·1차 보간 | 1,024점 FPS | 주변 12점 점수 평균 | 2차 보간 |
|---|---|---|---|---|
| 기준 GPU KD-tree | 동일 | 사용 | 사용 | 사용 |
| A: 1차 보간만 | 동일 | 제거 | 제거 | 제거 |
| B: 12점 평균만 제거 | 동일 | 사용 | 제거 | 사용 |

두 변경 조건은 같은 테스트 이미지에서 특징 추출과 1차 보간 결과를 공유함. 기준 결과와는 입력 manifest, 공식 소스 해시, 저장된 정상 메모리뱅크 SHA-256을 대조함. A와 B 모두 물체 점수 계산에는 기존의 상위 80점 평균 규칙을 사용함. MiniShift의 `capsule`은 먼저 완료한 독립 실행 두 건을 포함하고, 나머지 11개와 Anomaly-ShapeNet 40개는 각 카테고리 안에서 A·B를 함께 실행함.

## 결과

아래 AUROC·AP·시간은 **카테고리별 값의 산술평균**임. Δ는 변경 조건 − 기준이며, AUROC·AP 차이의 단위는 %p임.

| 데이터셋·조건 | 물체 AUROC (%) | 포인트 AUROC (%) | 포인트 AP (%) | 평균 추론 (ms/샘플) |
|---|---:|---:|---:|---:|
| MiniShift 12개 · 기준 | 67.03 | 65.85 | 6.60 | 2,892.3 |
| MiniShift · A | 70.79 (+3.76) | 65.89 (+0.03) | 8.88 (+2.28) | 2,815.1 (−77.2) |
| MiniShift · B | 67.08 (+0.04) | 65.67 (−0.18) | 6.53 (−0.07) | 3,109.2 (+216.9) |
| Anomaly-ShapeNet 40개 · 기준 | 88.81 | 93.84 | 52.24 | 509.6 |
| Anomaly-ShapeNet · A | 89.24 (+0.43) | 92.72 (−1.12) | 49.28 (−2.96) | 388.0 (−121.6) |
| Anomaly-ShapeNet · B | 88.60 (−0.20) | 93.21 (−0.63) | 50.49 (−1.75) | 421.8 (−87.8) |

MiniShift에서는 A가 물체 AUROC와 포인트 AP에서 높았으나 포인트 AUROC는 거의 같았음. Anomaly-ShapeNet에서는 A의 물체 AUROC가 약간 높고 포인트 AUROC·AP는 낮았음. 따라서 점수 후처리를 제거하면 두 데이터셋의 모든 지표가 좋아진다고 주장할 수 없음. B는 Anomaly-ShapeNet에서 A보다 포인트 AUROC가 높지만, 기준보다 낮았음.

시간은 기준 실행(2026-11-04)과 변경 실행(2026-12-01)의 시점이 다르며 계측 단계가 중첩됨. 표의 시간 차이를 해당 후처리만의 인과적 속도 향상으로 단정하지 않음. 이번 비교는 기존 저장 메모리뱅크를 재사용하므로 새 메모리뱅크 구성 시간은 비교하지 않음.

## 원본 결과와 재현 경로

| 데이터셋 | 카테고리별 비교 | 전체 평균 | 실행 코드 |
|---|---|---|---|
| MiniShift | [12개 비교 CSV](../source/results/minishift_score_postprocess_pair_20261201/category_comparison.csv) | [평균 JSON](../source/results/minishift_score_postprocess_pair_20261201/macro_summary.json) | [WSL 실행](../source/run_simple3d_minishift_score_postprocess_pair.sh) · [제어](../source/run_simple3d_minishift_score_postprocess_pair.py) · [측정](../source/measure_simple3d_minishift_score_postprocess_pair.py) |
| Anomaly-ShapeNet | [40개 비교 CSV](../source/results/shapenet_score_postprocess_pair_20261201/category_comparison.csv) | [평균 JSON](../source/results/shapenet_score_postprocess_pair_20261201/macro_summary.json) | [WSL 실행](../source/run_simple3d_shapenet_score_postprocess_pair.sh) · [제어](../source/run_simple3d_shapenet_score_postprocess_pair.py) · [측정](../source/measure_simple3d_shapenet_score_postprocess_pair.py) |

- 기준 실행: [GPU KD-tree 전체 결과](../source/results/official_vs_gpu_kdtree_20261104/category_summary.csv).
- 각 결과 폴더의 `gpu_kdtree/<dataset>/<category>/`에 `summary.json`, `metrics.csv`, `test_timings.csv`, `stage_summary.csv`, `resource_summary.json`, `environment.json`, `manifest.json`을 보관함. 전체 원시 점수 `.npz`, 장시간 자원 표본, 로그, 메모리뱅크는 로컬에만 보관함.
- 캡슐 A·B 독립 검증: [캡슐 상세 결과](W49_Simple3D_capsule_no_score_smoothing.md).
- code/result commit: `2d5e2bf` (원시 점수·데이터셋·가상환경 제외).
