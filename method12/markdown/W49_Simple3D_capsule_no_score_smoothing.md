# W49 Simple3D 캡슐 — 점수 평활화 제거 실험

## 질문과 변경 범위

MiniShift `capsule`에서 GPU KD-tree 기준의 **점수 평활화와 2차 보간만 제거**하면 탐지 지표가 어떻게 달라지는가? 정상 메모리뱅크 최근접 거리로 특징 대표점 4,096개의 이상 점수를 계산하고, 그 점수를 원본 점군에 옮기는 **1차 보간은 유지**함. 따라서 포인트 AUROC/AP를 같은 약 50만 점에서 계산할 수 있음.

- 기준: [기존 GPU KD-tree 결과](../source/results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule/summary.json). 특징용 PointNet2 FPS 4,096점, 1차 보간, 평활화용 FPS 1,024점·주변 12점 평균·2차 보간.
- 변경: 위 기준에서 **평활화용 FPS 1,024점·12-NN 점수 평균·2차 보간만 제거**. 물체 점수의 상위 80점 평균 규칙은 유지.
- 동일 조건 확인: 정상 학습 54개·테스트 130개, 입력 manifest 일치, 새로 구성한 메모리뱅크 파일의 SHA-256 일치, 원본 Simple3D Python 소스 해시 일치.
- 단계 호출 확인: 테스트에서 특징용 FPS 4,096점 130회, 1차 보간 130회. 평활화용 FPS 1,024점·12-NN·2차 보간 0회.

## 결과: 평활화·2차 보간 모두 제거

| 지표 | 기존 GPU KD-tree | 평활화 없음 | 차이 (새 조건 − 기존) |
|---|---:|---:|---:|
| 물체 AUROC (%) | 91.250 | 95.000 | +3.750%p |
| 포인트 AUROC (%) | 80.747 | 79.065 | −1.682%p |
| 포인트 AP (%) | 22.771 | 26.925 | +4.153%p |
| 평균 추론 (ms/점군) | 2,779.21 | 2,725.78 | −53.43 |

물체 AUROC와 포인트 AP는 높아졌지만 포인트 AUROC는 낮아졌음. 한 카테고리·한 번의 실험이므로 다른 범주에서도 같은 변화가 난다고 주장하지 않음. 두 실행 날짜가 다르므로 평균 추론 시간 차이 53.43ms를 평활화 제거만의 속도 효과로 단정하지 않음. 단계별 계측은 중첩될 수 있어 단순 합산하지 않음.

## 재현 경로

- 실행: [WSL 스크립트](../source/run_simple3d_capsule_no_smoothing.sh) · [제어 코드](../source/run_simple3d_capsule_no_smoothing.py) · [점수 계산 변경 코드](../source/measure_simple3d_capsule_no_smoothing.py)
- 결과: [검증·비교 JSON](../source/results/capsule_gpu_kdtree_no_smoothing_20261201/comparison.json) · [지표 CSV](../source/results/capsule_gpu_kdtree_no_smoothing_20261201/gpu_kdtree/minishift/capsule/metrics.csv) · [단계별 시간 CSV](../source/results/capsule_gpu_kdtree_no_smoothing_20261201/gpu_kdtree/minishift/capsule/stage_summary.csv) · [환경·소스 해시](../source/results/capsule_gpu_kdtree_no_smoothing_20261201/gpu_kdtree/minishift/capsule/environment.json)
- 대용량 원본 점수와 메모리뱅크는 WSL의 `/home/test/simple3d-capsule-no-smoothing-20261201/gpu_kdtree/minishift/capsule/`에 저장. 데이터셋·모델 파일은 GitHub에 올리지 않음.

## 후속 실험: 12점 평균만 제거하고 2차 보간 유지

1차 보간 이후 원본 점군에서 기존 PointNet2 FPS로 1,024점을 고름. 각 중심점의 **1차 보간 점수를 그대로 가져와** 주변 12점 평균은 계산하지 않음. 그 1,024개 점수를 기존의 최근접 3점 방식으로 원본 전체에 **2차 보간**함. 특징용 4,096점 선택, 정상 메모리뱅크, 최종 물체 점수의 상위 80점 평균은 유지함.

| 지표 | 기존: 12점 평균 + 2차 보간 | 둘 다 제거 | 12점 평균만 제거 + 2차 보간 |
|---|---:|---:|---:|
| 물체 AUROC (%) | 91.250 | **95.000** | 90.167 |
| 포인트 AUROC (%) | **80.747** | 79.065 | 80.335 |
| 포인트 AP (%) | 22.771 | **26.925** | 22.647 |
| 평균 추론 (ms/점군) | 2,779.21 | 2,725.78 | 3,121.20 |

새 조건은 정상 학습 54개·테스트 130개를 완료했고, 기존 결과와 입력 manifest 및 새로 구성한 메모리뱅크 SHA-256이 같음. 테스트 단계에는 특징용 FPS 4,096점과 평활화용 FPS 1,024점이 각각 130회, 1차·2차 보간이 각각 130회 기록됐고, 평활화 12-NN은 0회였음.

12점 평균 없이 2차 보간만 적용한 조건은 **아무 평활화·2차 보간도 하지 않은 조건보다 물체 AUROC 4.833%p 낮고 포인트 AUROC 1.270%p 높았음**. 이는 1,024개 점으로 다시 보간하는 것만으로도 최종 점수 순위가 변한다는 관찰임. 어느 샘플에서 순위가 바뀌었는지, 그 원인이 중심점 배치인지 점수 보간인지까지는 이 표만으로 확정하지 않음. 실행 시점이 달라 추론 시간 차이를 특정 단계의 인과적 속도 변화로 해석하지 않음.

- 실행: [WSL 스크립트](../source/run_simple3d_capsule_no_12nn_smoothing.sh) · [제어 코드](../source/run_simple3d_capsule_no_12nn_smoothing.py) · [점수 계산 변경 코드](../source/measure_simple3d_capsule_no_12nn_smoothing.py)
- 결과: [세 조건 비교·검증 JSON](../source/results/capsule_gpu_kdtree_no_12nn_smoothing_20261201/comparison.json) · [지표 CSV](../source/results/capsule_gpu_kdtree_no_12nn_smoothing_20261201/gpu_kdtree/minishift/capsule/metrics.csv) · [단계별 시간 CSV](../source/results/capsule_gpu_kdtree_no_12nn_smoothing_20261201/gpu_kdtree/minishift/capsule/stage_summary.csv)
- 대용량 원본 점수와 메모리뱅크: WSL `/home/test/simple3d-capsule-no-12nn-smoothing-20261201/gpu_kdtree/minishift/capsule/`.
