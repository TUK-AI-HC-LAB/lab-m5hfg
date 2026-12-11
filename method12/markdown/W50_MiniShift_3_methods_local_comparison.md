# W50 MiniShift: PatchCore-FP·PM·R3D-AD 로컬 12범주 비교

## 질문과 결론

MiniShift에서 기존 3D 이상 탐지 방법 세 가지를 이 PC에서 실제 실행하면 물체·포인트 AUROC와 처리시간이 어떻게 나오는가? PatchCore-FP, PatchCore-PM, R3D-AD의 **12범주 실행을 완료**함. GLFM은 사용자 요청에 따라 이번 로컬 비교에서 제외함.

이 수치는 공개 코드를 MiniShift에 연결한 **로컬 포트 결과**임. [Simple3D 논문 Table 2](https://arxiv.org/html/2507.07435)의 세부 baseline protocol이 모두 공개돼 있지 않아, 논문과 같은 결과가 나왔다거나 한 방법이 다른 방법보다 우수하다고 단정할 수 없음.

![MiniShift 논문 수치와 이 PC의 12범주 실측 비교](images/simple3d_flow/W50_MiniShift_three_method_comparison.png)

그림: 위쪽은 논문 Table 2의 12범주 AUROC, 아래쪽은 이 PC의 12범주 로컬 포트 결과임. 파란색은 물체 AUROC(%), 청록색은 포인트 AUROC(%)이며 막대 길이는 0~100% 범위를 뜻함. 오른쪽 시간은 각 방법의 측정 범위가 달라 속도 순위로 비교할 수 없음. [편집 가능한 draw.io 원본](images/simple3d_flow/W50_MiniShift_three_method_comparison.drawio) · [그림 생성 코드](../source/generate_w50_minishift_three_method_figure.py) · [원시 표](../source/results/minishift_fp_pm_r3dad_comparison_20261211/overall_comparison.csv).

## 1. 같은 데이터에서 무엇을 실행했나

- 데이터: MiniShift 12범주. 각 범주의 모든 정상 train 및 테스트 130개 사용. 각 원본 50만 점 점군의 평균 좌표를 빼고, 파일 경로와 시드 42로 정해지는 **동일한 8,192점 인덱스**를 세 방법에 적용함. 정답 mask도 같은 인덱스로 추출함.
- PatchCore-FP·PM: [Real3D-AD 공개 PatchCore 코드](https://github.com/M-3LAB/Real3D-AD/tree/9a9cd04d39e32ba83c2d5f89e01c57cba2b663c7)의 FPFH 또는 PointMAE 특징, coreset 10,000개, CPU FaissNN 최근접 5개를 사용함. PM의 그룹 중심은 8,192점 입력에 맞춰 1,024개로 설정함.
- R3D-AD: [공개 학습·평가 코드](https://github.com/zhouzheyuan/r3d-ad/tree/7b1d989f9f8ce55b67bb9aecf4eefd8c221c3fa7)에 MiniShift 로더를 연결함. 정상 증강 2,048개, 40,000회 학습, batch 2, `shape_unit`, 확산 200단계, cdist 이상 점수 사용. 정상/결함 원점 차이로 인한 [첫 실행의 NaN 문제와 중심 이동 수정](W50_MiniShift_R3D_AD_centering_diagnosis.md)을 확인한 후 **12범주를 새로 재실행**함.
- 물체 AUROC는 정상/결함 샘플의 점수 순위, 포인트 AUROC는 정상/결함 점의 점수 순위를 측정함. 높을수록 좋음. `12범주 평균`은 범주별 AUROC를 계산한 뒤 12개를 산술평균한 값임.

## 2. 12범주 평균: 논문 값과 로컬 값

`O/P`는 물체/포인트 AUROC(%), `Δ`는 **로컬−논문**으로 단위는 %p임.

| 방법 | 논문 O/P (%) | 로컬 O/P (%) | Δ O/P (%p) | 로컬 시간 (ms/샘플) | 시간의 측정 범위 |
|---|---:|---:|---:|---:|---|
| PatchCore-FP | 65.1 / 53.7 | 53.22 / 61.00 | −11.88 / +7.30 | 236.0 | 입력 로드 이후 `predict` |
| PatchCore-PM | 55.9 / 54.1 | 54.40 / 59.94 | −1.50 / +5.84 | 524.3 | 입력 로드 이후 `predict` |
| R3D-AD (cdist) | 53.6 / 49.8 | 73.58 / 49.54 | +19.98 / −0.26 | 744.2 | 확산 복원 + cdist·NN 두 점수의 평가 계산 |

**시간 열로 세 방법의 속도 순위를 정하면 안 됨.** PatchCore는 `predict`만 계측했고, R3D-AD 시간은 저장된 평가 로그의 `Validate`와 `Calculate`를 합쳐 130개로 나눈 근삿값이며 cdist·NN 두 점수 계산을 모두 포함함. 파일 로딩, 메모리뱅크 구성, 학습, 저장 시간은 포함 범위가 다름. [시간·정확도 원시 CSV](../source/results/minishift_fp_pm_r3dad_comparison_20261211/overall_comparison.csv)에 시간 범위를 따로 기록함.

논문 Table 2의 Simple3D **68.6/66.2%**도 12범주 수치지만, 이 PC에서 같은 8,192점으로 Simple3D를 새로 실행한 수치는 아님. 이전 [Simple3D `capsule` 50만 점 비교](W50_MiniShift_local_method_comparison.md)와 위의 12범주·8,192점 표를 한 행으로 합치지 않음.

## 3. 로컬 범주별 정확도

각 셀은 `물체 / 포인트 AUROC (%)`. 아래 값은 논문 표가 아니라 이 PC의 실행 결과임.

| MiniShift 범주 | PatchCore-FP | PatchCore-PM | R3D-AD (cdist) |
|---|---:|---:|---:|
| button_cell | 70.00 / 69.96 | 57.25 / 64.13 | 99.83 / 61.76 |
| capsule | 63.92 / 78.08 | 59.17 / 72.29 | 83.25 / 47.76 |
| cube | 38.58 / 53.19 | 49.92 / 52.90 | 56.00 / 51.95 |
| flat_pad | 77.50 / 65.40 | 47.58 / 51.82 | 100.00 / 49.03 |
| light | 43.42 / 61.58 | 54.17 / 65.13 | 52.17 / 53.65 |
| nut | 58.17 / 56.50 | 63.92 / 55.37 | 90.00 / 51.97 |
| piggy | 38.33 / 56.33 | 66.17 / 53.15 | 47.58 / 47.50 |
| plastic_cylinder | 52.83 / 66.17 | 52.08 / 66.61 | 68.08 / 48.13 |
| screen | 39.67 / 60.35 | 51.17 / 58.43 | 54.92 / 49.10 |
| screw | 48.08 / 60.27 | 46.00 / 61.18 | 85.42 / 50.78 |
| spring_pad | 58.08 / 56.62 | 55.75 / 56.72 | 88.58 / 43.61 |
| toothbrush | 50.00 / 47.61 | 49.67 / 61.58 | 57.08 / 39.29 |
| **12범주 평균** | **53.22 / 61.00** | **54.40 / 59.94** | **73.58 / 49.54** |

R3D-AD 공개 평가 코드는 cdist 외에 NN 점수도 계산함. 위에는 cdist를 일관되게 표시했고, 두 버전의 결과와 범주별 시간은 [상세 CSV](../source/results/minishift_fp_pm_r3dad_comparison_20261211/category_comparison.csv)에 모두 보존함. 특히 R3D-AD의 물체 AUROC가 논문보다 약 20%p 높은 것은 재현 성공이 아니라 **protocol 불일치 또는 평가 구현 차이를 더 점검해야 한다는 신호**임.

## 4. 재검토 가능한 원본

- 집계 코드: [`aggregate_minishift_fp_pm_r3dad.py`](../source/aggregate_minishift_fp_pm_r3dad.py)
- 집계 조건: [`protocol.json`](../source/results/minishift_fp_pm_r3dad_comparison_20261211/protocol.json)
- PatchCore 실행: [`run_minishift_patchcore_12categories.sh`](../source/run_minishift_patchcore_12categories.sh), [12범주 진행 기록](../source/results/minishift_patchcore_fp_pm_12categories_20261210/progress.json)
- R3D-AD 실행: [`run_minishift_r3dad_12categories.sh`](../source/run_minishift_r3dad_12categories.sh), [중심 이동 12범주 진행 기록](../source/results/minishift_r3dad_centered_12categories_20261211/progress.json)
- 범주별 원본: `method12/source/results/minishift_patchcore_fp_pm_12categories_20261210/<FPFH|PointMAE>/<범주>/summary.json`, `method12/source/results/minishift_r3dad_centered_12categories_20261211/<범주>/summary.json`
- 모델 가중치, 데이터셋, R3D-AD 학습 로그·체크포인트는 Git에 포함하지 않음. GitHub 업로드는 별도 요청 전까지 하지 않음.
