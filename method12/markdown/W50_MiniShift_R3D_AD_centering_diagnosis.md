# W50 R3D-AD MiniShift 입력 중심 이동 오류 진단

## 관찰

MiniShift 12범주 R3D-AD 첫 실행은 11범주를 평가했으나 `toothbrush`의 40,000회 학습 후 평가에서 복원 점군에 NaN이 발생함. 디코더에 진단 검사를 넣어 확인한 첫 실패는 테스트 인덱스 10, 즉 정상 10개 뒤 첫 결함 샘플 `toothbrush/test/gradual/easy/100_1_areal.txt`였음. 그 샘플의 인코더 출력은 유한하지만 범위가 약 −46.51~45.93이고, 복원 좌표 24,576개가 유한하지 않았음.

## 입력 전처리 원인

이전 MiniShift 어댑터는 원본 좌표를 그대로 R3D-AD의 `shape_unit` 정규화와 회전 증강으로 넘겼음. `shape_unit`의 분모는 점군 전체 좌표를 펼친 표준편차라서, 좌표축의 절대 원점 차이가 크면 물체 자체의 크기와 무관한 값이 됨.

| `toothbrush` 샘플 | 중심 이동 전 `shape_unit` 분모 | 정규화 좌표의 최대 절댓값 | 전체 점군 중심 이동 후 분모 |
|---|---:|---:|---:|
| 정상 `test/good/0.txt` | 1,129.07 | 0.070 | 32.04 |
| 결함 `test/gradual/easy/100_1_areal.txt` | 32.16 | 2.258 | 32.16 |

같은 크기의 물체라도 정상 좌표는 거의 0으로 압축되고 결함 좌표는 그렇지 않았음. 이 불일치는 회전 증강에도 영향을 주므로 **기존 11범주 수치를 비교표에 사용하지 않음**. 다만 이것이 NaN의 유일한 원인인지는 중심 이동 재실행 결과로 확인해야 함.

## 수정과 재실행

새 조건은 각 50만 점 점군의 평균 좌표를 먼저 빼고, 동일한 시드 42로 8,192점을 고른 뒤 R3D-AD의 기존 `shape_unit`·모델·학습을 적용함. 실패 범주 `toothbrush`를 첫 순서로 놓고 전 12범주를 새 결과 폴더에서 실행 완료함. 이전 결과는 삭제하거나 덮어쓰지 않음.

첫 범주 `toothbrush`는 40,000회 학습과 전체 130개 테스트 평가를 NaN 없이 완료함. 로컬 cdist 물체/포인트 AUROC는 57.08/39.29%임 ([원시 결과](../source/results/minishift_r3dad_centered_12categories_20261211/toothbrush/summary.json)). 이후 나머지 범주도 완료했으며 12범주 평균과 다른 방법과의 비교는 [최종 비교표](W50_MiniShift_3_methods_local_comparison.md)에 정리함.

- 입력 진단 코드: [`diagnose_r3dad_minishift_inputs.py`](../source/diagnose_r3dad_minishift_inputs.py)
- MiniShift 어댑터: [`run_minishift_r3dad_adapter.py`](../source/run_minishift_r3dad_adapter.py)
- 12범주 실행: [`run_minishift_r3dad_12categories.sh`](../source/run_minishift_r3dad_12categories.sh)
- 원래 조건의 실패 상태: [`progress.json`](../source/results/minishift_r3dad_12categories_20261210/progress.json)
- 중심 이동 재실행 상태: [`progress.json`](../source/results/minishift_r3dad_centered_12categories_20261211/progress.json)

이 실행은 MiniShift용 로컬 포트이며 [Simple3D 논문 Table 2](https://arxiv.org/html/2507.07435)와 모든 세부 protocol이 같다고 주장하지 않음.
