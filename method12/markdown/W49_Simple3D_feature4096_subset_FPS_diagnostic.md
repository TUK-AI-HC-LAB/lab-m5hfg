# W49 Simple3D — 특징 대표점 4,096개 안에서 평활화 FPS 재실행

## 질문과 가설

[중심점·점수맵 진단](W49_Simple3D_smoothing_center_failure_diagnosis.md)에서 앞 1,024점 재사용 시 일부 미세 결함 점수가 약해졌음. 앞부분을 그대로 쓰지 말고 **이미 선택한 특징 대표점 4,096개 중 FPS로 1,024개를 다시 고르면**, 전체 원본 점군에서 FPS를 재실행하는 비용 없이 공간 분포와 포인트 지표를 회복할 수 있는가?

이 비교는 MiniShift `plastic_cylinder`와 Anomaly-ShapeNet `tap0` 두 범주만의 **후보 검증**임. 결과가 달라지지 않으면 전체 52개 범주로 확장하지 않기로 함.

## 고정 및 변경 조건

- 고정: 입력·테스트 순서, 특징 집계용 혼합 4,096점, GPU KD-tree·FPFH·메모리뱅크, 12점 평활화 이웃, 2차 점수 보간, 원본 Simple3D 점수 계산.
- 변경: 평활화용 1,024점만 **(A) 원본 전체 점군 FPS**, **(B) 특징 4,096점의 앞 1,024점**, **(C) 특징 4,096점 내부 FPS 1,024점**으로 비교함. C는 4,096점의 좌표를 원본에서 모은 뒤 공식 PointNet2 FPS를 실행하고, 결과를 원본 점 인덱스로 돌려놓음.
- 기존 실험의 정상 메모리뱅크를 재사용하고, 테스트 manifest·공식 소스 해시·설정·샘플 수·메모리뱅크 SHA-256을 검증함. 추론 시간은 서로 다른 시점의 실행이므로 단계별 FPS 시간과 구분해서 봄.

## 결과

지표는 %, 시간은 ms/샘플. AUROC·AP는 높을수록 좋음.

| 범주 | 조건 | 물체 AUROC | 포인트 AUROC | 포인트 AP | 평활화 중심점 선택 | 전체 추론 |
|---|---|---:|---:|---:|---:|---:|
| MiniShift `plastic_cylinder` | A. 원본 전체 FPS | 78.833 | 72.709 | 7.918 | 208.16 | 2,089.69 |
|  | B. 앞부분 재사용 | 77.500 | 70.561 | 6.997 | **0.14** | 1,888.00 |
|  | C. 4,096점 내부 FPS | **77.500** | **70.561** | **6.997** | 2.62 | 1,888.33 |
| Anomaly-ShapeNet `tap0` | A. 원본 전체 FPS | 78.182 | 88.597 | 24.246 | 38.17 | 503.40 |
|  | B. 앞부분 재사용 | 75.152 | 87.046 | 22.450 | **0.14** | 455.36 |
|  | C. 4,096점 내부 FPS | **75.152** | **87.046** | **22.450** | 2.81 | 526.21 |

**B와 C는 반올림 지표만 같은 것이 아님.** 저장된 최종 포인트 점수 배열이 `plastic_cylinder` **130/130개**, `tap0` **37/37개** 테스트 샘플에서 완전히 같았음. 앞선 진단에 사용한 네 샘플에서 특징 대표점 4,096개와 평활화용 1,024개 **인덱스 순서까지 완전 일치**함. [배열·인덱스 검증 JSON](../source/results/smoothing_feature4096_fps1024_20261129/equivalence_check.json)

## 왜 같은 점을 골랐는가

혼합 샘플러는 전체 점군의 25%를 후보로 잡고 그 안에서 **첫 2,048점을 FPS 순서대로** 선택한 다음, 미선택 후보 2,048점으로 4,096개를 채움. 이 4,096점에는 최초 FPS가 고른 앞 1,024점이 그대로 포함됨. 같은 시작점·거리·동점 처리로 4,096점에서 FPS 1,024점을 다시 해도, 매 단계에서 원래 25% 후보 전체의 최원거리였던 점이 여전히 후보에 있음. 따라서 이번 데이터에서 C가 B와 같은 순서를 반복한 것임. [혼합 샘플러 코드](../source/simple3d_shapenet_hybrid_fps.py) · [C 어댑터](../source/simple3d_smoothing_fps_within_feature4096.py)

**판단:** 4,096점 안에서 단순히 같은 FPS를 반복하는 방법은 포인트 성능을 회복하지 못하고 약 2.6~2.8ms/샘플만 더 사용했음. 이 후보는 더 이상 전체 범주로 확장할 이유가 없음. `tap0`의 C 전체 추론이 B보다 70.85ms 느린 것은 별도 FPS 시간 2.67ms 증가만으로 설명되지 않으므로 실행 시점의 다른 단계 변동을 포함한 값으로 해석함. 다음에는 **후보 점 집합이나 선택 기준 자체를 달리해야** 앞부분 재사용과 다른 결과를 얻을 수 있음.

## 재현 근거

- [실행 스크립트](../source/run_simple3d_smoothing_feature4096_fps1024.sh) · [컨트롤러](../source/run_simple3d_smoothing_feature4096_fps1024.py) · [측정 재사용 래퍼](../source/measure_simple3d_smoothing_feature4096_fps1024.py) · [중심점 선택 어댑터](../source/simple3d_smoothing_fps_within_feature4096.py)
- [2범주 비교표](../source/results/smoothing_feature4096_fps1024_20261129/comparison.csv) · [배열·인덱스 동등성 검증 코드](../source/verify_simple3d_subset_fps_equivalence.py) · [검증 결과](../source/results/smoothing_feature4096_fps1024_20261129/equivalence_check.json) · [실행 계획·소스 해시](../source/results/smoothing_feature4096_fps1024_20261129/plan.json) · [완료 상태](../source/results/smoothing_feature4096_fps1024_20261129/progress.json)
- 대용량 샘플별 점수는 WSL의 `/home/test/simple3d-smoothing-feature4096-fps1024-20261129`에 보관하며 repository에 복사하지 않음.
