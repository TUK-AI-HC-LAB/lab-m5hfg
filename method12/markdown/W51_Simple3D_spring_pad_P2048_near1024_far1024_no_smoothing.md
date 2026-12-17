# W51 Simple3D — P 2,048 + 가까운 1,024 + 먼 1,024, 평활화 없음

## 확인할 질문

테스트 특징용 대표점 4,096개 중 P로 고른 2,048점을 고정하고, 나머지를 정상 FPFH 특징에 **가까운 1,024점 + 먼 1,024점**으로 나누면, 기존 **P 2,048 + 먼 2,048점**보다 탐지 성능이 나아지는가?

## 실행 조건

- MiniShift `spring_pad`: 정상 학습 76개, 테스트 130개(정상 10개·불량 120개), 한 번 실행.
- 두 조건 모두 **평활화 없음**: 대표점 4,096개에 이상 점수를 부여한 뒤 전체 점으로 **1차 보간만 유지**. 별도 1,024점 FPS·12점 평균·2차 보간은 사용하지 않음.
- 학습 조건(S/M/A/C/K, 학습 P 끔), 공식 Simple3D 소스·옵션, 데이터 목록, 정상 메모리뱅크 SHA-256이 같음. 테스트에서 P가 선택한 2,048점의 인덱스도 전체 130개 샘플에서 같음.
- 먼저 P: 시드 42로 원본 점 25%를 후보로 뽑고 그 안에서 exact skip128 FPS로 2,048점 선택. 이후 P와 겹치지 않는 점 중 정상 원본 FPFH 참조에 가장 **가까운** 1,024점 선택. P·가까운 점과 겹치지 않는 점 중 가장 **먼** 1,024점 선택. GT 마스크는 선택에 사용하지 않음.
- 가까움·멂은 XYZ 위치가 아닌, 테스트 점의 **132차원 FPFH 특징과 정상 참조 특징 사이의 최소 유클리드 거리**를 뜻함.

## 측정 결과

Δ는 `새 구성 − 기존 P 2,048 + 먼 2,048`이다. AUROC·AP의 Δ는 `%p`, 시간의 Δ는 `ms/샘플`이다.

| 지표 | P 2,048 + 먼 2,048 | P 2,048 + 가까운 1,024 + 먼 1,024 | Δ |
|---|---:|---:|---:|
| 물체 AUROC (%) | 65.08 | 64.67 | −0.42%p |
| 포인트 AUROC (%) | 62.61 | 62.52 | −0.09%p |
| 포인트 AP (%) | 5.28 | 5.19 | −0.08%p |
| 평균 추론 (ms/샘플) | 1,404.49 | 2,169.82 | +765.32 |

이 한 범주에서는 가까운 점 1,024개를 섞어도 성능이 개선되지 않았다. 물체·포인트 지표가 모두 소폭 낮아졌으며, 추론시간은 더 길게 계측됐다. 특징 거리 계산과 점 선택이 테스트 경로에 있으므로 가까운 점을 추가하는 것만으로 속도가 좋아질 이유는 없다. 다만 서로 다른 단일 실행의 시간 차이를 안정적인 속도 차이로 단정하지 않는다. 이 결과만으로 다른 범주의 성능도 판단하지 않는다.

## 실행 기록과 검증

- 최초 시도는 테스트 도중 CUDA `unknown error`로 중단됨. GPU 재사용 가능 상태를 확인한 뒤 동일 설정을 새 결과 폴더에 재실행해 완료함. 실패한 결과는 삭제하지 않음.
- 재실행의 테스트·지표 계산은 완료됨. 이후 검증 코드가 `none; first interpolation retained`라는 메타데이터를 `none`과 정확히 비교해 멈췄으나, 실행 자체의 오류는 아님. 평활화 단계가 실행되지 않은 계측 기록을 확인하고 검증 문자열 조건을 고쳐 `--finalize`로 비교 JSON만 생성함. 탐지 계산 코드는 수정하지 않음.
- [실행 스크립트](../source/run_simple3d_spring_pad_p2048_near1024_far1024_no_smoothing.sh) · [실행·점 선택 코드](../source/run_simple3d_spring_pad_p2048_near1024_far1024_no_smoothing.py) · [비교 JSON](../source/results/simple3d_spring_pad_p2048_near1024_far1024_no_smoothing_20261217_retry/comparison.json) · [완료 요약](../source/results/simple3d_spring_pad_p2048_near1024_far1024_no_smoothing_20261217_retry/gpu_kdtree/minishift/spring_pad/summary.json) · [단계별 시간](../source/results/simple3d_spring_pad_p2048_near1024_far1024_no_smoothing_20261217_retry/gpu_kdtree/minishift/spring_pad/stage_summary.csv)
- [기존 P 2,048 + 먼 2,048, 평활화 없음 보고](W51_Simple3D_spring_pad_P2048_far2048_no_smoothing_ablation.md)
- 대용량 점별 출력·선택 인덱스는 실행 PC의 `/home/test/simple3d-spring-pad-p2048-near1024-far1024-no-smoothing-20261217-retry/`에 보관. GitHub에는 자동 업로드하지 않음.
