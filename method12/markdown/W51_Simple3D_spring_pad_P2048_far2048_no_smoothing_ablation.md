# W51 Simple3D — P 2,048 + 먼 특징 2,048: 평활화 제거 실험

## 질문과 예상

테스트 대표점 선택을 그대로 둔 채 평활화용 1,024점 선택·12점 평균·2차 보간을 없애면 추론시간을 줄이면서 탐지 성능을 유지할 수 있는가? 평활화 단계의 계산이 사라지므로 추론시간은 짧아질 것으로 예상했다. 성능 변화의 방향은 미리 단정하지 않았다.

## 바꾼 부분

- MiniShift `spring_pad` 정상 학습 76개, 테스트 130개(정상 10개·불량 120개)를 사용했다.
- 학습 구성, 정상 메모리뱅크, 테스트 4,096점 선택(P 2,048 + 정상 FPFH에서 먼 2,048), 특징 추출·점수 계산, **4,096점에서 전체 점으로의 1차 보간**은 유지했다.
- 그 뒤의 **1,024점 별도 FPS → 각 점 주변 12개 점수 평균 → 전체 점으로 2차 보간**만 제거했다. 따라서 최종 포인트 점수는 1차 보간 결과이며, 물체 점수는 기존과 같이 상위 80개 포인트 점수의 평균이다.
- 테스트 목록, 공식 Simple3D 소스·옵션, 정상 메모리뱅크 SHA-256, P·먼 점을 포함한 테스트 대표점 인덱스 배열이 두 실험에서 동일함을 확인했다. GT는 점 선택에 사용하지 않았다.

## 결과

차이 Δ는 `평활화 없음 − 평활화 있음`이다. AUROC·AP 차이의 단위는 `%p`, 시간 차이의 단위는 `ms/샘플`이다. 각 조건은 한 범주에서 한 번 실행했다.

| 지표 | 평활화 있음 | 평활화 없음 | Δ |
|---|---:|---:|---:|
| 물체 AUROC (%) | 67.75 | 65.08 | −2.67%p |
| 포인트 AUROC (%) | 62.63 | 62.61 | −0.02%p |
| 포인트 AP (%) | 4.87 | 5.28 | +0.41%p |
| 평균 추론 (ms/샘플) | 2,022.81 | 1,404.49 | −618.32 |

평활화를 빼자 평균 추론시간은 약 **30.6% 짧게** 계측됐다. 포인트 AUROC는 거의 같고 AP는 소폭 높았지만, 물체 AUROC는 **2.67%p 낮아졌다**. 따라서 이 `spring_pad` 조건에서는 속도를 얻는 대신 물체 판별 성능을 잃는 결과다. 별도 실행의 시간 비교이므로 반복 측정 없는 확정적 속도 향상 주장으로 사용하지 않는다. 이 한 범주의 결과를 다른 범주에 일반화하지 않는다.

## 재현 근거

- 실행: [셸 스크립트](../source/run_simple3d_spring_pad_p2048_far2048_no_smoothing.sh) · [평활화 제거 코드](../source/run_simple3d_spring_pad_p2048_far2048_no_smoothing.py)
- 수치·동일 조건 검증: [비교 JSON](../source/results/simple3d_spring_pad_p2048_far2048_no_smoothing_20261217/comparison.json) · [평활화 제거 요약](../source/results/simple3d_spring_pad_p2048_far2048_no_smoothing_20261217/gpu_kdtree/minishift/spring_pad/summary.json) · [단계별 시간](../source/results/simple3d_spring_pad_p2048_far2048_no_smoothing_20261217/gpu_kdtree/minishift/spring_pad/stage_summary.csv)
- 평활화 적용 기준: [기존 실험 보고서](W51_Simple3D_spring_pad_P2048_far2048_test_pilot.md) · [기존 요약](../source/results/simple3d_spring_pad_p2048_far2048_test_20261217_v2/gpu_kdtree/minishift/spring_pad/summary.json)
- 대용량 점별 출력과 선택 인덱스 원본은 실행 PC의 `/home/test/simple3d-spring-pad-p2048-far2048-no-smoothing-20261217/`에 보관했다. GitHub에는 자동 업로드하지 않았다.
