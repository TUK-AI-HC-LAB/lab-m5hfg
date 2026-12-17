# W51 Simple3D — 정상 특징 거리로 테스트 대표점 선택한 파일럿

## 질문

테스트 점 50만 개에서 좌표 기반 FPS로 특징용 중심점 4,096개를 고르는 대신, 정상 학습 특징과 **가장 가까운 2,048개 + 가장 먼 2,048개**를 고르면 `spring_pad` 탐지 성능과 추론시간이 어떻게 바뀌는가?

## 실행 조건

- 데이터: MiniShift `spring_pad`, 정상 학습 76개, 테스트 130개. 두 조건의 학습·테스트 파일 목록과 공식 Simple3D 소스 해시·인자가 일치함.
- 공통: S=STEP, M=Morton, A=AABB, C=FPS-Cache 변형, K=skip128. P=FPS-Prune 변형은 양쪽 모두 끔. FPFH 40/80/120, 특징 집계 128개, 메모리뱅크 coreset 5% 등 유지.
- **기존 조건:** 테스트 특징용 4,096점을 원본 점 전체에서 FPS로 고름.
- **새 조건:** 학습 시 고른 4,096점 각각의 원본 MSND FPFH를 보관하고, 공식 5% coreset이 고른 인덱스에 해당하는 원본 FPFH만 정상 참조 특징으로 사용함. 테스트의 모든 점에서 이미 계산된 원본 MSND FPFH와 이 정상 특징의 최소 유클리드 거리를 정확히 계산해, 거리 하위 2,048점과 상위 2,048점을 특징용 중심점으로 사용함. 두 묶음은 중복되지 않음.
- 비교에 쓰는 것은 **원본 132차원 FPFH끼리**이고, 최종 이상 점수는 기존과 동일하게 선택된 중심점 주변 128개 FPFH를 집계한 뒤 학습 메모리뱅크와 비교함. 원본 특징과 집계 특징을 직접 비교하지 않음.
- 테스트의 평활화용 1,024점은 별도 원본 FPS로 고름. P를 끈 기존 조건에서 C가 사용한 4,096점의 앞 1,024점은 이 별도 FPS와 동일하므로, **평활화 중심점 선택은 바꾸지 않음**.
- 기존 실행과 새 실행의 정상 메모리뱅크 파일 SHA-256은 둘 다 `6601136825ef4161845c2f7a544e06340e8550c1adb4c582dd951274b4a941b3`으로 일치함.

## 결과

Δ는 새 조건 − 기존 조건. AUROC/AP의 Δ 단위는 %p.

| 지표 | 기존 FPS | 가까운 2,048 + 먼 2,048 | Δ |
|---|---:|---:|---:|
| 물체 AUROC (%) | 72.92 | **73.58** | +0.67%p |
| 포인트 AUROC (%) | **63.11** | 57.26 | −5.85%p |
| 포인트 AP (%) | **4.50** | 1.41 | −3.09%p |
| 평균 추론 (ms/장) | 2,550.86 | **1,781.47** | −769.39 |
| 테스트 특징용 4,096점 선택 계측 (ms/장) | 752.05 | **357.14** | −394.91 |

난이도별 물체 AUROC는 easy 76.00→72.75%, medium 73.75→72.50%, hard 69.00→75.50%였다. 포인트 AUROC는 easy 71.08→60.40%, medium 63.32→57.28%, hard 55.82→54.24%였다.

## 판단

물체 단위 판별은 이 범주에서 거의 유지됐지만, **결함 위치를 찾는 능력은 크게 악화**했다. 따라서 현재의 ‘가장 가까운 절반 + 가장 먼 절반’ 규칙을 FPS의 대체품으로 채택할 근거는 없음. 정상과 매우 가까운 점/먼 점으로 대표점을 몰아 고르면 물체 표면의 공간적 분포가 불균형해질 가능성이 있으나, 선택점 위치를 저장·시각화하지 않았으므로 이를 **확정 원인으로 주장하지 않음**.

평균 추론시간은 짧게 측정됐지만 두 실행일이 다르다. 위 시간은 계측 범위가 포함된 실행값이며 순수 커널 속도나 반복 실험 평균이 아님. 또한 현재 한 범주 한 번의 실행이므로 전체 카테고리 일반화도 주장하지 않음.

## 재현 근거

- 실행: [실행 스크립트](../source/run_simple3d_spring_pad_feature_guided_test.sh) · [실행 코드](../source/run_simple3d_spring_pad_feature_guided_test.py)
- 결과: [비교 JSON](../source/results/simple3d_spring_pad_feature_guided_test_20261217_v3/comparison.json) · [새 요약](../source/results/simple3d_spring_pad_feature_guided_test_20261217_v3/gpu_kdtree/minishift/spring_pad/summary.json) · [단계별 시간](../source/results/simple3d_spring_pad_feature_guided_test_20261217_v3/gpu_kdtree/minishift/spring_pad/stage_summary.csv) · [이미지별 점수·시간](../source/results/simple3d_spring_pad_feature_guided_test_20261217_v3/gpu_kdtree/minishift/spring_pad/test_timings.csv) · [선택 거리 요약](../source/results/simple3d_spring_pad_feature_guided_test_20261217_v3/gpu_kdtree/minishift/spring_pad/selection_summary.csv)
- 기존 기준선: [P를 끈 실험](W51_Simple3D_spring_pad_P_training_vs_test_ablation.md) · [기존 요약](../source/results/simple3d_spring_pad_no_p_20261216/aabb_cache_skip128_no_prune/gpu_kdtree/minishift/spring_pad/summary.json)
- 원본 점별 점수와 메모리뱅크 파일은 실행 PC의 `/home/test/simple3d-spring-pad-feature-guided-20261217-v3/`에 보관. 데이터셋·모델 파일은 GitHub에 올리지 않음.
