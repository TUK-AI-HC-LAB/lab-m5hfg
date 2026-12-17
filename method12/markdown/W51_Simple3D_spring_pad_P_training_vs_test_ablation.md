# W51 Simple3D — spring_pad에서 P 실패 위치 분리

## 질문과 방법

`spring_pad`에서 FPS-Prune 변형 `P`를 켜면 물체 AUROC가 떨어졌다. 하락이 **학습 시 정상 메모리뱅크를 만드는 4,096점 선택**에서 생기는지, **테스트 시 4,096점 선택**에서 생기는지 분리했다.

`S=STEP`, `M=Morton`, `A=AABB`, `C=FPS-Cache 변형`, `K=skip128`과 공식 Simple3D 인자는 고정했다. P만 학습/테스트 단계에 독립적으로 켜거나 껐다. P를 끄면 원본 점 전체에서 FPS로 4,096점을 고른다. P를 켜면 원본 점의 25% 후보에서 2,048점을 FPS로 고르고, 나머지 2,048점을 후보 인덱스 순으로 채운다.

| 조건 | 학습 4,096점 | 테스트 4,096점 | 메모리뱅크 |
|---|---|---|---|
| 양쪽 P 끔 | 원본 FPS | 원본 FPS | 새로 구성 |
| 학습만 P | P 혼합 선택 | 원본 FPS | 새로 구성 |
| 테스트만 P | 원본 FPS | P 혼합 선택 | 새로 구성 |
| 양쪽 P 켬 | P 혼합 선택 | P 혼합 선택 | 새로 구성 |

- MiniShift `spring_pad`: 정상 학습 76개, 테스트 130개(정상 10개·불량 120개).
- 양쪽 P 켬/끔은 앞선 전체 실행 결과를 재사용하고, 교차 조건 둘은 2026-12-17에 새로 실행했다. 네 조건의 학습·테스트 파일 목록, 공식 Simple3D 소스 해시, 기본 인자가 일치함을 확인했다.
- AUROC/AP는 높을수록 좋다. 시간은 특징 추출+점수 계산의 계측된 평균이며, 서로 다른 날의 실행을 섞었으므로 엄격한 속도 차이로 해석하지 않는다.

## 결과

| P 적용 단계 | 물체 AUROC (%) | 포인트 AUROC (%) | 포인트 AP (%) | 평균 추론 (ms/장) |
|---|---:|---:|---:|---:|
| 학습·테스트 모두 끔 | **72.92** | **63.11** | **4.50** | 2,550.86 |
| 학습에만 적용 | 65.58 | 61.85 | 4.22 | 1,725.10 |
| 테스트에만 적용 | 62.75 | 62.46 | 4.17 | 1,392.30 |
| 학습·테스트 모두 적용 | 55.08 | 62.70 | 4.09 | 1,144.12 |

양쪽 P를 끈 조건을 기준으로 **학습에만 P를 적용하면 물체 AUROC −7.33%p**, **테스트에만 적용하면 −10.17%p**였다. 양쪽에 적용하면 −17.83%p였다. 두 단독 하락의 합과 양쪽 하락의 차이는 물체 AUROC에서 −0.33%p로 작았다.

정상 샘플 `good/9.txt`의 물체 점수는 양쪽 끔 24.65, 학습만 P 32.02, 테스트만 P 41.17, 양쪽 P 55.80이었다. 이 샘플에서 학습·테스트 각각의 변화가 정상 점수를 올렸고, 함께 적용했을 때 가장 높아졌다. 단일 샘플 점수는 메커니즘 설명을 위한 사례이지 전체 범주의 통계는 아니다.

## 판단

**한쪽만 실패한 것이 아니다.** `spring_pad`에서는 학습 메모리뱅크를 만들 때 P를 써도 성능이 떨어지고, 테스트 대표점을 고를 때 P를 써도 성능이 떨어졌다. 물체 AUROC 기준으로는 테스트 측의 단독 하락이 더 컸다. 따라서 테스트 선택만 원본 FPS로 되돌리거나, 학습 선택만 원본 FPS로 되돌려서는 기준 성능 72.92%가 회복되지 않는다.

이는 P가 두 단계의 4,096점 집합을 바꾼다는 사실과 연결되지만, **어떤 물체 부위나 결함점이 누락되었는지는 이 지표만으로 확정할 수 없다.** 범주 하나, 조건별 한 번 실행, 서로 다른 날 측정한 기준선을 포함한다는 한계도 있다.

## 재현 근거

- commit: GitHub에서 이 문서의 History로 확인.
- sh: [실행 스크립트](../source/run_simple3d_spring_pad_p_phase_ablation.sh)
- code: [단계별 P 전환 코드](../source/run_simple3d_spring_pad_p_phase_ablation.py)
- result: [네 조건 비교 JSON](../source/results/simple3d_spring_pad_p_phase_ablation_20261217/comparison.json)
- raw: [학습만 P 이미지별 점수·시간](../source/results/simple3d_spring_pad_p_phase_ablation_20261217/train_p_only/gpu_kdtree/minishift/spring_pad/test_timings.csv) · [테스트만 P 이미지별 점수·시간](../source/results/simple3d_spring_pad_p_phase_ablation_20261217/test_p_only/gpu_kdtree/minishift/spring_pad/test_timings.csv)
- 기존 양쪽 P 켬: [요약](../source/results/simple3d_all_step_morton_aabb_pck_20261215/13_aabb_all_fps/gpu_kdtree/minishift/spring_pad/summary.json)
- 기존 양쪽 P 끔: [요약](../source/results/simple3d_spring_pad_no_p_20261216/aabb_cache_skip128_no_prune/gpu_kdtree/minishift/spring_pad/summary.json)
