# W51 Simple3D — spring_pad에서 P만 제거한 실험

## 질문

여섯 변경 `S=STEP`, `M=Morton`, `A=AABB`, `P=FPS-Prune 변형`, `C=FPS-Cache 변형`, `K=skip128`을 모두 적용했을 때 `spring_pad` 물체 AUROC가 낮아졌다. **S·M·A·C·K를 유지하고 P만 끄면 성능이 회복되는가?**

여기서 P는 특징용 4,096점을 고를 때 원본 점의 25%만 후보로 뽑고, 그중 2,048점을 FPS로 선택한 뒤 나머지 2,048점을 후보의 인덱스 순서로 채우는 혼합 방식이다. P를 끄면 원본 점 전체에서 기존 FPS로 4,096점을 고른다.

## 비교 조건

| 조건 | FPFH 120-NN | 특징용 4,096점 | 평활화용 1,024점 | FPS 거리 갱신 |
|---|---|---|---|---|
| 여섯 변경 | STEP+M+A | P 혼합 FPS | C: 특징용 점의 앞 1,024점 재사용 | K |
| **P만 제거** | STEP+M+A | **원본 점 전체에서 FPS** | C 유지 | K 유지 |

- 데이터: MiniShift `spring_pad`, 정상 학습 76장·테스트 130장(정상 10장·불량 120장).
- 두 조건 모두 정상 메모리뱅크를 새로 구성했다. 학습·테스트 파일 목록(`manifest.json`), 기본 인자, 공식 구현체 소스 해시가 일치함을 확인했다.
- `Δ = P만 제거 − 여섯 변경`. AUROC·AP의 Δ 단위는 **%p**, 추론시간의 Δ 단위는 **ms/장**이다.
- 추론시간은 특징 추출과 점수 계산의 샘플당 평균이며 데이터 로딩·결과 저장·지표 계산은 제외한다. 두 조건은 서로 다른 날에 한 번씩 실행했으므로 시간 차이에 실행 환경 변동이 섞일 수 있다.

## 결과

| 지표 | 여섯 변경 | P만 제거 | Δ |
|---|---:|---:|---:|
| 물체 AUROC (%) | 55.08 | **72.92** | +17.83%p |
| 포인트 AUROC (%) | 62.70 | **63.11** | +0.41%p |
| 포인트 AP (%) | 4.09 | **4.50** | +0.41%p |
| 평균 추론 (ms/장) | **1,144.12** | 2,550.86 | +1,406.74 |

기존 GPU KD-tree+원본 FPS 기준선도 `spring_pad` 물체 AUROC **72.92%**, 포인트 AUROC **63.11%**, 포인트 AP **4.50%**였다. P를 제거한 이번 실행의 **130장 이미지 점수는 기준선의 해당 130장 점수와 모두 정확히 같았다.** 따라서 이 범주의 물체 점수에서 S·M·A·C·K만으로 추가 하락은 관찰되지 않았다. 단, 점별 출력까지 비트 단위로 같다는 주장은 아니다.

MiniShift의 이미지 점수는 점별 점수 중 높은 **80개 점수의 평균**이다. 앞선 진단에서 정상 이미지 `good/9.txt`의 점수는 원본 FPS **24.65** → P 사용 **32.68** → P+C 사용 **55.80**이었다. 이번 P 제거 실행에서는 다시 **24.65**가 되었다. 정상 이미지가 불량 이미지보다 높은 순위에 놓이던 현상이 사라진 것이다.

## 해석과 범위

**`spring_pad`의 하락은 P가 켜진 조건과 P·C의 결합에 연결된다.** P를 끄면 전체 점에서 수행한 4,096점 FPS의 앞 1,024점이 별도로 수행한 1,024점 FPS 결과와 일치한다(`good/9.txt`에서 1,024/1,024개 일치 확인). 따라서 이 조건에서는 C가 평활화 중심점 선택을 바꾸지 않고 FPS 호출만 없앤다. 반대로 P를 켜면 후보를 먼저 25%로 줄이므로 이 동일성이 깨진다.

속도는 정확도와 반대 방향으로 움직였다. P를 제거한 조건은 여섯 변경보다 약 **1.41초/장 느리게** 측정됐다. 특징용 FPS를 원본 50만 점 전체에서 다시 수행하기 때문이다. 시간 차이의 정확한 크기는 같은 날 교차 순서로 반복 실행해 확인해야 한다.

이 결과는 **`spring_pad` 한 범주에 대한 P 제거 실험**이다. 모든 카테고리에서 P를 제거하는 것이 더 낫다는 결론은 아니다. 또한 P를 켰을 때의 첫 하락에는 학습 메모리뱅크와 테스트 대표점이 함께 바뀌었으므로, 둘 중 어느 쪽이 주된 원인인지는 이 실험만으로 분리할 수 없다.

## 재현 근거

- 실행: [P 제거 실행 스크립트](../../method12/source/run_simple3d_spring_pad_no_p.sh) · [실행 코드](../../method12/source/run_simple3d_spring_pad_no_p.py)
- 새 결과: [조건·소스 해시](../../method12/source/results/simple3d_spring_pad_no_p_20261216/plan.json) · [수치 비교 JSON](../../method12/source/results/simple3d_spring_pad_no_p_20261216/comparison.json) · [새 요약](../../method12/source/results/simple3d_spring_pad_no_p_20261216/aabb_cache_skip128_no_prune/gpu_kdtree/minishift/spring_pad/summary.json) · [새 이미지별 점수·시간](../../method12/source/results/simple3d_spring_pad_no_p_20261216/aabb_cache_skip128_no_prune/gpu_kdtree/minishift/spring_pad/test_timings.csv)
- 이전 결과: [여섯 변경 요약](../../method12/source/results/simple3d_all_step_morton_aabb_pck_20261215/13_aabb_all_fps/gpu_kdtree/minishift/spring_pad/summary.json) · [기존 GPU KD-tree+원본 FPS 이미지별 점수](../../method12/source/results/minishift_hybrid_fps_20261112/original_fps/gpu_kdtree/minishift/spring_pad/test_timings.csv)
- 원본 점별 점수 파일과 메모리뱅크는 GitHub에 올리지 않고 실행 PC의 `/home/test/simple3d-spring-pad-no-p-20261216/`에 보관한다.
