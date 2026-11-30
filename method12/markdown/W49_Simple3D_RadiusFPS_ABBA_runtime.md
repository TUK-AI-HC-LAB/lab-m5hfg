# W49 Simple3D 평활화 FPS: 기존 방식과 RadiusFPS 교차 반복 측정

## 질문과 가설

서로 다른 날짜의 캡슐 실행에서는 RadiusFPS의 평활화 FPS 단계가 빨랐지만 전체 추론은 오히려 길게 측정됐음. 이는 방법 자체의 역효과인가, 실행 시점에 따른 다른 단계의 시간 변동인가? 같은 세션에서 실행 순서를 뒤집어 반복하면, RadiusFPS 적용 시 전체 추론 시간이 줄 것으로 예상함.

## 실험 조건

- MiniShift `capsule`: 정상 학습 54개로 만든 **동일한 저장 메모리뱅크** 재사용, 테스트 점군 130개를 각 실행에서 같은 순서로 추론.
- 네 실행 순서: `기존 FPS → RadiusFPS → RadiusFPS → 기존 FPS` (ABBA). 각 실행은 별도 프로세스로 시작해 CUDA·계측 초기 상태를 분리함. 두 방식 모두 각 실행 초기에 워밍업함.
- 특징 집계용 4,096점: 모든 실행에서 동일한 무작위 25% 후보 기반 혼합 FPS. 평활화용 1,024점 선택만 변경함.
- FPFH, GPU KD-tree, 점수 계산, 공식 Simple3D 소스, 입력 목록, 모델 인자 고정. 데이터 로딩·점수 배열 저장·AUROC 계산은 `전체 추론` 측정에서 제외함.
- 검증: 네 실행의 manifest, 공식 소스 해시, 모델 인자, 메모리뱅크 SHA-256, 테스트 순서, AUROC/AP 지표가 동일함.

## 결과

시간 단위는 ms/점군. `Δ = RadiusFPS − 기존 FPS`이며, 음수는 RadiusFPS가 빠름을 뜻함. 각 행은 캡슐 테스트 130개의 평균임.

| 실행 순서 | 조건 | 특징 선택 FPS | 평활화 FPS | 점수 계산 | 전체 추론 |
|---:|---|---:|---:|---:|---:|
| 1 | 기존 FPS | 111.68 | 218.29 | 537.22 | 2,133.70 |
| 2 | RadiusFPS | 114.09 | 20.39 | 348.23 | 1,967.10 |
| 3 | RadiusFPS | 108.92 | 18.70 | 328.84 | 1,858.37 |
| 4 | 기존 FPS | 111.97 | 217.96 | 538.08 | 2,116.33 |
| 기존 FPS 2회 평균 |  | 111.83 | 218.13 | 537.65 | 2,125.01 |
| RadiusFPS 2회 평균 |  | 111.50 | 19.54 | 338.53 | 1,912.74 |
| Δ |  | −0.32 | **−198.58** | **−199.12** | **−212.27** |

RadiusFPS는 평활화 FPS 자체를 평균 **218.13 → 19.54ms**로 줄였고, 전체 추론 평균은 **2,125.01 → 1,912.74ms**로 **212.27ms/점군(약 10.0%)** 줄었음. 두 실행 순서 모두 RadiusFPS가 기존 FPS보다 빨랐음. 점수 계산 단계의 감소폭 199.12ms가 평활화 FPS의 감소폭 198.58ms와 거의 같음. 특징 선택 FPS 시간은 약 111.5–111.8ms로 유사함. 다만 `stage_timings`의 일부 중첩 계측값을 무작정 더해 전체 시간으로 해석하지 않음.

앞선 서로 다른 날짜의 전체 추론 `2,097.71 → 2,148.34ms`는 RadiusFPS가 느리다는 근거가 아니었음. 이번 ABBA 반복은 동일 세션에서 그 방향이 뒤집혔음을 보여 줌. **캡슐에서 동일 성능을 유지하면서 추론 시간을 줄일 수 있다는 판단은 강화됨.** 다만 조건당 2회, ABBA 순서 1세트이므로 통계적 신뢰구간이나 모든 카테고리에서의 일반화까지 주장하지 않음. 네 실행의 물체 AUROC **93.167%**, 포인트 AUROC **81.843%**, 포인트 AP **22.302%**는 모두 같음.

## 재현 경로

- commit: 로컬 실험, 아직 커밋하지 않음
- sh: [교차 반복 실행 스크립트](../source/run_simple3d_radiusfps_repeated_ab.sh) · [ABBA 제어 코드](../source/run_simple3d_radiusfps_repeated_ab.py) · [평가 진입점](../source/measure_simple3d_radiusfps_repeated_ab.py)
- result: [네 실행 원시 요약 CSV](../source/results/radiusfps_repeated_ab_capsule_20261130/runs.csv) · [테스트별 짝지은 시간](../source/results/radiusfps_repeated_ab_capsule_20261130/paired_samples.csv) · [조건 일치 검증 JSON](../source/results/radiusfps_repeated_ab_capsule_20261130/summary.json)
- 단계별 원시 시간: [기존 FPS 1회차](../source/results/radiusfps_repeated_ab_capsule_20261130/run_01_native/gpu_kdtree/minishift/capsule/stage_timings.csv) · [RadiusFPS 1회차](../source/results/radiusfps_repeated_ab_capsule_20261130/run_01_radius/gpu_kdtree/minishift/capsule/stage_timings.csv) · [RadiusFPS 2회차](../source/results/radiusfps_repeated_ab_capsule_20261130/run_02_radius/gpu_kdtree/minishift/capsule/stage_timings.csv) · [기존 FPS 2회차](../source/results/radiusfps_repeated_ab_capsule_20261130/run_02_native/gpu_kdtree/minishift/capsule/stage_timings.csv)
