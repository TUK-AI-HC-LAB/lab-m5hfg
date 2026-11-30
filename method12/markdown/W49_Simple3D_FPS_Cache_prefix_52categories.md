# W49 Simple3D — 평활화 중심점 재사용, 전체 52개 카테고리

## 질문과 가설

특징 집계용 혼합 샘플러가 선택한 4,096점의 앞 1,024점을 이상 점수 평활화에도 쓰면, 두 번째 FPS 계산을 없애면서 탐지 성능을 유지할 수 있는가? 캡슐 한 범주의 [선행 실험](W49_Simple3D_FPS_Cache_prefix_capsule.md)에서 시간이 줄었지만 포인트 AUROC도 낮아졌으므로, MiniShift 12개와 Anomaly-ShapeNet 40개 전체에서 확인함.

**혼합 샘플러의 앞 1,024점을 Simple3D 평활화에 쓰는 구체적 설정은 우리 실험에서 적용·검증함.** 앞부분 재사용 원리 자체는 [FlashFPS의 FPS-Cache](https://arxiv.org/html/2604.17720#S3.SS3)에 이미 있으나, 여기서는 정확한 FPS 결과의 무손실 캐시를 그대로 적용한 것이 아님. 혼합 샘플러의 앞 1,024점은 원본 점군에서 독립적으로 실행한 FPS 1,024점과 다름. **평활화 대표점 선택 자체를 바꾸는 실험**임.

## 비교 조건

- 기준: 기존 GPU KD-tree + 특징 집계용 혼합 샘플러 + 평활화용 원본 FPS 1,024점. [MiniShift 기준 결과](../source/results/minishift_hybrid_fps_20261112/hybrid/gpu_kdtree/minishift/) · [Anomaly-ShapeNet 기준 결과](../source/results/shapenet_hybrid_fps_20261111/hybrid/gpu_kdtree/shapenet/)
- 새 조건: 특징 집계 4,096점 선택 결과의 **앞 1,024점**을 같은 샘플의 평활화 중심점으로 재사용. 그 외 FPFH 40·80·120, GPU KD-tree, 128점 특징 집계 이웃, 12점 평활화 이웃, 정상 메모리뱅크, 점수 보간·최종 점수 계산은 유지함.
- 기존 실험의 카테고리별 **동일한 메모리뱅크 파일**을 다시 불러왔으며, SHA-256과 테스트 목록, 공식 코드의 Python 소스 해시, 주요 설정 및 샘플 수를 검증함. 학습·메모리뱅크 구성 시간은 이번 비교에 포함하지 않음.
- 지표는 카테고리별 AUROC·AP를 계산한 뒤 각 데이터셋에서 동일 가중치로 평균함. `Δ = 새 조건 − 기준`; AUROC·AP의 Δ 단위는 **%p**, 시간의 Δ 단위는 **ms/샘플**. 추론 시간은 특징 추출과 점수 계산이며 데이터 로딩·저장·지표 집계는 제외함.
- 두 결과는 **다른 시점에 실행**했으므로 전체 추론 시간 차이에는 실행 환경 변동도 섞일 수 있음. 특정 단계의 계산 제거 여부는 단계별 계측으로 따로 확인함.

## 전체 결과

| 데이터셋 (카테고리) | 지표 | 기준 | 재사용 | Δ |
|---|---|---:|---:|---:|
| MiniShift (12) | 물체 AUROC (%) | 65.160 | 66.806 | +1.646%p |
|  | 포인트 AUROC (%) | 66.992 | 66.230 | **−0.761%p** |
|  | 포인트 AP (%) | 6.528 | 6.434 | −0.093%p |
|  | 평균 추론 (ms/샘플) | 2,262.41 | 1,972.96 | −289.46 (−12.79%) |
|  | 평활화 FPS/캐시 반환 (ms/샘플) | 217.06 | 0.15 | −216.91 |
| Anomaly-ShapeNet (40) | 물체 AUROC (%) | 88.603 | 88.864 | +0.260%p |
|  | 포인트 AUROC (%) | 94.304 | 93.951 | **−0.353%p** |
|  | 포인트 AP (%) | 52.794 | 51.724 | **−1.070%p** |
|  | 평균 추론 (ms/샘플) | 331.08 | 289.33 | −41.75 (−12.61%) |
|  | 평활화 FPS/캐시 반환 (ms/샘플) | 25.84 | 0.15 | −25.69 |

숫자는 [52개 카테고리 원시 비교표](../source/results/all_smoothing_cache_20261129/category_comparison.csv)와 [데이터셋별 평균표](../source/results/all_smoothing_cache_20261129/macro_by_dataset.csv)에서 재계산 가능함. MiniShift의 `easy`·`medium`·`hard`별 변화는 [난이도별 비교표](../source/results/all_smoothing_cache_20261129/difficulty_comparison.csv)에 있음.

## 카테고리별 변동과 해석

- 추론 시간은 MiniShift **12/12개**, Anomaly-ShapeNet **39/40개**에서 감소함. 예외인 `ashtray0`은 306.93→444.40ms/샘플로 증가했음. 다른 단계의 변동이 있는지 원시 단계 기록으로 확인해야 하며, 이 한 범주의 전체 시간 증가를 재사용 알고리즘의 고유 비용으로 단정하지 않음.
- 별도 평활화 FPS는 두 데이터셋의 **52/52개 카테고리**에서 제거되어 캐시 반환 계측 약 0.15ms/샘플로 바뀜. 평균 PyTorch 최대 할당 메모리는 MiniShift 약 4.867GiB, Anomaly-ShapeNet 약 3.340GiB로 기준과 사실상 같음.
- 포인트 AUROC가 높아진 카테고리는 MiniShift **2/12개**, Anomaly-ShapeNet **7/40개**뿐임. 물체 AUROC가 소폭 높아졌다는 이유만으로 위치 탐지 품질을 유지했다고 주장할 수 없음.
- MiniShift `plastic_cylinder`의 포인트 AUROC는 **−2.147%p**, `spring_pad`의 물체 AUROC는 **−6.917%p**. Anomaly-ShapeNet `tap0` 포인트 AUROC는 **−1.550%p**. 대표점 위치 변경이 점수 분포를 흔드는 사례를 우선 분석할 필요가 있음.

## 판단

평활화 FPS 호출 제거와 해당 단계 시간 감소는 전체 카테고리에서 재현됨. 전체 추론 시간도 대부분의 카테고리에서 줄었음. 그러나 두 데이터셋 모두 포인트 AUROC가 평균적으로 하락했고, Anomaly-ShapeNet의 포인트 AP 하락은 1%p를 넘음. 따라서 **현재의 단순 앞부분 재사용을 ‘동일 탐지 성능의 가속’으로 채택할 근거는 부족함**. 다음에는 별도 FPS 비용을 없애면서 원본 평활화 대표점의 공간 분포나 위치 탐지 품질을 보존할 방법이 필요함.

## 재현 근거

- [실행 스크립트](../source/run_simple3d_smoothing_cache_all.sh) · [카테고리 실행·검증 코드](../source/run_simple3d_smoothing_cache_all.py) · [측정 코드](../source/measure_simple3d_smoothing_cache_all.py) · [중심점 재사용 어댑터](../source/simple3d_smoothing_cache_prefix_all.py)
- [52개 작업 계획과 소스 해시](../source/results/all_smoothing_cache_20261129/plan.json) · [완료 기록](../source/results/all_smoothing_cache_20261129/progress.json) · [검증 코드 정정 기록](../source/results/all_smoothing_cache_20261129/verification_revision.json)
- [카테고리별 성능·단계 시간·자원](../source/results/all_smoothing_cache_20261129/category_comparison.csv) · [난이도별 성능](../source/results/all_smoothing_cache_20261129/difficulty_comparison.csv) · [데이터셋별 평균](../source/results/all_smoothing_cache_20261129/macro_by_dataset.csv)
- 재실행: WSL에서 `bash /mnt/c/Users/test/Desktop/Codex/lab-m5hfg/method12/source/run_simple3d_smoothing_cache_all.sh`. 기존 결과가 있으면 덮어쓰지 않고 검증 후 건너뜀. 대용량 샘플별 점수와 메모리뱅크는 WSL의 `/home/test/simple3d-all-smoothing-cache-20261129` 및 기존 W46 원본 경로에 저장됨.
