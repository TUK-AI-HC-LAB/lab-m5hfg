# W49 Simple3D: 혼합 FPS·FPS 갱신 생략 구성의 단계별 비교

## 무엇을 비교하는가

MiniShift `capsule`의 50만 점 점군을 대상으로, 아래 세 **완료된 실행**을 비교함. 세 실행 모두 정상 학습 54개·테스트 130개, RTX 5080, 같은 테스트 목록·모델 인자·공식 Simple3D Python 소스임. `기존 GPU KD-tree`는 FPFH 이웃 탐색을 GPU KD-tree로 옮긴 초기 기준이며, `혼합 FPS+STEP`은 2026-11-14 실행, `후속 최속 구성`은 2026-11-25 실행임. 마지막 구성의 **1,153.98ms는 RadiusFPS 적용 결과가 아님**.

| 이름 | 아래에서 사용하는 뜻 | 원시 결과 |
|---|---|---|
| 기존 GPU KD-tree | FPFH 120-NN은 GPU KD-tree, 특징·평활화 대표점은 원본 전체 점군의 PointNet2 FPS | [요약](../../method12/source/results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule/summary.json) · [단계별 시간](../../method12/source/results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule/stage_summary.csv) |
| 혼합 FPS+STEP | 무작위 후보 기반 혼합 FPS + FPFH용 STEP(512묶음, Lloyd 갱신 50회) | [요약](../../method12/source/results/capsule_step_flashfps_e2e_20261114/step/gpu_kdtree/minishift/capsule/summary.json) · [단계별 시간](../../method12/source/results/capsule_step_flashfps_e2e_20261114/step/gpu_kdtree/minishift/capsule/stage_summary.csv) |
| 후속 최속 구성 | 같은 혼합 FPS에 FPS 갱신 생략, STEP 이웃 탐색의 Morton AABB·Radix 인덱스, 1차 보간 후보 탐색을 추가 | [요약](../../method12/source/results/indexed_interp_all_categories_20261125/capsule/skip/capsule/radix/step/gpu_kdtree/minishift/capsule/summary.json) · [단계별 시간](../../method12/source/results/indexed_interp_all_categories_20261125/capsule/skip/capsule/radix/step/gpu_kdtree/minishift/capsule/stage_summary.csv) |

여기서 `FPS 갱신 생략(skip128)`은 **FPS가 고르는 대표점 수를 줄이는 방법이 아님**. 새 대표점이 어떤 3D 묶음의 점들에 저장된 최근접 거리를 절대 줄일 수 없으면, 그 묶음의 거리 재계산을 건너뛰는 방법임. FPFH의 `STEP` 이웃 찾기와는 **다른 단계의 가지치기**임.

## 1. 파이프라인의 어디를 바꿨는가

①~⑤는 정상 학습 점군과 테스트 점군에 모두 적용되는 특징 처리임. **학습 단계**에서는 정상 점군의 특징으로 메모리뱅크를 구성함. **실행(추론) 단계**에서는 테스트 점군의 특징을 이미 만들어 둔 메모리뱅크와 비교하고, ⑦~⑨로 점수를 완성함. 아래 시간은 테스트 130개에서 측정한 **추론시간**이며, 메모리뱅크 구성 시간은 포함하지 않음.

| 실행 순서·단계                      | 기존 GPU KD-tree                                                         | 혼합 FPS+STEP                                                                 | 후속 최속 구성에서 추가로 바꾼 것                                                        | 담당 코드 | 기존 / 혼합 / 최속 (ms) |
| ----------------------------- | ---------------------------------------------------------------------- | --------------------------------------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --- |
| ① 원본 점군·법선                    | 50만 점 입력, CPU Open3D로 법선 계산                                            | 동일                                                                          | 동일                                                                         | [원본 특징 흐름](https://github.com/hustCYQ/MiniShift-Simple3D/blob/5951e097ed5f6c52c1e058490f8c64f9b6323501/feature_extractors/features.py) | 109.96 / 107.82 / 108.94 |
| ② FPFH용 120개 이웃 찾기            | GPU KD-tree에서 각 원본 점의 최근접 120점 찾음. 같은 결과의 앞 40·80·120개를 FPFH 세 스케일에 사용 | 512개 공간 묶음을 Lloyd 방식으로 50회 갱신하고 STEP 탐색으로 120-NN을 찾음                        | Morton 순서로 점을 묶어 AABB(축 정렬 경계상자)와 Radix 탐색 사용. **Lloyd 50회는 하지 않음**        | [첫 STEP 연결](../../method12/source/run_simple3d_capsule_step_flashfps.py) · [Morton AABB 연결](../../method12/source/run_simple3d_morton_aabb_e2e.py) | 1,106.81 / 606.18 / 433.20 |
| ③ FPFH 특징 계산                  | 찾아온 40·80·120 이웃으로 FPFH 계산                                             | FPFH 계산식 유지                                                                 | 계산식 유지. 이웃을 찾는 경로만 달라짐                                                     | [GPU FPFH](../../method12/source/simple3d_gpu_kdtree.py) | 38.94 / 42.59 / 42.90 |
| ④ 특징 집계용 4,096점 선택            | 원본 50만 점 전체에서 PointNet2 FPS로 4,096점 선택                                 | 전체에서 시드 42로 **무작위 25% 후보**를 고른 뒤, 그 안에서 기존 FPS 2,048점 + 미선택 후보 2,048점 순서 채움 | 후보·최종 4,096점 구성은 같음. 직접 FPS로 고르는 2,048점의 **불필요한 거리 갱신만 건너뛰는 `skip128`** 적용 | [혼합 FPS](../../method12/source/simple3d_shapenet_hybrid_fps.py) · [skip128 CUDA](../../method12/source/pilot_simple3d_fps_skip_updates.cu) | 분리 불가 / 113.85 / 75.68 |
| ⑤ 대표점마다 128개 이웃의 특징 집계        | GPU KD-tree 128-NN과 특징 평균                                              | 동일                                                                          | 동일                                                                         | [집계 구현](../../method12/source/simple3d_gpu_kdtree.py) | 31.90 / 33.56 / 34.05 |
| 학습 단계: 정상 메모리뱅크 구성 | 정상 학습 점군에 ①~⑤를 적용해 얻은 특징을 모아 정상 메모리뱅크를 만듦 | 혼합 FPS의 ④가 달라 기준판과 메모리뱅크 내용이 달라짐 | 혼합 FPS+STEP판과 메모리뱅크 SHA-256 동일 | [원본 특징 흐름](https://github.com/hustCYQ/MiniShift-Simple3D/blob/5951e097ed5f6c52c1e058490f8c64f9b6323501/feature_extractors/features.py) | — (학습 시간은 이 추론시간 표에 없음) |
| ⑥ 실행 단계: 정상 메모리뱅크 사용             | 테스트 점군의 집계 특징을 학습 단계에서 만든 정상 메모리뱅크와 최근접 비교                                                   | 동일한 점수 계산, 단 ④가 달라 메모리뱅크 자체는 기준판과 다름                                        | 혼합 FPS+STEP 실행과 **메모리뱅크 SHA-256 동일**                                       | [원본 점수 계산](https://github.com/hustCYQ/MiniShift-Simple3D/blob/5951e097ed5f6c52c1e058490f8c64f9b6323501/feature_extractors/features.py#L175) | 4.03+0.43 / 2.37+0.21 / 3.30+0.21 |
| ⑦ 1차 보간: 4,096점 점수 → 원본 50만 점 | 각 원본 점에서 대표점 4,096개와 비교해 가까운 3개로 점수 보간                                 | 같은 전체 비교·정렬 방식                                                              | GPU 인덱스에서 **후보 8개**를 찾고 거리를 재계산해 가까운 3개 사용. 동점·경계가 애매하면 기존 전체 비교로 되돌아감     | [보간 교체](../../method12/source/run_simple3d_indexed_interp_ab.py) · [후보 재검사](../../method12/source/pilot_simple3d_interpolation_rerank.py) | 223.18 / 243.60 / 116.83 |
| ⑧ 평활화용 1,024점 선택              | 원본 50만 점 전체에서 PointNet2 FPS                                            | 기존 FPS 그대로                                                                  | 원본 전체에서 1,024점을 고르되, **같은 `skip128` 거리 갱신 생략** 적용. RadiusFPS 아님            | [skip128 연결](../../method12/source/run_simple3d_indexed_interp_ab.py) | 분리 불가 / 220.37 / 101.06 |
| ⑨ 평활화 12-NN·2차 보간·최종 점수       | 1,024점 주변 12개 점수를 평균하고, 50만 점에 2차 보간. 최종 상위 80점으로 물체 점수 계산             | 동일                                                                          | 동일. **2차 보간은 ⑦의 인덱스 방식으로 바꾸지 않음**                                          | [원본 평활화·점수](https://github.com/hustCYQ/MiniShift-Simple3D/blob/5951e097ed5f6c52c1e058490f8c64f9b6323501/feature_extractors/features.py#L197) | 5.27+54.86+0.61 / 5.60+59.26+0.64 / 5.61+59.59+0.61 |

`skip128`의 `128`은 **FPS 후보 점을 정렬해 나누는 공간 묶음 수**임. 각 묶음의 AABB와 현재 최근접 거리의 상한을 이용해, 새 대표점이 기존 기록을 갱신할 수 없는 묶음만 건너뜀. 대표점 128개를 선택한다는 뜻도, 집계 이웃 수 128을 바꿨다는 뜻도 아님. [묶음 준비 코드](../../method12/source/pilot_simple3d_fps_far_pruning.py) · [FPS 갱신 생략 코드](../../method12/source/pilot_simple3d_fps_skip_updates.cu)

표의 시간 열은 **기존 GPU KD-tree / 혼합 FPS+STEP / 후속 최속 구성** 순서이며, 단위는 테스트 점군 1개당 평균 ms임. ③은 FPFH 40·80·120 스케일 계산 시간의 합, ⑤는 128-NN 탐색만, ⑥은 `cdist+min`, ⑨는 `12-NN+2차 보간+상위 80점 선택` 순서임. ②의 STEP 시간에는 인덱스 준비가 포함되지만 기존 GPU KD-tree의 별도 트리 생성 15.60ms는 포함되지 않음. 기존 GPU KD-tree의 ④·⑧ FPS는 한 라벨로만 기록돼 개별 시간이 없으며, **두 호출 합계는 1,027.45ms**임. 나머지 준비·이동 시간은 각 행에 모두 포함되지 않으므로 행을 더해 전체 추론시간을 계산하면 안 됨.

## 2. 단계별 측정값

모두 **테스트 점군 1개당 평균 ms**. `—`는 값이 없거나 원시 계측에서 분리되지 않았다는 뜻이지 0ms가 아님. 원본 GPU KD-tree판은 특징용·평활화용 FPS를 같은 `fps` 라벨로 기록해 둘의 개별 평균을 구분할 수 없음. 두 호출을 합친 시간은 `513.73ms/호출 × 2회 = 1,027.45ms/점군`으로 계산함.

| 측정 단계 | 기존 GPU KD-tree | 혼합 FPS+STEP | 후속 최속 구성 | STEP→최속 차이 |
|---|---:|---:|---:|---:|
| CPU 법선 계산 | 109.96 | 107.82 | 108.94 | +1.12 |
| FPFH용 전체 120-NN 이웃 찾기¹ | 1,106.81 | 606.18 | 433.20 | −172.98 |
| 특징용 4,096점 FPS | — | 113.85 | 75.68 | −38.17 |
| 평활화용 1,024점 FPS | — | 220.37 | 101.06 | −119.31 |
| FPS 두 호출 합계 | 1,027.45 | 334.21 | 176.74 | −157.47 |
| 특징 집계용 128-NN | 31.90 | 33.56 | 34.05 | +0.49 |
| 1차 점수 보간 | 223.18 | 243.60 | 116.83 | −126.77 |
| 2차 점수 보간 | 54.86 | 59.26 | 59.59 | +0.33 |
| **전체 평균 추론** | **2,779.21** | **1,608.19** | **1,153.98** | **−454.22** |

¹ FPFH용 120-NN 행은 인덱스 준비와 탐색을 포함하는 **상위 계측**임. STEP판은 별도로 측정한 묶음 준비 300.52ms와 질의 304.79ms를 포함하고, 후속 최속 구성은 준비 1.83ms와 질의 430.52ms를 포함함. 이를 상위 계측과 다시 합산하지 않음. 후속 결과의 `stage_summary.csv`에는 과거 공통 계측 문자열 `512 clusters; 50 Lloyd updates`가 남아 있지만, 그 실행의 [실제 variant 기록](../../method12/source/results/indexed_interp_all_categories_20261125/capsule/skip/capsule/radix/step/gpu_kdtree/minishift/capsule/variant.json)은 **Morton AABB, Lloyd 갱신 없음**을 명시함.

## 3. 탐지 결과와 비교 범위

| 지표 | 기존 GPU KD-tree | 혼합 FPS+STEP | 후속 최속 구성 |
|---|---:|---:|---:|
| 물체 AUROC (%) | 91.250 | 93.167 | 93.167 |
| 포인트 AUROC (%) | 80.747 | 81.818 | 81.818 |
| 포인트 AP (%) | **22.771** | 22.301 | 22.301 |
| 평균 추론 (ms/점군) | 2,779.21 | 1,608.19 | **1,153.98** |

세 실행의 데이터 manifest·GPU·모델 인자·공식 Simple3D 소스 해시는 같음. 그러나 기존 GPU KD-tree판은 ④의 대표점 선택부터 달라 **정상 메모리뱅크 SHA-256이 다름**. 반면 혼합 FPS+STEP과 후속 최속 구성은 **동일한 정상 메모리뱅크**를 확인함. 후속 최속 구성에서 1차 인덱스 보간만 바꾼 짝 비교에서는 [65,000,000개 점의 최종 점수 불일치가 0개](W48_Simple3D_capsule_indexed_interpolation_ab.md)였음. `skip128`만 바꾼 별도 짝 비교에서도 [최종 점수 불일치 0개](W48_Simple3D_capsule_fastest_FPS_ab.md)였음.

**해석:** 혼합 FPS+STEP → 후속 최속 구성의 기록상 전체 추론 차이는 **−454.22ms/점군**임. 이 사이에는 FPFH 인덱스, 두 FPS의 내부 갱신, 1차 보간이 **함께** 달라졌고 실행 날짜도 다름. 따라서 −454.22ms를 `skip128` 하나의 효과라고 말할 수 없음. 개별 변경 효과는 위의 같은 세션 짝 비교를 참고해야 함. 현재 표는 **어떤 단계에 무엇을 적용했고 결과가 얼마였는지**를 정리한 구성 비교임. 1,153.98ms 결과에 새 RadiusFPS를 추가해 재측정한 결과는 없음.

## 재현 경로

- commit: 기존 로컬 실행 자료를 대조한 문서; 이 표를 위해 새 실험을 실행하지 않음
- 설정·결과: 각 조건의 [환경](../../method12/source/results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule/environment.json) · [혼합 FPS+STEP 환경](../../method12/source/results/capsule_step_flashfps_e2e_20261114/step/gpu_kdtree/minishift/capsule/environment.json) · [후속 최속 환경](../../method12/source/results/indexed_interp_all_categories_20261125/capsule/skip/capsule/radix/step/gpu_kdtree/minishift/capsule/environment.json)
- 원시 시간: [기존 GPU KD-tree](../../method12/source/results/official_vs_gpu_kdtree_20261104/gpu_kdtree/minishift/capsule/stage_summary.csv) · [혼합 FPS+STEP](../../method12/source/results/capsule_step_flashfps_e2e_20261114/step/gpu_kdtree/minishift/capsule/stage_summary.csv) · [후속 최속](../../method12/source/results/indexed_interp_all_categories_20261125/capsule/skip/capsule/radix/step/gpu_kdtree/minishift/capsule/stage_summary.csv)
