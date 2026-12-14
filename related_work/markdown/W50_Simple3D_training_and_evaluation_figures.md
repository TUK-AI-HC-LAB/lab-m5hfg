# W50 Simple3D 학습·평가 흐름과 최적화 변경 지점

먼저 **공식 MiniShift-Simple3D의 학습·평가 흐름**, 그다음 **우리의 최적화 실험에서 바꾼 지점**을 설명함. 그림의 번호와 아래 설명의 번호를 맞춰 읽으면 됨.

색의 의미: **파랑**은 좌표·공간 이웃, **초록**은 FPFH·지역 특징, **주황**은 정상 기준·이상 점수, **보라**는 정답 기반 평가.

## 1. 공식 구현체: 학습 단계

![Simple3D 학습 단계: 정상 점군의 법선과 FPFH 계산부터 원본 특징을 저장하는 정상 메모리뱅크까지](../../method12/markdown/images/simple3d_flow/Simple3D_training_explained.png)

1. **정상 점군 입력:** 결함 점군이나 정답 마스크 없이 정상 샘플만 사용함.
2. **법선 추정:** 각 점 주변의 XYZ 좌표로 표면 방향을 구함.
3. **FPFH 계산:** 이웃 수 40·80·120으로 각각 계산해 점별 특징을 얻음.
4. **특징 연결:** 공식 코드는 `40 | 80 | 80 | 120` 순서로 연결해 132차원 벡터를 만듦. 80 특징은 다시 계산하지 않고 한 번 더 연결함.
5. **중심점 선택:** 원본 XYZ 좌표에 FPS를 적용해 샘플당 4,096점을 고름.
6. **지역 특징 생성:** 중심점마다 가까운 128점의 FPFH를 평균해 4,096개 지역 특징을 만듦.
7. **정상 특징 결합:** 모든 정상 샘플의 지역 특징을 한데 모음.
8. **대표 특징 선택:** 임시 랜덤 투영 공간에서 farthest-first로 5%의 **인덱스**를 고름.
9. **정상 메모리뱅크 저장:** 선택 인덱스에 해당하는 **원본 132차원 특징**을 저장함. 투영값을 저장하거나 신경망 가중치를 갱신하는 단계가 아님.

[학습 그림 draw.io 편집 파일](../../method12/markdown/images/simple3d_flow/Simple3D_training_explained.drawio)

## 2. 공식 구현체: 평가 단계

![Simple3D 평가 단계: 테스트 특징의 정상 메모리뱅크 거리, 두 번의 점수 보간, 최종 이상 맵과 물체 점수](../../method12/markdown/images/simple3d_flow/Simple3D_evaluation_explained.png)

1. **테스트 점군 입력:** 정상 또는 결함 점군을 받음. 정답 마스크는 점수 계산에 넣지 않음.
2. **특징 추출:** 학습과 같은 법선·FPFH 계산과 `40 | 80 | 80 | 120` 연결을 수행함.
3. **지역 특징 생성:** FPS로 고른 4,096개 중심점 각각에 128점 평균 특징을 만듦.
4. **이상 점수 계산:** 각 테스트 특징에서 **특징 공간상** 가장 가까운 정상 메모리뱅크 특징까지의 거리를 구함.
5. **1차 보간:** 4,096개 중심점의 점수를 **XYZ상** 가까운 중심 3개의 거리 가중치로 원본 모든 점에 전달함.
6. **평활화 중심 선택:** 원본 XYZ 전체에서 FPS를 **별도로 다시 실행**해 1,024점을 고름.
7. **평활화:** 각 중심 주변 12개 점의 1차 보간 점수를 평균함. 평균하는 것은 특징이 아니라 **이미 계산된 점수**임.
8. **2차 보간:** 1,024개 평활화 점수를 XYZ상 가까운 중심 3개를 이용해 원본 모든 점에 다시 전달함. 이것이 최종 포인트 이상 맵임.
9. **물체 점수·평가:** 최종 포인트 점수 상위 80개의 평균을 물체 점수로 사용함. 정답 마스크·라벨은 AUROC 계산에만 사용함.

**헷갈리기 쉬운 차이:** 4번은 *특징 벡터*와 정상 메모리뱅크를 비교함. 5·8번은 *공간 좌표*로 이웃을 찾고 **기존 점수**를 전달함. 점수는 연속값이며, 그림만으로 고정 임계값에 따른 이진 불량 판정을 뜻하지 않음.

[평가 그림 draw.io 편집 파일](../../method12/markdown/images/simple3d_flow/Simple3D_evaluation_explained.drawio)

## 3. 최적화 실험: 여섯 변경 지점 한눈에 보기

![Simple3D 최적화 실험의 여섯 변경 지점: FPFH 탐색의 STEP·Morton·AABB와 FPS의 P·C·K](../../method12/markdown/images/simple3d_flow/Simple3D_optimization_six_changes.png)

1. **STEP:** FPFH의 **120-NN 탐색**을 GPU KD-tree에서 묶음 경계 기반 탐색으로 교체함.
2. **M · Morton:** STEP이 사용할 점 묶음을 만드는 방법을 Lloyd 반복에서 Morton 순서로 바꿈.
3. **A · AABB:** STEP의 묶음 경계 검사 모양을 구에서 상자로 바꿈. 이번 실험에서는 STEP·M과 함께 사용함.
4. **P:** 특징용 **4,096점 선택**을 25% 후보 중 2,048점 FPS + 2,048점 무작위 채우기로 바꿈.
5. **C:** 평가의 평활화용 **1,024점 FPS**를 없애고, 특징용 4,096점의 앞 1,024점을 재사용함.
6. **K:** 실행되는 FPS에서 다음 선택에 영향 없는 128점 묶음의 거리 갱신을 생략함.

**구분:** 큰 변경은 STEP·P·C·K 네 가지이고, M·A는 STEP **내부**의 변경임. Simple3D 원 논문이 여섯 기법을 제안했다는 뜻이 아님. 120-NN 한 번의 결과에서 40·80 이웃을 재사용하는 경로도 **공식 구현체가 아닌 수정본**에 해당함.

[전체 그림 draw.io 편집 파일](../../method12/markdown/images/simple3d_flow/Simple3D_optimization_six_changes.drawio) · [기법별 쉬운 설명](../../method12/markdown/W49_Simple3D_optimization_techniques_beginner_guide.md) · [15조건 실험 결과](../../method12/markdown/W49_Simple3D_15way_optimization_ablation.md)

## 4. FPFH 확대: STEP·M·A는 어떤 순서로 작동하나

![FPFH 120-NN 탐색의 STEP과 STEP 내부의 Morton 묶음 구성 및 AABB 경계 검사](../../method12/markdown/images/simple3d_flow/Simple3D_STEP_Morton_AABB_detail.png)

1. **묶음 준비(M):** STEP은 점을 묶어 인덱스를 만듦. M을 켜면 Lloyd 50회 대신 Morton 순서로 512묶음을 만듦.
2. **경계 준비(A):** 각 묶음의 공간 범위를 기록함. A를 켜면 구 대신 AABB 상자로 경계를 검사함.
3. **STEP 탐색:** 질의점에서 가까울 가능성이 없는 묶음을 건너뛰고, 남은 후보의 실제 좌표 거리를 확인해 가까운 120점을 고름.

**변경하지 않은 부분:** FPFH의 40·80-NN, LFSA의 128-NN, 평활화의 12-NN. M·A는 필수 선행 단계가 아니라 STEP 내부를 바꾸는 선택적 설정임. A는 이번 실험에서 M·STEP과 함께 적용했고, 독립 조건으로 측정하지 않았음.

[STEP 확대 그림 draw.io 편집 파일](../../method12/markdown/images/simple3d_flow/Simple3D_STEP_Morton_AABB_detail.drawio)

## 5. FPS 확대: P·C·K는 어느 호출을 바꾸나

![특징용 4096점 FPS와 평활화용 1024점 FPS에서 P C K의 작동 및 상호작용](../../method12/markdown/images/simple3d_flow/Simple3D_P_C_K_FPS_detail.png)

1. **P — 특징용 FPS:** 원본 점 중 시드 42로 25% 후보를 고름. 그 안에서 FPS로 2,048점을 선택하고, 남은 후보에서 2,048점을 무작위로 채움. 최종 개수는 여전히 4,096개임.
2. **C — 평활화용 FPS:** 평가 때 원본 점에서 1,024점을 새로 고르는 호출을 없애고, 앞서 고른 특징용 4,096점의 **앞 1,024점**을 씀.
3. **K — 실행되는 FPS:** 점을 128점씩 묶고, 다음 FPS 선택에 영향을 줄 수 없는 묶음의 거리 갱신을 건너뜀. 같은 조건에서 선택 인덱스가 기존 FPS와 일치하는지 사전 검사함.

**조합 관계:** P가 4,096점의 위치·순서를 바꾸면 C가 가져오는 앞 1,024점도 바뀔 수 있음. C를 켜면 평활화 FPS 호출이 사라지므로 그 호출에 K를 적용할 수 없지만, **특징용 FPS에는 K를 적용할 수 있음**.

[FPS 확대 그림 draw.io 편집 파일](../../method12/markdown/images/simple3d_flow/Simple3D_P_C_K_FPS_detail.drawio)

## 6. 같은 MiniShift 데이터에서 기존 방법과 우리 개선 비교

![Simple3D와 기존 방법의 정확도, 로컬 최적화의 속도·정확도 비교 초안](../../method12/markdown/images/simple3d_flow/Simple3D_MiniShift_comparison_draft.png)

[draw.io 편집 초안](../../method12/markdown/images/simple3d_flow/Simple3D_MiniShift_comparison_draft.drawio)

### 6.1 비교 범위

- **정확도:** 위쪽은 이 PC에서 실행한 PatchCore-FP·PM·R3D-AD의 MiniShift **12범주 평균(샘플당 8,192점)**이고, 아래쪽은 Simple3D의 로컬 **`capsule` 한 범주(원본 약 50만 점)** 결과임. 서로 범위와 입력 점 수가 달라 수치를 직접 비교하지 않음.
- **지표:** 물체 AUROC는 물체가 이상인지, 포인트 AUROC는 어느 위치가 이상인지 구분하는 성능이며 둘 다 높을수록 좋음.
- **속도:** 로컬 세 방법의 측정 범위도 서로 달라 동일 조건 추론 시간으로 비교하지 않음. 논문의 `20 FPS 이상`은 [Anomaly-ShapeNet의 4k 집계점 속도 분석](https://arxiv.org/html/2507.07435) 결과이므로 이 비교에 대입하지 않음.

### 6.2 이 PC에서 측정한 MiniShift 12범주 평균 정확도

출처: [로컬 원시 결과표](../../method12/source/results/minishift_fp_pm_r3dad_comparison_20261211/overall_comparison.csv) · [실행 조건](../../method12/markdown/W50_MiniShift_3_methods_local_comparison.md). `-FP`는 FPFH, `-PM`은 PointMAE 특징을 뜻함. R3D-AD는 `cdist` 점수 버전임. GLFM은 실행하지 않았고, Simple3D는 동일한 12범주·8,192점 조건의 로컬 결과가 없음.

| 방법 | 물체 AUROC (%) | 포인트 AUROC (%) | 동일 조건 추론 시간 |
|---|---:|---:|---|
| PatchCore-FP | 53.22 | 61.00 | 미비교 |
| PatchCore-PM | 54.40 | 59.94 | 미비교 |
| R3D-AD (`cdist`) | 73.58 | 49.54 | 미비교 |
| GLFM | 미실행 | 미실행 | 미비교 |
| Simple3D | 동일 조건 미실행 | 동일 조건 미실행 | 미비교 |

위의 AUROC는 논문 Table 2 수치가 아니라 **이 PC의 로컬 실행값**임. 세 방법도 구현·점수 계산·시간 측정 범위가 달라, 이 표만으로 공정한 방법별 성능·속도 순위를 주장하지 않음. Simple3D의 별도 `capsule` 결과는 아래 6.3에 기록함.

### 6.3 로컬 MiniShift `capsule` 속도·정확도

출처: [15조건 최적화 실험](../../method12/markdown/W49_Simple3D_15way_optimization_ablation.md). 정상 54개·테스트 130개, 같은 데이터 분할·FPFH 40/80/120·LFSA 128·5% coreset·점수 보간을 사용했으며 조건별로 새 메모리뱅크를 구성함. 마지막 행의 차이는 **수정본 − 기준선**임.

| 조건 | 물체 AUROC (%) | 포인트 AUROC (%) | 평균 추론 (ms/샘플) |
|---|---:|---:|---:|
| GPU KD-tree 기준선 | 91.250 | 80.747 | 2,797.33 |
| STEP + Morton + AABB + P + C + K | 95.417 | 81.352 | 1,210.14 |
| 차이 (수정본 − 기준선) | +4.167%p | +0.605%p | −1,587.19ms (−56.7%) |

이는 **Simple3D 기준선과 우리 수정본**의 로컬 비교이지, PatchCore·R3D-AD·GLFM과의 속도 비교가 아님. 각 조건은 순서대로 **1회 실행**했으므로 다른 범주·시드·시스템에서도 같은 차이가 난다고 주장하지 않음. [설정·소스 해시](../../method12/source/results/capsule_15way_ablation_20261203/plan.json) · [성능·자원 원시표](../../method12/source/results/capsule_15way_ablation_20261203/ablation_table.csv)

### 6.4 한 문장씩 정리

**기존 방법의 공통 과제:** 밀집 점군의 미세 결함을 찾을 만큼 위치 정보를 보존하면서 추론 비용을 억제하기 어려움 ([Simple3D 논문 서론](https://arxiv.org/html/2507.07435)).

**우리의 개선:** 원 논문의 Simple3D 특징 추출·정상 메모리뱅크 흐름 위에서 STEP·Morton·AABB·P·C·K로 이웃 탐색과 FPS를 변경해, 로컬 MiniShift `capsule`에서 평균 추론을 2,797.33 → 1,210.14ms/샘플로 줄이면서 물체·포인트 AUROC를 91.250/80.747 → 95.417/81.352%로 측정함 ([로컬 실험](../../method12/markdown/W49_Simple3D_15way_optimization_ablation.md)).

Simple3D 자체와 MSND·LFSA는 **원 논문 저자의 제안**이며, 우리의 변경은 그 구현체의 계산 최적화와 검증임. 다른 방법을 동일 조건에서 재실행하기 전에는 **기존 방법보다 빠르다**는 직접 비교를 주장하지 않음.

## 근거 코드

- 공식 [FPFH 특징 추출](https://github.com/hustCYQ/MiniShift-Simple3D/blob/main/feature_extractors/FPFH.py)
- 공식 [메모리뱅크 구성·점수 계산](https://github.com/hustCYQ/MiniShift-Simple3D/blob/main/feature_extractors/features.py)
- 공식 [3점 보간](https://github.com/hustCYQ/MiniShift-Simple3D/blob/main/feature_extractors/pointnet2_utils.py)
- 수정본 [15조건 실험 스위치](../../method12/source/run_simple3d_capsule_15way_ablation.py)
- 비교 그림 [생성 코드와 수치](../../method12/source/generate_simple3d_minishift_comparison_draft.py)
