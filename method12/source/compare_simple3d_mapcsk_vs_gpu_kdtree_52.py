"""Compare the completed 52-category Simple3D six-change run to GPU KD-tree.

The two runs happened on different dates. This script verifies identical input
manifests, model arguments and official-source hashes before reporting deltas.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLD = HERE / "results/official_vs_gpu_kdtree_20261104"
NEW = HERE / "results/simple3d_all_step_morton_aabb_pck_20261215"
OUT = NEW / "comparison_vs_gpu_kdtree"
REPORT = HERE.parents[1] / "related_work/markdown/W51_Simple3D_MAPCSK_vs_GPU_KDTree_52_categories.md"
LABELS = {"minishift": "MiniShift", "shapenet": "Anomaly-ShapeNet"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def readcsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def writecsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stage_ms(path: Path, name: str, count: int) -> float:
    rows = readcsv(path)
    return 1000 * sum(float(r["total_s"]) for r in rows
                      if r["phase"] == "test" and r["stage"] == name) / count


def main() -> None:
    assert load(OLD / "progress.json")["status"] == "complete_verified"
    assert load(NEW / "progress.json") == dict(status="complete_verified", completed=52, total=52)
    old_summary = {(r["dataset"], r["category"]): r for r in readcsv(OLD / "category_summary.csv")
                   if r["mode"] == "gpu_kdtree" and r["status"] == "complete"}
    old_metrics = {(r["dataset"], r["category"]): r for r in readcsv(OLD / "metrics.csv")
                   if r["mode"] == "gpu_kdtree" and r["level"] == "ALL"}
    new_rows = readcsv(NEW / "category_results.csv")
    assert len(old_summary) == len(old_metrics) == len(new_rows) == 52
    assert set(old_summary) == set(old_metrics) == {(r["dataset"], r["category"]) for r in new_rows}

    rows, stages = [], []
    for new in new_rows:
        dataset, category = new["dataset"], new["category"]
        key = (dataset, category)
        old_path = OLD / "gpu_kdtree" / dataset / category
        new_path = NEW / "13_aabb_all_fps/gpu_kdtree" / dataset / category
        old_env, new_env = load(old_path / "environment.json"), load(new_path / "environment.json")
        old_run, new_run = load(old_path / "summary.json"), load(new_path / "summary.json")
        assert load(old_path / "manifest.json") == load(new_path / "manifest.json")
        assert old_env["args"] == new_env["args"]
        assert old_env["source_sha256"] == new_env["source_sha256"]
        assert old_env["gpu"] == new_env["gpu"] and old_env["torch"] == new_env["torch"]
        assert (old_run["train_count"], old_run["test_count"]) == (
            new_run["train_count"], new_run["test_count"])
        assert old_run["status"] == new_run["status"] == "complete"
        fps = new_env["fps"]
        assert all(fps[f"ablation_{k}"] for k in ("prune", "cache", "skip128"))
        new_stage = readcsv(new_path / "stage_summary.csv")
        assert any(r["phase"] == "test" and r["stage"] == "ablation_120nn_index_build"
                   and r["detail"] == "aabb" for r in new_stage)

        old_time = float(old_summary[key]["inference_mean_ms"])
        new_time = float(new["inference_mean_ms"])
        row = dict(dataset=dataset, category=category,
                   train_count=int(new_run["train_count"]), test_count=int(new_run["test_count"]),
                   old_object_auroc_pct=100 * float(old_metrics[key]["object_auroc"]),
                   new_object_auroc_pct=float(new["object_auroc_pct"]),
                   old_point_auroc_pct=100 * float(old_metrics[key]["point_auroc"]),
                   new_point_auroc_pct=float(new["point_auroc_pct"]),
                   old_point_ap_pct=100 * float(old_metrics[key]["point_ap"]),
                   new_point_ap_pct=float(new["point_ap_pct"]),
                   old_inference_mean_ms=old_time, new_inference_mean_ms=new_time,
                   delta_inference_ms=new_time - old_time,
                   time_reduction_pct=100 * (old_time - new_time) / old_time,
                   speedup_x=old_time / new_time,
                   old_fit_wall_s=float(old_run["fit_wall_s"]),
                   new_fit_wall_s=float(new_run["fit_wall_s"]))
        for metric in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct"):
            row[f"delta_{metric}_pp"] = row[f"new_{metric}"] - row[f"old_{metric}"]
        rows.append(row)
        for stage, label in (("gpu_kdtree_all_points_k120", "FPFH 120-NN"),
                             ("fps", "FPS calls total"),
                             ("coordinate_knn_gpu_kdtree", "coordinate kNN"),
                             ("point_score_interpolation", "score interpolation")):
            old_ms = stage_ms(old_path / "stage_summary.csv", stage, row["test_count"])
            new_ms = stage_ms(new_path / "stage_summary.csv", stage, row["test_count"])
            stages.append(dict(dataset=dataset, category=category, stage=label,
                               old_ms_per_sample=old_ms, new_ms_per_sample=new_ms,
                               delta_ms_per_sample=new_ms - old_ms))

    OUT.mkdir(parents=True, exist_ok=True)
    writecsv(OUT / "category_comparison.csv", rows)
    writecsv(OUT / "stage_comparison.csv", stages)
    macro = []
    for dataset, expected in (("minishift", 12), ("shapenet", 40)):
        group = [r for r in rows if r["dataset"] == dataset]
        assert len(group) == expected
        record = dict(dataset=dataset, categories=expected,
                      test_samples=sum(r["test_count"] for r in group))
        for metric in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct"):
            for variant in ("old", "new"):
                record[f"{variant}_{metric}"] = statistics.mean(
                    r[f"{variant}_{metric}"] for r in group)
            record[f"delta_{metric}_pp"] = record[f"new_{metric}"] - record[f"old_{metric}"]
        for variant in ("old", "new"):
            record[f"{variant}_inference_mean_ms"] = statistics.mean(
                r[f"{variant}_inference_mean_ms"] for r in group)
            record[f"{variant}_sample_weighted_inference_ms"] = sum(
                r[f"{variant}_inference_mean_ms"] * r["test_count"] for r in group) / record["test_samples"]
        record["delta_inference_ms"] = (record["new_inference_mean_ms"] -
                                        record["old_inference_mean_ms"])
        record["time_reduction_pct"] = 100 * (-record["delta_inference_ms"]) / record["old_inference_mean_ms"]
        record["speedup_x"] = record["old_inference_mean_ms"] / record["new_inference_mean_ms"]
        macro.append(record)
    writecsv(OUT / "dataset_comparison.csv", macro)

    lines = ["# W51 Simple3D — GPU KD-tree 기준선 vs STEP·M·A·P·C·K (전체 52개)", "",
        "## 비교 질문과 조건", "",
        "기존 Simple3D GPU KD-tree 경로에 여섯 변경 `S=STEP`, `M=Morton`, `A=AABB`, `P=FPS-Prune`, `C=FPS-Cache`, `K=skip128`을 함께 적용하면 전체 카테고리의 탐지 성능과 추론시간이 어떻게 달라지는가? `KD`는 여섯 변경을 모두 끈 기준선임.", "",
        "MiniShift 12개와 Anomaly-ShapeNet 40개, 총 **52/52개 카테고리**를 비교함. 각 카테고리에서 기존 실행과 이번 실행의 **학습·테스트 파일 목록, 샘플 수, 모델 기본 인자, 공식 구현체 소스 해시, GPU 및 PyTorch 버전이 모두 일치**함. 정상 메모리뱅크는 각 조건에서 새로 구성했음. 두 실행은 서로 다른 날짜에 순차 측정했으므로 시간 차이에는 시스템 부하·캐시·실행 시점의 영향이 섞일 수 있음.", "",
        "AUROC·AP는 카테고리별 값을 동일 가중치로 평균함. 추론시간도 카테고리별 샘플당 평균의 동일 가중치 평균이며, **특징 추출+이상 점수 계산**만 포함함. 로딩·결과 저장·지표 계산은 제외함. `Δ = 여섯 변경 적용 − KD`; 성능 Δ의 단위는 %p이고, 시간 단축률은 `(KD 시간 − 변경 시간) / KD 시간 × 100`임.", "",
        "## 데이터셋별 평균", "",
        "| 데이터셋 | 물체 AUROC KD → 변경 (Δ %p) | 포인트 AUROC KD → 변경 (Δ %p) | 포인트 AP KD → 변경 (Δ %p) | 평균 추론 KD → 변경 (단축률) |",
        "|---|---:|---:|---:|---:|"]
    for r in macro:
        cells = []
        for metric in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct"):
            cells.append(f'{r[f"old_{metric}"]:.2f} → {r[f"new_{metric}"]:.2f} ({r[f"delta_{metric}_pp"]:+.2f})')
        cells.append(f'{r["old_inference_mean_ms"]:,.2f} → {r["new_inference_mean_ms"]:,.2f} ms ({r["time_reduction_pct"]:.1f}% 단축)')
        lines.append(f'| {LABELS[r["dataset"]]} ({r["categories"]}개) | ' + " | ".join(cells) + " |")
    faster = sum(r["time_reduction_pct"] > 0 for r in rows)
    lines += ["", "## 핵심 관찰", "",
              f"- 이 두 실행에서 **{faster}/52개 카테고리**의 평균 추론시간이 줄었음. 반복 측정 없이 모든 실행에서 항상 빨라진다고 단정하지 않음.",
              "- MiniShift는 물체 AUROC와 포인트 AP가 소폭 낮고 포인트 AUROC는 소폭 높았음. Anomaly-ShapeNet은 물체·포인트 AUROC가 소폭 높고 포인트 AP는 낮았음. 따라서 속도 개선과 성능 변화를 분리해서 보고해야 함.",
              "", "같은 데이터셋 안에서는 입력과 기본 설정이 일치하지만, **MiniShift와 Anomaly-ShapeNet의 추론시간을 서로 직접 비교하지 않음**. 두 데이터셋은 점 수와 테스트 구성이 다름.", "",
              "## 단계별 시간 (카테고리 동일 가중 평균, ms/샘플)", "",
              "단계별 계측은 서로 중첩될 수 있으므로 아래 시간을 합해 전체 추론시간으로 해석하지 않음. `FPS calls total`은 특징 선택과 평활화에서 호출된 FPS 시간의 합임.", "",
              "| 데이터셋 | 단계 | KD | 여섯 변경 | Δ (변경 − KD) |", "|---|---|---:|---:|---:|"]
    for dataset in ("minishift", "shapenet"):
        for stage in ("FPFH 120-NN", "FPS calls total", "coordinate kNN", "score interpolation"):
            group = [r for r in stages if r["dataset"] == dataset and r["stage"] == stage]
            old_ms = statistics.mean(r["old_ms_per_sample"] for r in group)
            new_ms = statistics.mean(r["new_ms_per_sample"] for r in group)
            lines.append(f"| {LABELS[dataset]} | {stage} | {old_ms:,.2f} | {new_ms:,.2f} | {new_ms-old_ms:+,.2f} |")
    lines += ["", "## 카테고리별 결과", "",
              "괄호는 변경−KD의 차이임. AUROC·AP는 %p, 추론시간은 ms/샘플임.", ""]
    for dataset in ("minishift", "shapenet"):
        lines += [f"### {LABELS[dataset]}", "",
                  "| 카테고리 | 물체 AUROC KD → 변경 (Δ) | 포인트 AUROC KD → 변경 (Δ) | 포인트 AP KD → 변경 (Δ) | 추론 KD → 변경 (단축률) |",
                  "|---|---:|---:|---:|---:|"]
        for r in rows:
            if r["dataset"] != dataset:
                continue
            cells = []
            for metric in ("object_auroc_pct", "point_auroc_pct", "point_ap_pct"):
                cells.append(f'{r[f"old_{metric}"]:.2f} → {r[f"new_{metric}"]:.2f} ({r[f"delta_{metric}_pp"]:+.2f})')
            cells.append(f'{r["old_inference_mean_ms"]:,.1f} → {r["new_inference_mean_ms"]:,.1f} ({r["time_reduction_pct"]:.1f}% 단축)')
            lines.append(f'| {r["category"]} | ' + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## 해석 범위와 재현 근거", "",
              "이 표는 여섯 변경을 **동시에 적용한 결과**임. 각 변경의 독립 기여나 상호작용은 이 비교만으로 분리할 수 없음. 기존 KD 기준선과 이번 실행은 측정 날짜가 달라 속도 차이를 반복 측정으로 확정한 값으로 보지 않음. 각 카테고리 1회 실행이며 시드 분산도 측정하지 않았음.", "",
              "- 기존: [카테고리별 추론시간](../../method12/source/results/official_vs_gpu_kdtree_20261104/category_summary.csv) · [카테고리별 AUROC·AP](../../method12/source/results/official_vs_gpu_kdtree_20261104/metrics.csv)",
              "- 여섯 변경: [카테고리별 원시 결과](../../method12/source/results/simple3d_all_step_morton_aabb_pck_20261215/category_results.csv) · [설정·소스 해시](../../method12/source/results/simple3d_all_step_morton_aabb_pck_20261215/plan.json) · [실행 코드](../../method12/source/run_simple3d_all_step_morton_aabb_pck.py)",
              "- 이 비교: [카테고리별 차이 CSV](../../method12/source/results/simple3d_all_step_morton_aabb_pck_20261215/comparison_vs_gpu_kdtree/category_comparison.csv) · [데이터셋별 평균 CSV](../../method12/source/results/simple3d_all_step_morton_aabb_pck_20261215/comparison_vs_gpu_kdtree/dataset_comparison.csv) · [단계별 시간 CSV](../../method12/source/results/simple3d_all_step_morton_aabb_pck_20261215/comparison_vs_gpu_kdtree/stage_comparison.csv) · [집계·검증 코드](../../method12/source/compare_simple3d_mapcsk_vs_gpu_kdtree_52.py)", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
