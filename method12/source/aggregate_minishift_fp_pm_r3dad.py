"""Aggregate completed MiniShift 12-category local baseline-port results."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PATCHCORE = RESULTS / "minishift_patchcore_fp_pm_12categories_20261210"
R3D = RESULTS / "minishift_r3dad_centered_12categories_20261211"
OUT = RESULTS / "minishift_fp_pm_r3dad_comparison_20261211"
PAPER = {"PatchCore-FP": (65.1, 53.7), "PatchCore-PM": (55.9, 54.1),
         "R3D-AD": (53.6, 49.8)}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def seconds_from_progress(text: str, label: str) -> int:
    normalized = text.replace("\r", "\n")
    if label == "Validate":
        matches = re.findall(r"Validate:\s*100%\|[^\n]*?130/130\s*\[(\d+):(\d+)", normalized)
    else:
        matches = re.findall(r"Calculate:\s*130it\s*\[(\d+):(\d+)", normalized)
    if not matches:
        raise ValueError(f"Missing {label} terminal progress")
    minutes, seconds = matches[-1]
    return 60 * int(minutes) + int(seconds)


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if read(PATCHCORE / "progress.json")["status"] != "complete":
        raise RuntimeError("PatchCore 12-category run incomplete")
    if read(R3D / "progress.json")["status"] != "complete":
        raise RuntimeError("Centered R3D-AD 12-category run incomplete")
    categories = sorted(p.name for p in (PATCHCORE / "FPFH").iterdir() if p.is_dir())
    assert len(categories) == 12, categories
    rows = []
    for category in categories:
        fp = read(PATCHCORE / "FPFH" / category / "summary.json")
        pm = read(PATCHCORE / "PointMAE" / category / "summary.json")
        rd = read(R3D / category / "summary.json")
        assert (fp["test_count"], pm["test_count"]) == (130, 130)
        text = Path(rd["stdout_log"]).read_text(encoding="utf-8", errors="replace")
        validate_s = seconds_from_progress(text, "Validate")
        calculate_s = seconds_from_progress(text, "Calculate")
        rows.append(dict(category=category, test_count=130,
            fp_image_auroc_pct=100 * fp["image_auroc"],
            fp_point_auroc_pct=100 * fp["point_auroc"],
            fp_predict_ms=fp["mean_inference_ms"], fp_fit_s=fp["fit_s"],
            pm_image_auroc_pct=100 * pm["image_auroc"],
            pm_point_auroc_pct=100 * pm["point_auroc"],
            pm_predict_ms=pm["mean_inference_ms"], pm_fit_s=pm["fit_s"],
            r3d_cdist_image_auroc_pct=100 * rd["metrics"]["cdist"]["image_auroc"],
            r3d_cdist_point_auroc_pct=100 * rd["metrics"]["cdist"]["point_auroc"],
            r3d_nn_image_auroc_pct=100 * rd["metrics"]["nn"]["image_auroc"],
            r3d_nn_point_auroc_pct=100 * rd["metrics"]["nn"]["point_auroc"],
            r3d_validate_ms_per_sample=1000 * validate_s / 130,
            r3d_calculate_ms_per_sample=1000 * calculate_s / 130,
            r3d_eval_ms_per_sample=1000 * (validate_s + calculate_s) / 130,
            r3d_train_and_eval_wall_s=rd["wall_s"]))
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "category_comparison.csv", rows)
    specs = [
        ("PatchCore-FP", "fp_image_auroc_pct", "fp_point_auroc_pct", "fp_predict_ms", "predict_only"),
        ("PatchCore-PM", "pm_image_auroc_pct", "pm_point_auroc_pct", "pm_predict_ms", "predict_only"),
        ("R3D-AD (cdist)", "r3d_cdist_image_auroc_pct", "r3d_cdist_point_auroc_pct",
         "r3d_eval_ms_per_sample", "decode_plus_cdist_and_nn_evaluation"),
    ]
    overall = []
    for name, image_key, point_key, time_key, time_scope in specs:
        paper_image, paper_point = PAPER[name.split(" (")[0]]
        image = float(np.mean([r[image_key] for r in rows]))
        point = float(np.mean([r[point_key] for r in rows]))
        overall.append(dict(method=name, categories=12, image_auroc_pct=image,
            point_auroc_pct=point, paper_image_auroc_pct=paper_image,
            paper_point_auroc_pct=paper_point, image_delta_pp=image-paper_image,
            point_delta_pp=point-paper_point, mean_time_ms_per_sample=float(np.mean([r[time_key] for r in rows])),
            time_scope=time_scope))
    write_csv(OUT / "overall_comparison.csv", overall)
    protocol = dict(dataset="MiniShift", categories=categories, points_per_sample=8192,
        seed=42, matched_sample_indices=True, full_cloud_centering=True,
        glfm="excluded by user request", category_mean_not_pooled_auc=True,
        local_method_ports_not_exact_paper_reproduction=True,
        timing_caveat="PatchCore predict-only vs R3D-AD decode+both scorer evaluation; no direct speed ranking",
        upstream_patchcore="https://github.com/M-3LAB/Real3D-AD/tree/9a9cd04d39e32ba83c2d5f89e01c57cba2b663c7",
        upstream_r3dad="https://github.com/zhouzheyuan/r3d-ad/tree/7b1d989f9f8ce55b67bb9aecf4eefd8c221c3fa7",
        paper="https://arxiv.org/html/2507.07435",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
