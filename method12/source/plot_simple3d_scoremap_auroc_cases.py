"""Render two same-sample Simple3D score-map comparisons for AUROC directions."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BASE = RESULTS / "official_vs_gpu_kdtree_20261104/gpu_kdtree"
OUT = RESULTS / "simple3d_scoremap_auroc_two_cases_20261202"


def load_saved(path):
    with np.load(path) as data:
        return data["scores"].copy(), data["labels"].copy()


def source_folders(dataset, category):
    prefix = "shapenet" if dataset == "shapenet" else "minishift"
    first_folder = RESULTS / f"{prefix}_score_postprocess_pair_20261201/gpu_kdtree/{dataset}/{category}"
    final_folder = BASE / dataset / category
    first_summary = json.loads((first_folder / "summary.json").read_text())
    final_summary = json.loads((final_folder / "summary.json").read_text())
    assert json.loads((first_folder / "manifest.json").read_text()) == json.loads(
        (final_folder / "manifest.json").read_text()
    )
    return (Path(first_summary["raw_assets"]) / "first_interpolation_only",
            Path(final_summary["raw_assets"]))


def draw(path, x, y, before, after, labels, indices, limits, row,
         axis_y_label, full=False):
    combined = np.r_[before, after]
    score_low = float(np.percentile(combined, 5))
    score_cap = float(np.percentile(combined, 95))
    diff_cap = float(np.percentile(np.abs(after - before), 99.9))
    score_norm = Normalize(vmin=score_low, vmax=score_cap)
    diff_norm = TwoSlopeNorm(vmin=-diff_cap, vcenter=0, vmax=diff_cap)
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.7), constrained_layout=True)
    size = 0.45 if full else 1.2
    axes[0].scatter(x[indices], y[indices], c="0.77", marker=".", s=size,
                    linewidths=0, rasterized=True)
    defect_indices = indices[labels[indices]]
    axes[0].scatter(x[defect_indices], y[defect_indices], c="#c62828",
                    marker=".", s=size * 2.0, linewidths=0, rasterized=True)
    for panel, values in ((axes[1], before), (axes[2], after)):
        panel.scatter(x[indices], y[indices], c=values[indices], cmap="viridis",
                      norm=score_norm, marker=".", s=size, linewidths=0,
                      rasterized=True)
    axes[3].scatter(x[indices], y[indices], c=(after - before)[indices],
                    cmap="BrBG_r", norm=diff_norm, marker=".", s=size,
                    linewidths=0, rasterized=True)
    titles = ("Ground truth (red = defect)", "Before: first interpolation",
              "After: average + second interpolation", "Change: after - before")
    for panel, title in zip(axes, titles):
        panel.set_xlim(*limits[0])
        panel.set_ylim(*limits[1])
        panel.set_aspect("equal", adjustable="box")
        panel.set_xlabel("X")
        panel.set_title(title, fontsize=10)
    axes[0].set_ylabel(axis_y_label)
    fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=score_norm),
                 ax=axes[1:3].tolist(), shrink=0.68,
                 label="Anomaly score (blue low, yellow high; 5-95% contrast)")
    fig.colorbar(plt.cm.ScalarMappable(cmap="BrBG_r", norm=diff_norm),
                 ax=[axes[3]], shrink=0.68,
                 label="Score change (teal lower, brown higher)")
    direction = "higher" if row["category_delta_point_auroc_pp"] > 0 else "lower"
    fig.suptitle(f"{row['dataset']} / {row['category']}  |  category point AUROC: "
                 f"{row['category_before_point_auroc_pct']:.2f}% -> "
                 f"{row['category_after_point_auroc_pct']:.2f}% ({direction})  |  "
                 f"sample {row['index']:05d}", fontsize=13)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return score_low, score_cap, diff_cap


def main():
    selected = json.loads((OUT / "selected_cases.json").read_text())
    report = []
    for row in selected:
        category, dataset, index = row["category"], row["dataset"], row["index"]
        first_dir, final_dir = source_folders(dataset, category)
        before, label = load_saved(first_dir / f"{index:05d}.npz")
        after, final_label = load_saved(final_dir / f"{index:05d}.npz")
        assert np.array_equal(label, final_label)
        if dataset == "shapenet":
            source = np.loadtxt(row["path"], delimiter=",", dtype=np.float32)
            assert np.array_equal((source[:, 3] > 0.5).astype(np.uint8), label)
            coords = source[:, :3]
        else:
            coords = np.loadtxt(row["path"], dtype=np.float32)
        assert len(coords) == len(label) == len(before) == len(after)
        # Both datasets retain original point ordering in their loader.
        axis_y = 2 if dataset == "minishift" else 1
        axis_y_label = "Z" if axis_y == 2 else "Y"
        x, y = coords[:, 0], coords[:, axis_y]
        defect = label.astype(bool)
        span_x, span_y = float(np.ptp(x[defect])), float(np.ptp(y[defect]))
        pad_x = max(span_x * 0.32, float(np.ptp(x)) * 0.06)
        pad_y = max(span_y * 0.32, float(np.ptp(y)) * 0.06)
        crop_limits = ((float(x[defect].min() - pad_x), float(x[defect].max() + pad_x)),
                       (float(y[defect].min() - pad_y), float(y[defect].max() + pad_y)))
        crop = np.flatnonzero((x >= crop_limits[0][0]) & (x <= crop_limits[0][1]) &
                              (y >= crop_limits[1][0]) & (y <= crop_limits[1][1]))
        crop = crop[np.argsort(np.maximum(before[crop], after[crop]))]
        full = np.arange(0, len(x), 2 if len(x) > 200_000 else 1)
        full = full[np.argsort(np.maximum(before[full], after[full]))]
        stem = f"{dataset}_{category}_{index:05d}"
        crop_name = f"{stem}_defect_closeup_clear_colors.png"
        full_name = f"{stem}_full_clear_colors.png"
        low, cap, diff_cap = draw(OUT / crop_name, x, y, before, after, defect,
                                  crop, crop_limits, row, axis_y_label)
        draw(OUT / full_name, x, y, before, after, defect, full,
             ((float(x.min()), float(x.max())), (float(y.min()), float(y.max()))),
             row, axis_y_label, full=True)
        report.append(dict(row, crop_figure=crop_name, full_figure=full_name,
                           score_color_min=low, score_color_max=cap,
                           change_color_abs_max=diff_cap,
                           projection=f"original X-{axis_y_label} coordinates",
                           crop_point_count=int(len(crop))))
    (OUT / "visualization_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
