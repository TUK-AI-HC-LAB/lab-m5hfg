"""Show thresholded Simple3D decisions beside ground truth for two saved cases.

The threshold is the 95th percentile of the BEFORE score for each sample.
It uses no ground-truth labels, and the identical numeric threshold is applied
to BEFORE and AFTER. This is a diagnostic example, not a calibrated production
threshold or a threshold specified by the Simple3D paper.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_simple3d_scoremap_auroc_cases import OUT, load_saved, source_folders


COLORS = {"TN": "#d4d7da", "TP": "#147d64", "FP": "#e58b24", "FN": "#604ab2"}


def counts(labels, scores, threshold):
    predicted = scores >= threshold
    actual = labels.astype(bool)
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                flagged=int(np.count_nonzero(predicted)),
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None)


def plot_panel(ax, x, y, labels, scores, threshold, ids, size):
    predicted = scores >= threshold
    actual = labels.astype(bool)
    groups = (("TN", ~predicted & ~actual), ("FN", ~predicted & actual),
              ("FP", predicted & ~actual), ("TP", predicted & actual))
    for name, mask in groups:
        selected = ids[mask[ids]]
        if len(selected):
            ax.scatter(x[selected], y[selected], c=COLORS[name], marker=".",
                       s=size * (1.3 if name != "TN" else 1), linewidths=0,
                       rasterized=True)


def draw(path, x, y, labels, before, after, threshold, ids, limits, row, full):
    size = 0.55 if full else 1.8
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    normal = ids[~labels[ids].astype(bool)]
    defect = ids[labels[ids].astype(bool)]
    axes[0].scatter(x[normal], y[normal], c=COLORS["TN"], marker=".",
                    s=size, linewidths=0, rasterized=True)
    axes[0].scatter(x[defect], y[defect], c="#d33b39", marker=".",
                    s=size * 1.3, linewidths=0, rasterized=True)
    before_counts = counts(labels, before, threshold)
    after_counts = counts(labels, after, threshold)
    for panel, scores in ((axes[1], before), (axes[2], after)):
        plot_panel(panel, x, y, labels, scores, threshold, ids, size)
    axes[0].set_title("Ground truth: red = real defect")
    for panel, name, stat in ((axes[1], "Before", before_counts),
                              (axes[2], "After", after_counts)):
        panel.set_title(f"{name}: detected {stat['flagged']:,} points\n"
                        f"TP {stat['TP']:,} / FP {stat['FP']:,} / FN {stat['FN']:,}")
    for panel in axes:
        panel.set_xlim(*limits[0])
        panel.set_ylim(*limits[1])
        panel.set_aspect("equal", adjustable="box")
        panel.set_xlabel("X")
    axes[0].set_ylabel("Y" if row["dataset"] == "shapenet" else "Z")
    legend = [Line2D([], [], marker="o", linestyle="", markersize=7,
                     color=COLORS[key], label=label)
              for key, label in (("TP", "correct defect detection (TP)"),
                                 ("FP", "false alarm on normal point (FP)"),
                                 ("FN", "missed defect point (FN)"),
                                 ("TN", "correct normal point (TN)"))]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=9)
    fig.suptitle(f"{row['dataset']} / {row['category']} / sample {row['index']:05d}  |  "
                 f"same threshold {threshold:.4f} (before-score 95th percentile)\n"
                 "Illustration only: no GT used to set threshold; not paper's decision rule",
                 fontsize=12)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.17, wspace=0.20)
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return before_counts, after_counts


def main():
    selected = json.loads((OUT / "selected_cases.json").read_text())
    records = []
    for row in selected:
        dataset, category, index = row["dataset"], row["category"], row["index"]
        first_dir, final_dir = source_folders(dataset, category)
        before, labels = load_saved(first_dir / f"{index:05d}.npz")
        after, final_labels = load_saved(final_dir / f"{index:05d}.npz")
        assert np.array_equal(labels, final_labels)
        if dataset == "shapenet":
            raw = np.loadtxt(row["path"], delimiter=",", dtype=np.float32)
            assert np.array_equal((raw[:, 3] > 0.5).astype(np.uint8), labels)
        else:
            raw = np.loadtxt(row["path"], dtype=np.float32)
        assert len(raw) == len(before) == len(after) == len(labels)
        x = raw[:, 0]
        y = raw[:, 1 if dataset == "shapenet" else 2]
        actual = labels.astype(bool)
        threshold = float(np.percentile(before, 95))
        span_x, span_y = float(np.ptp(x[actual])), float(np.ptp(y[actual]))
        pad_x = max(span_x * 0.32, float(np.ptp(x)) * 0.06)
        pad_y = max(span_y * 0.32, float(np.ptp(y)) * 0.06)
        crop_limits = ((float(x[actual].min() - pad_x), float(x[actual].max() + pad_x)),
                       (float(y[actual].min() - pad_y), float(y[actual].max() + pad_y)))
        crop = np.flatnonzero((x >= crop_limits[0][0]) & (x <= crop_limits[0][1]) &
                              (y >= crop_limits[1][0]) & (y <= crop_limits[1][1]))
        # Sparse neutral background only; keep every defect and every alert.
        full = np.flatnonzero((np.arange(len(x)) % 5 == 0) | actual |
                             (before >= threshold) | (after >= threshold))
        stem = f"{dataset}_{category}_{index:05d}"
        closeup_name = f"{stem}_thresholded_closeup.png"
        full_name = f"{stem}_thresholded_full.png"
        before_counts, after_counts = draw(
            OUT / closeup_name, x, y, labels, before, after, threshold, crop,
            crop_limits, row, full=False)
        draw(OUT / full_name, x, y, labels, before, after, threshold, full,
             ((float(x.min()), float(x.max())), (float(y.min()), float(y.max()))),
             row, full=True)
        records.append(dict(dataset=dataset, category=category, sample_index=index,
                            threshold=threshold,
                            threshold_rule="95th percentile of this sample's before scores; same numerical cutoff for after; GT-independent diagnostic only",
                            ground_truth_defect_points=int(actual.sum()),
                            total_points=len(labels),
                            before=before_counts, after=after_counts,
                            closeup_figure=closeup_name, full_figure=full_name,
                            crop_points=len(crop)))
    (OUT / "thresholded_decision_summary.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (OUT / "thresholded_decision_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "category", "sample_index",
                                                "threshold", "condition", "TP", "FP", "FN",
                                                "TN", "flagged", "precision", "recall"])
        writer.writeheader()
        for row in records:
            for condition in ("before", "after"):
                writer.writerow({"dataset": row["dataset"], "category": row["category"],
                                 "sample_index": row["sample_index"],
                                 "threshold": row["threshold"], "condition": condition,
                                 **row[condition]})
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
