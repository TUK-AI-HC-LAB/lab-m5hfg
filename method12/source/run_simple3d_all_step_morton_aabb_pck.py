"""Run Simple3D STEP+Morton+AABB+FPS-Prune+FPS-Cache+skip128 on 52 categories.

Each category receives a fresh normal memory bank. The underlying instrumented
worker records per-sample inference and per-stage times. Existing outputs are
never overwritten; the controller resumes only after completed categories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_15way_ablation as ablation
import run_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/simple3d_all_step_morton_aabb_pck_20261215"
ASSETS = Path("/home/test/simple3d-all-step-morton-aabb-pck-20261215")
ARM = "13_aabb_all_fps"
HISTORY = {"minishift": "minishift_hybrid_fps_20261112",
           "shapenet": "shapenet_hybrid_fps_20261111"}
TOTAL = 52


def jobs() -> list[tuple[str, str]]:
    result = []
    for dataset, folder in HISTORY.items():
        names = bench.load(bench.HERE / "results" / folder / "plan.json")["categories"]
        assert len(names) == (12 if dataset == "minishift" else 40)
        assert len(names) == len(set(names))
        result.extend((dataset, category) for category in names)
    assert len(result) == TOTAL
    return result


def leaf(dataset: str, category: str) -> Path:
    return ROOT / ARM / "gpu_kdtree" / dataset / category


def source_hashes() -> dict[str, str]:
    names = (Path(__file__).name, "run_simple3d_capsule_15way_ablation.py",
             "measure_simple3d_capsule_flashfps.py", "run_simple3d_capsule_flashfps.py",
             "simple3d_gpu_kdtree.py", "simple3d_gpu_kdtree.cu",
             "simple3d_step_index.cu", "measure_simple3d_capsule_step.py",
             "simple3d_morton_groups.py", "pilot_simple3d_morton_aabb.py",
             "simple3d_shapenet_hybrid_fps.py", "pilot_simple3d_fps_skip_updates.py",
             "pilot_simple3d_fps_skip_updates.cu")
    return {name: hashlib.sha256((bench.HERE / name).read_bytes()).hexdigest()
            for name in names}


def publish(planned: list[tuple[str, str]]) -> int:
    rows = []
    for dataset, category in planned:
        folder = leaf(dataset, category)
        path = folder / "summary.json"
        if not path.exists():
            continue
        summary = bench.load(path)
        assert summary["status"] == "complete"
        metric = next(r for r in summary["metrics"] if r["level"] == "ALL")
        environment = bench.load(folder / "environment.json")
        fps = environment["fps"]
        assert (fps["ablation_prune"], fps["ablation_cache"],
                fps["ablation_skip128"]) == (True, True, True)
        with (folder / "stage_summary.csv").open(newline="") as stream:
            assert any(r["phase"] == "test" and r["stage"] == "ablation_120nn_index_build"
                       and r["detail"] == "aabb" for r in csv.DictReader(stream))
        with (folder / "test_timings.csv").open(newline="") as stream:
            assert sum(1 for _ in csv.DictReader(stream)) == summary["test_count"]
        resources = bench.load(folder / "resource_summary.json")
        test_resource = next(r for r in resources if r["phase"] == "test")
        rows.append(dict(dataset=dataset, category=category,
                         train_count=summary["train_count"], test_count=summary["test_count"],
                         object_auroc_pct=100 * metric["object_auroc"],
                         point_auroc_pct=100 * metric["point_auroc"],
                         point_ap_pct=100 * metric["point_ap"],
                         inference_mean_ms=summary["inference_mean_ms"],
                         inference_median_ms=summary["inference_median_ms"],
                         inference_p95_ms=summary["inference_p95_ms"],
                         fit_wall_s=summary["fit_wall_s"],
                         peak_torch_allocated_gib=summary["peak_torch_allocated_bytes"] / 2**30,
                         whole_gpu_used_mib_max=test_resource["whole_gpu_used_mib_max"],
                         gpu_util_percent_mean=test_resource["gpu_util_percent_mean"],
                         summary_path=str(path.relative_to(bench.HERE))))
    bench.writecsv(ROOT / "category_results.csv", rows)
    macros = []
    for dataset, count in (("minishift", 12), ("shapenet", 40)):
        group = [r for r in rows if r["dataset"] == dataset]
        if not group:
            continue
        keys = ("object_auroc_pct", "point_auroc_pct", "point_ap_pct",
                "inference_mean_ms", "fit_wall_s")
        macro = dict(dataset=dataset, completed_categories=len(group), expected_categories=count,
                     total_test_samples=sum(r["test_count"] for r in group))
        macro.update({key: statistics.mean(r[key] for r in group) for key in keys})
        macro["sample_weighted_inference_mean_ms"] = (
            sum(r["inference_mean_ms"] * r["test_count"] for r in group) /
            macro["total_test_samples"])
        macros.append(macro)
    bench.writecsv(ROOT / "dataset_macro.csv", macros)
    return len(rows)


def worker() -> None:
    import measure_simple3d_capsule_flashfps as measure

    ablation.ROOT = ROOT
    ablation.ASSETS = ASSETS
    os.environ["SIMPLE3D_ABLATION_ARM"] = ARM
    measure.ROOT = ROOT / ARM
    measure.ASSETS = ASSETS / ARM
    ablation.install_index("aabb", measure)
    measure.main(lambda native: ablation.install_fps(native, True, True, True))
    dataset = sys.argv[sys.argv.index("--dataset") + 1]
    category = sys.argv[sys.argv.index("--category") + 1]
    output = (measure.ROOT / "preflight" if "--smoke" in sys.argv else measure.ROOT)
    output = output / "gpu_kdtree" / dataset / category / "variant.json"
    bench.atomic(output, dict(name=ARM, index_mode="aabb", fps_prune=True,
        fps_cache=True, skip128=True, fixed="FPFH40/80/120, LFSA128, 5% coreset, two interpolations"))


def controller() -> None:
    planned = jobs()
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = ROOT / "plan.json"
    hashes = source_hashes()
    if plan.exists():
        old = bench.load(plan)
        assert [tuple(job) for job in old["jobs"]] == planned
        if old["source_sha256"] != hashes:
            old["resume_source_sha256"] = hashes
            old["resume_note"] = (
                "Controller-only fix: read the recipe from environment/stage records "
                "and write variant.json to the active category; model operations unchanged.")
            bench.atomic(plan, old)
    else:
        bench.atomic(plan, dict(jobs=planned, source_sha256=hashes,
            recipe="STEP+Morton+AABB+FPS-Prune+FPS-Cache+skip128",
            arm=ARM, fresh_fit_each_category=True,
            inference_scope="feature extraction and score computation; excludes loading, saving and metrics"))
    completed = publish(planned)
    bench.atomic(ROOT / "progress.json", dict(status="running", completed=completed, total=TOTAL))
    previous_root = bench.ROOT
    bench.ROOT = ROOT / ARM
    try:
        for dataset, category in planned:
            folder = leaf(dataset, category)
            if (folder / "summary.json").exists():
                continue
            if folder.exists():
                raise RuntimeError(f"Incomplete outputs need inspection; not overwritten: {folder}")
            job = dict(mode="gpu_kdtree", dataset=dataset, category=category)
            bench.atomic(ROOT / "progress.json", dict(status="running", completed=completed,
                total=TOTAL, active=job))
            bench.run(job, worker=Path(__file__).resolve())
            completed = publish(planned)
            bench.atomic(ROOT / "progress.json", dict(status="running", completed=completed,
                total=TOTAL, active=job))
        assert completed == TOTAL and source_hashes() == hashes
        bench.atomic(ROOT / "progress.json", dict(status="complete_verified",
            completed=completed, total=TOTAL))
    except BaseException:
        bench.atomic(ROOT / "progress.json", dict(status="failed", completed=completed,
            total=TOTAL, error=traceback.format_exc()))
        raise
    finally:
        bench.ROOT = previous_root


def main() -> None:
    if "--mode" in sys.argv:
        worker()
        return
    detach = next((arg for arg in sys.argv if arg.startswith("--detach")), None)
    if detach is not None:
        ROOT.mkdir(parents=True, exist_ok=True)
        suffix = detach.removeprefix("--detach").replace("-", "_")
        marker = ROOT / f"controller{suffix}.pid"
        with marker.open("x") as pid_file, (ROOT / f"controller{suffix}.log").open("ab", buffering=0) as log:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
            pid_file.write(f"{child.pid}\n")
        print(child.pid)
        return
    controller()


if __name__ == "__main__":
    main()
