"""Same-protocol 15-arm MiniShift capsule ablation of five optimization choices.

No official model source is edited. Every arm runs a fresh fit/test in a separate
process; source hashes and the exact recipe are recorded. The matrix is a
selected design, not the full factorial of all possible choices.
"""

import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import run_simple3d_capsule_flashfps as bench


ROOT = bench.HERE / "results/capsule_15way_ablation_20261203"
ASSETS = Path("/home/test/simple3d-capsule-15way-ablation-20261203")
ITEM = dict(mode="gpu_kdtree", dataset="minishift", category="capsule")
LEAF = Path("gpu_kdtree/minishift/capsule")

# P: random-25% candidate / 2048 exact FPS + 2048 fill (existing hybrid FPS-Prune).
# C: use the feature-4096 prefix as the smoothing-1024 centers (FPS-Cache).
# K: exact skip128 FPS kernel in place of the native direct FPS call.
# Index: KD, STEP/Lloyd sphere, STEP/Morton sphere, STEP/Morton AABB.
ARMS = (
    ("00_baseline", "kd", False, False, False),
    ("01_prune", "kd", True, False, False),
    ("02_cache", "kd", False, True, False),
    ("03_skip128", "kd", False, False, True),
    ("04_prune_cache", "kd", True, True, False),
    ("05_prune_skip128", "kd", True, False, True),
    ("06_cache_skip128", "kd", False, True, True),
    ("07_prune_cache_skip128", "kd", True, True, True),
    ("08_step", "step", False, False, False),
    ("09_step_morton", "morton", False, False, False),
    ("10_step_morton_aabb", "aabb", False, False, False),
    ("11_step_all_fps", "step", True, True, True),
    ("12_morton_all_fps", "morton", True, True, True),
    ("13_aabb_all_fps", "aabb", True, True, True),
    ("14_aabb_prune", "aabb", True, False, False),
)


def recipe(name):
    return next(v for v in ARMS if v[0] == name)


def install_index(index_mode, worker):
    if index_mode == "kd":
        return
    import cupy as cp
    import numpy as np
    import simple3d_gpu_kdtree as backend
    from measure_simple3d_capsule_step import indexing as lloyd_index
    from simple3d_morton_groups import indexing as morton_index
    from pilot_simple3d_morton_aabb import aabb_code, box, box_builder, OPTS

    native_tree = backend.KDTree
    kernel_source = (bench.HERE / "simple3d_step_index.cu").read_text()
    kernel = cp.RawKernel(aabb_code(kernel_source) if index_mode == "aabb" else kernel_source,
                          "search", options=OPTS)
    builder = box_builder() if index_mode == "aabb" else None

    class FpfhOnlyTree:
        def __init__(self, xyz):
            self.xyz = xyz
            self.native = native_tree(xyz)
            self.replaced = 0

        def query(self, q, *, k, eps, p):
            if k != 120:
                assert k in (128, 12)
                return self.native.query(q, k=k, eps=eps, p=p)
            assert q is self.xyz and eps == 0 and p == 2 and self.replaced == 0
            self.replaced += 1
            if index_mode == "step":
                build = lambda: lloyd_index(q, 512, 50)
            elif index_mode == "morton":
                build = lambda: morton_index(q, 512)
            else:
                build = lambda: box(q, 512, builder)
            idx = worker.observed("ablation_120nn_index_build", build, "gpu_wall", index_mode)
            ids = cp.empty((len(q), 120), cp.int32)
            worker.observed("ablation_120nn_query",
                            lambda: kernel((len(q),), (128,),
                                           (q, *idx, np.int32(512), np.int32(len(q)), ids)),
                            "gpu_wall", index_mode)
            if "--smoke" in sys.argv:
                reference = self.native.query(q, k=120, eps=0, p=2)[1]
                assert bool(cp.all((ids >= 0) & (ids < len(q))))
                ordered_diff = int(cp.count_nonzero(cp.any(ids != reference, axis=1)).item())
                set_diff = int(cp.count_nonzero(cp.any(
                    cp.sort(ids, axis=1) != cp.sort(reference, axis=1), axis=1)).item())
                arm = os.environ["SIMPLE3D_ABLATION_ARM"]
                audit = ROOT / arm / "preflight" / LEAF / "neighbor_audit.json"
                bench.atomic(audit, dict(index_mode=index_mode, points=len(q), k=120,
                    order_difference_rows=ordered_diff, set_difference_rows=set_diff,
                    note="Diagnostic only; differing neighbors are measured, not silently treated as exact"))
            return None, ids

    backend.KDTree = FpfhOnlyTree


def install_fps(native, prune, cache, skip):
    import cupy as cp
    import torch
    from simple3d_shapenet_hybrid_fps import install as hybrid_install

    calls = {"native": 0, "skip128": 0, "cache": 0}

    def direct(xyz, count):
        if not skip:
            calls["native"] += 1
            return native(xyz, count)
        from pilot_simple3d_fps_skip_updates import choose, prepare
        assert xyz.ndim == 3 and xyz.shape[0] == 1 and xyz.shape[-1] == 3
        assert xyz.is_cuda and xyz.dtype == torch.float32 and xyz.is_contiguous()
        with cp.cuda.ExternalStream(torch.cuda.current_stream(xyz.device).cuda_stream,
                                    device_id=xyz.device.index):
            x = cp.from_dlpack(xyz[0])
            ids, _ = choose(x, prepare(x, 128), count)
            result = torch.from_dlpack(ids).unsqueeze(0)
        if "--smoke" in sys.argv:
            assert torch.equal(result, native(xyz, count)), f"skip128 FPS differs at {count}"
        calls["skip128"] += 1
        return result

    feature, meta = hybrid_install(direct, "hybrid" if prune else "original_fps")
    pending = {}

    def sample(xyz, count):
        if count == 4096:
            result = feature(xyz, count)
            if cache:
                pending.clear()
                pending.update(pointer=xyz.data_ptr(), shape=tuple(xyz.shape),
                               device=xyz.device, prefix=result[:, :1024].contiguous())
            return result
        assert count == 1024, count
        if not cache:
            return feature(xyz, count)
        assert (pending.get("pointer") == xyz.data_ptr() and
                pending.get("shape") == tuple(xyz.shape) and
                pending.get("device") == xyz.device), "FPS-Cache sample mismatch"
        result = pending.pop("prefix")
        pending.clear()
        assert result.shape == (1, 1024) and result.unique().numel() == 1024
        calls["cache"] += 1
        return result

    return sample, dict(meta, ablation_prune=prune, ablation_cache=cache,
                        ablation_skip128=skip, call_counters=calls)


def worker(name):
    import measure_simple3d_capsule_flashfps as m

    _, index_mode, prune, cache, skip = recipe(name)
    m.ROOT, m.ASSETS = ROOT / name, ASSETS / name
    install_index(index_mode, m)
    m.main(lambda native: install_fps(native, prune, cache, skip))
    folder = (ROOT / name / "preflight" if "--smoke" in sys.argv else ROOT / name) / LEAF
    bench.atomic(folder / "variant.json", dict(name=name, index_mode=index_mode,
        fps_prune=prune, fps_cache=cache, skip128=skip,
        fixed="FPFH40/80/120, LFSA128, 5% coreset, full-sort two interpolations, same data split"))


def main():
    if "--mode" in sys.argv:
        worker(os.environ["SIMPLE3D_ABLATION_ARM"])
        return
    if "--detach" in sys.argv:
        ROOT.mkdir(parents=True, exist_ok=False)
        with (ROOT / "launcher.pid").open("x") as marker, (ROOT / "controller.log").open("ab", buffering=0) as log:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
            marker.write(str(child.pid) + "\n")
        print(child.pid)
        return
    if "--detach-resume" in sys.argv:
        assert (ROOT / "progress.json").exists()
        with (ROOT / "launcher_resume.pid").open("x") as marker, (ROOT / "controller_resume.log").open("ab", buffering=0) as log:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--resume"],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
            marker.write(str(child.pid) + "\n")
        print(child.pid)
        return
    resume = "--resume" in sys.argv
    if (ROOT / "progress.json").exists() and not resume:
        raise RuntimeError("Existing outputs preserved; inspect rather than overwrite")
    files = [Path(__file__), *(bench.HERE / n for n in (
        "measure_simple3d_capsule_flashfps.py", "run_simple3d_capsule_flashfps.py",
        "simple3d_shapenet_hybrid_fps.py", "simple3d_gpu_kdtree.py",
        "simple3d_gpu_kdtree.cu", "simple3d_step_index.cu",
        "measure_simple3d_capsule_step.py", "simple3d_morton_groups.py",
        "pilot_simple3d_morton_aabb.py", "pilot_simple3d_fps_skip_updates.py",
        "pilot_simple3d_fps_skip_updates.cu", "pilot_simple3d_fps_far_pruning.py",
        "pilot_simple3d_fps_far_pruning.cu"))]
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    plan_path = ROOT / "plan.json"
    if resume:
        plan = json.loads(plan_path.read_text())
        assert len(plan["arms"]) == len(ARMS)
        plan["resume_source_sha256"] = source_hashes
        plan["resume_note"] = "Only the smoke-test neighbor equality assertion was replaced by an explicit mismatch audit; the STEP/Morton/AABB query and FPS recipes are unchanged."
        bench.atomic(plan_path, plan)
    else:
        bench.atomic(plan_path, dict(dataset="MiniShift", category="capsule",
            train_count=54, test_count=130, arms=[dict(name=n, index_mode=i,
                fps_prune=p, fps_cache=c, skip128=k) for n, i, p, c, k in ARMS],
            source_sha256=source_hashes, selected_design_not_full_factorial=True,
            threshold="not applicable; AUROC/AP use continuous scores"))
    original_root = bench.ROOT
    results = json.loads((ROOT / "completed.json").read_text()) if resume else []
    try:
        for n, index_mode, prune, cache, skip in ARMS:
            if any(r["name"] == n for r in results):
                continue
            os.environ["SIMPLE3D_ABLATION_ARM"] = n
            bench.ROOT = ROOT / n
            bench.atomic(ROOT / "progress.json", dict(status="running", completed=len(results),
                total=len(ARMS), active=n))
            bench.run(ITEM, smoke=True, worker=Path(__file__).resolve())
            result = bench.run(ITEM, worker=Path(__file__).resolve())
            assert (result["train_count"], result["test_count"]) == (54, 130)
            assert source_hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            leaf = ROOT / n / LEAF
            bank = Path(result["raw_assets"]) / "memory_bank.pt"
            results.append(dict(name=n, index_mode=index_mode, fps_prune=prune,
                fps_cache=cache, skip128=skip, bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
                summary=result, leaf=str(leaf)))
            bench.atomic(ROOT / "completed.json", results)
        bench.atomic(ROOT / "progress.json", dict(status="complete", completed=len(results), total=len(ARMS)))
    except BaseException:
        bench.atomic(ROOT / "progress.json", dict(status="failed", completed=len(results),
            total=len(ARMS), error=traceback.format_exc()))
        raise
    finally:
        bench.ROOT = original_root


if __name__ == "__main__":
    main()
