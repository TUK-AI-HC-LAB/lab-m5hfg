"""Sequential, resumable MiniShift 12-category PatchCore-FPFH/PointMAE port run."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = Path("/home/test/data/MiniShift")
ROOT = HERE / "results/minishift_patchcore_fp_pm_12categories_20261210"
RUNNERS = {
    "FPFH": HERE / "run_minishift_patchcore_adapter.sh",
    "PointMAE": HERE / "run_minishift_patchcore_pm_adapter.sh",
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    categories = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    assert len(categories) == 12, categories
    jobs = [(method, category) for method in RUNNERS for category in categories]
    if ROOT.exists() and not args.resume:
        raise RuntimeError(f"Existing results preserved: {ROOT}; use --resume")
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "protocol.json").exists():
        save(ROOT / "protocol.json", dict(data=str(DATA), categories=categories,
            methods=list(RUNNERS), points=8192, seed=42, memory_size=10000,
            jobs=len(jobs), note="Real3D-AD public-component ports, not exact Table 2 reproduction",
            source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (HERE / "run_minishift_patchcore_adapter.py",
                          HERE / "run_minishift_patchcore_pm_adapter.py")}))
    done = []
    for index, (method, category) in enumerate(jobs, 1):
        out = ROOT / method / category
        summary = out / "summary.json"
        if summary.exists():
            done.append(dict(method=method, category=category,
                             result=json.loads(summary.read_text(encoding="utf-8"))))
            continue
        if out.exists():
            raise RuntimeError(f"Partial output requires inspection: {out}")
        state = dict(status="running", job=index, total=len(jobs), method=method,
                     category=category, completed=len(done), updated=time.time())
        save(ROOT / "progress.json", state)
        log = ROOT / method / f"{category}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = ["bash", str(RUNNERS[method]), "--category", category,
                   "--memory-size", "10000", "--out", str(out)]
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                  cwd="/mnt/c/Users/test/Desktop/Codex/Project/Real3D-AD")
        if proc.returncode != 0 or not summary.exists():
            save(ROOT / "progress.json", {**state, "status": "failed",
                                          "exit_code": proc.returncode, "log": str(log)})
            raise RuntimeError(f"{method} {category} failed; inspect {log}")
        done.append(dict(method=method, category=category,
                         result=json.loads(summary.read_text(encoding="utf-8"))))
        save(ROOT / "completed.json", done)
        print(f"{index}/{len(jobs)} {method} {category} complete", flush=True)
    save(ROOT / "progress.json", dict(status="complete", completed=len(done), total=len(jobs)))


if __name__ == "__main__":
    main()
