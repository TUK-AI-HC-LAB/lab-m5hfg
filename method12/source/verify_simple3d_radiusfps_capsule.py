"""Validate identical protocol and saved point scores for the RadiusFPS pilot."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE/'results/minishift_hybrid_fps_20261112/hybrid/gpu_kdtree/minishift/capsule'
TRIAL = HERE/'results/radiusfps_capsule_pilot_20261130/e2e/gpu_kdtree/minishift/capsule'
OUTPUT = HERE/'results/radiusfps_capsule_pilot_20261130/verification.json'


def load(path):
    return json.loads(path.read_text())


def stage(folder, count):
    with (folder/'stage_summary.csv').open(newline='') as stream:
        return next(float(r['mean_ms']) for r in csv.DictReader(stream)
                    if r['phase']=='test' and r['stage']=='fps'
                    and f'output_count={count}' in r['detail'])


def main():
    if OUTPUT.exists():
        raise RuntimeError(f'Existing verification preserved: {OUTPUT}')
    b, t = load(BASE/'summary.json'), load(TRIAL/'summary.json')
    be, te = load(BASE/'environment.json'), load(TRIAL/'environment.json')
    assert b['status']==t['status']=='complete'
    assert (b['train_count'],b['test_count'])==(t['train_count'],t['test_count'])==(54,130)
    assert load(BASE/'manifest.json')==load(TRIAL/'manifest.json')
    assert be['args']==te['args'] and be['source_sha256']==te['source_sha256']
    bank = Path(b['raw_assets'])/'memory_bank.pt'
    assert bank==Path(te['memory_bank']['path'])
    assert hashlib.sha256(bank.read_bytes()).hexdigest()==te['memory_bank']['sha256']
    assert te['fps']['smoothing_sampler']=='RadiusFPS spherical voxel pruning plus point skip'
    assert b['metrics']==t['metrics']
    max_error = 0.0
    changed = 0
    for i in range(t['test_count']):
        with np.load(Path(b['raw_assets'])/f'{i:05d}.npz') as old, \
                np.load(Path(t['raw_assets'])/f'{i:05d}.npz') as new:
            assert np.array_equal(old['labels'],new['labels'])
            assert old['scores'].shape==new['scores'].shape
            diff=float(np.max(np.abs(old['scores']-new['scores'])))
            max_error=max(max_error,diff)
            changed+=int(diff!=0)
    base_fps,trial_fps=stage(BASE,1024),stage(TRIAL,1024)
    result=dict(status='verified',category='capsule',dataset='MiniShift',
                same_manifest=True,same_official_source=True,same_memory_bank=True,
                identical_metrics=True,point_map_changed_samples=changed,
                point_map_max_abs_error=max_error,
                baseline_fps1024_mean_ms=base_fps,radius_fps1024_mean_ms=trial_fps,
                fps1024_delta_ms=trial_fps-base_fps,
                baseline_inference_mean_ms=b['inference_mean_ms'],
                radius_inference_mean_ms=t['inference_mean_ms'],
                inference_delta_ms=t['inference_mean_ms']-b['inference_mean_ms'],
                note='Full inference timings are from separate sessions; not a controlled paired A/B.')
    OUTPUT.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
