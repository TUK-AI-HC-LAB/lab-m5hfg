"""Inspect smoothing-center coverage on fixed MiniShift capsule test clouds."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pointnet2_ops import pointnet2_utils
from scipy.spatial import cKDTree

from simple3d_flashfps_random25_feature50 import install as ordered_install
from simple3d_flashfps_smoothing_random_fill import install as random_install
from simple3d_smoothing_voxel_fill import install as voxel_install

HERE = Path(__file__).resolve().parent
RUN = HERE/'results/capsule_smoothing_repeated_ab_20261128'
OUT = HERE/'results/capsule_smoothing_coverage_20261128'
SAMPLES = (0, 65, 129)


def percentile(x, p):
    return float(np.percentile(x, p))


def picture(xyz, labels, choices, sample):
    width, height = 1500, 570
    image = Image.new('RGB', (width, height), '#ffffff')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    title_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    centered = xyz - xyz.mean(axis=0)
    _, _, vh = np.linalg.svd(centered[::250], full_matrices=False)
    projected = centered @ vh[:2].T
    lo, hi = np.percentile(projected, [0.5, 99.5], axis=0)
    span = np.maximum(hi-lo, 1e-6)
    rng = np.random.default_rng(14)
    background = rng.choice(len(xyz), 8500, replace=False)

    def xy(points, left):
        p = (projected[points]-lo)/span
        return np.column_stack((left+40+np.clip(p[:, 0], 0, 1)*395,
                                510-np.clip(p[:, 1], 0, 1)*420))

    for col, (name, indices) in enumerate(choices.items()):
        left = col*500
        draw.text((left+40, 15), f'{name} · sample {sample}', font=title_font, fill='#1b1b1b')
        draw.text((left+40, 46), 'gray: cloud   red: defect   blue: smoothing centers',
                  font=font, fill='#404040')
        for px, py in xy(background, left):
            draw.point((round(px), round(py)), fill='#c6c6c6')
        if np.any(labels):
            defect = np.flatnonzero(labels)
            chosen_defect = defect[rng.choice(len(defect), min(2000,len(defect)), replace=False)]
            for px,py in xy(chosen_defect,left):
                draw.ellipse((px-1,py-1,px+1,py+1),fill='#d1493f')
        for px, py in xy(indices, left):
            draw.ellipse((px-2,py-2,px+2,py+2),fill='#125ba6')
        draw.text((left+40, 535), 'Same PCA projection and scale across panels',
                  font=font,fill='#404040')
    image.save(OUT/f'sample_{sample:03d}_centers.png')


def main():
    global OUT
    voxel_mode = '--voxel' in sys.argv
    if voxel_mode:
        OUT = HERE/'results/capsule_smoothing_voxel_coverage_20261128'
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    manifest = json.loads((RUN/'round1/ordered/gpu_kdtree/minishift/capsule/manifest.json').read_text())
    ref_assets = Path(json.loads((RUN/'round1/ordered/gpu_kdtree/minishift/capsule/summary.json').read_text())['raw_assets'])
    native = pointnet2_utils.furthest_point_sample
    ordered, _ = ordered_install(native)
    random, _ = random_install(native)
    voxel, _ = voxel_install(native)
    rows = []
    for i in SAMPLES:
        xyz = np.loadtxt(manifest['test'][i]['path'], dtype=np.float32)
        assert xyz.shape == (500000,3)
        for axis in range(3):
            xyz[:,axis] -= np.mean(xyz[:,axis])
        with np.load(ref_assets/f'{i:05d}.npz') as z:
            labels = z['labels'].astype(bool)
        assert labels.size == len(xyz)
        points = torch.from_numpy(xyz).cuda()[None].contiguous()
        with torch.inference_mode():
            if voxel_mode:
                choices = {'random': random(points,1024).cpu().numpy()[0],
                           'voxel': voxel(points,1024).cpu().numpy()[0],
                           'original': native(points,1024).cpu().numpy()[0]}
                assert np.array_equal(choices['random'][:256],choices['voxel'][:256])
            else:
                choices = {'ordered': ordered(points,1024).cpu().numpy()[0],
                           'random': random(points,1024).cpu().numpy()[0],
                           'original': native(points,1024).cpu().numpy()[0]}
                assert np.array_equal(choices['ordered'][:256],choices['random'][:256])
        assert all(len(np.unique(v)) == 1024 for v in choices.values())
        diagonal = float(np.linalg.norm(xyz.max(axis=0)-xyz.min(axis=0)))
        for name, indices in choices.items():
            center_xyz = xyz[indices]
            distance = cKDTree(center_xyz).query(xyz, k=1, workers=4)[0]
            region = distance[labels]
            rows.append(dict(sample=i,variant=name,defect_points=int(labels.sum()),
                unique_centers=len(np.unique(indices)),bbox_diagonal=diagonal,
                mean_distance=float(distance.mean()),p50_distance=percentile(distance,50),
                p95_distance=percentile(distance,95),p99_distance=percentile(distance,99),
                max_distance=float(distance.max()),
                defect_mean_distance=float(region.mean()) if len(region) else None,
                defect_p95_distance=percentile(region,95) if len(region) else None,
                normalized_p95=percentile(distance,95)/diagonal))
        picture(xyz,labels,choices,i)
        print('Completed sample',i,flush=True)
    with (OUT/'coverage.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'verification.json').write_text(json.dumps(dict(samples=SAMPLES,
        same_first_256=True,point_count=500000,variants=list(choices),
        source='MiniShiftADTest mean-centered xyz; prior-run GT labels'),indent=2))


if __name__ == '__main__':
    main()
