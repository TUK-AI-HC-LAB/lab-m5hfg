# Simple3D single-category reproduction

## Sample-level resume after user pause (2026-10-30)

The all-category runner now validates and reloads an interrupted category's saved
bank/settings, train manifest, test prefix and compressed prediction files.
Completed test rows are retained and measurement resumes at the next sample;
completed category summaries still skip all computation. Bank/score reuse is
resume of completed work, not caching features of newly evaluated inputs.
`resume_state.json` records reused samples and measurement scope. For historical
banks without fit_state.json, full fit_wall_s is null rather than misreported
as reload time. Process memory peaks exclude earlier processes. New category
fits now save fit_state.json for accurate later resume.

## Resource sampling during native rerun

`monitor_native_resources.py` samples the running model process tree every 10s:
CPU percentage (100% = one logical CPU), normalized machine capacity, RSS/USS
RAM, plus whole-device GPU utilization, VRAM and power from nvidia-smi.
CSV rows include dataset/category/phase so fit, feature/scoring and metric phases
can be compared. GPU device readings include desktop/other programs and must
not be labelled model-only. RSS sums may double-count shared pages; USS is
private memory. This observer begins mid-run and cannot recover earlier peaks.
It stops automatically when the original target PID/creation-time exits.
Output: native run's `resource_samples.csv` and `resource_summary.json`; report:
`../markdown/Simple3D_native_resource_usage.md`. This does not change model code.

## Native CPU/GPU-placement rerun (2026-10-29)

`setup_native_ops.sh` builds PointNet2 (`b5ceb6d9ca0467ea34beb81023f96ee82228f626`)
and source-preserving KNN_CUDA fork (`unique1i/knn_cuda`,
`8b21dbfc86988f56588a5ed8ca3cc354122c5656`) in
`/home/test/simple3d-native-env`, inheriting the prior environment. CUDA12.8.1
and GCC13 are isolated in `/home/test/simple3d-native-toolkit`. Original unlimblue
repository/release URLs return 404. The fork source is explicitly disclosed;
this is not a claim of identical original wheel provenance or old binary versions.

PointNet2 setup's obsolete architecture list is changed to sm_120 only. Its CUDA
kernels are unmodified. KNN source kernels are used directly; the smoke test
compares native GPU KNN distances/indices to direct PyTorch distances on a small
random cloud, and validates native FPS/gather execution. Evidence:
`results/native_ops_20261029/build.log` (`NATIVE_OPS_SMOKE_PASSED`).

`bash run_native_all_categories.sh` rebuilds every class bank and evaluates all
52 classes. FPFH/normals remain Open3D CPU; coordinate kNN is native CUDA;
FPS/gather are native PointNet2 CUDA; interpolation uses original full sorting,
not the prior topk adapter. GPU memory-bank cdist/min is unchanged. MiniShift
difficulty splits use the same normal set. No prior test features/banks/scores
are reused. Results: `results/native_all_categories_20261029`; raw assets:
`/home/test/simple3d-native-all-assets`; report:
`../markdown/Simple3D_native_all_categories_local.md`.

Existing path reconstruction and original score-map CPU/CUDA indexing fix remain
necessary runtime fixes, and the absent unused `data.quan` import remains stubbed.
The official Simple3D checkout is not edited. This preserves original operation
placement and kernel algorithms, but is not byte-for-byte execution of the old
Python3.8/Torch1.12/CUDA11.3 environment. Timing has per-stage synchronization;
the unchanged instrumentation can add overhead. Existing results are preserved.

## All-category local weakness benchmark (2026-10-28)

Run `bash run_all_categories.sh` in the existing WSL environment. Evaluates
Anomaly-ShapeNet 40 classes and MiniShift 12 classes using one normal-only bank
per class and the full test set. Existing RAR supplies ShapeNet PCD/GT data;
MiniShift ZIPs are downloaded from its official Hugging Face dataset as needed.
MiniShift predictions are evaluated for ALL/easy/medium/hard, including the same
normal samples in every difficulty subset. No input downsampling or test feature
cache is introduced. Settings match the earlier full-resolution capsule run.
The official Features constructor resets seed to 0; that behavior is preserved.

Paths: `results/all_categories_20261028` (metadata, manifests, per-sample timings,
category summaries and aggregate metrics); `/home/test/simple3d-all-assets`
(memory banks and compressed point scores); report:
`../markdown/Simple3D_all_categories_local.md`. Completed category summaries are
reused on restart; interrupted categories rebuild their banks. Failures are
listed explicitly and a partially failed run is never labelled complete.

The official ShapeNet loader has a path-wide test->GT substitution bug under
`/home/test`; intended GT paths are reconstructed without changing the sample
coordinates or labels. Archive names `jar`/`phone`, if present, are referenced
through aliases `jar0`/`microphone0` used by the official Simple3D class list.

Coordinate kNN retains the faster measured CPU cKDTree backend; memory-bank
search remains GPU torch.cdist/min. For each score calculation, those two GPU
calls are separately synchronized and timed, then original functions restored.
Other scoring costs remain in score_s. This instrumentation adds synchronization
overhead; compare these times within this run rather than treating earlier
timings as an identical instrumentation baseline. Paper metrics are not used.

## GPU coordinate-neighbor trial (2026-10-28)

`simple3d_gpu_knn.py` provides CUDA-only exact coordinate kNN with bounded
query/reference chunks using direct Euclidean `torch.cdist` and top-k merging.
`SIMPLE3D_KNN_BACKEND=gpu` selects it through `simple3d_compat.install()`;
the CPU cKDTree remains the default because this measured GPU implementation
is slower. Memory-bank matching is unchanged (GPU torch.cdist + min).

`check_gpu_knn.py` compares CPU/GPU on synthetic batched, transposed, chunked
inputs (k=1/7/128), then one real capsule normal cloud: 500,000 points,
4096 centers and k=128. It also compares full extracted descriptors.
Evidence: `results/gpu_knn_20261028/summary.json`.

Measured coordinate kNN: CPU 0.128 s, GPU 3.993 s (about 31x slower).
Full feature extraction: CPU-kNN path 5.032 s, GPU-kNN path 9.096 s.
Real-cloud neighbor indices match 100%; maximum distance difference 1.49e-8;
descriptor maximum difference 0. GPU allocator peak in the kNN phase: 0.531 GB.
These are single-cloud trials, not full-dataset anomaly metrics or statistical
speed estimates. GPU brute-force compares all query/reference pairs, while
cKDTree exploits 3D spatial structure. This result does not imply every GPU
spatial-index implementation is slower. FPFH/normal extraction remains CPU.
Prior reports, memory banks and final comparison metrics are unchanged.

## Fresh rerun (2026-10-22)

Run `bash run_simple3d_rerun.sh` in WSL. This uses the same full-resolution
official parameter settings and complete capsule train/test sets as the earlier
run, but builds a fresh memory bank. Simple3D has no optimizer epochs to extend.
The previous results are preserved. New results, progress and the final storage
inventory go to `results/capsule_20261022/`; the report is
`../markdown/Simple3D_capsule_rerun_20261022.md`. Existing Blackwell compatibility
backends and their timing limitations still apply. No test limit or resume-fit
is used. `rerun_simple3d.py` wraps the existing benchmark without changing
feature extraction, coreset selection or anomaly scoring.

- Official code: https://github.com/hustCYQ/MiniShift-Simple3D
- Upstream commit: `5951e097ed5f6c52c1e058490f8c64f9b6323501`
- Paper: https://doi.org/10.1609/aaai.v40i5.37328
- Dataset: https://huggingface.co/datasets/ChengYuQi99/MiniShift
- Scope: MiniShift `capsule`, all three defect levels, all available train/test files, full input point resolution.

Run under WSL2:

```bash
bash setup_simple3d.sh
bash run_simple3d.sh
# Reuse a completed fit if evaluation was interrupted:
bash run_simple3d.sh --resume-fit
# After a successful evaluation:
/home/test/simple3d-env/bin/python finalize_report.py
```

The exact installed versions are recorded in `results/capsule_20261020/pip_freeze.txt`.
The environment is `/home/test/simple3d-env`; data is `/home/test/data/MiniShift`.
The upstream checkout is outside this repository in `Codex/Project/MiniShift-Simple3D`.

## Compatibility changes

The original Python 3.8 / Torch 1.12 CUDA binaries do not support RTX 5080.
`simple3d_compat.py` provides CUDA farthest-point sampling through NVRTC, exact
Euclidean KNN through scipy cKDTree, and nearest-three interpolation through
topk rather than a complete distance sort. The FPS implementation follows the
Pointnet2 starting point and near-origin exclusion rule; different block size
and tie-breaking can produce different centers. Small-cloud reference checks
are run before evaluation. An unused `data.quan` import is stubbed because that
module is absent upstream. Original FPFH/MSND/LFSA, coreset and anomaly scoring
code are imported without editing the upstream checkout.
The score-map reconstruction wrapper moves the resulting map to CUDA before
upstream code indexes it with CUDA indices, fixing an upstream CPU/CUDA device
mismatch without changing score values.
The dataset ground-truth path is rebuilt by relative directory components:
the upstream global `replace('test','gt')` incorrectly changes `/home/test` too.

The official MSND concatenation duplicates the second-scale descriptor when
`num_MSND=2`; this is deliberately preserved rather than silently corrected.

## Timing definitions

- Fit: all normal cloud loading + feature extraction + coreset selection. No neural optimizer/epochs.
- Warmup: first cloud feature extraction, CUDA context/JIT; measured separately and excluded from fit.
- Inference: geometry descriptors + aggregation + retrieval + interpolation, CUDA synchronized.
- Loading, compressed score persistence and metric computation: recorded separately.
- RSS: process memory sampled every 50ms; GPU: PyTorch allocator peak. CuPy/driver memory is not included in the PyTorch allocator peak.
- AU-PRO: not supported by the upstream MiniShift path; reported as null, not its placeholder zero.
- Storage: final report includes logical retained sizes for data (including ZIP), dedicated environment, checkout, method artifacts and cache files modified during this session; historical caches/OS excluded.

Backend timings are for this compatibility implementation and must not be
presented as the paper's original >20 FPS reproduction. Object/point AUROC and
AP are computed over the selected category; they are not a 12-category average.
