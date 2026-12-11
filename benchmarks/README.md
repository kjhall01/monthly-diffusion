# AE input preparation benchmark

`scripts/train_autoencoders.py` now calls `ComponentStates.materialize()` once
per train/validation split. That method invokes the original monthly sample
function without changing its arithmetic, then stores normalized states and
masked **raw physical targets** in float32 CPU tensors. Batch size, shuffle
generator, DataLoader worker count (zero), VAE draws, optimizer, EMA and loss
remain unchanged. The driver releases the loaded raw fields once both splits
are prepared, and releases the tensor datasets before switching components.

This cache is transient. It is rebuilt when restarting training, using the
already fitted preprocessing. Completed AEs with existing latent caches skip
the preparation. `--stream` retains on-demand reading/preprocessing when RAM is
limited. A walltime interruption during preparation exits 75 and leaves the
existing training checkpoints intact.

## Measured results

Measured on macOS ARM64, PyTorch 2.14.1, CPU, four threads, using the original
winning AE weights and actual 1° E3SM member data. The train/validation periods
were 1966–2006 and 1958–1965: 492 + 96 monthly samples. Both input methods used
source fields already loaded in RAM, so these improvements do not depend on
removing disk I/O. Timings are medians of three repetitions, alternating the
order of the two methods. Raw measurements and checkpoint hashes are in
`results/ae_input_cache_macos.json`.

| Measurement | Atmosphere | Ocean |
| --- | ---: | ---: |
| Old input preparation/collation, all 588 months | 7.356 s | 4.309 s |
| Cached input collation, all 588 months | 0.076 s | 0.107 s |
| Input-path speedup | 97.0× | 40.4× |
| Repeated CPU input work removed per train/validation pass | 7.280 s | 4.202 s |
| One-time cache construction | 7.364 s | 4.370 s |
| Tensor storage for both splits | 4.542 GiB | 2.271 GiB |
| Old 16 training batches, including model work | 7.127 s | 6.843 s |
| Cached 16 training batches, including model work | 6.220 s | 6.383 s |
| Reduction in measured training-batch time | 12.7% | 6.7% |

The input-pass timing includes no model computation. The training-batch timing
uses the full production AE at batch size four, with sampled reconstruction,
backpropagation, AdamW, EMA and physical-space RMSE. It uses 64 training samples,
not a full train/validation epoch. The source checkpoints are never modified.

These are **local CPU measurements**, not Derecho CUDA epoch timings. Removing
7.3/4.2 seconds of input work on this machine does not establish that those exact
numbers will be removed from a 40-second GPU epoch on another machine. The
architecture and GPU workload are unchanged. Cache preparation briefly retains
the loaded raw fields too; the tensor sizes above describe the retained cache,
not peak process memory. Preparation timing is logged separately from epochs.

## Reproduce on Derecho

Inside a GPU allocation with the campaign environment active, substitute your
completed AE run and paths if they have moved:

```bash
python -u benchmarks/ae_input_cache.py \
  --ae-run /absolute/path/to/completed/ae \
  --data /glade/work/khall/MDv1/monthly-diffusion-data/data/e3smv2-five-member-1850-2100/regular_latlon_1deg/e3smv2_monthly_1deg_r1i1p1f1_185001-210012.nc \
  --co2 /glade/work/khall/MDv1/monthly-diffusion-data/data/co2-forcing-v1/products/co2_monthly_e3sm_ssp370_185001-210012.nc \
  --device cuda --threads 4 --repeats 3 --training-batches 16 \
  --output ae-input-cache-cuda.json
```

`--data` and `--co2` are optional if the run's recorded input paths still work.
`--component atmosphere` or `--component ocean` restricts the test. Omitting
`--training-batches` measures only the input path; `--device cpu` reproduces the
local setup. The benchmark deliberately retains old and cached datasets at the
same time for paired comparison, so its memory footprint exceeds normal
training's steady-state footprint. It requires a trusted completed AE run,
including its fitted `setup.pt` and selected `model.pt`.

## Numerical checks

- All 588 real monthly samples, for both components, matched exactly before and
  after caching (zero tolerances, including NaN masks). The production-weight
  training-batch losses also matched exactly with paired seeds.
- The small full-driver regression compares on-demand and cached two-epoch
  training: exact model/optimizer/EMA state, RNG state, all non-timing metrics,
  selected checkpoint, posterior-mean latent caches and latent scalers.
- Additional tests cover physical SIC endpoints and missing cells, batch shuffle
  order, no RNG consumption during preparation, and preparation interruption.
- The full suite passed **45 tests**, with two MPS tests skipped. Exact CPU
  parity against `release/vae-enso-v1` at `c73f3b7`, including the original
  winning weights, and interrupted training/rollout tests passed. CUDA numerical
  parity has not been measured in this off-cluster session.

Existing submitted PBS arrays execute their frozen source snapshots. Updating a
checkout does not change those running jobs. Ordinary training commands can
resume existing checkpoints with this input optimization; the scientific resume
settings are unchanged. A campaign's code-identity guard still requires a new
output root for a different source snapshot.
