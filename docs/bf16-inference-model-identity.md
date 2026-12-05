# bf16-inference leaves the float32 model unchanged

2026-12-04. Branch `bf16-inference` (c1329d9) against `main` (962c4e7), eagle7 (6 × Tesla T4).

## Question

`bf16-inference` changes `models/ffno_model.py` and `distributed_inference.py`. These are the casts that keep heights,
quadrature, FFTs, normalisation statistics, the frequency MLPs and the last head layer in float32 when the network
runs in bfloat16. In float32, every one of these casts should be the identity. Does the branch predict exactly the
same populations as main in float32?

## Method

The zaug checkpoints (H epoch 174, Ca epoch 240) were run on the paper's solving sets
(`data/ffnoml/models/zaug/pipeline_predictions/3D_sim_predict_*.hdf5`) with each code, on the same GPUs with the same
settings, and the written populations were compared bit for bit.

- **FSDP prediction path** (`pipeline.py --fsdppredict`, the path that produced the paper's `output_3D_sim_s5_*`
  files): torchrun on 6 T4s, one run directory per atmosphere, atom and code. The `output_3D_sim_s5_*` files written by
  main and by the branch were compared.
- **Batched backend** (`ffno_batched_backend.BatchedFFNOBackend.predict_log10`, float32): 6 T4s, batches of 16 levels ×
  8 rows. Both the float32 log10 output of the network and the written populations were compared.

## Results

| Atmosphere | Atom | Path | Values | Branch = main, bit for bit |
|---|---|---|---|---|
| en024048_hion_385 (252² × 467) | H | FSDP | 1.78 × 10⁸ | yes, 0 differ |
| en024048_hion_385 | Ca II | FSDP | 1.78 × 10⁸ | yes, 0 differ |
| nw012023_1050 (256² × 350) | H | FSDP | 1.38 × 10⁸ | yes, 0 differ |
| nw012023_1050 | Ca II | FSDP | 1.38 × 10⁸ | yes, 0 differ |
| nw012023_1050 | H | batched | 1.38 × 10⁸ | yes, 0 differ (populations and log10 output) |
| nw012023_1050 | Ca II | batched | 1.38 × 10⁸ | yes, 0 differ (populations and log10 output) |

**In float32, the branch computes the same model as main, bit for bit, on both prediction paths.**

## Against the paper's files

For reference, main on eagle7 was also compared with the paper's Olivia files. These cannot match bit for bit:

- Olivia's H200s run cuDNN convolutions in TF32 (PyTorch's default on Ampere and Hopper; the T4 has no TF32).
- The cube is split over a different number of ranks, so sums are added in a different order.
- cuFFT and cuDNN choose different algorithms on each GPU generation.

| Atmosphere | Atom | Main (eagle7) vs paper (Olivia), dex: median / p99 / max |
|---|---|---|
| en024048_hion_385 | H | 7.1 × 10⁻⁵ / 1.5 × 10⁻³ / 0.020 |
| en024048_hion_385 | Ca II | 1.6 × 10⁻⁴ / 1.9 × 10⁻³ / 0.015 |
| nw012023_1050 | H | 7.3 × 10⁻³ / 0.31 / 2.8 |
| nw012023_1050 | Ca II | 2.1 × 10⁻² / 0.37 / 3.6 |

- **en024048** agrees to rounding, as expected across hardware.
- **nw012023** differs well beyond rounding, for main exactly as for the branch, and by the same amount on both
  prediction paths. The paper's nw012023 files therefore do not correspond to today's code applied to today's solving
  set (dated 23 Nov, after the outputs of 21 Nov). This is unrelated to `bf16-inference`; it is noted for the paper's
  nw012023 numbers.

## Files

`data/ffnoml/analysis/model_identity_20261204/`:
- `run_fsdp.sh`, `fsdp_compare_<atmosphere>_<atom>.json`: FSDP path; run directories and logs in `fsdp/`.
- `run.sh`, `predict.py`, `compare.py`, `compare_nw012023_1050_<atom>.json`: batched path.
