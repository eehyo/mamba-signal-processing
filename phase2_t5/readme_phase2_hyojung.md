# Hyojung Lee · Causal convolution ablation

This guide reproduces the kernel-width comparison, first-block response probe,
and Random scan follow-up in the final report. Run commands from the repository
root in the Python environment described in the [team README](../README.md).
The archived CPU evaluation used Python 3.12.15 and PyTorch 2.14.1.
Use a CUDA-enabled PyTorch installation for the optional training commands.

| Analysis | Data | Saved inputs or results |
|---|---|---|
| Raster–Snake row boundaries, shared with Yerim | All 60,000 official training images | [Row-boundary statistics](results/train-local/row_boundary.csv) |
| Width 4 vs. 1, per-seed gaps, Shirt errors and convolution response | Official test, 10,000 images | [Frozen evaluation](results/mamba-final-test/combined_test.json) |
| Random scan orders 42, 43 and 44 at both widths | Fixed validation set, 12,000 images | [18 validation runs](results/random-permutation-validation/runs.csv) |

## 1. Row-boundary analysis

Run Yerim's [scan reproduction commands](report/yerim/README.md) through
`t5_local_analysis.py` to regenerate `row_boundary.csv`. The analysis compares
13 row crossings with 182 within-row steps per image. Its brightness
measurements use anti-aliased 14×14 images scaled to [0, 1].

## 2. Reproduce the test results from frozen checkpoints

Download the official IDX gzip files as shown in the [team README](../README.md).
Keep the two checkpoint directories and their manifests in the original paths.
The following CPU command checks the dataset and checkpoint hashes and writes
classification metrics, confusion matrices and the convolution probe for all
30 saved checkpoints to a new file.

```bash
mkdir -p phase2_t5/outputs/repro-hyojung
python phase2_t5/results/mamba-final-test/evaluate_part04.py \
  --data-root phase2_t5/data/FashionMNIST/raw \
  --output phase2_t5/outputs/repro-hyojung/combined_test.json \
  --workers 2
```

For each scan and width, report mean and sample standard deviation over model
seeds 0, 1 and 2. Compute width-4 minus width-1 macro-F1 and Snake minus Random
within seed before averaging and rounding. For the Shirt example, use class 6
and the Shirt-to-Pullover cell `confusion_matrix[6][2]`, with true labels as
rows. For the RMS figure, use the width-four entries in `relative_rms_change_pct`.
The evaluator keeps the first block's filter fixed and replaces the three
preceding projected tokens with copies of the current projected token. It
measures pre-activation output change at the 193 positions with full context.
See the [Part 04 evaluation protocol](results/mamba-final-test/PROTOCOL.md).

Regenerate the boundary, RMS, test-performance, seed-gap and Shirt-F1 figures
from the saved results with Matplotlib.

```bash
python presentation/part04_figures/render.py \
  --data-root phase2_t5/data/FashionMNIST/raw \
  --results phase2_t5/results/mamba-final-test/combined_test.json \
  --output-dir phase2_t5/outputs/repro-hyojung/figures
```

## 3. Optional retraining and extra Random orders

The original models use the common 48,000/12,000 stratified split (split seed
42), train-only standardization, 20 epochs, AdamW with learning rate 0.001,
and batch size 64. For the five primary scans, set `FASHION_DATA_ROOT` to the
absolute IDX directory and run `bash phase2_t5/run_t5.sh 4` or
`bash phase2_t5/run_t5.sh 1`. These commands require CUDA and write to the
script's standard training output directories. The frozen test command in
section 2 reads the published checkpoints.

The following commands train the 12 additional Random runs. Each command
trains three **model seeds** on one fixed **pixel permutation seed** and one
kernel width. Choose a fresh output directory if rerunning.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for permutation in 43 44; do
  for width in 4 1; do
    python mamba_starter/train.py --dataset fashion --model mamba --device cuda \
      --data_root phase2_t5/data/FashionMNIST/raw --image_mode pixel \
      --image_size 14 --image_filter t5_bilinear --scan random \
      --split_seed 42 --permutation_seed "$permutation" --d_conv "$width" \
      --epochs 20 --seeds 0 1 2 \
      --out "phase2_t5/outputs/repro-hyojung/perm_${permutation}_width_${width}" || exit 1
  done
done
```

Use `seed_*/validation.json` from each run and the saved seed-42 Random scores
from the [width-four](results/mamba-validation/combined_validation.json) and
[width-one](results/mamba-validation-dconv1/combined_validation.json) validation
results. Pair the two widths by permutation and model seed. The observed mean
validation drops were 4.39, 4.30 and 5.16 percentage points for permutation
seeds 42, 43 and 44. All nine paired comparisons showed a drop. Permutations
43 and 44 were evaluated on validation data.

Recompute the three mean drops directly from the archived validation scores.

```bash
python - <<'PY'
import csv
from statistics import mean

with open("phase2_t5/results/random-permutation-validation/runs.csv", newline="") as f:
    scores = {
        (int(row["permutation_seed"]), int(row["model_seed"]), int(row["d_conv"])):
            float(row["validation_macro_f1"])
        for row in csv.DictReader(f)
    }
for order in (42, 43, 44):
    drops = [100 * (scores[order, seed, 4] - scores[order, seed, 1]) for seed in range(3)]
    print(f"Permutation {order}: {mean(drops):.2f} pp ({sum(d > 0 for d in drops)}/3 seeds)")
PY
```

## Reproduction check

- Re-evaluated all 30 checkpoints on CPU with 12 workers. The new
  `combined_test.json` was byte-for-byte identical to the archived result.
- Regenerated the row-boundary CSV and the five figures above. The CSV
  matched the archived file, and all five figures matched pixel for pixel.
- Recomputed the validation drops from the archived scores and checked all
  12 additional runs against their 20-epoch training histories. A one-epoch
  CUDA smoke run with 1,000 training images, permutation seed 43, and width
  one produced a checkpoint and metrics for the full validation set.
