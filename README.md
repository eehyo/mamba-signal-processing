# Team 3 · A Signal Processing Analysis of Mamba on Fashion-MNIST

## Per-member contribution statement

| Team member and role | Experiments and analysis | Saved results |
|---|---|---|
| **Yerim Kim**<br>Scan Implementation and Spectral Analysis | Implemented scan orders and anti-aliased Fashion-MNIST preprocessing. Measured spatial discontinuities, pixel-sequence PSD, and path periodicity, and visualized the results. | [Scan and PSD](phase2_t5/results/train-raster/) · [Row boundaries](phase2_t5/results/train-local/row_boundary.csv) |
| **Jeehyo Jeon**<br>Model Training and Evaluation | Implemented and trained the 1D CNN baseline and trained additional Mamba models for Column and inward Spiral. Compared scan and direction effects across three model seeds using accuracy, macro-F1, and confusion matrices. Analyzed Mamba’s internal step sizes on validation images. | [Official test scores](phase2_t5/results/model-test/performance.csv) · [Step-size analysis](phase2_t5/results/delta-analysis/) |
| **Hyojung Lee**<br>Controlled Experiments and Interpretation | Analyzed Raster–Snake row-boundary discontinuities with Yerim. Trained width-one Mamba models and evaluated both kernel widths on the official test set. Measured first-layer convolution responses, analyzed changes in classification errors, and repeated the width comparison with two additional Random scan orders on validation data. Interpreted the kernel-width results across scans and the limits of relating scan distance to the internal step size. | [Ablation and RMS probe](phase2_t5/results/mamba-final-test/combined_test.json) · [Random validation runs](phase2_t5/results/random-permutation-validation/runs.csv) |

## Reproduce the main results

Run the commands from the repository root. Use a Python environment with
NumPy, SciPy, scikit-learn, Matplotlib and PyTorch. The evaluation commands
use saved checkpoints and run on CPU. Mamba retraining uses CUDA.
[Environment setup](mamba_starter/README.md)

Download the four official Fashion-MNIST IDX files into the shared data directory.

```bash
mkdir -p phase2_t5/data/FashionMNIST/raw
for name in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fsSL "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/${name}.gz" \
    -o "phase2_t5/data/FashionMNIST/raw/${name}.gz" || exit 1
done
```

**Scan geometry, PSD and row boundaries · Yerim**

```bash
python mamba_starter/analyze_t5.py --data phase2_t5/data/FashionMNIST/raw --split train --direction raster \
  --output phase2_t5/outputs/repro-scan/raster
python mamba_starter/analyze_t5.py --data phase2_t5/data/FashionMNIST/raw --split train --direction column \
  --output phase2_t5/outputs/repro-scan/column
python mamba_starter/t5_local_analysis.py \
  --data phase2_t5/data/FashionMNIST/raw \
  --output phase2_t5/outputs/repro-scan/local \
  --figures phase2_t5/outputs/repro-scan/figures
```

These scripts use all 60,000 official training images. [Full scan procedure](phase2_t5/report/yerim/README.md)

**Model classification and Spiral direction · Jeehyo**

```bash
mkdir -p phase2_t5/outputs
cp -rn phase2_t5/checkpoints-extra/t5-* phase2_t5/outputs/
bash phase2_t5/run_t5_test.sh 2
python mamba_starter/t5_test_summary.py --out phase2_t5/outputs/repro-model-test
```

This reproduces the main Mamba and CNN test tables on the 10,000 official test
images. [Model training, step-size analysis and figures](phase2_t5/readme_phase2_jeehyo.md)

**Kernel-width ablation and first-convolution probe · Hyojung**

```bash
mkdir -p phase2_t5/outputs/repro-hyojung
python phase2_t5/results/mamba-final-test/evaluate_part04.py \
  --data-root phase2_t5/data/FashionMNIST/raw \
  --output phase2_t5/outputs/repro-hyojung/combined_test.json \
  --workers 2
```

The evaluator uses 30 frozen checkpoints and writes classification metrics,
confusion matrices and relative RMS response. The follow-up with two new
Random pixel orders uses the 12,000-image validation set.
[Kernel-width retraining and Random follow-up](phase2_t5/readme_phase2_hyojung.md)
