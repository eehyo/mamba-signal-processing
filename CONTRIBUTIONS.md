# Team 3 contribution statement

## Yerim Kim · Scan Implementation and Spectral Analysis

Implemented scan orders and anti-aliased Fashion-MNIST preprocessing. Measured spatial discontinuities, pixel-sequence PSD, and path periodicity, and visualized the results. [Reproduction guide](phase2_t5/report/yerim/README.md)

## Jeehyo Jeon · Model Training and Evaluation

Implemented and trained the 1D CNN baseline and trained additional Mamba models for Column and inward Spiral. Compared scan and direction effects across three model seeds using accuracy, macro-F1, and confusion matrices. Analyzed Mamba’s internal step sizes on validation images. [Reproduction guide](phase2_t5/readme_phase2_jeehyo.md)

## Hyojung Lee · Controlled Experiments and Interpretation

Analyzed Raster–Snake row-boundary discontinuities with Yerim. Trained width-one Mamba models and evaluated both kernel widths on the official test set. Measured first-layer convolution responses, analyzed changes in classification errors, and repeated the width comparison with two additional Random scan orders on validation data. Interpreted the kernel-width results across scans and the limits of relating scan distance to the internal step size. [Reproduction guide](phase2_t5/readme_phase2_hyojung.md)
