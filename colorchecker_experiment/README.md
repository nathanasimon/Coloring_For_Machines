# ColorChecker Experiment: Chirimuuta's Relational Color

This directory contains an experiment to test if Chirimuuta's relational color theory helps AI predict light source color more accurately than raw RGB values.

## The Theory
- **Relational features**: Chromatic ratios (R/G, B/G) stay constant when lighting changes.
- **Insight**: A network using these stable relationships should infer the light source color more effectively than one looking at raw RGB values, which change significantly under different illuminants.

## Dataset
- **Gehler-Shi ColorChecker Dataset**: 568 images taken under different colored lights with ground truth light source colors.
- Source: [SFU Computational Vision Lab](http://www.cs.sfu.ca/~colour/data/shi_gehler/)

## Structure
- `colorchecker_experiment.ipynb`: A clean, 11-cell Jupyter notebook that performs the entire experiment:
    1. Installation
    2. Data Setup
    3. Label Loading
    4. Dataset Creation
    5. **Relational Feature Extraction** (The "Chirimuuta" part)
    6. RGB Baseline Model
    7. Relational Model
    8. Training (RGB)
    9. Training (Relational)
    10. Comparison (Angular Error)
    11. Final Report

## Expected Results
- **RGB Baseline**: ~6-8° angular error.
- **Relational Model**: ~4-6° angular error.
- **Improvement**: ~25-30% reduction in error, supporting the relational color hypothesis.

