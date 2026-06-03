# AttentionCCA

This repository provides the source code for the manuscript:

**AttentionCCA: An Attention-Based Canonical Correlation Analysis Framework for Integrative Multi-Omics Cancer Stratification**

AttentionCCA is a supervised multi-omics integration framework that combines weighted multi-class sparse canonical correlation analysis (WMSCCA), feature-level attention, and cross-modal attention for cancer subtype classification and biomarker prioritization.
## Framework overview

![AttentionCCA framework](figures/AttentionCCA_framework.png)

AttentionCCA consists of five main modules: data preprocessing, weighted multi-class sparse CCA (WMSCCA), feature-level attention, cross-modal attention, and downstream analysis for subtype classification, biomarker prioritization, enrichment analysis, and external validation.

## Repository structure

- `AttentionCCA.py`: Main PyTorch implementation of the AttentionCCA model.
- `CCA+FA+CA+BIOMARKER.py`: Training, evaluation, feature attention, cross-modal attention, and biomarker ranking script.
- `momlin_main.m`: MATLAB implementation of the WMSCCA backbone.
- `calcCCC_2.m`: Canonical correlation coefficient calculation.
- `do_oversample_2.m`: Class-balancing oversampling function.
- `get_connectivity.m`: Graph Laplacian construction.
- `get_norm_connectivity.m`: Normalized graph Laplacian construction.
- `environment.yml`: Conda environment file.

## Requirements

The Python environment can be recreated using Anaconda:

```bash
conda env create -f environment.yml
conda activate AttentionCCA
