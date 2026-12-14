# UA-TCN-PC: Uncertainty-Aware Probabilistic Tensor Completion and Temporal Convolution for Longitudinal Diabetic Retinopathy Care-Gap Triage

Official PyTorch and LightGBM implementation for **UA-TCN-PC**, an inductive precision-weighted Canonically Polyadic (CP) tensor completion and positive-floor uncertainty-gated dilated temporal convolutional network for post-discharge diabetic retinopathy (DR) ophthalmology care-gap triage under high-sparsity longitudinal electronic health records (EHRs).

---

## Key Methodological Components

1. **Sequence-Length-Symmetrized Pre-Cutoff Cohort ($T_{\text{in}} \ge 2$):**
   Eliminates pre-cutoff sequence-length confounding on the Diabetes 130-US Hospitals (1999–2008) longitudinal cohort ($N = 6,251$ patients, $16,580$ pre-cutoff encounters, $60$ incident inpatient-coded DR cases, $48$ strictly pre-cutoff clinical predictors with `readmitted` excluded).
2. **Precision-Weighted Inductive Ridge CP Completion & Empirical-Bayes Ultra-Sparse Variance Floor:**
   Combines rank-ordered ridge normal equations with empirical-Bayes channel residual variance estimation and an ultra-sparse prior variance floor ($\Delta_{\text{sparse},m}$) so $>95\%$-missing features retain conservative posterior predictive variance ($\Sigma_{\text{imp}}$) rather than collapsing toward zero.
3. **Padding-Masked Positive-Floor Variance Gate & Multi-Branch Dilated TCN:**
   Attenuates high-uncertainty imputed cells via a bounded positive-floor gate ($f_{\text{gate}} = 0.20$) while masking padded visits ($t > T_i$) across CP outputs, gated channels, residual tensor skip paths, and temporal softmax attention logits ($-10^9$).
4. **Stochastic Logit-Noise Focal Optimization & Non-Test OOF Calibration:**
   Trains $M_{\text{ens}} = 5$ neural initializations per fold with stochastic logit-noise-regularized focal loss ($\gamma = 0.5$, $\omega_1 = 2.5$, cosine annealing + SWA) followed by pooled non-test out-of-fold affine logit temperature calibration.

---

## Repository Structure

```text
ua-tcn-pc/
├── LICENSE                  # MIT License
├── README.md                # Documentation and reproduction guide
├── requirements.txt         # Python package dependencies
├── run_all.py               # Unified CLI entrypoint (--stage {all,cohort,benchmarks,audits,figures})
└── src/
    ├── __init__.py
    ├── e1_pipeline.py       # Symmetrized cohort builder, 48-feature encoder, PrecisionWeightedCPMember, UATCN_PC_V2
    ├── e2_benchmarks.py     # Inner 3-fold nested CV, 5-fold benchmark models, ablations, OOF scaling, Holm-Bonferroni tests
    ├── e3_audits.py         # TRIPOD+AI baseline table, Integrated Gradients / LightGBM attribution, fairness, DCA, shift audits
    ├── evaluate_5fold.py    # Equal-width ECE, Sensitivity@90%Spec, OOF thresholding, Sun-Xu DeLong, exact McNemar tests
    ├── generate_figures.py  # Reproduces publication Figures 1-5 (300 DPI PDF/PNG, Okabe-Ito palette)
    ├── models.py            # Class-weighted FocalLoss and stochastic logit-noise-regularized focal objective
    ├── saits_module.py      # Fold-isolated PyTorch SAITS (Diagonally-Masked Self-Attention) baseline imputer
    └── track_a_pipeline.py  # Standard deterministic L2-regularized CP completion baseline (Wang et al., 2024)
```

---

## Setup & Data Preparation

### 1. Install Dependencies

Python $\ge 3.10$ with PyTorch (CUDA recommended):

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the Public UCI Diabetes 130-US Dataset

Download [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (Strack et al., *BioMed Research International*, 2014) from the UCI Machine Learning Repository and place `diabetic_data.csv` at:

```text
data/raw/uci_diabetes/diabetic_data.csv
```

*(Alternatively, point `UA_TCN_RAW_CSV=/path/to/diabetic_data.csv` to an existing local copy.)*

```bash
mkdir -p data/raw/uci_diabetes
curl -L "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip" -o /tmp/uci_diabetes.zip
unzip -j /tmp/uci_diabetes.zip "diabetic_data.csv" -d data/raw/uci_diabetes/
```

---

## Reproducing All Experiments & Figures

Run the complete end-to-end 4-stage pipeline:

```bash
python run_all.py --stage all
```

Or run individual stages sequentially:

```bash
# Stage 1: Build symmetrized 5-fold patient splits (N=6,251, Tin>=2) & controlled masking audit
python run_all.py --stage cohort

# Stage 2: Inner 3-fold nested CV, 5-fold benchmarks (UA-TCN-PC, SAITS+TCN, Strong Det-CP+TCN,
#          LightGBM, MB-TCN-TC variants), full ablation suite, and Holm-Bonferroni DeLong / McNemar tests
python run_all.py --stage benchmarks

# Stage 3: TRIPOD+AI baseline table, Integrated Gradients & LightGBM attribution, variance-gate audit,
#          demographic/payer subgroup fairness, epistemic uncertainty benchmark, DCA, and shift audits
python run_all.py --stage audits

# Stage 4: Generate 300-DPI PDF/PNG Figures 1-5 in outputs/figures/
python run_all.py --stage figures
```

All generated fold tensors, checkpoints, JSON result manifests, and figures are written under `outputs/` (`outputs/data_folds/`, `outputs/checkpoints/`, `outputs/results/`, `outputs/figures/`).

---

## License

Released under the [MIT License](LICENSE).
