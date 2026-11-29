# Adaptive Causal-Informed and Domain-Constrained Fuzzy Time Series Forecasting with Online Meta-Fusion and Conformal Risk Calibration for Wildfire Management

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24341460.svg)](https://doi.org/10.5281/zenodo.24341460)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/Unit_Tests-24%2F24_Passing-brightgreen.svg)](tests/test_pipeline.py)

Official Python implementation and reproducible multi-biome benchmark for **"Adaptive Causal-Informed and Domain-Constrained Fuzzy Time Series Forecasting with Online Meta-Fusion and Conformal Risk Calibration for Wildfire Management"** (**ACID-FTS**).

![Graphical Abstract](assets/GraphicalAbstract.png)

---

## Overview

Wildfire activity across tropical deciduous and montane forest ecosystems is governed by non-stationary, zero-inflated (`>97.2%` zero-fire days) interactions among atmospheric aridity, fuel moisture desiccation, wind advection, and terrain complexity across multi-week lead times. **ACID-FTS** is a seven-phase forecasting, spatial disaggregation, and uncertainty quantification framework that integrates:

1. **Variational Mode Decomposition & Fuzzy Interval Residual Learning (`P2-ICPDA`)**
2. **Regime-Switching Causal Meta-Learners (`P3-Causal`)**
3. **Deep Causal Query-Attention Hybrids (`P4-DeepHybrid`)**
4. **Calibration-Split Dynamic Model Routing (`P5-Candidate`)**
5. **Reality-Coupled Multi-Window Causal Online Adaptive Meta-Fusion (`P6-Adaptive / MW-COAMF`)** with mass-conserving 4D spatial hazard disaggregation
6. **Bounded 1-Step Causal Adaptive Conformal Inference (`Phase 7 ACI`)** on $[0, \infty)$

---

## Key Empirical Highlights

| Benchmark Dimension | Empirical Verification Across Chamba, Bandhavgarh & Similipal |
| :--- | :--- |
| **Multi-Horizon Point Dominance** | `MW-COAMF` (`P6-Adaptive`) ranks **#1 across all 9/9 reserve–target blocks** (`FWI`, `Fire Count`, `Burnt Area`) and wins **45/45** calibration-routed tasks (`W` in `{1, 2, 7, 14, 30}` d). |
| **Error Compression vs. Baseline** | Cuts Chamba `FWI` MAE by **29.82%**, Bandhavgarh `FWI` MAE by **18.50%**, Bandhavgarh `Fire Count` MAE by **83.44%**, and Bandhavgarh `Burnt Area` MAE by **99.57%** (`0.0703` to `0.0003 km²`) with **0 orphan burnt-area spikes**. |
| **Asymmetric Tail-Risk Control** | Reduces scale-normalized LinEx under-prediction risk by **95.38%–99.11%** on `FWI`, **98.39%–99.70%** on Chamba/Bandhavgarh `Burnt Area`, and **48.42%–92.00%** on `Fire Count` vs. LSTM (`p < 0.05` Wilcoxon signed-rank). |
| **Co-Located 4D Spatial Skill** | Improves pixel-wise `FWI` MAE across **97.19%–100.00%** of active reserve cells, correlates across hazards at **`r = 0.9248–0.9891`**, captures **69.23%–87.64%** of holdout VIIRS fires in top-25% zones, and captures **67.21%–97.27%** of MODIS burn scars in Critical zones (`0` spatial orphans). |
| **Causal Conformal Calibration** | Attains **0.8990** (`90%` tier) and **0.9460** (`95%` tier) mean empirical `FWI` coverage (`PINAW <= 0.2550`), backed by **24 unit tests** and **45 `+500` future-perturbation invariance proofs** (`max |Δŷ| = 0.0`). |

---

## Seven-Phase Pipeline Architecture

| Phase | Module | Methodological Role |
| :--- | :--- | :--- |
| **Phase 1** | `models/phase1_baseline.py` | **Baseline Ensemble Prediction**: Evaluates statistical baselines (Naive, Seasonal Naive, Moving Average, ARIMA) alongside Ridge Regression, Optuna-tuned Random Forest, Multi-layer LSTM, and Temporal Fusion Transformer (TFT), combining the top four multivariate learners into an equal-weight ensemble. |
| **Phase 2** | `models/phase2_vmd_fuzzy.py` | **VMD–Fuzzy Residual Learning (ICPDA)**: Decomposes Phase 1 training residuals into band-limited Intrinsic Mode Functions via Variational Mode Decomposition (VMD), fuzzifies each mode across `M = 5` triangular quantile intervals, and trains mode-specific Fuzzy Random Forest regressors. |
| **Phase 3** | `models/phase3_causal_metalearners.py` | **Regime-Switching Causal Meta-Learners**: Screens lagged causal parents, defines binary extreme fire-weather treatments at the 90th training percentile of the Canadian Fire Weather Index (`FWI`), estimates logistic propensity scores, and trains unified S-Learner and propensity-weighted T-Learner surfaces. |
| **Phase 4** | `models/phase4_causal_attention.py` | **Deep Causal Attention Hybrid**: Encodes causal lookback sequences through an LSTM with Bahdanau additive query attention and refines the concatenated context vector and terminal state via an XGBoost regressor. |
| **Phase 5** | `models/phase5_dynamic_routing.py` | **Candidate Assembly & Dynamic Routing**: Benchmarks a joint multi-target Extra Trees candidate (`P5-Candidate`) against single-target phases and routes each `(Y, W)` task strictly on the initial 365-day calibration slice (`D_cal`). |
| **Phase 6** | `models/phase6_adaptive_stacking.py` | **Reality-Coupled Online Adaptive Meta-Fusion (`MW-COAMF`) & 4D Spatial Disaggregation**: Unifies CEMS–NFDRS state-transition innovation specialists (`ΔFWI`, `Δlog(1+FWI)`), 4D upwind advection, 1-step Huber-IRLS filtering, Second-Order Pareto Bernstein Online Aggregation (`BOA`), fuel-depletion refractory gating, cross-target zero-orphan laws (`FWI -> Fire Count -> Burnt Area`), and mass-conserving 4D spatial hazard disaggregation (`compute_coupled_spatial_fields`). |
| **Phase 7** | `models/phase7_conformal_calibration.py` | **1-Step Causal Bounded Conformal Calibration & Climate Outlooks**: Selects residual families (KDE, Skew-Normal, Gaussian) via Kolmogorov–Smirnov distance, updates finite-sample conformal quantiles online via 1-step Gibbs–Candès ACI projected onto `[0, ∞)` (`60%`, `80%`, `90%`, `95%`), generates multi-year recursive/analog projections, and runs paired Wilcoxon signed-rank tests. |

---

## Core Mathematical Formulations

### 1. Circular Topographic Aspect Decomposition

To eliminate discontinuity jumps at `0° / 360°`, terrain azimuth $\theta_i$ (degrees clockwise from north) maps onto continuous orthogonal components:

$$
\mathrm{Northness}_i = \cos\left(\frac{\theta_i \pi}{180}\right), \qquad \mathrm{Eastness}_i = \sin\left(\frac{\theta_i \pi}{180}\right)
$$

### 2. Scale-Normalized Asymmetric LinEx Loss

To penalize missed wildfire surges exponentially while penalizing false-alarm over-predictions linearly across heterogeneous physical units, normalized residuals are clipped to `[-10, 10]`:

$$
u_i = \mathrm{clip}\left(\frac{y_i - \tilde{y}_i}{\max(\sigma_Y, 1.0)}, \; -10, \; 10\right), \qquad \mathcal{L}_{\mathrm{asym}}(y_i, \tilde{y}_i; b) = \frac{2}{b^2}\left(\exp(b u_i) - b u_i - 1\right)
$$

### 3. Propensity-Weighted Causal Meta-Learners

Extreme fire weather above the 90th training percentile defines binary regime treatment $T_{t-1}$ weighted by logistic propensity $e(\mathbf{x}_{t-1})$:

$$
T_{t-1} = \mathbf{1}\left[\mathrm{FWI}_{t-1} > Q_{90}(\mathrm{FWI}_{\mathrm{train}})\right], \qquad \hat{y}_t^{\mathrm{T}} = \max\left(0, \; e(\mathbf{x}_{t-1})\hat{\mu}_1(\mathbf{X}_{t-1}^{\mathcal{P}}) + \left(1 - e(\mathbf{x}_{t-1})\right)\hat{\mu}_0(\mathbf{X}_{t-1}^{\mathcal{P}})\right)
$$

### 4. Reality-Coupled Multi-Window Causal Online Adaptive Meta-Fusion (`MW-COAMF`)

Across nested filtration windows $\{w \le W\}$ measurable strictly through $t - 1$, Phase 6 fuses innovation specialists, 1-step Huber-IRLS state filters, and walk-forward residual stackers via Second-Order Pareto `BOA` with dry-regime Zellner tilt, fuel-depletion refractory gating, and zero-orphan burnt-area coupling:

$$
w_{t,m} \propto w_{0,m} \exp\left(\eta_{t-1,m} R_{t-1,m} - \eta_{t-1,m}^2 V_{t-1,m}\right), \qquad \hat{y}_t^{\mathrm{P6,FWI}} = \Pi_{[0,\infty)}\left(\sum_{m=1}^{M_e} w_{t,m} \hat{y}_{t,m} + \frac{c_Z s_t^2}{2\sigma_Y}\mathbf{1}[y_{t-1} > 10]\right)
$$

$$
\hat{y}_t^{\mathrm{P6,BA}} = \mathbf{1}\left[y_{t-1}^{\mathrm{BA}} > 0 \; \vee \; \sum_{j=0}^{14} \hat{y}_{t-j}^{\mathrm{P6,FC}} \ge 1\right] \cdot \tilde{y}_t^{\mathrm{BA,base}}
$$

### 5. Spatially Co-Located 4D Hazard Disaggregation

Training-only fuel receptivity $R_{\mathrm{fuel}}(x, y)$ couples mass-conserving daily disaggregation ($\sum_{x,y}\hat{\lambda}_t^{\mathrm{FC}}(x,y) = \hat{y}_t^{\mathrm{P6,FC}}$) across co-located FWI sensitivity, Fire Count ignition probability, and four-tier Burnt Area susceptibility zones:

$$
\Psi_{\mathrm{FWI}}^{\mathrm{P6}}(x, y) = \mathcal{N}_{[0,1]}\!\left(0.30\,\mathcal{N}_{[0,1]}\!\left(Q_{95}(\widehat{\mathrm{FWI}}^{\mathrm{P6}})\right) + 0.70\,R_{\mathrm{fuel}}(x, y)\right)
$$

$$
P_{\mathrm{FC}}^{\mathrm{P6}}(x, y) = \mathcal{N}_{[0,1]}\!\left(0.55\,\mathcal{N}_{[0,1]}\!\left(\log\left(1 + \gamma_{\mathrm{sp}}\sum_t \hat{\lambda}_t^{\mathrm{FC}}(x, y)\right)\right) + 0.45\,\Psi_{\mathrm{FWI}}^{\mathrm{P6}}(x, y)\right)
$$

### 6. 1-Step Causal Bounded Adaptive Conformal Inference (`ACI`)

Using rolling 365-day absolute residual pools $\mathcal{S}_{t-1}$ and realized 1-step interval feedback $\mathrm{err}_{t-1}$, finite-sample quantiles project onto $[0, \infty)$:

$$
\alpha_t = \mathrm{clip}\left(\alpha_{t-1} + \gamma(\alpha - \mathrm{err}_{t-1}), \; 0.001, \; \alpha_{\max}\right), \qquad \mathcal{C}_t^{(\alpha)} = \left[\max\left(0, \; \hat{y}_t^{\mathrm{P6}} - \hat{q}_{1-\alpha_t}(\mathcal{S}_{t-1})\right), \; \hat{y}_t^{\mathrm{P6}} + \hat{q}_{1-\alpha_t}(\mathcal{S}_{t-1})\right]
$$

---

## Repository Structure

```text
acid-fts/
├── assets/
│   └── GraphicalAbstract.png              # Multi-panel overview of domain, MW-COAMF, and coupled skill
├── config.py                              # Study regions, chronological splits, 27 features, and hyperparameters
├── data_loader.py                         # Aspect encoding, zero-leakage standardization, sliding-window tensors
├── generate_sample_data.py                # Synthetic 27-feature HDF5 data cube generator for fallback testing
├── run_pipeline.py                        # Master CLI orchestrator for Phases 1-7
├── requirements.txt                       # Python package dependencies
├── CITATION.cff                           # Machine-readable citation metadata (ORCIDs & Zenodo DOI)
├── LICENSE                                # MIT License
├── data/                                  # Cleaned, unit-verified regional benchmark datasets (HDF5 + CSV)
│   ├── Bandhavgarh_DataCube.h5            # Bandhavgarh Tiger Reserve 27-feature HDF5 data cube
│   ├── Bandhavgarh_Cleaned_Daily.csv      # Bandhavgarh daily time-series table with partition labels
│   ├── Similipal_DataCube.h5              # Similipal Biosphere Reserve 27-feature HDF5 data cube
│   ├── Similipal_Cleaned_Daily.csv        # Similipal daily time-series table with partition labels
│   ├── Chamba_DataCube.h5                 # Chamba Himalayan Division 27-feature HDF5 data cube
│   ├── Chamba_Cleaned_Daily.csv           # Chamba daily time-series table with partition labels
│   ├── Data_Dictionary_and_Metadata.csv   # Variable definitions, physical units, and sensor provenance
│   └── Unit_Verification_Summary.csv      # Empirical range, mean, std, and zero-inflation statistics
├── models/
│   ├── __init__.py
│   ├── phase1_baseline.py                 # Phase 1: Statistical, ML, DL (LSTM/TFT) & 4-Model Ensemble
│   ├── phase2_vmd_fuzzy.py                # Phase 2: VMD ADMM decomposition + 5-set triangular Fuzzy RF (ICPDA)
│   ├── phase3_causal_metalearners.py      # Phase 3: FWI regime switching, propensity scores, S- & T-Learners
│   ├── phase4_causal_attention.py         # Phase 4: Bahdanau query attention LSTM + XGBoost hybrid
│   ├── phase5_dynamic_routing.py          # Phase 5: Joint multi-target candidate & dynamic routing
│   ├── phase6_adaptive_stacking.py        # Phase 6: Reality-coupled MW-COAMF & 4D spatial disaggregation
│   └── phase7_conformal_calibration.py    # Phase 7: KS diagnostics, 1-step causal ACI, climate analogs
├── tests/
│   └── test_pipeline.py                   # 24 unit tests verifying mathematical fidelity, spatial coupling & zero lookahead
└── utils/
    ├── __init__.py
    ├── metrics.py                         # RMSE, MAE, LinEx loss, PICP, PINAW, ACE, AWD, and POD/FAR/F1/CSI
    └── plotting.py                        # Grouped horizon bar charts & conformal fan chart utilities
```

---

## Installation & Usage

```bash
git clone https://github.com/murushyam/acid-fts.git
cd acid-fts
pip install -r requirements.txt
```

### Run the Full 7-Phase Pipeline & Verification Suite

```bash
# Run across all 5 forecast windows (1, 2, 7, 14, 30 days) for Bandhavgarh Tiger Reserve
python run_pipeline.py --region bandhavgarh --lags 1 2 7 14 30

# Run for Similipal Biosphere Reserve or Chamba Himalayan Forest Division
python run_pipeline.py --region similipal --lags 1 2 7 14 30
python run_pipeline.py --region chamba --lags 1 2 7 14 30

# Execute all 24 automated unit, spatial mass-conservation & zero-lookahead tests
python tests/test_pipeline.py
```

> **Benchmark Datasets**: Cleaned, unit-verified 27-feature daily benchmark datasets (`data/*_DataCube.h5` and `data/*_Cleaned_Daily.csv`) for Bandhavgarh, Similipal, and Chamba are bundled directly in [`data/`](data/) and permanently archived under CC-BY 4.0 on Zenodo at **[https://doi.org/10.5281/zenodo.24341460](https://doi.org/10.5281/zenodo.24341460)**.

---

## Authors & Correspondence

- **M. S. Shyam Sunder** *(First Author)* — Department of Earth and Atmospheric Sciences, National Institute of Technology Rourkela, Odisha, India | ORCID: [0000-0002-9964-6199](https://orcid.org/0000-0002-9964-6199) | `521er1012@nitrkl.ac.in`
- **Dr. Sibarama Panigrahi** *(Submitting Corresponding Author)* — Department of Computer Science and Engineering, National Institute of Technology Rourkela, Odisha, India | ORCID: [0000-0002-1409-3856](https://orcid.org/0000-0002-1409-3856) | `panigrahis@nitrkl.ac.in`
- **Dr. Bhishma Tyagi** *(Corresponding Author)* — Department of Earth and Atmospheric Sciences, National Institute of Technology Rourkela, Odisha, India | ORCID: [0000-0001-9210-383X](https://orcid.org/0000-0001-9210-383X) | `tyagib@nitrkl.ac.in`

---

## Citation

```bibtex
@article{sunder2026acidfts,
  title   = {Adaptive Causal-Informed and Domain-Constrained Fuzzy Time Series Forecasting with Online Meta-Fusion and Conformal Risk Calibration for Wildfire Management},
  author  = {Shyam Sunder, M. S. and Panigrahi, Sibarama and Tyagi, Bhishma},
  year    = {2026},
  url     = {https://github.com/murushyam/acid-fts}
}

@dataset{sunder2026zenodo,
  title     = {ACID-FTS Multi-Biome Daily Wildfire Benchmark Dataset (Bandhavgarh, Similipal, and Chamba)},
  author    = {Shyam Sunder, M. S. and Panigrahi, Sibarama and Tyagi, Bhishma},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24341460},
  url       = {https://doi.org/10.5281/zenodo.24341460}
}
```

---

## License

Code is released under the [MIT License](LICENSE); benchmark datasets in [`data/`](data/) are released under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
