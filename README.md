# Motor Insurance Claim Frequency Modeling

## Objective
Model and rank motor insurance claim frequency risk using exposure-aware statistical and machine learning models.

## Data
French motor third-party liability insurance portfolio with policy-level exposure, vehicle, driver, and geographic features.

## Methodology
- Exposure-weighted one-way EDA across driver age, vehicle power, vehicle age, region, and density
- Feature engineering using actuarially meaningful risk bands
- Baseline Poisson GLM with exposure offset
- Advanced models: Negative Binomial, Tweedie GLMs, LightGBM, XGBoost (Poisson objectives)

## Evaluation
Models evaluated using insurance-relevant ranking metrics:
- AUC / Gini
- Top 1% claim capture
- Lift vs random selection

## Key Insight
Across linear and tree-based models, ranking performance converged (AUC ≈ 0.55), indicating that available features explain average risk but provide limited signal for tail-risk separation.

## Tools
Python, pandas, NumPy, statsmodels, scikit-learn, LightGBM, XGBoost

