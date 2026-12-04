# Credit Risk & Fraud Analytics

**Behavioural scorecards and capacity-constrained fraud review** · Banking / Payments

[![ci](https://github.com/ayman-stat/powerbi-card-portfolio-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-card-portfolio-risk/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/card-portfolio-risk) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** Which card accounts need a credit-line review, and which transactions should a fixed-size fraud team check first?

| Dataset / evidence | Scale or validation | Headline result |
| :--- | :--- | :--- |
| 30,000 cardholders (default data) · 284,807 transactions (fraud data) | Hold-out PD test · forward-in-time fraud test | 0.790 fraud PR AUC for the challenger vs 0.742 for the champion |

**Recommendation:** The monotone PD challenger matches the report benchmark; the unweighted fraud challenger improves average precision without increasing recall at the 0.1% review budget.

> **Evidence type: public data.** UCI Default of Credit Card Clients (30,000 Taiwanese cardholders, 2005) and the ULB/Worldline Credit Card Fraud Detection set (284,807 European transactions, Sep 2013). The two are separate populations and are never joined. Results are historical analyses or offline simulations unless explicitly identified as randomized experimental estimates. No client or employer data is used, and no deployment is claimed.

[![Portfolio — report preview](docs/img/01-portfolio.png)](docs/img/01-portfolio.png)

**Explore:** [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Decision context

Prioritise credit-line reviews and fraud investigations under risk and capacity constraints.

**Evidence boundary:** Default and fraud datasets represent distinct populations and periods. Detection at a review threshold is not prevention; fairness ratios are diagnostics, not legal or comprehensive fairness certification.

**Release gate:** Before operational use, validate on recent issuer data, assess subgroup uncertainty, calibration, reason codes and regulatory requirements with risk owners.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## Key findings

- 1 in 5 cardholders defaulted the following month; those already late on a recent statement defaulted at 47%.
- Two months late is a high-risk state: 69% default the next month; only 1 in 4 past-due accounts cures each month.
- Behaviour score: hold-out AUC 0.78 (Gini 0.55, KS 0.42) vs 0.74 for logistic regression, with no demographic inputs.
- Reviewing lines below a score of 525 targets 31% of accounts and catches 63% of defaults (54% of expected loss).
- Fraud: reviewing the riskiest 0.1% of transactions identifies 76% of labelled fraudulent transactions at 83% precision, tested forward in time.

## Semantic model and business intelligence

- Roll-rate matrix, status mix and delinquency trend from 180,000 statements.
- What-if tables for score cutoff, loss given default, review share and review cost.
- A primer page on the four-party card model, interchange and what a network monitors.

## Machine learning

- PD: gradient boosting on six months of repayment status, utilisation and payment ratios; scores scaled to 600 points at 50:1 odds, 20 points to double.
- Fraud: gradient boosting trained on the first ~31 hours, tested on the next ~17 hours; ROC AUC 0.98, PR AUC 0.74 (fraud is 0.17% of transactions).

## Research workflow

Three notebooks rebuild both models from the raw data, reproduce the published numbers exactly, then challenge them. Full results, figures and the model card: [ds/README.md](ds/README.md).

- [01 · EDA](ds/notebooks/01_eda_credit_and_fraud.ipynb): undocumented status codes decoded, roll rates, information value, a proxy check on protected attributes, and a step change at midnight in the fraud data.
- [02 · PD scorecard](ds/notebooks/02_pd_scorecard.ipynb): a 6-characteristic WoE points scorecard (AUC 0.746) and a monotone LightGBM challenger (0.778, level with the 0.776 champion); the 525 cutoff, fairness by sex and age band, SHAP reason codes.
- [03 · Fraud model](ds/notebooks/03_fraud_model.ipynb): an unweighted LightGBM challenger (PR AUC 0.790 vs 0.742), a review share chosen on money (0.15%), calibration on rare events and a drift test.

## Research evidence

| PD model comparison | Fraud review budget |
| :---: | :---: |
| [![PD model comparison](ds/figures/02-model-panel.png)](ds/figures/02-model-panel.png) | [![Fraud review budget](ds/figures/03-alert-budget.png)](ds/figures/03-alert-budget.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Portfolio | <img src="docs/img/01-portfolio.png" width="420"> |
| 2. Delinquency | <img src="docs/img/02-delinquency.png" width="420"> |
| 3. Risk scorecard | <img src="docs/img/03-risk-scorecard.png" width="420"> |
| 4. Line strategy | <img src="docs/img/04-line-strategy.png" width="420"> |
| 5. Fraud detection | <img src="docs/img/05-fraud-detection.png" width="420"> |
| 6. Network economics | <img src="docs/img/06-network-economics.png" width="420"> |
| 7. About & method | <img src="docs/img/07-about-method.png" width="420"> |

## Design

- Identity: **Card risk**: graphite header with a segmented page control, cobalt and coral, KPIs in a left column so charts get the full height.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 Taiwanese cardholders, statements Apr - Sep 2005 (Yeh & Lien, 2009). Licence: CC BY 4.0.
- [Credit Card Fraud Detection (ULB Machine Learning Group & Worldline)](https://www.openml.org/d/1597): 284,807 European card transactions over two days in Sep 2013, 492 frauds; features are PCA components. Licence: DbCL v1.0.

The derived CSVs in `data/` are built by `etl/build_data.py` and keep the source licence above.

## Reproduce the report

1. Open `CardPortfolioRisk.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Refresh. The model reads `data/*.csv` straight from this GitHub repo (parameter `DataSource` = GitHub), so no setup or gateway is needed.
3. To rebuild everything from source:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv (and models, where relevant)
python build/model.py         # writes the TMDL semantic model
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- Not affiliated with, or endorsed by, any card network; the network-economics page is a primer built from public descriptions.
- In the UCI file, 'one month late' appears only on the latest statement; roll rates use any past-due status.

## Related case studies

- [Olist Marketplace Performance](https://github.com/ayman-stat/powerbi-olist-marketplace): E-commerce / marketplace
- [Retail Bank Campaign Strategy](https://github.com/ayman-stat/powerbi-bank-campaign-strategy): Banking / direct marketing
- [CVM Command Centre: retention, churn and offer experiments](https://github.com/ayman-stat/powerbi-cvm-experiments): CVM / retention / experimentation
- [Retail Network Performance](https://github.com/ayman-stat/powerbi-retail-network): Retail / store operations
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/powerbi-telecom-churn-value): Telecom / CVM

---
## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/card-portfolio-risk) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
