# Architecture and release boundaries

## Decision

Prioritise credit-line reviews and fraud investigations under risk and capacity constraints.

## Current repository architecture

```mermaid
flowchart TD
    A[Public source datasets] --> B[ETL: etl/build_data.py]
    B --> C[Derived data and report metrics]
    A --> D[Feature engineering: ds/features.py]
    D --> E[Research notebooks: ds/notebooks]
    E --> F[Evaluation artifacts and model card]
    C --> G[TMDL generator: build/model.py]
    G --> H[Power BI semantic model]
    C --> I[PBIR generator: build/report.py]
    I --> J[Power BI report]
    H --> J
    K[Tests and CI] -.-> D
    K -.-> E
```

The notebooks reproduce and challenge the ETL/report results; a notebook challenger does not automatically replace the report model. The diagram represents repository components, not a deployed service.

| Layer | Location | Responsibility |
|---|---|---|
| Ingestion and transformation | `etl/build_data.py` | Source-specific preparation and derived tables |
| Modelling | `ds/features.py`, `ds/notebooks/` | Features, validation, comparison and decision analysis |
| Evaluation | `ds/dskit/`, `ds/reports/metrics.json` | Reusable metrics and published research artifacts |
| Presentation | `build/`, PBIP/PBIR/TMDL | Generated report and semantic model |
| Assurance | `tests/`, `.github/workflows/ci.yml` | Synthetic-data regression checks |

## Reproduction and review

1. Review data sources, licence and prerequisites in [README](../README.md).
2. Install the CI environment with `python -m pip install -r requirements-ci.txt`; run `ruff check ds tests` and `pytest -q`.
3. Follow the data-science [reproduction instructions](../ds/README.md) with the permitted raw inputs. Record Python and dependency versions, source dataset version and checksums for any externally obtained files.
4. Rebuild the semantic model and report using the commands in the root README; inspect diffs and refresh in the supported Power BI Desktop version.
5. Review changes to figures and metrics with the [model card](../ds/model_card.md). Do not silently replace published benchmark results.

## Evidence and deployment gate

Default and fraud datasets represent distinct populations and periods. Detection at a review threshold is not prevention; fairness ratios are diagnostics, not legal or comprehensive fairness certification.

Before operational use, validate on recent issuer data, assess subgroup uncertainty, calibration, reason codes and regulatory requirements with risk owners.

Operational adoption is a separate decision: agree ownership, data contracts, validation windows, monitoring thresholds, alert handling, access controls and rollback with stakeholders. This repository does not assert that such a production service is deployed.

## Architecture decision record: keep research and reporting distinct

The report retains reproducible benchmark artifacts while research notebooks can compare challengers. This avoids changing a published dashboard whenever a new experiment is tried. The trade-off is that report metrics and research metrics must be explicitly labelled and reviewed together when promoting a model.
