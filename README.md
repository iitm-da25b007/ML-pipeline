# Credit Risk ML Pipeline

A NumPy and pandas pipeline for analyzing credit risk through anomaly detection, feature engineering, clustering, default classification, and interest-rate regression.

## Pipeline stages

1. **Anomaly detection** — identifies invalid records and numerical outliers.
2. **Feature preparation** — transforms and scales numerical features, encodes categorical features, and creates credit-risk interactions.
3. **Borrower clustering** — groups records using a NumPy k-means implementation.
4. **Default classification** — estimates default probability with regularized logistic regression trained using mini-batch Adam.
5. **Interest-rate regression** — predicts interest rates for non-defaulted loans with ridge regression.

The pipeline reuses the preprocessing parameters learned during fitting when transforming new records.

## Project structure

- `src/ml_pipeline.py` — preprocessing, feature engineering, models, and pipeline stages.
- `src/metrics.py` — F1, macro F1, RMSE, and silhouette-score functions.
- `tests/test_public_ml_pipeline.py` — integration tests and stage-level evaluation.
- `data/` — input tables, anomaly masks, and the data dictionary.

## Run

From the repository root:

```bash
python -m unittest discover -s tests -v
```

The integration test writes its metrics and filtering summary to `results/pipeline_report.json`.

## Example

```python
import pandas as pd
from src.ml_pipeline import CreditPipeline

loans = pd.read_csv("data/train_dataset.csv")
pipeline = CreditPipeline(random_state=42)
results = pipeline.run_full_pipeline(loans, contamination=0.05, n_clusters=4)

print(results["pred_defaults"][:5])
print(results["pred_int_rates"][:5])
```

The input table should include the loan, borrower, categorical, and target fields used by the pipeline, including `is_default` and `int_rate`.