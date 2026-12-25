# Review-Aware Product Recommender on Amazon Reviews 2023

A big-data pipeline built with **Apache Spark** (Spark SQL and MLlib). It recommends products using both what users *rate* and what they *write*:

- **Pre-processing:** cleans millions of reviews (validation, missing values, duplicates, spam, outliers, price imputation) into a Parquet data lake.
- **Sentiment model:** TF-IDF and logistic regression on review text, labelled from the stars.
- **Recommender:** ALS collaborative filtering on user-product ratings: explicit ALS for rating prediction, implicit ALS for top-10 lists.
- **Review-aware ranking:** ALS scores are blended with each product's text sentiment, so products with good stars but unhappy reviews move down.

Course project for **CSCI461 Introduction to Big Data**, Nile University, Fall 2026, by Kerolos Wageh, Peter Safwat, SalahEldin Mohamed and Abdelrhman Mohamed.

```mermaid
flowchart LR
  A[Amazon Reviews 2023<br/>JSONL.gz] --> B[(Bronze<br/>Parquet)]
  B -->|Spark SQL cleaning| C[(Silver)]
  C --> D[(Gold: labels,<br/>k-core ratings)]
  D --> E[MLlib: TF-IDF + LR]
  D --> F[MLlib: ALS]
  E --> G[Hybrid re-ranker]
  F --> G
  G --> H[Metrics, figures, tables]
```

## Get the code

```bash
git clone https://github.com/salahtarek404/review-aware-recommender.git
cd review-aware-recommender
```

## Results (Video Games, 4.6M reviews, free Colab with 2 cores)

| | Result |
|---|---|
| Clean reviews after pre-processing | 4,554,062 (57k duplicates, 152 spam accounts, 380 copy-pasted texts removed) |
| Sentiment model (TF-IDF + logistic regression) | accuracy 0.946, macro-F1 0.916, ROC-AUC 0.971 |
| Rating prediction (RMSE) | bias baseline 1.066, global mean 1.192, explicit ALS 1.192 |
| Top-10 ranking (NDCG@10) | implicit ALS 0.0232 vs. popularity 0.0190 (+22%) |
| Review-aware re-ranking | no further gain (stars and text sentiment correlate at 0.957) |
| Scaling | sentiment training 506 s → 963 s → 1,876 s for 1.2M → 2.3M → 4.6M reviews |

All numbers are in `results/metrics/`, the figures are in `results/figures/`, and the list of products whose stars and text disagree most is in `results/tables/mismatch_products.csv`.

## Setup

**Easiest: Google Colab.** Open `notebooks/CSCI461_pipeline_colab.ipynb` in Colab and choose **Runtime > Run all**. It downloads the data, installs Spark and runs every step (about 3 hours on the free tier).

**On your own machine:**


1. Download the two Video Games files into `data/raw/` (keep them gzipped):
   - https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz
   - https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz

   On Linux or macOS, `bash scripts/download_data.sh` does the same.
2. Run the pipeline in one of two ways.

   **With Docker** (easiest on Windows):

   ```bash
   docker build -t recsys .
   docker run --rm -v "$PWD:/workspace" -e SPARK_DRIVER_MEMORY=6g recsys
   ```

   **Without Docker** (needs Python 3.10+ and Java 17):

   ```bash
   pip install -r requirements.txt
   bash scripts/run_pipeline.sh
   ```

For a quick trial, set `SAMPLE_FRACTION=0.1` (10% of the reviews) and `QUICK=1` (no ALS grid search).

## Pipeline steps

| Step | Command | What it does |
|---|---|---|
| 1 | `python -m src.p01_ingest` | JSON to Parquet with an explicit schema; counts malformed lines |
| 2 | `python -m src.p02_preprocess` | Validation, missing values, text cleaning, duplicates, spam, outliers, price imputation, k-core filtering |
| 3 | `python -m src.p03_sentiment` | Naive Bayes vs. logistic regression on TF-IDF; scores every review |
| 4 | `python -m src.p04_recommender` | Explicit ALS (grid search, RMSE vs. baselines) and implicit ALS (top-10 ranking vs. popularity) |
| 5 | `python -m src.p05_hybrid` | Product sentiment, review-aware re-ranking, star/text mismatch list |
| 6 | `python -m src.p06_figures` | Figures for the paper |
| 7 | `python -m src.p07_scaling` | Runtime at 10/25/50/100% of the data |

All numbers are saved to `output/metrics/<category>/*.json`, figures to `output/figures/`, and tables to `output/tables/`.

| Setting | Default | Meaning |
|---|---|---|
| `CATEGORY` | `Video_Games` | Any Amazon Reviews 2023 category |
| `SAMPLE_FRACTION` | `1.0` | Fraction of reviews to use |
| `QUICK` | `0` | `1` = one ALS configuration instead of a grid |
| `ALS_RANKS`, `ALS_REGS` | `10,20` / `0.2,0.5,1.0` | Grid for explicit ALS |
| `IMPLICIT_ALPHAS` | `1,10,40` | Confidence weights tried for implicit ALS |
| `SPARK_DRIVER_MEMORY` | `6g` | Spark memory; lower it on small machines |
| `MAX_TRAIN_ROWS` | `1000000` | Cap on reviews used to train the sentiment model |

## Responsible use

- **Personal data:** reviewers appear only as anonymised IDs, and we never try to identify them.
- **Data license:** the dataset is for research use, so this repository contains code only.
- **Popularity bias:** collaborative filtering favours popular products. We report catalogue coverage so this is visible.

See `docs/DATASHEET.md` for more on the data.

## License

Code: MIT. Data: see the Amazon Reviews 2023 terms at https://amazon-reviews-2023.github.io.
