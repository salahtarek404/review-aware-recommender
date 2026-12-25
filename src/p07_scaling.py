"""Step 7 - Scalability experiment: runtime vs. data size.

Runs the three heaviest operations on 10%, 25%, 50% and 100% of the silver
reviews and records wall-clock time:
  * cleaning + de-duplication (Spark SQL, wide shuffle)
  * sentiment pipeline training (TF-IDF + logistic regression, 10 iterations)
  * ALS training (rank 20, 5 iterations)

Run it twice with different core counts to show parallel speed-up, e.g.
  SPARK_MASTER=local[1] python -m src.p07_scaling --tag 1core
  SPARK_MASTER=local[*] python -m src.p07_scaling --tag allcores

Run:  python -m src.p07_scaling
"""
import argparse
import os

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import IDF

from src.common import SEED, get_spark, lake, load_metrics, save_metrics, timer
from src.p02_preprocess import clean_text_col
from src.p03_sentiment import feature_stages
from src.p04_recommender import make_als

FRACTIONS = [float(x) for x in os.environ.get("FRACTIONS", "0.1,0.25,0.5,1.0").split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="default")
    args = ap.parse_args()
    spark = get_spark("scaling")
    reviews = spark.read.parquet(lake("bronze", "reviews"))
    labelled = spark.read.parquet(lake("gold", "sentiment")).filter("label IS NOT NULL")
    inter = spark.read.parquet(lake("gold", "interactions"))
    runs = []
    for frac in FRACTIONS:
        run = {"fraction": frac, "cores": spark.sparkContext.defaultParallelism}
        part = reviews.sample(fraction=frac, seed=SEED) if frac < 1 else reviews
        run["rows"] = part.count()
        with timer(run, "clean_seconds"):
            (part.withColumn("clean_text", clean_text_col(part["title"], part["text"]))
             .dropDuplicates(["user_id", "parent_asin", "timestamp"])
             .groupBy("rating").count().collect())
        lab = labelled.sample(fraction=frac, seed=SEED) if frac < 1 else labelled
        pipe = Pipeline(stages=feature_stages() + [IDF(inputCol="tf", outputCol="features"),
                                                   LogisticRegression(labelCol="label", maxIter=10, regParam=0.01)])
        with timer(run, "sentiment_fit_seconds"):
            pipe.fit(lab)
        it = inter.sample(fraction=frac, seed=SEED) if frac < 1 else inter
        with timer(run, "als_fit_seconds"):
            make_als(20, 0.1, max_iter=5).fit(it).itemFactors.count()
        runs.append(run)
        spark.catalog.clearCache()
        print("[scaling]", run)
    previous = load_metrics("scaling").get("by_tag", {})
    previous[args.tag] = runs
    save_metrics("scaling", {"runs": runs, "by_tag": previous})
    spark.stop()


if __name__ == "__main__":
    main()
