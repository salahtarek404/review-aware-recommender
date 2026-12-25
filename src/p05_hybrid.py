"""Step 5 - Review-aware hybrid re-ranking and the star/text mismatch analysis.

Idea: star ratings on Amazon are skewed towards 5 stars, while the review
text often carries complaints the stars hide. We compute a product-level
text sentiment (smoothed mean of the classifier's P(positive)) and re-rank
ALS candidates with

    score(u, i) = alpha * als_norm(u, i) + (1 - alpha) * sentiment(i)

where als_norm is the implicit-ALS score min-max scaled to [0, 1] within each
user's candidate list.
alpha is chosen on one half of the evaluation users and reported on the
other half, so the reported numbers are not tuned on the test users.

Also produces:
  * products whose stars look great but whose text is negative (mismatch list)

Run:  python -m src.p05_hybrid
"""
from pyspark.ml.recommendation import ALSModel
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common import SEED, get_spark, lake, out, save_metrics, timer
from src.p04_recommender import als_candidates, ranking_metrics, top_k_lists

ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
SMOOTHING = 10.0           # pseudo-reviews pulling small products towards the global mean
CANDIDATES = 100


def main():
    spark = get_spark("hybrid")
    m = {"alphas": ALPHAS, "smoothing": SMOOTHING, "candidates": CANDIDATES}
    model = ALSModel.load(lake("models", "als_implicit"))
    train = spark.read.parquet(lake("gold", "als_train")).cache()
    test = spark.read.parquet(lake("gold", "als_test"))
    eval_users = spark.read.parquet(lake("gold", "eval_users"))
    item_map = spark.read.parquet(lake("gold", "item_map"))
    sent = spark.read.parquet(lake("gold", "review_sentiment"))

    # ---- product-level text sentiment (Bayesian smoothing) ----
    g = sent.agg(F.avg("p_pos")).first()[0]
    prod = (sent.groupBy("parent_asin").agg(
                F.count("*").alias("n_text_reviews"), F.avg("p_pos").alias("raw_sentiment"),
                F.avg("rating").alias("avg_stars"))
            .withColumn("sentiment", (F.col("raw_sentiment") * F.col("n_text_reviews") + F.lit(g * SMOOTHING))
                        / (F.col("n_text_reviews") + F.lit(SMOOTHING))))
    prod.write.mode("overwrite").parquet(lake("gold", "product_sentiment"))
    prod = spark.read.parquet(lake("gold", "product_sentiment")).cache()
    m["global_mean_p_pos"] = g
    m["corr_stars_vs_text_sentiment"] = prod.filter(F.col("n_text_reviews") >= 20).stat.corr("avg_stars", "raw_sentiment")

    # products that look good by stars but read badly
    mismatch = (prod.filter((F.col("n_text_reviews") >= 50) & (F.col("avg_stars") >= 4.0))
                .withColumn("gap", F.col("avg_stars") / 5 - F.col("raw_sentiment"))
                .orderBy(F.desc("gap")).limit(25)
                .join(spark.read.parquet(lake("silver", "products")).select("parent_asin", "title"), "parent_asin", "left")
                .orderBy(F.desc("gap")))
    mismatch.toPandas().to_csv(out("tables", "mismatch_products.csv"), index=False)
    m["mismatch_products_ge4stars_sentiment_lt_0_6"] = prod.filter(
        (F.col("n_text_reviews") >= 50) & (F.col("avg_stars") >= 4.0) & (F.col("raw_sentiment") < 0.6)).count()

    item_sent = item_map.join(prod.select("parent_asin", "sentiment"), "parent_asin", "left").fillna({"sentiment": g})

    # ---- candidates for evaluation users ----
    with timer(m, "candidate_seconds"):
        cands = (als_candidates(model, eval_users, train, CANDIDATES)
                 .join(F.broadcast(item_sent.select("item_idx", "sentiment")), "item_idx", "left")
                 .fillna({"sentiment": g})
                 .withColumn("u_min", F.min("als_score").over(Window.partitionBy("user_idx")))
                 .withColumn("u_max", F.max("als_score").over(Window.partitionBy("user_idx")))
                 .withColumn("als_norm", F.when(F.col("u_max") > F.col("u_min"),
                                                (F.col("als_score") - F.col("u_min")) / (F.col("u_max") - F.col("u_min")))
                             .otherwise(F.lit(1.0)))
                 .cache())
        cands.count()

    truth = (test.filter(F.col("rating") >= 4).groupBy("user_idx")
             .agg(F.collect_list(F.col("item_idx").cast("double")).alias("relevant")))
    half_a = eval_users.filter(F.abs(F.hash("user_idx", F.lit(SEED))) % 2 == 0)
    half_b = eval_users.join(half_a, "user_idx", "left_anti")

    sweep = []
    for a in ALPHAS:
        scored = cands.withColumn("hybrid", F.lit(a) * F.col("als_norm") + F.lit(1 - a) * F.col("sentiment"))
        recs = top_k_lists(scored, "hybrid")
        ra = ranking_metrics(recs.join(half_a, "user_idx"), truth, f"alpha={a} tune-half")
        rb = ranking_metrics(recs.join(half_b, "user_idx"), truth, f"alpha={a} report-half")
        sweep.append({"alpha": a, "tune": ra, "report": rb})
    best = max(sweep, key=lambda s: s["tune"]["ndcgAtK"])
    m["alpha_sweep"], m["best_alpha"] = sweep, best["alpha"]
    # popularity baseline on the same reporting half, for a fair comparison
    popular = (train.filter(F.col("rating") >= 4).groupBy("item_idx").count()
               .orderBy(F.desc("count")).limit(200).withColumnRenamed("count", "pop"))
    pop_cands = (half_b.crossJoin(F.broadcast(popular))
                 .join(train.select("user_idx", "item_idx"), ["user_idx", "item_idx"], "left_anti"))
    m["ranking_report_half"] = {
        "popularity": ranking_metrics(top_k_lists(pop_cands, "pop"), truth, "popularity report-half"),
        "als_only": sweep[0]["report"], "hybrid_best_alpha": best["report"]}

    save_metrics("hybrid", m)
    spark.stop()


if __name__ == "__main__":
    main()
