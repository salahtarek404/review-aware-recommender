"""Step 4 - Collaborative filtering with ALS (Spark MLlib) plus baselines.

Evaluation protocol
  * Interactions are split 80/20 at random (seeded). The 80% part is split
    again (85/15) to choose ALS hyper-parameters on a validation set, so the
    test set is only used once, for the final numbers.
  * Rating prediction: RMSE against (a) the global mean and (b) a damped
    user/item bias model  r = mu + b_u + b_i.
  * Top-10 ranking for a sample of test users: an item is "relevant" if the
    user rated it 4 or 5 in the test set. Items already rated in training are
    never recommended. Metrics: Precision@10, Recall@10, NDCG@10, MAP@10,
    and catalogue coverage. Baseline: most-popular items.

Run:  python -m src.p04_recommender            (QUICK=1 skips the grid search)
"""
import itertools
import os

from pyspark.ml.evaluation import RankingEvaluator, RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common import SEED, get_spark, lake, save_metrics, timer

K = 10
QUICK = os.environ.get("QUICK", "0") == "1"
EVAL_USERS = int(os.environ.get("EVAL_USERS", "20000"))
DAMPING = 10.0


def make_als(rank, reg, max_iter=15):
    return ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=rank, regParam=reg,
               maxIter=max_iter, nonnegative=True, coldStartStrategy="drop", implicitPrefs=False,
               seed=SEED, checkpointInterval=5)


def make_implicit(alpha, rank, reg=0.1, max_iter=10):
    """ALS on implicit feedback (Hu et al., 2008): a rating is treated as an interaction
    whose confidence grows with alpha * rating. Better suited to top-K ranking."""
    return ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=rank, regParam=reg,
               maxIter=max_iter, implicitPrefs=True, alpha=alpha, nonnegative=True,
               coldStartStrategy="drop", seed=SEED, checkpointInterval=5)


def rmse(pred, col="prediction"):
    return RegressionEvaluator(labelCol="rating", predictionCol=col, metricName="rmse").evaluate(pred)


def bias_model(train):
    mu = train.agg(F.avg("rating")).first()[0]
    bi = train.groupBy("item_idx").agg((F.sum(F.col("rating") - mu) / (F.count("*") + DAMPING)).alias("b_i"))
    bu = (train.join(bi, "item_idx").groupBy("user_idx")
          .agg((F.sum(F.col("rating") - mu - F.col("b_i")) / (F.count("*") + DAMPING)).alias("b_u")))
    return mu, bu, bi


def top_k_lists(cands, score_col, k=K):
    """cands(user_idx, item_idx, score) -> (user_idx, recs array<double>) ordered by score."""
    w = Window.partitionBy("user_idx").orderBy(F.desc(score_col), F.asc("item_idx"))
    ranked = cands.withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= k)
    return ranked.groupBy("user_idx").agg(
        F.expr("transform(sort_array(collect_list(struct(rk, item_idx))), x -> cast(x.item_idx as double))").alias("recs"))


def ranking_metrics(recs, truth, name):
    df = recs.join(truth, "user_idx")
    out = {}
    for metric in ["precisionAtK", "recallAtK", "ndcgAtK", "meanAveragePrecisionAtK"]:
        ev = RankingEvaluator(predictionCol="recs", labelCol="relevant", metricName=metric, k=K)
        out[metric] = ev.evaluate(df)
    out["users_evaluated"] = df.count()
    out["catalogue_coverage"] = recs.select(F.explode("recs")).distinct().count()
    print(f"[{name}] {out}")
    return out


def als_candidates(model, users, train, n):
    """Top-n ALS items per user with already-seen training items removed."""
    recs = model.recommendForUserSubset(users, n)
    c = recs.select("user_idx", F.explode("recommendations").alias("r")).select(
        "user_idx", F.col("r.item_idx").alias("item_idx"), F.col("r.rating").alias("als_score"))
    return c.join(train.select("user_idx", "item_idx"), ["user_idx", "item_idx"], "left_anti")


def main():
    spark = get_spark("recommender")
    m = {"k": K}
    inter = spark.read.parquet(lake("gold", "interactions")).select("user_idx", "item_idx", "rating", "timestamp")
    train, test = inter.randomSplit([0.8, 0.2], seed=SEED)
    train.write.mode("overwrite").parquet(lake("gold", "als_train"))
    test.write.mode("overwrite").parquet(lake("gold", "als_test"))
    train = spark.read.parquet(lake("gold", "als_train")).cache()
    test = spark.read.parquet(lake("gold", "als_test")).cache()
    m["train_rows"], m["test_rows"] = train.count(), test.count()
    m["n_items"] = inter.select("item_idx").distinct().count()

    # ---- hyper-parameter search on a validation split of train ----
    ranks = [int(x) for x in os.environ.get("ALS_RANKS", "10,20").split(",")]
    regs = [float(x) for x in os.environ.get("ALS_REGS", "0.2,0.5,1.0").split(",")]
    if QUICK:
        ranks, regs = [20], [0.1]
    fit_tr, val = train.randomSplit([0.85, 0.15], seed=SEED + 1)
    grid = []
    for rank, reg in itertools.product(ranks, regs):
        rec = {"rank": rank, "regParam": reg}
        with timer(rec, "fit_seconds"):
            model = make_als(rank, reg).fit(fit_tr)
        rec["val_rmse"] = rmse(model.transform(val))
        grid.append(rec)
        print("[grid]", rec)
    best = min(grid, key=lambda g: g["val_rmse"])
    m["als_grid"], m["als_best"] = grid, best

    with timer(m, "als_final_fit_seconds"):
        model = make_als(best["rank"], best["regParam"]).fit(train)
    model.write().overwrite().save(lake("models", "als"))

    # ---- rating prediction ----
    mu, bu, bi = bias_model(train)
    bias_pred = (test.join(bu, "user_idx", "left").join(bi, "item_idx", "left")
                 .withColumn("bias_pred", F.lit(mu) + F.coalesce("b_u", F.lit(0.0)) + F.coalesce("b_i", F.lit(0.0)))
                 .withColumn("bias_pred", F.least(F.greatest("bias_pred", F.lit(1.0)), F.lit(5.0)))
                 .withColumn("mean_pred", F.lit(mu)))
    als_pred = model.transform(test).withColumn("prediction", F.least(F.greatest("prediction", F.lit(1.0)), F.lit(5.0)))
    m["rmse"] = {
        "global_mean": rmse(bias_pred, "mean_pred"),
        "bias_baseline": rmse(bias_pred, "bias_pred"),
        "als": rmse(als_pred),
        "als_test_rows_scored": als_pred.count(),
    }
    print("[rmse]", m["rmse"])

    # ---- top-K ranking ----
    truth = (test.filter(F.col("rating") >= 4).groupBy("user_idx")
             .agg(F.collect_list(F.col("item_idx").cast("double")).alias("relevant")))
    eval_users = (truth.join(train.select("user_idx").distinct(), "user_idx")
                  .select("user_idx").orderBy(F.rand(SEED)).limit(EVAL_USERS))
    eval_users.write.mode("overwrite").parquet(lake("gold", "eval_users"))
    eval_users = spark.read.parquet(lake("gold", "eval_users")).cache()
    truth = truth.join(eval_users, "user_idx").cache()

    # explicit ALS used for ranking (kept for comparison)
    cands = als_candidates(model, eval_users, train, K + 50)
    m["ranking_als_explicit"] = ranking_metrics(top_k_lists(cands, "als_score"), truth, "als explicit")

    # implicit ALS for ranking: choose alpha on the validation split, then refit on train
    alphas = [float(x) for x in os.environ.get("IMPLICIT_ALPHAS", "1,10,40").split(",")]
    impl_rank = int(os.environ.get("IMPLICIT_RANK", "20"))
    val_truth = (val.filter(F.col("rating") >= 4).groupBy("user_idx")
                 .agg(F.collect_list(F.col("item_idx").cast("double")).alias("relevant")))
    val_users = (val_truth.join(fit_tr.select("user_idx").distinct(), "user_idx")
                 .select("user_idx").orderBy(F.rand(SEED)).limit(10000).cache())
    impl_grid = []
    for a in alphas:
        rec = {"alpha": a, "rank": impl_rank}
        with timer(rec, "fit_seconds"):
            mi = make_implicit(a, impl_rank).fit(fit_tr)
        recs = top_k_lists(als_candidates(mi, val_users, fit_tr, K + 50), "als_score")
        rec["val_ndcg"] = ranking_metrics(recs, val_truth, f"implicit alpha={a} (validation)")["ndcgAtK"]
        impl_grid.append(rec)
    best_impl = max(impl_grid, key=lambda g: g["val_ndcg"])
    m["implicit_grid"], m["implicit_best"] = impl_grid, best_impl
    with timer(m, "implicit_final_fit_seconds"):
        impl_model = make_implicit(best_impl["alpha"], impl_rank).fit(train)
    impl_model.write().overwrite().save(lake("models", "als_implicit"))
    with timer(m, "als_recommend_seconds"):
        als_recs = top_k_lists(als_candidates(impl_model, eval_users, train, K + 50), "als_score").cache()
    m["ranking_als"] = ranking_metrics(als_recs, truth, "als implicit")

    popular = (train.filter(F.col("rating") >= 4).groupBy("item_idx").count()
               .orderBy(F.desc("count")).limit(200))
    pop_cands = (eval_users.crossJoin(F.broadcast(popular)).withColumnRenamed("count", "pop")
                 .join(train.select("user_idx", "item_idx"), ["user_idx", "item_idx"], "left_anti"))
    m["ranking_popularity"] = ranking_metrics(top_k_lists(pop_cands, "pop"), truth, "popularity")

    save_metrics("recommender", m)
    spark.stop()


if __name__ == "__main__":
    main()
