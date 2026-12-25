"""Step 3 - Sentiment classifier on review text (Spark ML pipeline).

Labels come from star ratings (weak supervision): 4-5 stars = positive,
1-2 stars = negative, 3 stars = neutral (not used for training, but scored).

Pipeline: RegexTokenizer -> StopWordsRemover (negations kept) -> bigrams ->
HashingTF (2^18 features) -> IDF -> classifier.
Two classifiers are compared against a majority-class baseline:
  * Multinomial Naive Bayes on term counts (fast, classic baseline)
  * Logistic Regression on TF-IDF with class weights (handles imbalance)

The best model scores every review that has text; the scores feed the
review-aware recommender (step 5), the streaming job and the web demo.

Run:  python -m src.p03_sentiment            (TUNE=1 for a small grid search)
"""
import os

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import IDF, HashingTF, NGram, RegexTokenizer, SQLTransformer, StopWordsRemover
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import functions as F

from src.common import SEED, get_spark, lake, save_metrics, timer

MAX_TRAIN_ROWS = int(os.environ.get("MAX_TRAIN_ROWS", "1000000"))
NUM_FEATURES = 1 << 18
TUNE = os.environ.get("TUNE", "0") == "1"
NEGATIONS = {"no", "nor", "not", "never", "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't",
             "weren't", "won't", "wouldn't", "shouldn't", "couldn't", "can't", "cannot", "haven't",
             "hasn't", "hadn't", "mustn't", "needn't", "but", "against", "very", "too", "few", "more", "most"}


def feature_stages():
    stop = [w for w in StopWordsRemover.loadDefaultStopWords("english") if w not in NEGATIONS]
    return [
        RegexTokenizer(inputCol="clean_text", outputCol="tokens", pattern=r"\s+", minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="words", stopWords=stop),
        NGram(n=2, inputCol="words", outputCol="bigrams"),
        SQLTransformer(statement="SELECT *, concat(words, bigrams) AS terms FROM __THIS__"),
        HashingTF(inputCol="terms", outputCol="tf", numFeatures=NUM_FEATURES),
    ]


def evaluate(pred, name):
    mc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    res = {
        "accuracy": mc.evaluate(pred, {mc.metricName: "accuracy"}),
        "f1_weighted": mc.evaluate(pred, {mc.metricName: "f1"}),
        "f1_negative": mc.evaluate(pred, {mc.metricName: "fMeasureByLabel", mc.metricLabel: 0.0}),
        "f1_positive": mc.evaluate(pred, {mc.metricName: "fMeasureByLabel", mc.metricLabel: 1.0}),
        "precision_negative": mc.evaluate(pred, {mc.metricName: "precisionByLabel", mc.metricLabel: 0.0}),
        "recall_negative": mc.evaluate(pred, {mc.metricName: "recallByLabel", mc.metricLabel: 0.0}),
    }
    res["f1_macro"] = (res["f1_negative"] + res["f1_positive"]) / 2
    if "rawPrediction" in pred.columns:
        res["auc_roc"] = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
    res["confusion"] = {f"{int(r['label'])}_{int(r['prediction'])}": r["count"]
                        for r in pred.groupBy("label", "prediction").count().collect()}
    print(f"[{name}] {res}")
    return res


def top_terms(model, sample, k=15):
    """Map logistic-regression weights back to readable words via HashingTF.indexOf."""
    tf_stage = model.stages[4]
    lr = model.stages[-1]
    coef = lr.coefficients.toArray()
    terms = (
        model.stages[0].transform(sample)
    )
    for stage in model.stages[1:4]:
        terms = stage.transform(terms)
    vocab = (terms.select(F.explode("terms").alias("t")).groupBy("t").count()
             .orderBy(F.desc("count")).limit(20000).collect())
    scored = [(row["t"], float(coef[tf_stage.indexOf(row["t"])])) for row in vocab]
    scored.sort(key=lambda x: x[1])
    return {"most_negative": scored[:k], "most_positive": scored[::-1][:k]}


def main():
    spark = get_spark("sentiment")
    m = {"num_features": NUM_FEATURES}
    data = spark.read.parquet(lake("gold", "sentiment"))
    labelled = data.filter(F.col("label").isNotNull())
    n = labelled.count()
    if n > MAX_TRAIN_ROWS:
        labelled = labelled.sample(fraction=MAX_TRAIN_ROWS / n, seed=SEED)
    train, test = labelled.randomSplit([0.8, 0.2], seed=SEED)
    train, test = train.cache(), test.cache()
    m["train_rows"], m["test_rows"] = train.count(), test.count()

    pos = train.agg(F.avg("label")).first()[0]
    m["train_positive_share"] = pos
    train = train.withColumn("weight", F.when(F.col("label") == 1.0, 0.5 / pos).otherwise(0.5 / (1 - pos)))

    # majority-class baseline (always "positive")
    test_pos = test.agg(F.avg("label")).first()[0]
    f1_pos = 2 * test_pos / (1 + test_pos)
    m["baseline_majority"] = {"accuracy": test_pos, "f1_positive": f1_pos, "f1_negative": 0.0, "f1_macro": f1_pos / 2}

    # Naive Bayes
    nb_pipe = Pipeline(stages=feature_stages() + [
        NaiveBayes(featuresCol="tf", labelCol="label", weightCol="weight", modelType="multinomial", smoothing=1.0)])
    with timer(m, "train_nb_seconds"):
        nb_model = nb_pipe.fit(train)
    m["naive_bayes"] = evaluate(nb_model.transform(test), "naive_bayes")

    # Logistic Regression on TF-IDF
    lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight",
                            maxIter=50, regParam=0.01, elasticNetParam=0.0)
    lr_pipe = Pipeline(stages=feature_stages() + [IDF(inputCol="tf", outputCol="features", minDocFreq=5), lr])
    with timer(m, "train_lr_seconds"):
        if TUNE:
            grid = ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1]).addGrid(lr.elasticNetParam, [0.0, 0.5]).build()
            tvs = TrainValidationSplit(estimator=lr_pipe, estimatorParamMaps=grid, trainRatio=0.85, seed=SEED,
                                       evaluator=BinaryClassificationEvaluator(labelCol="label"), parallelism=2)
            tvs_model = tvs.fit(train)
            lr_model = tvs_model.bestModel
            m["lr_grid"] = [{"params": {p.name: v for p, v in pm.items()}, "val_auc": s}
                            for pm, s in zip(grid, tvs_model.validationMetrics)]
        else:
            lr_model = lr_pipe.fit(train)
    best_lr = lr_model.stages[-1]
    m["lr_params"] = {"regParam": best_lr.getRegParam(), "elasticNetParam": best_lr.getElasticNetParam()}
    m["logistic_regression"] = evaluate(lr_model.transform(test), "logistic_regression")
    try:
        m["top_terms"] = top_terms(lr_model, test.limit(100000))
    except Exception as e:  # nice to have only
        print("top_terms skipped:", e)

    lr_model.write().overwrite().save(lake("models", "sentiment_lr"))

    # score every review with text (including 3-star ones)
    with timer(m, "score_all_seconds"):
        scored = (
            lr_model.transform(data)
            .withColumn("p_pos", vector_to_array("probability")[1])
            .select("review_id", "user_id", "parent_asin", "rating", "p_pos")
        )
        scored.write.mode("overwrite").parquet(lake("gold", "review_sentiment"))
    save_metrics("sentiment", m)
    spark.stop()


if __name__ == "__main__":
    main()
