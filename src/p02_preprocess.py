"""Step 2 - Clean, de-duplicate and enrich the data (bronze -> silver -> gold).

What happens here (each step is counted in output/metrics/<cat>/preprocess.json
so the paper's data-quality table can be filled from real numbers):

  1. Drop malformed JSON lines and rows missing required fields.
  2. Validate ranges (rating 1-5, timestamp between 1996 and 2023).
  3. Fill harmless missing values (empty title/text, helpful_vote = 0).
  4. Normalise text: lower-case, strip HTML tags/entities and URLs, keep
     apostrophes so negations such as "don't" survive.
  5. Remove duplicates (same user, product and time, or same user, product and text).
  6. Remove noise / likely spam: users posting an extreme number of reviews in
     one day and identical long texts posted by many different users.
  7. Handle outliers: cap helpful votes at the 99.9th percentile, truncate
     extremely long reviews.
  8. Clean product metadata: parse prices, impute missing prices with the
     median of the product's category, flag imputed values.
  9. Build gold tables: labelled sentiment data and a k-core filtered,
     integer-indexed user-item rating matrix for ALS.

Run:  python -m src.p02_preprocess          (SAMPLE_FRACTION=0.1 for a quick run)
"""
import os

from pyspark import StorageLevel
from pyspark.ml.feature import StringIndexer
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common import SEED, get_spark, lake, save_metrics, timer

SAMPLE_FRACTION = float(os.environ.get("SAMPLE_FRACTION", "1.0"))
K_CORE = int(os.environ.get("K_CORE", "5"))
BURST_THRESHOLD = int(os.environ.get("BURST_THRESHOLD", "30"))   # reviews by one user in one day
TEMPLATE_MIN_USERS = int(os.environ.get("TEMPLATE_MIN_USERS", "5"))
MAX_WORDS = int(os.environ.get("MAX_WORDS", "400"))


def clean_text_col(title, text):
    t = F.lower(F.concat_ws(" ", F.coalesce(title, F.lit("")), F.coalesce(text, F.lit(""))))
    t = F.regexp_replace(t, r"<[^>]+>", " ")                 # <br />, <a ...>
    t = F.regexp_replace(t, r"&[a-z#0-9]+;", " ")            # &amp; &#39;
    t = F.regexp_replace(t, r"(https?://|www\.)\S+", " ")    # URLs
    t = F.regexp_replace(t, r"[^a-z0-9' ]", " ")             # punctuation, emoji
    t = F.regexp_replace(t, r"\s+", " ")
    return F.trim(t)


def count_nulls(df, cols):
    row = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first()
    return {c: int(row[c] or 0) for c in cols}


def k_core(df, k, max_rounds=10):
    """Keep only users and items with at least k ratings (repeat until stable)."""
    prev = df.count()
    for i in range(max_rounds):
        users = df.groupBy("user_id").count().filter(F.col("count") >= k).select("user_id")
        items = df.groupBy("parent_asin").count().filter(F.col("count") >= k).select("parent_asin")
        df = df.join(users, "user_id").join(items, "parent_asin").localCheckpoint()
        cur = df.count()
        print(f"[k-core] round {i + 1}: {prev} -> {cur}")
        if cur == prev:
            break
        prev = cur
    return df


def main():
    spark = get_spark("preprocess")
    m = {"sample_fraction": SAMPLE_FRACTION, "k_core": K_CORE}

    with timer(m, "preprocess_seconds"):
        # ---------------- reviews ----------------
        r = spark.read.parquet(lake("bronze", "reviews"))
        m["rows_bronze"] = r.count()
        r = r.filter(F.col("_corrupt_record").isNull()).drop("_corrupt_record", "ingested_at")
        m["rows_after_corrupt"] = r.count()
        if SAMPLE_FRACTION < 1.0:
            r = r.sample(fraction=SAMPLE_FRACTION, seed=SEED)
            m["rows_after_sample"] = r.count()

        m["missing_values"] = count_nulls(
            r, ["rating", "title", "text", "user_id", "parent_asin", "timestamp", "helpful_vote", "verified_purchase"]
        )

        r = (
            r.filter(F.col("user_id").isNotNull() & F.col("parent_asin").isNotNull()
                     & F.col("timestamp").isNotNull() & F.col("rating").isNotNull())
            .withColumn("review_ts", F.timestamp_millis("timestamp"))
            .filter(F.col("rating").between(1, 5))
            .filter(F.col("review_ts").between("1996-01-01", "2023-12-31"))
        )
        m["rows_after_validity"] = r.count()

        r = (
            r.fillna({"title": "", "text": "", "helpful_vote": 0, "verified_purchase": False})
            .withColumn("clean_text", clean_text_col(F.col("title"), F.col("text")))
            .withColumn("n_words", F.when(F.col("clean_text") == "", 0)
                        .otherwise(F.size(F.split("clean_text", " "))))
            .withColumn("has_text", F.col("n_words") >= 3)
            .withColumn("review_date", F.to_date("review_ts"))
            .withColumn("year", F.year("review_ts"))
        )

        # keep the cleaned rows in memory/disk so the counts below do not re-read the raw data
        r = r.persist(StorageLevel.MEMORY_AND_DISK)

        # duplicates
        r = r.dropDuplicates(["user_id", "parent_asin", "timestamp"])
        m["rows_after_exact_dupes"] = r.count()
        r = r.dropDuplicates(["user_id", "parent_asin", "rating", "clean_text"])
        m["rows_after_text_dupes"] = r.count()

        # noise: burst users (many reviews by one account in one day)
        daily = r.groupBy("user_id", "review_date").count()
        burst_users = daily.filter(F.col("count") >= BURST_THRESHOLD).select("user_id").distinct()
        m["burst_users_removed"] = burst_users.count()
        r = r.join(F.broadcast(burst_users), "user_id", "left_anti")

        # noise: identical long texts posted by many different accounts
        templates = (
            r.filter(F.col("n_words") >= 8)
            .groupBy("clean_text").agg(F.countDistinct("user_id").alias("n_users"))
            .filter(F.col("n_users") >= TEMPLATE_MIN_USERS).select("clean_text")
        )
        m["template_texts_removed"] = templates.count()
        r = r.join(F.broadcast(templates), "clean_text", "left_anti").persist(StorageLevel.MEMORY_AND_DISK)
        m["rows_after_noise"] = r.count()

        # outliers
        hv_cap, words_cap = r.approxQuantile(["helpful_vote", "n_words"], [0.999], 0.001)
        hv_cap, words_cap = hv_cap[0], words_cap[0]
        m["helpful_vote_cap_p999"] = hv_cap
        m["n_words_p999"] = words_cap
        m["rows_long_reviews"] = r.filter(F.col("n_words") > words_cap).count()
        r = (
            r.withColumn("helpful_vote_capped", F.least(F.col("helpful_vote").cast("double"), F.lit(hv_cap)))
            .withColumn("log_helpful", F.log1p("helpful_vote_capped"))
            .withColumn("clean_text", F.array_join(F.slice(F.split("clean_text", " "), 1, MAX_WORDS), " "))
            .withColumn("review_id", F.substring(F.sha2(F.concat_ws("|", "user_id", "parent_asin", "timestamp"), 256), 1, 16))
        )

        # ---------------- products ----------------
        p = spark.read.parquet(lake("bronze", "meta"))
        p = p.filter(F.col("_corrupt_record").isNull() & F.col("parent_asin").isNotNull()).dropDuplicates(["parent_asin"])
        p = (
            p.withColumn("price_num", F.regexp_replace(F.coalesce("price", F.lit("")), r"[^0-9.]", "").cast("double"))
            .withColumn("price_num", F.when(F.col("price_num") > 0, F.col("price_num")))
            .withColumn("title", F.when(F.trim(F.coalesce("title", F.lit(""))) == "", "Unknown product").otherwise(F.col("title")))
            .withColumn("main_category", F.coalesce("main_category", F.lit("Unknown")))
        )
        m["products"] = p.count()
        m["products_missing_price"] = p.filter(F.col("price_num").isNull()).count()
        global_median = p.approxQuantile("price_num", [0.5], 0.01)
        global_median = global_median[0] if global_median else 0.0
        cat_median = p.groupBy("main_category").agg(F.percentile_approx("price_num", 0.5).alias("cat_median_price"))
        p = (
            p.join(F.broadcast(cat_median), "main_category", "left")
            .withColumn("price_imputed", F.col("price_num").isNull())
            .withColumn("price", F.coalesce("price_num", "cat_median_price", F.lit(global_median)))
            .select("parent_asin", "title", "main_category", "store", "price", "price_imputed",
                    "average_rating", "rating_number", "categories",
                    F.concat_ws(" ", "description").alias("description"))
        )
        p.write.mode("overwrite").parquet(lake("silver", "products"))

        r = r.join(p.select("parent_asin", F.col("title").alias("product_title"), "price", "main_category"),
                   "parent_asin", "left")
        r = r.withColumn("has_metadata", F.col("product_title").isNotNull())
        r.write.mode("overwrite").parquet(lake("silver", "reviews"))
        r = spark.read.parquet(lake("silver", "reviews"))
        m["rows_silver"] = r.count()
        m["rows_with_text"] = r.filter("has_text").count()
        m["rows_without_metadata"] = r.filter(~F.col("has_metadata")).count()
        m["rating_distribution"] = {str(int(x["rating"])): x["count"] for x in r.groupBy("rating").count().collect()}

        # ---------------- gold: sentiment training data ----------------
        s = (
            r.filter("has_text")
            .withColumn("label", F.when(F.col("rating") >= 4, 1.0).when(F.col("rating") <= 2, 0.0))
            .select("review_id", "user_id", "parent_asin", "rating", "clean_text", "label", "review_ts")
        )
        s.write.mode("overwrite").parquet(lake("gold", "sentiment"))
        s = spark.read.parquet(lake("gold", "sentiment"))
        m["sentiment_labelled_rows"] = s.filter(F.col("label").isNotNull()).count()
        m["sentiment_positive_share"] = s.filter(F.col("label").isNotNull()).agg(F.avg("label")).first()[0]
        m["sentiment_neutral_rows"] = s.filter(F.col("label").isNull()).count()

        # ---------------- gold: ALS interactions ----------------
        # one rating per (user, product): keep the most recent one
        inter = r.groupBy("user_id", "parent_asin").agg(
            F.max_by("rating", "timestamp").alias("rating"), F.max("timestamp").alias("timestamp"))
        m["interactions_before_kcore"] = inter.count()
        m["users_before_kcore"] = inter.select("user_id").distinct().count()
        m["items_before_kcore"] = inter.select("parent_asin").distinct().count()
        inter = k_core(inter, K_CORE)

        users = StringIndexer(inputCol="user_id", outputCol="user_idx").fit(inter)
        items = StringIndexer(inputCol="parent_asin", outputCol="item_idx").fit(inter)
        inter = (
            items.transform(users.transform(inter))
            .withColumn("user_idx", F.col("user_idx").cast("int"))
            .withColumn("item_idx", F.col("item_idx").cast("int"))
        )
        inter.write.mode("overwrite").parquet(lake("gold", "interactions"))
        inter = spark.read.parquet(lake("gold", "interactions"))
        inter.select("user_id", "user_idx").distinct().write.mode("overwrite").parquet(lake("gold", "user_map"))
        inter.select("parent_asin", "item_idx").distinct().write.mode("overwrite").parquet(lake("gold", "item_map"))

        n = inter.count()
        nu = inter.select("user_idx").distinct().count()
        ni = inter.select("item_idx").distinct().count()
        m.update({"interactions_after_kcore": n, "users_after_kcore": nu, "items_after_kcore": ni,
                  "matrix_density": n / (nu * ni) if nu and ni else None})

    save_metrics("preprocess", m)
    spark.stop()


if __name__ == "__main__":
    main()
