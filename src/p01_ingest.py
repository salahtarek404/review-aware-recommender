"""Step 1 - Ingest raw JSON Lines into the bronze layer (Parquet).

Raw files are gzip-compressed JSON Lines downloaded by scripts/download_data.sh.
Gzip is not splittable, so Spark reads each file with a single task; we
repartition right after reading so every later step runs in parallel.

An explicit schema is used instead of schema inference: inference would scan
the whole multi-GB file twice and can guess different types per file.
Malformed lines are kept in `_corrupt_record` so they can be counted.

Run:  python -m src.p01_ingest
"""
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.common import get_spark, lake, raw_uri, save_metrics, timer

REVIEW_SCHEMA = T.StructType([
    T.StructField("rating", T.DoubleType()),
    T.StructField("title", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("asin", T.StringType()),
    T.StructField("parent_asin", T.StringType()),
    T.StructField("user_id", T.StringType()),
    T.StructField("timestamp", T.LongType()),          # epoch milliseconds
    T.StructField("helpful_vote", T.LongType()),
    T.StructField("verified_purchase", T.BooleanType()),
    T.StructField("_corrupt_record", T.StringType()),
])

META_SCHEMA = T.StructType([
    T.StructField("parent_asin", T.StringType()),
    T.StructField("main_category", T.StringType()),
    T.StructField("title", T.StringType()),
    T.StructField("average_rating", T.DoubleType()),
    T.StructField("rating_number", T.LongType()),
    T.StructField("features", T.ArrayType(T.StringType())),
    T.StructField("description", T.ArrayType(T.StringType())),
    T.StructField("price", T.StringType()),           # numbers, "None" or null -> cleaned later
    T.StructField("store", T.StringType()),
    T.StructField("categories", T.ArrayType(T.StringType())),
    T.StructField("_corrupt_record", T.StringType()),
])


def ingest(spark, kind, schema, partitions):
    df = (
        spark.read.schema(schema)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .json(raw_uri(kind))
        .withColumn("ingested_at", F.current_timestamp())
    )
    # Spark refuses queries that touch only _corrupt_record on raw JSON, so cache first.
    df = df.repartition(partitions).cache()
    total = df.count()
    corrupt = df.filter(F.col("_corrupt_record").isNotNull()).count()
    df.write.mode("overwrite").parquet(lake("bronze", kind))
    df.unpersist()
    return total, corrupt


def main():
    import os
    spark = get_spark("ingest")
    if os.environ.get("SKIP_EXISTING", "0") == "1":
        try:
            spark.read.parquet(lake("bronze", "reviews")).limit(1).count()
            spark.read.parquet(lake("bronze", "meta")).limit(1).count()
            print("bronze layer already exists, skipping ingest")
            return
        except Exception:
            pass
    m = {}
    with timer(m, "ingest_reviews_seconds"):
        m["bronze_review_rows"], m["corrupt_review_rows"] = ingest(spark, "reviews", REVIEW_SCHEMA, 64)
    with timer(m, "ingest_meta_seconds"):
        m["bronze_meta_rows"], m["corrupt_meta_rows"] = ingest(spark, "meta", META_SCHEMA, 16)
    save_metrics("ingest", m)
    spark.stop()


if __name__ == "__main__":
    main()
