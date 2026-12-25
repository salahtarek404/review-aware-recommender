"""Shared configuration, Spark session factory and small helpers.

Every pipeline step imports from here so that paths, the category being
processed and Spark settings are defined in exactly one place. All settings
can be overridden with environment variables (see .env.example).
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- configuration -----------------------------------------------------------
CATEGORY = os.environ.get("CATEGORY", "Video_Games")
# Where Spark reads/writes the data lake. Local folder by default;
# set to hdfs://namenode:9000/amazon to use HDFS (docker compose --profile hdfs).
DATA_ROOT = os.environ.get("DATA_ROOT", str(PROJECT_ROOT / "data")).rstrip("/")
# Raw downloads always live on the local disk of the machine running Spark.
RAW_DIR = Path(os.environ.get("RAW_DIR", PROJECT_ROOT / "data" / "raw"))
# Small driver-side outputs: metrics, figures, tables.
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_ROOT / "output"))
SEED = int(os.environ.get("SEED", "42"))


def lake(*parts: str) -> str:
    """Path inside the data lake for the current category, e.g. lake('silver', 'reviews')."""
    return "/".join([DATA_ROOT, CATEGORY, *parts])


def raw_uri(kind: str) -> str:
    """URI of a raw download. kind is 'reviews' or 'meta'."""
    name = f"{CATEGORY}.jsonl.gz" if kind == "reviews" else f"meta_{CATEGORY}.jsonl.gz"
    return "file://" + str((RAW_DIR / name).resolve())


def out(*parts: str) -> Path:
    """Local output path (created on demand)."""
    p = OUTPUT_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --- spark -------------------------------------------------------------------
def get_spark(app_name: str):
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.appName(f"amazon-recsys-{app_name}")
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "6g"))
        .config("spark.sql.shuffle.partitions", os.environ.get("SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.session.timeZone", "UTC")
    )
    packages = os.environ.get("SPARK_PACKAGES")
    if packages:
        builder = builder.config("spark.jars.packages", packages)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(os.environ.get("SPARK_LOG_LEVEL", "WARN"))
    # ALS needs a checkpoint dir to cut long lineages between iterations.
    spark.sparkContext.setCheckpointDir(lake("_checkpoints"))
    return spark


# --- metrics -----------------------------------------------------------------
def metrics_path(name: str) -> Path:
    return out("metrics", CATEGORY, f"{name}.json")


def save_metrics(name: str, values: dict) -> Path:
    """Merge `values` into output/metrics/<category>/<name>.json."""
    p = metrics_path(name)
    current = {}
    if p.exists():
        current = json.loads(p.read_text())
    current.update(values)
    p.write_text(json.dumps(current, indent=2, default=str))
    print(f"[metrics] {name}: {json.dumps(values, default=str)[:400]}")
    return p


def load_metrics(name: str) -> dict:
    p = metrics_path(name)
    return json.loads(p.read_text()) if p.exists() else {}


@contextmanager
def timer(store: dict, key: str):
    """Measure wall-clock seconds of a block into store[key]."""
    t0 = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - t0, 2)
    print(f"[timer] {key}: {store[key]}s")
