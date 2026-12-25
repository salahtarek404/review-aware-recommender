"""Step 6 - Figures for the paper (PNG, 300 dpi).

Two parts:
  1. If Spark and the data are available, small summaries of the data
     (rating counts, reviews per year, review lengths, a sample of products'
     stars vs. text sentiment) are saved to metrics/data_summary.json.
  2. Every figure is drawn from the metrics JSON files only, so figures can be
     re-drawn anywhere without Spark or the data.

File names match the \\plot calls in paper/main.tex - copy output/figures/*.png
into paper/figures/ before compiling the paper.

Run:  python -m src.p06_figures
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common import load_metrics, out, save_metrics  # noqa: E402

plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN = "#2b6cb0", "#dd6b20", "#2f855a"


def save(fig, name):
    fig.tight_layout()
    p = out("figures", name)
    fig.savefig(p, dpi=300)
    plt.close(fig)
    print("saved", p)


def safe(fn):
    def wrapper(*a, **k):
        try:
            fn(*a, **k)
        except Exception as e:
            print(f"skipped {fn.__name__}: {e}")
    return wrapper


@safe
def compute_data_summary():
    from pyspark.sql import functions as F
    from src.common import get_spark, lake
    spark = get_spark("figures")
    r = spark.read.parquet(lake("silver", "reviews"))
    rating = {str(int(x["rating"])): x["count"] for x in r.groupBy("rating").count().collect()}
    years = {str(x["year"]): x["count"] for x in r.groupBy("year").count().collect()}
    lengths = {str(x["b"]): x["count"] for x in
               r.filter("has_text").select(((F.least(F.col("n_words"), F.lit(400)) / 10).cast("int") * 10).alias("b"))
               .groupBy("b").count().collect()}
    prod = (spark.read.parquet(lake("gold", "product_sentiment")).filter(F.col("n_text_reviews") >= 20)
            .orderBy(F.rand(42)).limit(3000).select("avg_stars", "raw_sentiment").collect())
    save_metrics("data_summary", {
        "rating_counts": rating, "reviews_per_year": years, "length_bins": lengths,
        "product_sample": [[round(p["avg_stars"], 3), round(p["raw_sentiment"], 3)] for p in prod]})
    spark.stop()


@safe
def data_figures():
    d = load_metrics("data_summary")
    rc = sorted((int(k), v) for k, v in d["rating_counts"].items())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.bar([k for k, _ in rc], [v / 1e6 for _, v in rc], color=BLUE)
    ax.set_xlabel("Star rating"); ax.set_ylabel("Reviews (millions)")
    save(fig, "fig_rating_dist.png")

    yr = sorted((int(k), v) for k, v in d["reviews_per_year"].items())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot([k for k, _ in yr], [v / 1e3 for _, v in yr], color=BLUE, marker="o", ms=3)
    ax.set_xlabel("Year"); ax.set_ylabel("Reviews (thousands)")
    save(fig, "fig_reviews_per_year.png")

    lb = sorted((int(k), v) for k, v in d["length_bins"].items())
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.bar([k for k, _ in lb], [v for _, v in lb], width=9, color=BLUE)
    ax.set_yscale("log"); ax.set_xlabel("Words per review (capped at 400)"); ax.set_ylabel("Reviews (log)")
    save(fig, "fig_review_length.png")


@safe
def stars_vs_text_figure():
    pts = np.array(load_metrics("data_summary")["product_sample"])
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    hb = ax.hexbin(pts[:, 0], pts[:, 1], gridsize=30, cmap="Blues", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="Products (log)")
    ax.set_xlabel("Average star rating"); ax.set_ylabel("Mean text sentiment P(positive)")
    save(fig, "fig_stars_vs_text.png")


@safe
def sentiment_figures():
    m = load_metrics("sentiment")["logistic_regression"]["confusion"]
    cm = np.array([[m.get("0_0", 0), m.get("0_1", 0)], [m.get("1_0", 0), m.get("1_1", 0)]], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j]):,})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks([0, 1], ["Negative", "Positive"]); ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    save(fig, "fig_confusion.png")


@safe
def als_grid_figure():
    grid = load_metrics("recommender")["als_grid"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for reg in sorted({g["regParam"] for g in grid}):
        pts = sorted([(g["rank"], g["val_rmse"]) for g in grid if g["regParam"] == reg])
        ax.plot(*zip(*pts), marker="o", ms=3, label=f"λ = {reg}")
    ax.set_xlabel("ALS rank (latent factors)"); ax.set_ylabel("Validation RMSE"); ax.legend(frameon=False)
    save(fig, "fig_als_grid.png")


@safe
def ranking_figure():
    hyb = load_metrics("hybrid")
    rows = [("Popularity", hyb["ranking_report_half"]["popularity"]), ("ALS", hyb["ranking_report_half"]["als_only"]),
            (f"Hybrid (α={hyb['best_alpha']})", hyb["ranking_report_half"]["hybrid_best_alpha"])]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for i, (key, name, c) in enumerate([("precisionAtK", "P@10", BLUE), ("recallAtK", "R@10", ORANGE), ("ndcgAtK", "NDCG@10", GREEN)]):
        ax.bar(x + (i - 1) * 0.26, [r[1][key] for r in rows], width=0.26, label=name, color=c)
    ax.set_xticks(x, [r[0] for r in rows]); ax.set_ylabel("Score")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save(fig, "fig_ranking.png")


@safe
def alpha_figure():
    sweep = load_metrics("hybrid")["alpha_sweep"]
    a = [s["alpha"] for s in sweep]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(a, [s["tune"]["ndcgAtK"] for s in sweep], marker="o", ms=3, color=BLUE, label="Tuning half")
    ax.plot(a, [s["report"]["ndcgAtK"] for s in sweep], marker="s", ms=3, color=ORANGE, label="Reporting half")
    ax.set_xlabel("α (weight of ALS score)"); ax.set_ylabel("NDCG@10"); ax.invert_xaxis(); ax.legend(frameon=False)
    save(fig, "fig_alpha.png")


@safe
def scaling_figure():
    runs = load_metrics("scaling")["runs"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    rows = [r["rows"] / 1e6 for r in runs]
    for key, name, c in [("clean_seconds", "Cleaning + dedup", BLUE), ("sentiment_fit_seconds", "Sentiment training", ORANGE), ("als_fit_seconds", "ALS training", GREEN)]:
        ax.plot(rows, [r[key] for r in runs], marker="o", ms=3, label=name, color=c)
    ax.set_xlabel("Reviews processed (millions)"); ax.set_ylabel("Runtime (s)"); ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_scaling.png")


def main():
    try:
        import pyspark  # noqa: F401
        compute_data_summary()
    except ImportError:
        print("Spark not installed: drawing figures from saved metrics only")
    data_figures(); stars_vs_text_figure(); sentiment_figures(); als_grid_figure()
    ranking_figure(); alpha_figure(); scaling_figure()


if __name__ == "__main__":
    main()
