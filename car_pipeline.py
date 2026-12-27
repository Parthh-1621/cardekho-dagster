"""
CarDekho used-car price pipeline (Dagster software-defined assets).

  cardekho_csv (file on disk, versioned by content hash)
      -> raw_listings -> clean_listings -> eda_plots
                                       -> model_input -> dt_regressor ------\
                                                      -> rf_regressor -------\
                                                      -> linear_regressor ----> leaderboard
                                                      -> knn_regressor ------/

code_version of every asset = hash of its block in config.json,
so editing one setting only invalidates that asset and what depends on it.
"""
import hashlib, json, os, re, time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dagster import (AssetExecutionContext, DataVersion, Definitions, FilesystemIOManager,
                     MetadataValue, asset, observable_source_asset)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

HOME = os.environ.get("CAR_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(HOME, "data", "car_details.csv")
CONFIG = json.load(open(os.path.join(HOME, "config.json")))
PLOTS = os.path.join(HOME, "plots")


def cfg_hash(block: str) -> str:
    return hashlib.sha1(json.dumps(CONFIG.get(block, {}), sort_keys=True).encode()).hexdigest()[:10]


NUMERIC = ["car_age", "km_driven", "mileage_kmpl", "engine_cc", "power_bhp", "seats"]
CATEGORICAL = ["brand", "fuel", "seller_type", "transmission", "owner"]


def _num(series: pd.Series) -> pd.Series:
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248, ' bhp' -> NaN"""
    return pd.to_numeric(series.astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")


# ---------------- source + ingestion ----------------
@observable_source_asset(group_name="ingestion", description="Car details CSV; data version = SHA1 of file")
def cardekho_csv():
    h = hashlib.sha1(open(CSV_PATH, "rb").read()).hexdigest()[:12]
    return DataVersion(h)


@asset(deps=[cardekho_csv], group_name="ingestion", code_version=cfg_hash("ingest"))
def raw_listings(context: AssetExecutionContext) -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    context.add_output_metadata({"rows": len(df), "columns": len(df.columns),
                                 "years": f"{df.year.min()}–{df.year.max()}"})
    return df


# ---------------- preparation ----------------
@asset(group_name="preparation", code_version=cfg_hash("clean"))
def clean_listings(context: AssetExecutionContext, raw_listings: pd.DataFrame) -> pd.DataFrame:
    df = raw_listings.drop_duplicates().copy()
    df["brand"] = df["name"].str.split().str[0]
    df["mileage_kmpl"] = _num(df["mileage"])
    df["engine_cc"] = _num(df["engine"])
    df["power_bhp"] = _num(df["max_power"])
    df["car_age"] = df["year"].max() + 1 - df["year"]
    df = df.drop(columns=["torque", "mileage", "engine", "max_power"])
    df = df.dropna(subset=["mileage_kmpl", "engine_cc", "power_bhp", "seats"])
    df = df[df["owner"] != "Test Drive Car"]                 # only a handful, not real used cars
    lo, hi = df["selling_price"].quantile([0.005, 0.995])     # trim extreme prices
    df = df[df["selling_price"].between(lo, hi)]
    df["log_price"] = np.log1p(df["selling_price"])
    context.add_output_metadata({"rows_kept": len(df), "rows_removed": len(raw_listings) - len(df),
                                 "brands": df["brand"].nunique()})
    return df


@asset(group_name="analysis", code_version=cfg_hash("eda"))
def eda_plots(context: AssetExecutionContext, raw_listings: pd.DataFrame, clean_listings: pd.DataFrame) -> list:
    os.makedirs(f"{PLOTS}/eda", exist_ok=True)
    sns.set_theme(style="ticks", palette="deep")
    df, saved = clean_listings, []
    lakh = df["selling_price"] / 1e5

    def keep(fig, name):
        path = f"{PLOTS}/eda/{name}"; fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig); saved.append(path)

    fig, ax = plt.subplots(figsize=(8, 4))
    raw_listings.isna().sum().sort_values().plot.barh(ax=ax, color="#c0504d")
    ax.set_title("Missing values per column (raw)"); keep(fig, "a_missing.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(lakh, bins=60, ax=axes[0], color="#4f81bd"); axes[0].set_title("Selling price (₹ lakh): right-skewed")
    sns.histplot(df["log_price"], bins=60, ax=axes[1], color="#9bbb59"); axes[1].set_title("log(price): closer to normal")
    keep(fig, "b_price_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(x=df["year"], y=lakh, ax=ax, showfliers=False, color="#8eb4e3")
    ax.set_ylabel("₹ lakh"); ax.set_title("Price by manufacturing year"); ax.tick_params(axis="x", rotation=90)
    keep(fig, "c_price_by_year.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for a, col in zip(axes, ["fuel", "transmission", "seller_type"]):
        sns.boxplot(x=df[col], y=lakh, ax=a, showfliers=False); a.set_title(f"Price by {col}"); a.set_ylabel("₹ lakh")
        a.tick_params(axis="x", rotation=20)
    keep(fig, "d_price_by_category.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    top = df["brand"].value_counts().head(15).index
    (df[df.brand.isin(top)].groupby("brand")["selling_price"].median() / 1e5).sort_values().plot.barh(ax=ax, color="#f79646")
    ax.set_xlabel("median price (₹ lakh)"); ax.set_title("Median price: 15 most-listed brands"); keep(fig, "e_brand_price.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[NUMERIC + ["log_price"]].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation of numeric features with log(price)"); keep(fig, "f_correlation.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df.sample(min(2500, len(df)), random_state=1), x="power_bhp", y="log_price",
                    hue="transmission", alpha=0.5, s=14, ax=ax)
    ax.set_title("Engine power vs log(price)"); keep(fig, "g_power_vs_price.png")

    context.add_output_metadata({"plots": len(saved)})
    return saved


@asset(group_name="preparation", code_version=cfg_hash("model_input"))
def model_input(context: AssetExecutionContext, clean_listings: pd.DataFrame) -> dict:
    """Exactly which rows go into training is decided here (config: brands)."""
    c = CONFIG["model_input"]
    df = clean_listings[clean_listings["brand"].isin(c["brands"])] if c.get("brands") else clean_listings
    X, y = df[NUMERIC + CATEGORICAL], df["log_price"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=c["test_size"], random_state=7)
    context.add_output_metadata({"train_rows": len(Xtr), "test_rows": len(Xte),
                                 "brands_in_training": MetadataValue.text(", ".join(sorted(df.brand.unique())))})
    return {"Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte}


# ---------------- models ----------------
def _prep(scale: bool):
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


def _train(context, label, regressor, scale, d):
    pipe = Pipeline([("prep", _prep(scale)), ("reg", regressor)])
    t = time.perf_counter(); pipe.fit(d["Xtr"], d["ytr"]); pred_log = pipe.predict(d["Xte"]); t = time.perf_counter() - t
    actual, pred = np.expm1(d["yte"]), np.expm1(pred_log)
    scores = {"r2_log": r2_score(d["yte"], pred_log),
              "mae_lakh": mean_absolute_error(actual, pred) / 1e5,
              "rmse_lakh": np.sqrt(mean_squared_error(actual, pred)) / 1e5,
              "train_seconds": t}
    context.add_output_metadata({k: round(float(v), 4) for k, v in scores.items()})
    return {"label": label, "pipe": pipe, "scores": scores, "pred": pred, "actual": actual.values}


@asset(group_name="training", code_version=cfg_hash("dt"))
def dt_regressor(context: AssetExecutionContext, model_input: dict) -> dict:
    return _train(context, "Decision Tree", DecisionTreeRegressor(random_state=7, **CONFIG["dt"]), False, model_input)


@asset(group_name="training", code_version=cfg_hash("rf"))
def rf_regressor(context: AssetExecutionContext, model_input: dict) -> dict:
    return _train(context, "Random Forest", RandomForestRegressor(random_state=7, n_jobs=-1, **CONFIG["rf"]), False, model_input)


@asset(group_name="training", code_version=cfg_hash("linear"))
def linear_regressor(context: AssetExecutionContext, model_input: dict) -> dict:
    return _train(context, "Linear (Ridge)", Ridge(**CONFIG["linear"]), True, model_input)


@asset(group_name="training", code_version=cfg_hash("knn"))
def knn_regressor(context: AssetExecutionContext, model_input: dict) -> dict:
    return _train(context, "KNN", KNeighborsRegressor(**CONFIG["knn"]), True, model_input)


# ---------------- evaluation ----------------
@asset(group_name="evaluation", code_version=cfg_hash("leaderboard"))
def leaderboard(context: AssetExecutionContext, dt_regressor: dict, rf_regressor: dict,
                linear_regressor: dict, knn_regressor: dict) -> pd.DataFrame:
    os.makedirs(f"{PLOTS}/models", exist_ok=True)
    runs = [dt_regressor, rf_regressor, linear_regressor, knn_regressor]
    board = pd.DataFrame([{"model": r["label"], **r["scores"]} for r in runs]).sort_values("r2_log", ascending=False)
    board.to_csv(f"{PLOTS}/models/leaderboard.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    board.plot.bar(x="model", y="r2_log", ax=axes[0], legend=False, color="#4f81bd", rot=0)
    axes[0].set_ylim(0, 1); axes[0].set_title("R² on log(price): higher is better")
    board.plot.bar(x="model", y="mae_lakh", ax=axes[1], legend=False, color="#c0504d", rot=0)
    axes[1].set_title("Mean absolute error (₹ lakh): lower is better")
    fig.tight_layout(); fig.savefig(f"{PLOTS}/models/leaderboard.png", dpi=110); plt.close(fig)

    best = max(runs, key=lambda r: r["scores"]["r2_log"])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(best["actual"] / 1e5, best["pred"] / 1e5, s=8, alpha=0.4)
    m = max(best["actual"].max(), best["pred"].max()) / 1e5
    ax.plot([0, m], [0, m], "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("actual (₹ lakh)"); ax.set_ylabel("predicted (₹ lakh)"); ax.set_title(f"Actual vs predicted: {best['label']}")
    fig.tight_layout(); fig.savefig(f"{PLOTS}/models/actual_vs_predicted.png", dpi=110); plt.close(fig)

    rf = rf_regressor["pipe"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["reg"].feature_importances_, index=names)
    imp.index = imp.index.str.replace("num__", "").str.replace("cat__", "")
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.nlargest(12).sort_values().plot.barh(ax=ax, color="#9bbb59"); ax.set_title("Random Forest: top 12 features")
    fig.tight_layout(); fig.savefig(f"{PLOTS}/models/rf_feature_importance.png", dpi=110); plt.close(fig)

    context.add_output_metadata({"best": best["label"], "board": MetadataValue.md(board.round(3).to_markdown(index=False))})
    return board


EVERYTHING = [cardekho_csv, raw_listings, clean_listings, eda_plots, model_input,
              dt_regressor, rf_regressor, linear_regressor, knn_regressor, leaderboard]
IO = {"io_manager": FilesystemIOManager(base_dir=os.path.join(HOME, "asset_store"))}
defs = Definitions(assets=EVERYTHING, resources=IO)
