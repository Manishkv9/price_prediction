#!/usr/bin/env python3
"""
E-commerce Product Price Prediction (Mercari Price Suggestion data)
-------------------------------------------------------------------
Runs the full case-study pipeline:
  load -> EDA -> cleaning -> split -> feature engineering -> 4 models -> evaluation -> figures

Usage:
    python mercari_price_prediction.py --data train.tsv --n 200000 --out results

Outputs (inside --out):
    figures/*.png      every figure used in the report
    tokens.json        every number / sentence the report needs (used by fill_report.py)
    metrics.csv        test-set metrics for every model
"""
import argparse
import json
import os
import platform
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="path to Mercari train.tsv")
ap.add_argument("--n", type=int, default=200_000, help="rows to sample (0 = use all)")
ap.add_argument("--out", default="results")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

SEED = args.seed
FIG = os.path.join(args.out, "figures")
os.makedirs(FIG, exist_ok=True)
T = {}  # tokens for the report


def money(x):
    return f"{x:,.2f}"


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name + ".png"), dpi=150)
    plt.close()


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# --------------------------------------------------------------------------
# 1. load + raw dataset statistics
# --------------------------------------------------------------------------
print("[1/8] Loading data ...")
raw = pd.read_csv(args.data, sep="\t")
T["n_raw"] = f"{len(raw):,}"
T["n_cols_raw"] = str(raw.shape[1])
T["missing_brand_pct"] = f"{raw.brand_name.isna().mean() * 100:.1f}"
T["missing_cat_pct"] = f"{raw.category_name.isna().mean() * 100:.2f}"
T["missing_desc_pct"] = f"{(raw.item_description.isna() | (raw.item_description == 'No description yet')).mean() * 100:.2f}"
T["zero_price_raw"] = f"{(raw.price <= 0).sum():,}"
T["dup_raw"] = f"{raw.drop(columns=['train_id']).duplicated().sum():,}"
T["price_min_raw"] = money(raw.price.min())
T["price_max_raw"] = money(raw.price.max())

if args.n and args.n < len(raw):
    df = raw.sample(args.n, random_state=SEED).reset_index(drop=True)
else:
    df = raw.copy()
del raw
T["n_sample"] = f"{len(df):,}"
T["head_rows"] = []
for _, r in df.head(5).iterrows():
    T["head_rows"].append([
        str(r["name"])[:32], str(r["brand_name"])[:16] if pd.notna(r["brand_name"]) else "NaN",
        str(r["category_name"])[:34] if pd.notna(r["category_name"]) else "NaN",
        str(int(r["item_condition_id"])), str(int(r["shipping"])), money(r["price"])])

# missing-value figure (on sample, before cleaning)
miss = (df[["name", "category_name", "brand_name", "item_description"]].isna().mean() * 100)
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.barh(miss.index, miss.values, color="#4C78A8")
ax.set_xlabel("Missing values (%)")
for i, v in enumerate(miss.values):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center")
savefig("missing_values")

# --------------------------------------------------------------------------
# 2. cleaning
# --------------------------------------------------------------------------
print("[2/8] Cleaning ...")
n0 = len(df)
T["zero_price_sample"] = f"{(df.price <= 0).sum():,}"
df = df[df.price > 0]
n1 = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "train_id"])
T["dup_sample"] = f"{n1 - len(df):,}"

df["has_brand"] = df.brand_name.notna().astype(int)
df["brand_name"] = df.brand_name.fillna("missing").str.lower()
df["category_name"] = df.category_name.fillna("missing/missing/missing")
cats = df.category_name.str.split("/", n=2, expand=True)
df["cat1"] = cats[0].fillna("missing")
df["cat2"] = cats[1].fillna("missing")
df["cat3"] = cats[2].fillna("missing")
df["desc_missing"] = (df.item_description.isna() | (df.item_description == "No description yet")).astype(int)
df["item_description"] = df.item_description.fillna("").replace("No description yet", "")
df["name"] = df["name"].fillna("")
df["name_len"] = df["name"].str.split().str.len().fillna(0)
df["desc_len"] = df["item_description"].str.split().str.len().fillna(0)
df["log_price"] = np.log1p(df.price)
df = df.reset_index(drop=True)
T["n_clean"] = f"{len(df):,}"

# --------------------------------------------------------------------------
# 3. EDA (on the cleaned sample)
# --------------------------------------------------------------------------
print("[3/8] EDA ...")
p = df.price
T["price_mean"], T["price_median"], T["price_std"] = money(p.mean()), money(p.median()), money(p.std())
T["price_min"], T["price_max"] = money(p.min()), money(p.max())
T["price_q25"], T["price_q75"] = money(p.quantile(.25)), money(p.quantile(.75))
T["price_p99"] = money(p.quantile(.99))
T["price_skew"] = f"{p.skew():.2f}"
T["logprice_skew"] = f"{df.log_price.skew():.2f}"
T["pct_under_20"] = f"{(p < 20).mean() * 100:.1f}"
T["pct_over_100"] = f"{(p > 100).mean() * 100:.1f}"

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].hist(p.clip(upper=p.quantile(.99)), bins=60, color="#4C78A8")
ax[0].set(title="Price (clipped at 99th percentile)", xlabel="Price (USD)", ylabel="Listings")
ax[1].hist(df.log_price, bins=60, color="#F58518")
ax[1].set(title="log(1 + price)", xlabel="log(1 + price)")
savefig("price_dist")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
groups = [df.log_price[df.item_condition_id == c] for c in sorted(df.item_condition_id.unique())]
ax[0].boxplot(groups, showfliers=False)
ax[0].set_xticklabels(sorted(df.item_condition_id.unique()))
ax[0].set(title="log price by item condition", xlabel="item_condition_id", ylabel="log(1 + price)")
ax[1].boxplot([df.log_price[df.shipping == 0], df.log_price[df.shipping == 1]], showfliers=False)
ax[1].set_xticklabels(["0 (buyer pays)", "1 (seller pays)"])
ax[1].set(title="log price by shipping", xlabel="shipping")
savefig("price_condition_shipping")
T["med_ship0"] = money(p[df.shipping == 0].median())
T["med_ship1"] = money(p[df.shipping == 1].median())
T["pct_ship1"] = f"{(df.shipping == 1).mean() * 100:.1f}"
cm = p.groupby(df.item_condition_id).median()
T["med_cond1"], T["med_cond5"] = money(cm.loc[1]), money(cm.loc[5])

c1 = df.groupby("cat1").agg(n=("price", "size"), med=("price", "median")).sort_values("n", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax[0].barh(c1.index[::-1], c1.n[::-1], color="#4C78A8"); ax[0].set(title="Listings per main category", xlabel="Count")
c1m = c1.sort_values("med")
ax[1].barh(c1m.index, c1m.med, color="#54A24B"); ax[1].set(title="Median price per main category", xlabel="USD")
savefig("category_overview")
T["n_cat1"] = str(df.cat1.nunique())
T["n_cat2"] = str(df.cat2.nunique())
T["n_cat3"] = str(df.cat3.nunique())
T["top_cat1"] = c1.index[0]
T["top_cat1_pct"] = f"{c1.n.iloc[0] / len(df) * 100:.1f}"
T["cat1_highest_med"], T["cat1_highest_med_val"] = c1.med.idxmax(), money(c1.med.max())
T["cat1_lowest_med"], T["cat1_lowest_med_val"] = c1.med.idxmin(), money(c1.med.min())

b = df[df.brand_name != "missing"].groupby("brand_name").agg(n=("price", "size"), med=("price", "median"))
T["n_brands"] = f"{df.brand_name.nunique():,}"
b = b[b.n >= max(30, int(len(df) * 0.0005))].sort_values("med", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh(b.index[::-1], b.med[::-1], color="#E45756")
ax.set(title="Top 15 brands by median price (frequent brands only)", xlabel="Median price (USD)")
savefig("brand_median_price")
T["med_brand_present"] = money(p[df.has_brand == 1].median())
T["med_brand_missing"] = money(p[df.has_brand == 0].median())

fig, ax = plt.subplots(figsize=(5.5, 4))
d = df[df.desc_len <= df.desc_len.quantile(.99)]
hb = ax.hexbin(d.desc_len, d.log_price, gridsize=40, cmap="Blues", mincnt=1, bins="log")
ax.set(xlabel="Description length (words)", ylabel="log(1 + price)", title="Description length vs price")
fig.colorbar(hb, label="log10(count)")
savefig("desc_len_vs_price")

num = df[["log_price", "item_condition_id", "shipping", "has_brand", "name_len", "desc_len"]]
corr = num.corr()
fig, ax = plt.subplots(figsize=(5.8, 4.8))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im)
ax.set_title("Correlation matrix (numeric features)")
savefig("correlation")
for k, c in [("corr_cond", "item_condition_id"), ("corr_ship", "shipping"), ("corr_brand", "has_brand"),
             ("corr_namelen", "name_len"), ("corr_desclen", "desc_len")]:
    T[k] = f"{corr.loc['log_price', c]:.2f}"

# --------------------------------------------------------------------------
# 4. split + leakage-safe outlier handling
# --------------------------------------------------------------------------
print("[4/8] Splitting ...")
trainval, test = train_test_split(df, test_size=0.15, random_state=SEED)
train, val = train_test_split(trainval, test_size=0.15 / 0.85, random_state=SEED)
thr = train.price.quantile(0.999)
n_before = len(train)
train = train[train.price <= thr]
T["outlier_thr"] = money(thr)
T["n_outliers_removed"] = f"{n_before - len(train):,}"
T["n_train"], T["n_val"], T["n_test"] = f"{len(train):,}", f"{len(val):,}", f"{len(test):,}"
tot = len(train) + len(val) + len(test)
T["pct_train"], T["pct_val"], T["pct_test"] = [f"{x / tot * 100:.1f}" for x in (len(train), len(val), len(test))]

# --------------------------------------------------------------------------
# 5. feature engineering (fit on TRAIN only)
# --------------------------------------------------------------------------
print("[5/8] Feature engineering ...")
minf = 20 if len(train) > 50_000 else 2
name_tf = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, min_df=3, sublinear_tf=True)
desc_tf = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000, min_df=5, stop_words="english", sublinear_tf=True)
cat_cols = ["brand_name", "cat1", "cat2", "cat3"]
ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=minf)
cond_ohe = OneHotEncoder(handle_unknown="ignore")
scaler = StandardScaler()
svd = None
ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def sparse_features(d, fit=False):
    num_log = np.log1p(d[["name_len", "desc_len"]].values)
    if fit:
        A = name_tf.fit_transform(d["name"]); B = desc_tf.fit_transform(d["item_description"])
        C = ohe.fit_transform(d[cat_cols]); D = cond_ohe.fit_transform(d[["item_condition_id"]])
        E = scaler.fit_transform(num_log)
    else:
        A = name_tf.transform(d["name"]); B = desc_tf.transform(d["item_description"])
        C = ohe.transform(d[cat_cols]); D = cond_ohe.transform(d[["item_condition_id"]])
        E = scaler.transform(num_log)
    F = sparse.csr_matrix(d[["shipping", "has_brand", "desc_missing"]].values.astype(np.float32))
    text = sparse.hstack([A, B]).tocsr()
    X = sparse.hstack([A, B, C, D, sparse.csr_matrix(E.astype(np.float32)), F]).tocsr().astype(np.float32)
    return X, text


Xtr, txt_tr = sparse_features(train, fit=True)
Xva, txt_va = sparse_features(val)
Xte, txt_te = sparse_features(test)
T["n_feat_sparse"] = f"{Xtr.shape[1]:,}"

svd = TruncatedSVD(n_components=min(100, txt_tr.shape[1] - 1), random_state=SEED)
svd_tr = svd.fit_transform(txt_tr)
ord_tr = ord_enc.fit_transform(train[cat_cols])
extra_cols = ["item_condition_id", "shipping", "has_brand", "desc_missing", "name_len", "desc_len"]


def dense_features(d, svd_part, fit=False):
    o = ord_tr if fit else ord_enc.transform(d[cat_cols])
    return np.hstack([svd_part, o, d[extra_cols].values.astype(np.float32)])


Dtr = dense_features(train, svd_tr, fit=True)
Dva = dense_features(val, svd.transform(txt_va))
Dte = dense_features(test, svd.transform(txt_te))
dense_names = [f"text_svd_{i}" for i in range(svd_tr.shape[1])] + ["brand (ordinal)", "cat1 (ordinal)", "cat2 (ordinal)", "cat3 (ordinal)"] + extra_cols
T["n_feat_dense"] = str(Dtr.shape[1])

ytr, yva, yte = train.log_price.values, val.log_price.values, test.log_price.values


def evaluate(y_log, pred_log):
    pred_log = np.clip(pred_log, 0, None)
    y, pr = np.expm1(y_log), np.expm1(pred_log)
    return {"MAE": mean_absolute_error(y, pr), "RMSE": float(np.sqrt(mean_squared_error(y, pr))),
            "R2": r2_score(y_log, pred_log), "RMSLE": float(np.sqrt(mean_squared_error(y_log, pred_log)))}


# --------------------------------------------------------------------------
# 6. models
# --------------------------------------------------------------------------
print("[6/8] Training models ...")
results, preds, times, extra = {}, {}, {}, {}
NAMES = {"ridge": "Ridge Regression (baseline)", "rf": "Random Forest",
         "mlp_a": "MLP-A (1 hidden layer, 128)", "mlp_b": "MLP-B (2 hidden layers, 256-64)"}

# Ridge: alpha chosen on validation set
best_alpha, best_v = None, 1e9
for a in [0.3, 1.0, 3.0, 10.0]:
    m = Ridge(alpha=a, solver="auto", random_state=SEED).fit(Xtr, ytr)
    v = evaluate(yva, m.predict(Xva))["RMSLE"]
    if v < best_v:
        best_alpha, best_v = a, v
t0 = time.time()
ridge = Ridge(alpha=best_alpha, random_state=SEED).fit(Xtr, ytr)
times["ridge"] = time.time() - t0
preds["ridge"] = ridge.predict(Xte)
T["ridge_alpha"] = str(best_alpha)

# Random Forest on reduced dense features
t0 = time.time()
rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, max_features=0.33, n_jobs=-1, random_state=SEED)
rf.fit(Dtr, ytr)
times["rf"] = time.time() - t0
preds["rf"] = rf.predict(Dte)

# Neural networks (MLP on sparse TF-IDF + categorical input)
mlp_cfg = {"mlp_a": (128,), "mlp_b": (256, 64)}
mlp_models = {}
for key, hidden in mlp_cfg.items():
    t0 = time.time()
    m = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=1e-4, batch_size=256,
                     learning_rate_init=1e-3, max_iter=30, early_stopping=True, validation_fraction=0.1,
                     n_iter_no_change=3, random_state=SEED, verbose=False)
    m.fit(Xtr, ytr)
    times[key] = time.time() - t0
    preds[key] = m.predict(Xte)
    mlp_models[key] = m
    T[f"{key}_epochs"] = str(m.n_iter_)

# --------------------------------------------------------------------------
# 7. evaluation
# --------------------------------------------------------------------------
print("[7/8] Evaluating ...")
for k in NAMES:
    results[k] = evaluate(yte, preds[k])
    for met, val_ in results[k].items():
        T[f"{k}_{met}"] = money(val_) if met in ("MAE", "RMSE") else f"{val_:.4f}"
    T[f"{k}_time"] = f"{times[k]:.0f}"
    T[f"{k}_name"] = NAMES[k]
metrics = pd.DataFrame(results).T
metrics["train_time_s"] = pd.Series(times)
metrics.to_csv(os.path.join(args.out, "metrics.csv"))

rank = sorted(results, key=lambda k: results[k]["RMSLE"])
best, worst = rank[0], rank[-1]
T["best_model"], T["worst_model"] = NAMES[best], NAMES[worst]
T["best_rmsle"], T["worst_rmsle"] = T[f"{best}_RMSLE"], T[f"{worst}_RMSLE"]
T["best_mae"], T["best_r2"] = T[f"{best}_MAE"], T[f"{best}_R2"]
T["ranking_sentence"] = "Ranked by test RMSLE (lower is better): " + " < ".join(f"{NAMES[k]} ({results[k]['RMSLE']:.4f})" for k in rank) + "."
best_nn = min(["mlp_a", "mlp_b"], key=lambda k: results[k]["RMSLE"])
T["best_nn"] = NAMES[best_nn]
T["nn_vs_ridge_pct"] = f"{(results['ridge']['RMSLE'] - results[best_nn]['RMSLE']) / results['ridge']['RMSLE'] * 100:+.1f}"
T["nn_vs_rf_pct"] = f"{(results['rf']['RMSLE'] - results[best_nn]['RMSLE']) / results['rf']['RMSLE'] * 100:+.1f}"
T["median_ape_best"] = f"{np.median(np.abs(np.expm1(np.clip(preds[best], 0, None)) - np.expm1(yte)) / np.expm1(yte)) * 100:.1f}"
T["within_5usd_best"] = f"{(np.abs(np.expm1(np.clip(preds[best], 0, None)) - np.expm1(yte)) <= 5).mean() * 100:.1f}"

# figures: model comparison
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
short = {"ridge": "Ridge", "rf": "Random\nForest", "mlp_a": "MLP-A", "mlp_b": "MLP-B"}
ks = list(NAMES)
ax[0].bar([short[k] for k in ks], [results[k]["RMSLE"] for k in ks], color="#4C78A8"); ax[0].set(title="Test RMSLE (lower is better)")
ax[1].bar([short[k] for k in ks], [results[k]["MAE"] for k in ks], color="#F58518"); ax[1].set(title="Test MAE in USD (lower is better)")
for a_, key in zip(ax, ["RMSLE", "MAE"]):
    for i, k in enumerate(ks):
        a_.text(i, results[k][key], f"{results[k][key]:.2f}" if key == "MAE" else f"{results[k][key]:.3f}", ha="center", va="bottom", fontsize=8)
savefig("model_comparison")

# figures: actual vs predicted + residuals (best model)
pb = np.clip(preds[best], 0, None)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
hb = ax[0].hexbin(yte, pb, gridsize=45, cmap="Blues", mincnt=1, bins="log")
lim = [0, max(yte.max(), pb.max())]
ax[0].plot(lim, lim, "r--", lw=1); ax[0].set(xlabel="Actual log(1 + price)", ylabel="Predicted log(1 + price)", title=f"Actual vs predicted: {short[best].replace(chr(10), ' ')}")
res = yte - pb
ax[1].hist(res, bins=60, color="#54A24B"); ax[1].axvline(0, color="r", ls="--", lw=1)
ax[1].set(xlabel="Residual (actual - predicted, log scale)", ylabel="Test listings", title="Residual distribution")
savefig("actual_vs_pred_residuals")
T["resid_mean"], T["resid_std"] = f"{res.mean():.3f}", f"{res.std():.3f}"

# figure: training curves of the MLPs
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
for key, m in mlp_models.items():
    ax[0].plot(range(1, len(m.loss_curve_) + 1), m.loss_curve_, marker="o", ms=3, label=short[key])
    ax[1].plot(range(1, len(m.validation_scores_) + 1), m.validation_scores_, marker="o", ms=3, label=short[key])
ax[0].set(title="MLP training loss", xlabel="Epoch", ylabel="Loss (squared error / 2)"); ax[0].legend()
ax[1].set(title="MLP validation R² (early stopping)", xlabel="Epoch", ylabel="R²"); ax[1].legend()
savefig("mlp_training_curves")

# figure: error by price range (best model)
bins = [0, 10, 20, 50, 100, np.inf]
labels = ["<$10", "$10-20", "$20-50", "$50-100", ">$100"]
true_p = np.expm1(yte); pred_p = np.expm1(pb)
band = pd.cut(true_p, bins=bins, labels=labels, right=False)
band_df = pd.DataFrame({"band": band, "ae": np.abs(true_p - pred_p), "res": res}).groupby("band", observed=True).agg(n=("ae", "size"), mae=("ae", "mean"), bias=("res", "mean"))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax[0].bar(band_df.index.astype(str), band_df.mae, color="#E45756"); ax[0].set(title=f"MAE by actual price band ({short[best].replace(chr(10), ' ')})", ylabel="MAE (USD)")
ax[1].bar(band_df.index.astype(str), band_df.bias, color="#72B7B2"); ax[1].axhline(0, color="k", lw=.8)
ax[1].set(title="Mean residual by price band (log scale)", ylabel="actual - predicted")
savefig("error_by_price_band")
T["mae_low_band"], T["mae_high_band"] = money(band_df.mae.iloc[0]), money(band_df.mae.iloc[-1])
T["low_band_label"], T["high_band_label"] = str(band_df.index[0]), str(band_df.index[-1])
T["band_rows"] = [[str(i), f"{int(r.n):,}", money(r.mae), f"{r.bias:+.3f}"] for i, r in band_df.iterrows()]

# figure: random forest importances
imp = pd.Series(rf.feature_importances_, index=dense_names).sort_values(ascending=False)
imp_g = imp.copy()
svd_total = imp[[n for n in imp.index if n.startswith("text_svd_")]].sum()
imp_g = imp[[n for n in imp.index if not n.startswith("text_svd_")]]
imp_g.loc["text (SVD, all 100 comps)"] = svd_total
imp_g = imp_g.sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.barh(imp_g.index[::-1], imp_g.values[::-1], color="#B279A2"); ax.set(title="Random Forest feature importance (grouped)", xlabel="Importance")
savefig("rf_importance")
T["rf_top_feature"] = imp_g.index[0]
T["rf_top_feature_val"] = f"{imp_g.iloc[0]:.2f}"

# --------------------------------------------------------------------------
# 8. sample predictions + environment
# --------------------------------------------------------------------------
print("[8/8] Sample predictions ...")
rng = np.random.RandomState(SEED)
idx = rng.choice(len(test), 5, replace=False)
T["sample_rows"] = []
for i in idx:
    r = test.iloc[i]
    T["sample_rows"].append([str(r["name"])[:28], str(r["brand_name"])[:14], str(r["category_name"])[:30],
                             f"{int(r['item_condition_id'])}/{int(r['shipping'])}", money(r["price"]),
                             money(np.expm1(pb[i]))])

T["py_version"] = platform.python_version()
T["sk_version"], T["pd_version"], T["np_version"] = sklearn.__version__, pd.__version__, np.__version__
T["os_info"] = f"{platform.system()} {platform.release()}"
T["cpu_count"] = str(os.cpu_count())
T["seed"] = str(SEED)

with open(os.path.join(args.out, "tokens.json"), "w") as f:
    json.dump(T, f, indent=2)
print("\nDone. Results in:", args.out)
print(metrics.round(4))
