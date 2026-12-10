# %% [markdown]
# # Credit Card Fraud Detection using Machine Learning and Power BI
# **Course:** FIN 107 – Financial Big Data Analytics
#
# **Dataset:** Credit Card Transactions Fraud Detection (Sparkov simulation) –
# https://www.kaggle.com/datasets/kartik2112/fraud-detection
#
# **Pipeline in this notebook**
# 1. Setup & data loading (Google Drive)
# 2. Data quality check
# 3. Data cleaning
# 4. Feature engineering
# 5. Train / validation / test split (time-based)
# 6. Models: Logistic Regression, Random Forest, LightGBM
# 7. Evaluation, threshold tuning & business impact
# 8. Export for Power BI

# %% [markdown]
# ## 1. Setup & data loading
# In Google Colab the notebook mounts Google Drive and reads the two CSV files from
# `My Drive/FIN 107 Project/Dataset/`. All outputs (charts, metrics, Power BI files)
# are written to `My Drive/FIN 107 Project/Outputs/`.

# %%
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = "/content/drive/MyDrive/FIN 107 Project"
    DATA_DIR = f"{BASE_DIR}/Dataset"
    OUT_DIR = f"{BASE_DIR}/Outputs"
else:  # running locally
    DATA_DIR = os.environ.get("DATA_DIR", "../data")
    OUT_DIR = os.environ.get("OUT_DIR", "../outputs")

FIG_DIR = f"{OUT_DIR}/figures"
PBI_DIR = f"{OUT_DIR}/powerbi"
for d in (OUT_DIR, FIG_DIR, PBI_DIR):
    os.makedirs(d, exist_ok=True)
print("Data folder  :", DATA_DIR)
print("Output folder:", OUT_DIR)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             precision_recall_curve, roc_curve)
import lightgbm as lgb

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
FRAUD_C, LEGIT_C = "#d62728", "#1f77b4"

def save(fig, name):
    fig.savefig(f"{FIG_DIR}/{name}.png")

# %% [markdown]
# **Memory-efficient loading.** The raw CSVs are ~500 MB. We read only the columns we
# need and assign compact data types (category, float32, int8), which keeps the whole
# dataset well under the RAM of a free Colab session or an 8 GB laptop.

# %%
DTYPES = {
    "cc_num": "int64", "merchant": "category", "category": "category",
    "amt": "float32", "first": "category", "last": "category",
    "gender": "category", "street": "category", "city": "category",
    "state": "category", "zip": "int32", "lat": "float32", "long": "float32",
    "city_pop": "int32", "job": "category", "dob": "string",
    "trans_num": "string", "unix_time": "int64",
    "merch_lat": "float32", "merch_long": "float32", "is_fraud": "int8",
}

def load(name, split):
    t0 = time.time()
    df = pd.read_csv(f"{DATA_DIR}/{name}", dtype=DTYPES, parse_dates=["trans_date_trans_time"])
    df["split"] = split
    print(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} cols  ({time.time()-t0:.1f}s)")
    return df

train_raw = load("fraudTrain.csv", "train")
test_raw = load("fraudTest.csv", "test")
raw = pd.concat([train_raw, test_raw], ignore_index=True)
del train_raw, test_raw
for c in ["merchant", "category", "first", "last", "gender", "street", "city", "state", "job"]:
    raw[c] = raw[c].astype("category")   # re-unify categories after concat
print(f"Combined: {raw.shape[0]:,} rows | memory {raw.memory_usage(deep=True).sum()/1e6:,.0f} MB")
raw.head(3)

# %% [markdown]
# ## 2. Data quality check

# %%
n = len(raw)
quality = {
    "rows": n,
    "columns (raw)": raw.shape[1] - 1,
    "missing values (total cells)": int(raw.isna().sum().sum()),
    "duplicate rows (excl. index col)": int(raw.drop(columns=["Unnamed: 0"]).duplicated().sum()),
    "duplicate transaction IDs (trans_num)": int(raw["trans_num"].duplicated().sum()),
    "unique cards (cc_num)": int(raw["cc_num"].nunique()),
    "unique merchants": int(raw["merchant"].nunique()),
    "categories": int(raw["category"].nunique()),
    "states": int(raw["state"].nunique()),
    "date range": f"{raw.trans_date_trans_time.min():%Y-%m-%d} to {raw.trans_date_trans_time.max():%Y-%m-%d}",
    "fraud transactions": int(raw["is_fraud"].sum()),
    "fraud rate (%)": round(raw["is_fraud"].mean() * 100, 3),
    "merchant names starting with 'fraud_'": int(raw["merchant"].astype(str).str.startswith("fraud_").sum()),
    "non-positive amounts": int((raw["amt"] <= 0).sum()),
    "amount max ($)": float(raw["amt"].max()),
    "amount 99th percentile ($)": float(raw["amt"].quantile(0.99)),
}
quality_df = pd.DataFrame(quality.items(), columns=["check", "result"])
quality_df.to_csv(f"{OUT_DIR}/data_quality.csv", index=False)
quality_df

# %%
split_summary = raw.groupby("split").agg(
    rows=("is_fraud", "size"), frauds=("is_fraud", "sum"), fraud_rate_pct=("is_fraud", "mean"),
    start=("trans_date_trans_time", "min"), end=("trans_date_trans_time", "max"))
split_summary["fraud_rate_pct"] = (split_summary["fraud_rate_pct"] * 100).round(3)
split_summary

# %% [markdown]
# **Data quality issues found**
# * **Extreme class imbalance** – only ~0.52% of transactions are fraud. Accuracy is
#   therefore meaningless (predicting "legit" always gives 99.5%); we use PR-AUC, recall,
#   precision and F1, and class weighting during training.
# * **Redundant index column** (`Unnamed: 0`) exported from pandas – dropped.
# * **Personally identifiable information** (name, street, card number, transaction ID) –
#   removed from modelling and from the Power BI export.
# * **Artifact in merchant names** – every merchant name carries a `fraud_` prefix from the
#   simulator. It is *not* a label and is stripped to avoid misleading anyone.
# * **Skewed amounts** – amounts range from about $1 to $28,949 with a long right tail;
#   we use a log transform.
# * **Card number stored as a number** – treated as an ID, never as a numeric feature.
# * **Dates stored as text** (`dob`) – converted to dates to calculate age.
# * No missing values and no duplicate transactions were found.

# %% [markdown]
# ## 3. Data cleaning

# %%
df = raw.drop(columns=["Unnamed: 0"]).copy()
del raw
df["merchant"] = df["merchant"].astype(str).str.replace(r"^fraud_", "", regex=True).astype("category")
df["dob"] = pd.to_datetime(df["dob"])
df = df.rename(columns={"trans_date_trans_time": "trans_time"})
df = df.sort_values(["cc_num", "unix_time"]).reset_index(drop=True)
print(df.shape)

# %% [markdown]
# ## 4. Exploratory analysis – where does fraud happen?

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
counts = df["is_fraud"].value_counts().sort_index()
axes[0].bar(["Legitimate", "Fraud"], counts.values, color=[LEGIT_C, FRAUD_C])
axes[0].set_yscale("log"); axes[0].set_title("Class balance (log scale)")
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{v:,}\n({v/n*100:.2f}%)", ha="center", va="bottom")
axes[0].set_ylim(1e3, 1e7)
bins = np.logspace(0, np.log10(df.amt.max()), 60)
axes[1].hist(df.loc[df.is_fraud == 0, "amt"], bins=bins, density=True, alpha=.6, label="Legitimate", color=LEGIT_C)
axes[1].hist(df.loc[df.is_fraud == 1, "amt"], bins=bins, density=True, alpha=.6, label="Fraud", color=FRAUD_C)
axes[1].set_xscale("log"); axes[1].set_xlabel("Amount ($, log scale)"); axes[1].set_title("Amount distribution"); axes[1].legend()
save(fig, "01_class_balance_amount"); plt.show()

print(df.groupby("is_fraud")["amt"].describe().round(2))

# %%
df["hour"] = df["trans_time"].dt.hour.astype("int8")
cat = (df.groupby("category", observed=True)
         .agg(transactions=("is_fraud", "size"), frauds=("is_fraud", "sum"),
              fraud_amount=("amt", lambda s: s[df.loc[s.index, "is_fraud"] == 1].sum()))
         .assign(fraud_rate_pct=lambda d: d.frauds / d.transactions * 100)
         .sort_values("fraud_rate_pct", ascending=False))
hour = df.groupby("hour")["is_fraud"].agg(["mean", "sum"]).rename(columns={"mean": "rate", "sum": "frauds"})

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].barh(cat.index.astype(str), cat.fraud_rate_pct, color=FRAUD_C)
axes[0].invert_yaxis(); axes[0].set_xlabel("Fraud rate (%)"); axes[0].set_title("Fraud rate by merchant category")
axes[1].bar(hour.index, hour.rate * 100, color=[FRAUD_C if h in (22, 23, 0, 1, 2, 3) else "#999999" for h in hour.index])
axes[1].set_xlabel("Hour of day"); axes[1].set_ylabel("Fraud rate (%)"); axes[1].set_title("Fraud rate by hour (red = 22:00–03:59)")
save(fig, "02_category_hour"); plt.show()
cat.round(3)

# %% [markdown]
# ## 5. Feature engineering
# Features are built from what a bank would know **at the moment of the transaction**:
#
# | Group | Features |
# |---|---|
# | Transaction | `log_amt`, `category`, `hour`, `day_of_week`, `is_night` (22:00–03:59), `is_weekend` |
# | Customer profile | `age`, `gender`, `log_city_pop` |
# | Location | `distance_km` – customer home to merchant (haversine) |
# | Customer behaviour (velocity) | number and total amount of the card's transactions in the previous 1 h and 24 h; hours since previous transaction; amount ÷ card's average past amount; amount ÷ card's past average for the same category |
#
# Behaviour features use only *earlier* transactions of the same card (no look-ahead).
# Train and test are processed together because the test file continues the same
# cards in time, so a test transaction's history correctly includes its train-period
# transactions. No labels are used to build any feature.

# %%
t0 = time.time()
df["day_of_week"] = df["trans_time"].dt.dayofweek.astype("int8")
df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
df["is_night"] = df["hour"].isin([22, 23, 0, 1, 2, 3]).astype("int8")
df["age"] = ((df["trans_time"] - df["dob"]).dt.days / 365.25).astype("float32")
df["gender_m"] = (df["gender"] == "M").astype("int8")
df["log_amt"] = np.log1p(df["amt"]).astype("float32")
df["log_city_pop"] = np.log1p(df["city_pop"]).astype("float32")

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
df["distance_km"] = haversine_km(df.lat.values, df.long.values, df.merch_lat.values, df.merch_long.values).astype("float32")

# --- velocity features with a vectorised sliding window -------------------
# Rows are sorted by (card, time). A combined key card_id*1e9 + time lets one
# np.searchsorted call find, for every row, the first row of the same card inside
# the look-back window. Counts and sums then come from cumulative sums.
card_id = df["cc_num"].astype("category").cat.codes.values.astype(np.int64)
t = df["unix_time"].values - df["unix_time"].values.min()
key = card_id * 1_000_000_000 + t
amt = df["amt"].values.astype(np.float64)
csum = np.concatenate([[0.0], np.cumsum(amt)])
idx = np.arange(len(df))
for name, secs in [("1h", 3600), ("24h", 86400)]:
    start = np.searchsorted(key, key - secs, side="left")
    df[f"txn_count_{name}"] = (idx - start).astype("int16")             # previous txns only
    df[f"amt_sum_{name}"] = (csum[idx] - csum[start]).astype("float32")

first_of_card = np.r_[True, card_id[1:] != card_id[:-1]]
prev_gap = np.r_[np.nan, np.diff(t).astype(float)] / 3600
prev_gap[first_of_card] = np.nan
df["hours_since_prev"] = prev_gap.astype("float32")

g = df.groupby("cc_num", sort=False)["amt"]
past_n = g.cumcount()
past_mean = (g.cumsum() - df["amt"]) / past_n.replace(0, np.nan)
df["amt_to_card_avg"] = (df["amt"] / past_mean).astype("float32")

gc = df.groupby(["cc_num", "category"], sort=False, observed=True)["amt"]
past_n_c = gc.cumcount()
past_mean_c = (gc.cumsum() - df["amt"]) / past_n_c.replace(0, np.nan)
df["amt_to_card_cat_avg"] = (df["amt"] / past_mean_c).astype("float32")
df["card_txn_number"] = past_n.astype("int32")
print(f"Feature engineering done in {time.time()-t0:.1f}s")

FEATURES_NUM = ["log_amt", "hour", "day_of_week", "is_night", "is_weekend", "age", "gender_m",
                "log_city_pop", "distance_km", "txn_count_1h", "txn_count_24h", "amt_sum_1h",
                "amt_sum_24h", "hours_since_prev", "amt_to_card_avg", "amt_to_card_cat_avg",
                "card_txn_number"]
FEATURES_CAT = ["category"]
FEATURES = FEATURES_NUM + FEATURES_CAT
df[FEATURES_NUM].describe().T.round(2)

# %%
cmp = df.groupby("is_fraud")[["amt", "is_night", "txn_count_24h", "amt_to_card_avg", "amt_to_card_cat_avg", "distance_km", "age"]].median().T
cmp.columns = ["Legitimate (median)", "Fraud (median)"]
cmp.round(2)

# %% [markdown]
# ## 6. Time-based train / validation / test split
# * **Train** – fraudTrain.csv up to 2020-03-31 (fit models)
# * **Validation** – fraudTrain.csv 2020-04-01 to 2020-06-21 (choose decision threshold)
# * **Test** – fraudTest.csv, 2020-06-21 to 2020-12-31 (final, untouched evaluation)
#
# Splitting by time (not randomly) mimics real deployment: the model is trained on the
# past and judged on future transactions.

# %%
VAL_START = pd.Timestamp("2020-04-01")
is_test = df["split"].eq("test").values
is_val = (~is_test) & (df["trans_time"] >= VAL_START).values
is_tr = (~is_test) & (~is_val)
for nm, m in [("train", is_tr), ("validation", is_val), ("test", is_test)]:
    print(f"{nm:<11} {m.sum():>9,} rows | frauds {df.loc[m,'is_fraud'].sum():>5,} | rate {df.loc[m,'is_fraud'].mean()*100:.3f}%")

X = df[FEATURES].copy()
X[["hours_since_prev", "amt_to_card_avg", "amt_to_card_cat_avg"]] = (
    X[["hours_since_prev", "amt_to_card_avg", "amt_to_card_cat_avg"]].fillna(-1))  # -1 = no history yet
y = df["is_fraud"].values
X_tr, y_tr = X[is_tr], y[is_tr]
X_val, y_val = X[is_val], y[is_val]
X_te, y_te = X[is_test], y[is_test]

# %% [markdown]
# ## 7. Models
# Three models of increasing power. Imbalance is handled with **class weights** (no
# oversampling, so memory stays low and no synthetic rows are invented).
#
# 1. **Logistic Regression** – interpretable baseline (scaled numbers + one-hot category).
# 2. **Random Forest** – non-linear, robust; each tree sees a 30% bootstrap sample to keep
#    training fast on 1 M+ rows.
# 3. **LightGBM** – gradient boosted trees, fast and memory-efficient on large tabular data.

# %%
results, probs, models, train_time = {}, {}, {}, {}

lr = Pipeline([
    ("prep", ColumnTransformer([
        ("num", StandardScaler(), FEATURES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT)])),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0))])
t0 = time.time(); lr.fit(X_tr, y_tr); train_time["Logistic Regression"] = time.time() - t0
models["Logistic Regression"] = lr
print(f"Logistic Regression trained in {train_time['Logistic Regression']:.0f}s")

# %%
X_tr_tree = X_tr.assign(category=X_tr["category"].cat.codes)
X_val_tree = X_val.assign(category=X_val["category"].cat.codes)
X_te_tree = X_te.assign(category=X_te["category"].cat.codes)

rf = RandomForestClassifier(n_estimators=150, max_depth=20, min_samples_leaf=5,
                            max_samples=0.3, class_weight="balanced_subsample",
                            n_jobs=-1, random_state=RANDOM_STATE)
t0 = time.time(); rf.fit(X_tr_tree, y_tr); train_time["Random Forest"] = time.time() - t0
models["Random Forest"] = rf
print(f"Random Forest trained in {train_time['Random Forest']:.0f}s")

# %%
pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
lgbm = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, scale_pos_weight=np.sqrt(pos_weight),
                          random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
t0 = time.time()
lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="average_precision",
         callbacks=[lgb.early_stopping(50, verbose=False)])
train_time["LightGBM"] = time.time() - t0
models["LightGBM"] = lgbm
print(f"LightGBM trained in {train_time['LightGBM']:.0f}s, best iteration {lgbm.best_iteration_}, "
      f"scale_pos_weight={np.sqrt(pos_weight):.1f}")

# %% [markdown]
# ## 8. Evaluation
# **Threshold tuning:** a model outputs a fraud probability; the default 0.5 cut-off is
# rarely right for imbalanced data. For each model we pick the threshold that maximises
# F1 on the **validation** period, then apply that fixed threshold to the **test** period.

# %%
def predict(name, Xv):
    m = models[name]
    if name == "Random Forest":
        Xv = Xv.assign(category=Xv["category"].cat.codes)
    return m.predict_proba(Xv)[:, 1]

def best_threshold(y_true, p):
    prec, rec, thr = precision_recall_curve(y_true, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = np.nanargmax(f1[:-1])
    return float(thr[i])

amt_te = df.loc[is_test, "amt"].values.astype(np.float64)
rows = []
for name in models:
    p_val = predict(name, X_val)
    thr = best_threshold(y_val, p_val)
    p = predict(name, X_te)
    probs[name] = p
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    rows.append({
        "Model": name, "Threshold": round(thr, 3),
        "ROC-AUC": roc_auc_score(y_te, p), "PR-AUC": average_precision_score(y_te, p),
        "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Fraud $ caught": amt_te[(y_te == 1) & (pred == 1)].sum(),
        "Fraud $ missed": amt_te[(y_te == 1) & (pred == 0)].sum(),
        "Train time (s)": round(train_time[name], 1)})
metrics = pd.DataFrame(rows).set_index("Model")
metrics["% fraud $ caught"] = metrics["Fraud $ caught"] / (metrics["Fraud $ caught"] + metrics["Fraud $ missed"]) * 100
metrics.to_csv(f"{OUT_DIR}/model_metrics.csv")
metrics.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
colors = {"Logistic Regression": "#7f7f7f", "Random Forest": "#2ca02c", "LightGBM": "#ff7f0e"}
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    axes[0].plot(fpr, tpr, color=colors[name], label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p)
    axes[1].plot(rc, pr, color=colors[name], label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC curve – test set")
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=.8); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision–Recall curve – test set")
for a in axes: a.legend(loc="lower right" if a is axes[0] else "lower left")
save(fig, "03_roc_pr_curves"); plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for a, name in zip(axes, models):
    r = metrics.loc[name]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
    sns.heatmap(cm, annot=np.array([[f"{v:,}" for v in row] for row in cm]), fmt="", cmap="Blues",
                cbar=False, ax=a, xticklabels=["Pred legit", "Pred fraud"], yticklabels=["Actual legit", "Actual fraud"])
    a.set_title(f"{name}\nthreshold={r.Threshold:.2f}  F1={r.F1:.3f}")
save(fig, "04_confusion_matrices"); plt.show()

# %% [markdown]
# ### Feature importance (LightGBM, gain)

# %%
imp = (pd.DataFrame({"feature": FEATURES, "importance": lgbm.booster_.feature_importance("gain")})
         .assign(importance_pct=lambda d: d.importance / d.importance.sum() * 100)
         .sort_values("importance_pct", ascending=False))
imp.to_csv(f"{OUT_DIR}/feature_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(imp.feature, imp.importance_pct, color="#ff7f0e"); ax.invert_yaxis()
ax.set_xlabel("Share of total gain (%)"); ax.set_title("LightGBM feature importance")
save(fig, "05_feature_importance"); plt.show()
imp.round(2)

# %% [markdown]
# ### Business view: alert volume vs. fraud caught (best model)
# Lowering the threshold catches more fraud but creates more alerts for the fraud team
# to review. This table shows the trade-off on the test period.

# %%
best = metrics["PR-AUC"].idxmax()
p_best = probs[best]
trade = []
for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pred = p_best >= thr
    trade.append({"threshold": thr, "alerts": int(pred.sum()),
                  "frauds_caught": int((pred & (y_te == 1)).sum()),
                  "recall_%": (pred & (y_te == 1)).sum() / y_te.sum() * 100,
                  "precision_%": (pred & (y_te == 1)).sum() / max(pred.sum(), 1) * 100,
                  "false_alarms": int((pred & (y_te == 0)).sum()),
                  "fraud_$_caught_%": amt_te[pred & (y_te == 1)].sum() / amt_te[y_te == 1].sum() * 100})
trade = pd.DataFrame(trade)
trade.to_csv(f"{OUT_DIR}/threshold_tradeoff.csv", index=False)
print("Best model by PR-AUC:", best)
trade.round(2)

# %% [markdown]
# ## 9. Export for Power BI
# * `transactions_powerbi.csv` – one row per transaction (train + test, 1.85 M rows) with
#   business columns only (no names, card numbers or addresses) plus the best model's
#   fraud score for test-period transactions. `prediction_result`: TP = fraud caught,
#   FN = fraud missed, FP = false alarm, TN = correctly passed legit transaction.
# * `model_metrics.csv`, `feature_importance.csv`, `threshold_tradeoff.csv`,
#   `test_outcomes.csv` – for the model performance page.

# %%
pbi = pd.DataFrame({
    "transaction_id": np.arange(1, len(df) + 1),
    "trans_date": df["trans_time"].dt.strftime("%Y-%m-%d"),
    "month": df["trans_time"].dt.strftime("%Y-%m"),
    "hour": df["hour"], "day_name": df["trans_time"].dt.day_name(),
    "category": df["category"].astype(str).str.replace("_", " "),
    "amount": df["amt"].round(2),
    "amount_band": pd.cut(df["amt"], [0, 20, 50, 100, 250, 500, 1000, np.inf],
                          labels=["<$20", "$20-50", "$50-100", "$100-250", "$250-500", "$500-1000", ">$1000"]).astype(str),
    "gender": df["gender"].astype(str),
    "age": df["age"].round(0).astype(int),
    "age_group": pd.cut(df["age"], [0, 25, 35, 45, 55, 65, 120],
                        labels=["Under 25", "25-34", "35-44", "45-54", "55-64", "65+"], right=False).astype(str),
    "state": df["state"].astype(str),
    "is_night": df["is_night"],
    "time_of_day": np.where(df["is_night"] == 1, "Night (22:00-03:59)", "Day (04:00-21:59)"),
    "is_fraud": df["is_fraud"],
    "dataset": np.where(is_test, "Test", "Train"),
})
# numeric sort keys so Power BI shows bands in the right order ("Sort by column")
pbi["amount_band_order"] = pbi["amount_band"].map({b: i for i, b in enumerate(
    ["<$20", "$20-50", "$50-100", "$100-250", "$250-500", "$500-1000", ">$1000"])})
pbi["age_group_order"] = pbi["age_group"].map({b: i for i, b in enumerate(
    ["Under 25", "25-34", "35-44", "45-54", "55-64", "65+"])})
pbi["day_order"] = df["day_of_week"].values + 1
pbi["fraud_score"] = np.nan
pbi.loc[is_test, "fraud_score"] = np.round(p_best, 4)
thr_best = metrics.loc[best, "Threshold"]
pbi["predicted_fraud"] = pd.array([pd.NA] * len(pbi), dtype="Int8")
pbi.loc[is_test, "predicted_fraud"] = (p_best >= thr_best).astype("int8")
pbi["prediction_result"] = ""
m = is_test
pbi.loc[m & (pbi.is_fraud == 1) & (pbi.predicted_fraud == 1), "prediction_result"] = "TP"
pbi.loc[m & (pbi.is_fraud == 1) & (pbi.predicted_fraud == 0), "prediction_result"] = "FN"
pbi.loc[m & (pbi.is_fraud == 0) & (pbi.predicted_fraud == 1), "prediction_result"] = "FP"
pbi.loc[m & (pbi.is_fraud == 0) & (pbi.predicted_fraud == 0), "prediction_result"] = "TN"
pbi = pbi.sort_values(["trans_date", "hour"])
pbi.to_csv(f"{PBI_DIR}/transactions_powerbi.csv", index=False)

# small tables with Power BI-friendly column names
metrics.reset_index().rename(columns={
    "ROC-AUC": "ROC_AUC", "PR-AUC": "PR_AUC", "Fraud $ caught": "Fraud_Caught_USD",
    "Fraud $ missed": "Fraud_Missed_USD", "Train time (s)": "Train_Time_s",
    "% fraud $ caught": "Fraud_Caught_Pct"}).round(4).to_csv(f"{PBI_DIR}/model_metrics.csv", index=False)
imp.round(3).to_csv(f"{PBI_DIR}/feature_importance.csv", index=False)
trade.rename(columns={"recall_%": "recall_pct", "precision_%": "precision_pct",
                      "fraud_$_caught_%": "fraud_usd_caught_pct"}).round(3).to_csv(
    f"{PBI_DIR}/threshold_tradeoff.csv", index=False)
outcome_names = {"TP": "Fraud caught", "FN": "Fraud missed", "FP": "False alarm"}
test_out = (pbi[pbi.prediction_result.isin(list(outcome_names))]
            .astype({"amount": "float64"}).groupby("prediction_result").agg(transactions=("amount", "size"), amount=("amount", "sum"))
            .reset_index().assign(outcome=lambda d: d.prediction_result.map(outcome_names)))
test_out[["outcome", "transactions", "amount"]].round(2).to_csv(f"{PBI_DIR}/test_outcomes.csv", index=False)
print(f"Power BI export: {len(pbi):,} rows -> {PBI_DIR}")
pbi.head()

# %% [markdown]
# ## 10. Key numbers for the report

# %%
summary = {
    "total_transactions": int(len(df)),
    "fraud_transactions": int(df.is_fraud.sum()),
    "fraud_rate_pct": round(df.is_fraud.mean() * 100, 3),
    "total_amount": round(float(df.amt.astype("float64").sum()), 2),
    "fraud_amount": round(float(df.loc[df.is_fraud == 1, "amt"].astype("float64").sum()), 2),
    "avg_fraud_amount": round(float(df.loc[df.is_fraud == 1, "amt"].mean()), 2),
    "avg_legit_amount": round(float(df.loc[df.is_fraud == 0, "amt"].mean()), 2),
    "night_share_of_fraud_pct": round(df.loc[df.is_fraud == 1, "is_night"].mean() * 100, 1),
    "night_share_of_legit_pct": round(df.loc[df.is_fraud == 0, "is_night"].mean() * 100, 1),
    "best_model": best,
    "test_fraud_amount": round(float(amt_te[y_te == 1].astype("float64").sum()), 2),
}
with open(f"{OUT_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
summary
