"""
Football Player Market Value Prediction Using Multi-Season Performance Data

Dự đoán giá trị thị trường cuối mùa 25/26 của cầu thủ tại thời điểm 01/09/2025.
- Đặc trưng: thống kê FBref 3 mùa 22/23-24/25, hồ sơ (tuổi, chiều cao, chân thuận, vị trí theo FBref)
  và lịch sử giá Transfermarkt có ngày trước 01/09/2025.
- Target: log1p(mv_2526), với mv_2526 = lần định giá gần nhất trong [01/05/2026, 15/07/2026].
Dữ liệu train.csv/test.csv được tạo bởi build_dataset.py (xem README.md).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import KFold, cross_validate, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100
SEED = 42

# ---------- 1. Đọc dữ liệu ----------
# Thư mục gốc project (script nằm trong src/)
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

print("Kích thước train:", train.shape)
print("Kích thước test :", test.shape)
print(train.head())

# ---------- 2. Khám phá dữ liệu (EDA) ----------
# Cột *_2223, *_2324 thiếu khi cầu thủ chưa đá ở top-5 giải mùa đó; pipeline sẽ điền giá trị thiếu
missing = (train.isna().mean() * 100).sort_values(ascending=False)
print(missing[missing > 0].head(15).round(1))

# Giá gốc lệch phải mạnh -> huấn luyện trên log1p(giá), đổi ngược về € bằng expm1
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(train["mv_2526"] / 1e6, bins=50, ax=axes[0])
axes[0].set_title("Giá trị thị trường mùa 25/26 (triệu €)")
sns.histplot(train["target_log_mv"], bins=50, ax=axes[1], color="darkorange")
axes[1].set_title("Sau khi lấy log(1 + giá)")
plt.tight_layout()
plt.show()

order = ["Goalkeeper", "Defender", "Midfield", "Attack"]
age_groups = pd.cut(train["age"], [-np.inf, 20, 23, 26, 29, 32, np.inf],
                    labels=["≤20", "(20,23]", "(23,26]", "(26,29]", "(29,32]", ">32"])
print("Giá trị trung vị (triệu €) theo nhóm tuổi:")
print((train.groupby(age_groups, observed=True)["mv_2526"].agg(["median", "count"])
       .assign(median=lambda d: d["median"] / 1e6)).round(1).to_string())

plt.figure(figsize=(9, 5))
sns.scatterplot(data=train, x="age", y="target_log_mv", hue="position",
                hue_order=order, alpha=0.5)
sns.lineplot(x=train["age"].round(), y=train["target_log_mv"], estimator="median",
             errorbar=None, color="black", label="Trung vị theo tuổi")
plt.title("Tuổi và giá trị thị trường (log)")
plt.show()

# ---------- 3. Đặc trưng và pipeline tiền xử lý ----------
TARGET = "target_log_mv"

# Không đưa vào mô hình: định danh, Nation (quá nhiều giá trị), Pos (trùng position),
# mv_2526 (đáp án), Squad_* (tên CLB) và LEAKAGE_COLS - hồ sơ Transfermarkt không rõ ngày ghi nhận.
# build_dataset.py đã bỏ LEAKAGE_COLS; danh sách ở đây là chốt chặn nếu dùng file dữ liệu cũ.
id_cols = ["player_id", "fbref_id", "Player", "Nation", "Pos", "mv_2526"]
LEAKAGE_COLS = ["international_caps", "international_goals", "contract_years_left",
                "contract_expiration_date", "sub_position", "pos_main", "target_date"]
squad_cols = [c for c in train.columns if c.startswith("Squad_")]
drop_cols = id_cols + squad_cols + LEAKAGE_COLS + [TARGET]
assert not set(LEAKAGE_COLS[:3]) & set(train.columns), \
    "train.csv còn cột rò rỉ -> chạy lại build_dataset.py để tạo dữ liệu mới"


PROFILE_COLS = ["position", "foot", "age", "height_in_cm"]


def get_features(df, feature_set="full"):
    """Trả về danh sách cột đặc trưng.
    feature_set: "full"          = thống kê thi đấu + hồ sơ + lịch sử giá
                 "no_price"      = thống kê thi đấu + hồ sơ (bỏ mv_*)
                 "price_profile" = chỉ lịch sử giá + hồ sơ (bỏ thống kê thi đấu)
    """
    cols = [c for c in df.columns if c not in drop_cols]
    if feature_set == "no_price":
        cols = [c for c in cols if not c.startswith("mv_")]
    elif feature_set == "price_profile":
        cols = [c for c in cols if c.startswith("mv_") or c in PROFILE_COLS]
    return cols


def make_preprocess(df, cols):
    """Số: điền median + chuẩn hoá. Chữ: điền giá trị phổ biến nhất + one-hot."""
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in cols if c not in num_cols]
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("cat", cat_pipe, cat_cols)])


def make_models(df, cols):
    """Tạo dict {tên: pipeline(tiền xử lý + mô hình)}."""
    models = {
        "Ridge": Ridge(alpha=10),
        "Random Forest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8,
                                random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=15,
                                  subsample=0.8, subsample_freq=1,  # freq=0 (mặc định) thì subsample không có tác dụng
                                  colsample_bytree=0.8,
                                  random_state=SEED, verbose=-1),
    }
    return {name: Pipeline([("prep", make_preprocess(df, cols)), ("model", m)])
            for name, m in models.items()}


features_full = get_features(train, "full")
features_noprice = get_features(train, "no_price")
features_price_profile = get_features(train, "price_profile")
print("Số đặc trưng (đầy đủ)            :", len(features_full))
print("Số đặc trưng (không lịch sử giá) :", len(features_noprice))
print("Số đặc trưng (chỉ giá + hồ sơ)   :", len(features_price_profile))

FIG_DIR = REPORT_DIR / "figures"  # hình dùng trong README
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 4. So sánh mô hình bằng 5-fold CV ----------
# Chọn và tinh chỉnh mô hình chỉ bằng CV trên train; tập test chỉ dùng để báo cáo kết quả cuối và phân tích.
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)


def compare_models(cols):
    X, y = train[cols], train[TARGET]
    rows = []
    for name, pipe in make_models(train, cols).items():
        cv = cross_validate(pipe, X, y, cv=kf, n_jobs=-1,
                            scoring=("r2", "neg_root_mean_squared_error"))
        rows.append({"Mô hình": name,
                     "R2": cv["test_r2"].mean(),
                     "R2 std": cv["test_r2"].std(),
                     "RMSE (log)": -cv["test_neg_root_mean_squared_error"].mean()})
        print(f"  xong {name}")
    return pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)


print("Đầy đủ đặc trưng:")
results_full = compare_models(features_full)
print(results_full.round(4).to_string(index=False))

plt.figure(figsize=(8, 4))
sns.barplot(data=results_full, y="Mô hình", x="R2", hue="Mô hình", palette="Blues_r", legend=False)
for i, r2 in enumerate(results_full["R2"]):
    plt.text(r2 + 0.003, i, f"{r2:.3f}", va="center")
plt.title("R² của các mô hình - CV 5 fold trên tập train (cao hơn là tốt hơn)")
plt.xlim(results_full["R2"].min() - 0.05, 1)
plt.ylabel("")
plt.tight_layout()
plt.savefig(FIG_DIR / "model_r2_cv.png", bbox_inches="tight")
plt.show()

# ---------- 5. So sánh 3 bộ đặc trưng ----------
# "Không lịch sử giá": riêng thống kê thi đấu + hồ sơ dự đoán được bao nhiêu?
# "Chỉ giá + hồ sơ"  : thống kê thi đấu có thêm được gì so với giá cũ không?
print("Không dùng lịch sử giá:")
results_noprice = compare_models(features_noprice)
print("Chỉ giá + hồ sơ:")
results_price_profile = compare_models(features_price_profile)

compare = (results_full[["Mô hình", "R2"]].rename(columns={"R2": "Đầy đủ"})
           .merge(results_noprice[["Mô hình", "R2"]].rename(columns={"R2": "Không lịch sử giá"}),
                  on="Mô hình")
           .merge(results_price_profile[["Mô hình", "R2"]].rename(columns={"R2": "Chỉ giá + hồ sơ"}),
                  on="Mô hình"))
print(compare.round(4).to_string(index=False))

compare.set_index("Mô hình").plot(kind="barh", figsize=(9, 6))
plt.title("R² (CV) theo bộ đặc trưng")
plt.xlabel("R²")
plt.gca().invert_yaxis()
plt.legend(loc="lower left")
plt.tight_layout()
plt.show()

# ---------- 6. Tinh chỉnh siêu tham số mô hình tốt nhất ----------
param_grids = {
    "Ridge": {
        "model__alpha": [0.1, 0.3, 1, 3, 10, 30, 100, 300],
    },
    "Random Forest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 8, 12, 16],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "XGBoost": {
        "model__n_estimators": [300, 500, 800],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__max_depth": [3, 4, 6],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.5, 0.8, 1.0],
    },
    "LightGBM": {
        "model__n_estimators": [300, 500, 800],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__num_leaves": [7, 15, 31],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.5, 0.8, 1.0],
    },
}

# Mô hình có R² CV cao nhất trong số các mô hình có lưới tham số
tunable = results_full[results_full["Mô hình"].isin(param_grids)]
best_name = tunable.iloc[0]["Mô hình"]
print("Mô hình được tinh chỉnh:", best_name)

base_pipe = make_models(train, features_full)[best_name]
search = RandomizedSearchCV(base_pipe, param_grids[best_name], n_iter=15, cv=kf,
                            scoring="r2", random_state=SEED, n_jobs=-1)
search.fit(train[features_full], train[TARGET])

print("R² CV trước khi tinh chỉnh:", round(float(tunable.iloc[0]["R2"]), 4))
print("R² CV sau khi tinh chỉnh  :", round(search.best_score_, 4))
print("Tham số tốt nhất:", search.best_params_)

final_model = search.best_estimator_

# ---------- 7. Đánh giá trên tập test ----------
X_test, y_test = test[features_full], test[TARGET]

pred_log = final_model.predict(X_test)
pred_eur = np.expm1(pred_log)
true_eur = test["mv_2526"].values


def report(y_true_log, y_pred_log, name):
    y_true_eur, y_pred_eur = np.expm1(y_true_log), np.expm1(y_pred_log)
    return {
        "Mô hình": name,
        "R2 (log)": r2_score(y_true_log, y_pred_log),
        "RMSE (log)": np.sqrt(mean_squared_error(y_true_log, y_pred_log)),
        "MAE (triệu €)": mean_absolute_error(y_true_eur, y_pred_eur) / 1e6,
        "Sai số % trung vị": np.median(np.abs(y_pred_eur - y_true_eur) / y_true_eur) * 100,
    }


rows = [report(y_test, pred_log, f"{best_name} (đã tinh chỉnh)")]

# Baseline: giá 25/26 = giá cuối mùa 24/25
mask = test["mv_2425"].notna()
rows.append(report(y_test[mask], np.log1p(test.loc[mask, "mv_2425"]), "Baseline: giữ nguyên giá 24/25"))

# Hai bộ đặc trưng rút gọn dùng lại siêu tham số đã tinh chỉnh cho bộ đầy đủ
model_noprice = make_models(train, features_noprice)[best_name]
model_noprice.set_params(**{k: v for k, v in search.best_params_.items()})
model_noprice.fit(train[features_noprice], train[TARGET])
rows.append(report(y_test, model_noprice.predict(test[features_noprice]),
                   f"{best_name} (không lịch sử giá)"))

model_pp = make_models(train, features_price_profile)[best_name]
model_pp.set_params(**search.best_params_)
model_pp.fit(train[features_price_profile], train[TARGET])
rows.append(report(y_test, model_pp.predict(test[features_price_profile]),
                   f"{best_name} (chỉ giá + hồ sơ)"))

test_table = pd.DataFrame(rows).round(3)
print(test_table.to_string(index=False))

# Vẽ trên thang log vì giá gốc lệch phải, thang € dồn hết điểm về góc trái
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred_log, alpha=0.5, color="darkorange")
lo, hi = min(y_test.min(), pred_log.min()), max(y_test.max(), pred_log.max())
plt.plot([lo, hi], [lo, hi], "r--", label="Dự đoán đúng")
ticks = [1e5, 1e6, 1e7, 1e8]
plt.xticks(np.log1p(ticks), ["0,1tr", "1tr", "10tr", "100tr"])
plt.yticks(np.log1p(ticks), ["0,1tr", "1tr", "10tr", "100tr"])
plt.xlabel("Giá thực tế (€, thang log)")
plt.ylabel("Giá dự đoán (€, thang log)")
plt.title(f"Thực tế và dự đoán trên tập test - R² = {r2_score(y_test, pred_log):.3f}")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "actual_vs_pred_log.png", bbox_inches="tight")
plt.show()

# Phần dư (residual) trên thang log
residual = y_test - pred_log
test_res = test.assign(pred_eur=pred_eur, residual=residual)

print(f"Phần dư: trung bình {residual.mean():+.3f}, trung vị {residual.median():+.3f}, "
      f"độ lệch chuẩn {residual.std():.3f}")
print(f"Tỉ lệ cầu thủ sai lệch hơn e^1 ≈ 2,7 lần (|phần dư| > 1): {(residual.abs() > 1).mean():.1%}")
print("\nPhần dư theo vị trí:")
print(test_res.groupby("position")["residual"].agg(["median", "std", "count"]).reindex(order).round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(residual, bins=40, kde=True, ax=axes[0])
axes[0].axvline(0, color="red", ls="--")
axes[0].set_title("Phần dư = thực tế - dự đoán (log)")
sns.boxplot(data=test_res, x="position", y="residual", order=order, ax=axes[1])
axes[1].axhline(0, color="red", ls="--")
axes[1].set_title("Phần dư theo vị trí")
plt.tight_layout()
plt.show()

# ---------- 8. Phân tích mô hình ----------
# Permutation importance: xáo trộn một cột rồi đo R² giảm bao nhiêu
perm = permutation_importance(final_model, X_test, y_test, n_repeats=10,
                              random_state=SEED, scoring="r2", n_jobs=-1)
imp = (pd.Series(perm.importances_mean, index=features_full)
       .sort_values(ascending=False).head(10))

plt.figure(figsize=(8, 5))
sns.barplot(x=imp.values, y=imp.index, hue=imp.index, palette="magma", legend=False)
plt.title("Top 10 đặc trưng quan trọng nhất (permutation importance, tập test)")
plt.xlabel("Mức giảm R² khi xáo trộn cột")
plt.ylabel("")
plt.tight_layout()
plt.savefig(FIG_DIR / "feature_importance_top10.png", bbox_inches="tight")
plt.show()

# Cầu thủ bị dự đoán sai nhiều nhất
cols_show = ["Player", "age", "position", "mv_2425", "mv_2526", "pred_eur"]
test_res["sai_lech_trieu_eur"] = (test_res["pred_eur"] - test_res["mv_2526"]) / 1e6

print("Mô hình dự đoán CAO hơn thực tế nhiều nhất (mô hình cho giá cao hơn thực tế):")
display_cols = cols_show + ["sai_lech_trieu_eur"]
print(test_res.sort_values("sai_lech_trieu_eur", ascending=False)[display_cols].head(10)
      .round(1).to_string(index=False))

print("\nMô hình dự đoán THẤP hơn thực tế nhiều nhất:")
print(test_res.sort_values("sai_lech_trieu_eur")[display_cols].head(10)
      .round(1).to_string(index=False))

# Sai số phần trăm tuyệt đối trung vị theo nhóm giá
bins = [0, 1e6, 5e6, 15e6, 40e6, np.inf]
labels = ["≤1tr", "(1,5]tr", "(5,15]tr", "(15,40]tr", ">40tr"]  # pd.cut đóng bên phải
test_res["nhom_gia"] = pd.cut(test_res["mv_2526"], bins=bins, labels=labels)
test_res["sai_so_pct"] = np.abs(test_res["pred_eur"] - test_res["mv_2526"]) / test_res["mv_2526"] * 100

print(test_res.groupby("nhom_gia", observed=True)
      .agg(so_cau_thu=("Player", "count"),
           sai_so_pct_trung_vi=("sai_so_pct", "median"))
      .round(1))

# ---------- 9. Lưu mô hình và dự đoán thử ----------
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump({"model": final_model, "features": features_full}, MODEL_DIR / "best_model.joblib")
test_res[["player_id", "Player", "mv_2526", "pred_eur"]].to_csv(REPORT_DIR / "test_predictions.csv", index=False)
print("Đã lưu models/best_model.joblib và reports/test_predictions.csv")

sample = test.head(5)
sample_pred = np.expm1(final_model.predict(sample[features_full]))
print(pd.DataFrame({"Cầu thủ": sample["Player"].values,
                    "Giá thực tế (triệu €)": sample["mv_2526"].values / 1e6,
                    "Giá dự đoán (triệu €)": sample_pred / 1e6}).round(2).to_string(index=False))
