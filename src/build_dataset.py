"""
Football Player Market Value Prediction Using Multi-Season Performance Data
---------------------------------------------------------------------------
Mỗi dòng = 1 cầu thủ.

THỜI ĐIỂM DỰ ĐOÁN: 01/09/2025, chỉ dùng thông tin đã biết đến hết mùa 24/25.
  Feature : thống kê 3 mùa 22/23, 23/24, 24/25 (cột ngang _2223/_2324/_2425)
            + hồ sơ "tĩnh" (ngày sinh, chiều cao, chân thuận) + vị trí theo FBref 24/25
            + giá cuối các mùa trước (chỉ dùng định giá có ngày < 01/09/2025)
  Bỏ hẳn  : international_caps, international_goals, contract_expiration_date /
            contract_years_left, position / sub_position của Transfermarkt
            -> đây là ảnh chụp hồ sơ HIỆN TẠI, không biết ngày ghi nhận => rò rỉ dữ liệu.
  Target  : mv_2526 = lần định giá GẦN NHẤT trong giai đoạn cuối mùa 25/26,
            tức ngày định giá nằm trong [01/05/2026, 15/07/2026].
            Cầu thủ không có định giá trong cửa sổ này bị loại.
Chia: ngẫu nhiên theo cầu thủ 80/20, phân tầng theo mức giá (mỗi cầu thủ chỉ nằm ở 1 file).

Đầu vào: data/raw/ (dữ liệu gốc), data/manual/match_overrides.csv (sửa tay).
Đầu ra : data/processed/train.csv, data/processed/test.csv, data/interim/match_review.csv.

File phụ sinh ra:
  match_review.csv : mọi cặp ghép DỰ PHÒNG (họ + năm sinh), các trường hợp trùng/mơ hồ và mọi cầu thủ có sửa tay.
                     auto_status/candidate_player_id = ứng viên tự động; final_status/final_player_id = cặp
                     ghép cuối cùng sau sửa tay; override_reason = lý do sửa tay.
  match_overrides.csv (tuỳ chọn, do bạn tự tạo): cột fbref_id, player_id
      -> ép ghép fbref_id với player_id; để trống player_id = bỏ cầu thủ đó.
"""
import sys, unicodedata, re
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Thư mục gốc project (script nằm trong src/)
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW = ROOT / "data" / "raw"

STAT_FILES = {
    "2223": RAW / "stats_22_23.csv",
    "2324": RAW / "stats_23_24.csv",
    "2425": RAW / "stats_24_25.csv",
}
PLAYERS = RAW / "players.csv"
VALUES = RAW / "player_valuations.csv"
OVERRIDES = ROOT / "data" / "manual" / "match_overrides.csv"
# Truyền 1 thư mục làm tham số -> ghi mọi file ra đó; mặc định ghi vào data/interim và data/processed
if len(sys.argv) > 1:
    INTERIM = PROCESSED = Path(sys.argv[1])
else:
    INTERIM, PROCESSED = ROOT / "data" / "interim", ROOT / "data" / "processed"
INTERIM.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)
SEED = 42

# ----- Quy tắc thời gian (ghi trong README) -----
PRED_DATE = pd.Timestamp("2025-09-01")          # thời điểm dự đoán
END_OF_SEASON = ("05-01", "07-15")              # cửa sổ "giá cuối mùa", áp dụng cho MỌI mùa
TARGET_SEASON_END_YEAR = 2026                   # mùa 25/26


# Ký tự NFKD không tách được dấu -> phải đổi tay (nếu không "Łukasz" thành "ukasz")
TRANSLIT = str.maketrans({"ł": "l", "Ł": "l", "đ": "d", "Đ": "d", "ø": "o", "Ø": "o", "æ": "ae",
                          "Æ": "ae", "ß": "ss", "þ": "th", "Þ": "th", "ð": "d", "Ð": "d", "ı": "i"})


def norm(s):
    s = unicodedata.normalize("NFKD", str(s).translate(TRANSLIT)).encode("ascii", "ignore").decode()
    s = s.lower().replace("-", " ").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", s)).strip()


def first_names_compatible(fb_first, tm_first):
    """True: tên riêng khớp; False: khác nhau; None: một bên không có tên riêng."""
    a, b = fb_first.split(), tm_first.split()
    if not a or not b:
        return None
    for x in a:
        for y in b:
            if x == y:
                return True
            if min(len(x), len(y)) >= 3 and (x.startswith(y) or y.startswith(x)):
                return True   # Alex <-> Alexander, Nico <-> Nicolas
    return False


def first_names_similar(fb_first, tm_first):
    """Biệt danh / phiên âm: cùng chữ cái đầu hoặc chuỗi giống >= 60% (Andy~Andrew, Momo~Mamadou)."""
    a, b = fb_first.split(), tm_first.split()
    return any(x[0] == y[0] or SequenceMatcher(None, x, y).ratio() >= 0.6 for x in a for y in b)


def main_by_minutes(s, col):
    """Giá trị `col` (giải/CLB/vị trí) nơi cầu thủ đá nhiều phút nhất trong mùa.
    Cộng phút theo (cầu thủ, col) trước; hoà phút -> nhiều trận (MP) hơn -> xếp trước theo ABC.
    Không dùng thứ tự dòng: CSV FBref không có ngày chuyển CLB nên dòng cuối không chắc là CLB cuối mùa."""
    t = s.groupby(["fbref_id", col], as_index=False)[["Min", "MP"]].sum()
    t = t.sort_values(["fbref_id", "Min", "MP", col], ascending=[True, False, False, True])
    return t.drop_duplicates("fbref_id").set_index("fbref_id")[col]


# ---------- 1. Thống kê từng mùa (gộp cầu thủ chuyển CLB giữa mùa) ----------
SUM_COLS = ["MP", "Starts", "Min", "Gls", "Ast", "G-PK", "PK", "CrdY", "CrdR"]
info, wide = [], []
for sfx, f in STAT_FILES.items():
    s = pd.read_csv(f).rename(columns={"-9999": "fbref_id"})
    s = s[s["Player"] != "Player"]
    for c in SUM_COLS + ["Born"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    a = s.groupby("fbref_id")[SUM_COLS].sum()
    a["Comp"] = main_by_minutes(s, "Comp")
    a["Squad"] = main_by_minutes(s, "Squad")
    m90 = (a["Min"] / 90).replace(0, np.nan)
    a["GA_p90"] = ((a["Gls"] + a["Ast"]) / m90).fillna(0).round(3)
    a["Gls_p90"] = (a["Gls"] / m90).fillna(0).round(3)
    a["start_rate"] = (a["Starts"] / a["MP"].replace(0, np.nan)).fillna(0).round(3)
    a["Comp"] = a["Comp"].str.split(n=1).str[1]
    wide.append(a.add_suffix(f"_{sfx}"))
    i = s.groupby("fbref_id").agg(Player=("Player", "first"), Nation=("Nation", "first"),
                                  Born=("Born", "first"))
    i["Pos"] = main_by_minutes(s, "Pos")
    i["Squad_latest"] = a["Squad"]
    i["order"] = int(sfx)
    info.append(i.reset_index())

# thông tin cơ bản lấy từ mùa gần nhất có mặt (tối đa 24/25 -> đã biết trước 01/09/2025)
info = pd.concat(info).sort_values("order").drop_duplicates("fbref_id", keep="last").drop(columns="order")
info["Nation"] = info["Nation"].str.split().str[-1]
# Vị trí lấy từ FBref (mùa gần nhất <= 24/25) thay cho position của Transfermarkt (hồ sơ hiện tại)
POS_MAP = {"GK": "Goalkeeper", "DF": "Defender", "MF": "Midfield", "FW": "Attack"}
info["position"] = info["Pos"].str[:2].map(POS_MAP)
df = info.set_index("fbref_id").join(wide, how="left").reset_index()

# ---------- 2. Feature tổng hợp 3 mùa ----------
S = list(STAT_FILES)
for c in ["MP", "Starts", "Min"]:
    df[[f"{c}_{x}" for x in S]] = df[[f"{c}_{x}" for x in S]].fillna(0)
df["seasons_played"] = sum((df[f"Min_{x}"] > 0).astype(int) for x in S)
df["Min_total"] = sum(df[f"Min_{x}"] for x in S)
df["Gls_total"] = sum(df[f"Gls_{x}"].fillna(0) for x in S)
df["Ast_total"] = sum(df[f"Ast_{x}"].fillna(0) for x in S)
df["GA_p90_3y"] = ((df["Gls_total"] + df["Ast_total"]) / (df["Min_total"] / 90).replace(0, np.nan)).round(3)
df["Min_trend"] = df["Min_2425"] - df["Min_2324"]               # thời gian thi đấu tăng/giảm mùa gần nhất
df["GA_p90_trend"] = df["GA_p90_2425"] - df["GA_p90_2324"]
df["played_2425"] = (df["Min_2425"] > 0).astype(int)

# ---------- 3. Ghép Transfermarkt ----------
# Chỉ lấy hồ sơ không đổi theo thời gian: ngày sinh, chiều cao, chân thuận.
p = pd.read_csv(PLAYERS)
p["dob"] = pd.to_datetime(p["date_of_birth"], errors="coerce")
p["Born"] = p["dob"].dt.year
p["key"] = p["name"].map(norm)
p["last_key"] = p["last_name"].fillna("").map(norm).str.split().str[-1].fillna("")
p["first_key"] = p["first_name"].fillna("").map(norm)
prof = ["player_id", "dob", "height_in_cm", "foot"]
review_cols = ["name", "country_of_citizenship"]

df["key"] = df["Player"].map(norm)
df["last_key"] = df["key"].str.split().str[-1]
df["first_key"] = df["key"].str.split().str[:-1].str.join(" ")

# 3a. Ghép CHÍNH: tên đầy đủ chuẩn hoá + năm sinh, chỉ khi cặp này DUY NHẤT bên Transfermarkt
n_key = p.groupby(["key", "Born"])["player_id"].transform("size")
exact = df[["fbref_id", "key", "Born", "Nation"]].merge(
    p.loc[n_key == 1, ["key", "Born"] + prof + review_cols], on=["key", "Born"], how="inner")
exact["method"], exact["status"] = "exact_name_year", "accepted"

amb_exact = df[["fbref_id", "Player", "Born", "Nation", "Squad_latest", "key"]].merge(
    p.loc[n_key > 1, ["key", "Born", "player_id"] + review_cols], on=["key", "Born"])
amb_exact = amb_exact[~amb_exact["fbref_id"].isin(exact["fbref_id"])]
amb_exact["method"], amb_exact["status"] = "exact_name_year", "rejected_ambiguous_tm"

# Bảng mã quốc tịch FBref (ESP, GRE...) -> quốc tịch Transfermarkt, học từ các cặp ghép chính
#   mỗi mã nhận các quốc gia chiếm >= 20% (và >= 2 cầu thủ) -> chấp nhận cầu thủ 2 quốc tịch phổ biến
nat = exact.dropna(subset=["Nation", "country_of_citizenship"])
cnt = nat.groupby(["Nation", "country_of_citizenship"]).size()
share = cnt / cnt.groupby(level=0).transform("sum")
NATION_MAP = (cnt[(share >= 0.2) & (cnt >= 2)].reset_index()
              .groupby("Nation")["country_of_citizenship"].agg(set).to_dict())


def nation_check(code, tm_country):
    """True/False nếu so được, None nếu thiếu thông tin."""
    if pd.isna(code) or pd.isna(tm_country):
        return None
    if norm(tm_country).startswith(code.lower()):        # TOG~Togo, TUR~Turkey/Turkiye
        return True
    if code not in NATION_MAP:
        return None
    return tm_country in NATION_MAP[code]


# 3b. Ghép DỰ PHÒNG 1: bỏ họ cuối (tên kép kiểu Tây Ban Nha: "Fabián Ruiz Peña" -> "Fabián Ruiz")
short = df.loc[~df["fbref_id"].isin(exact["fbref_id"]) & (df["key"].str.count(" ") >= 2),
               ["fbref_id", "first_key", "Born", "Nation"]].rename(columns={"first_key": "key"})
short = short.merge(p.loc[n_key == 1, ["key", "Born"] + prof + review_cols], on=["key", "Born"], how="inner")
short["nation_ok"] = [nation_check(c, t) for c, t in zip(short["Nation"], short["country_of_citizenship"])]
short["method"] = "fallback_drop_last_surname"
short["status"] = np.where(short["nation_ok"] == False, "rejected_nation_mismatch",  # noqa: E712
                           "accepted_drop_last_surname")

# 3c. Ghép DỰ PHÒNG 2: họ + năm sinh (duy nhất bên TM), có kiểm tra tên riêng + quốc tịch
done = set(exact["fbref_id"]) | set(short.loc[short["status"].str.startswith("accepted"), "fbref_id"])
rest = df.loc[~df["fbref_id"].isin(done), ["fbref_id", "last_key", "first_key", "Born", "Nation"]]
n_last = p.groupby(["last_key", "Born"])["player_id"].transform("size")
fb = rest.merge(p.loc[(n_last == 1) & (p["last_key"] != ""),
                      ["last_key", "Born", "first_key"] + prof + review_cols],
                on=["last_key", "Born"], how="inner", suffixes=("", "_tm"))
fb["nation_ok"] = [nation_check(c, t) for c, t in zip(fb["Nation"], fb["country_of_citizenship"])]


def fallback_status(fb_first, tm_first, nation_ok):
    name = first_names_compatible(fb_first, tm_first)
    if nation_ok is False and name is not True:
        return "rejected_nation_mismatch"                  # vd Óscar Gil (ESP) <-> Nicolás Gil (Colombia)
    if name is True:
        return "accepted_first_name_match" if nation_ok is not False else "accepted_check_nation"
    if name is None:
        return "accepted_check_mononym"                     # FBref/TM chỉ ghi 1 tên, quốc tịch không mâu thuẫn
    if nation_ok is True and first_names_similar(fb_first, tm_first):
        return "accepted_nickname_same_nation"              # Andy <-> Andrew Robertson (cùng Scotland)
    return "rejected_first_name_mismatch"


fb["method"] = "fallback_last_name_year"
fb["status"] = [fallback_status(a, b, n) for a, b, n in zip(fb["first_key"], fb["first_key_tm"], fb["nation_ok"])]
fb = pd.concat([short, fb])

# Ghép chính nhưng quốc tịch khác -> vẫn nhận (có thể 2 quốc tịch) nhưng đưa vào danh sách kiểm tra
exact["nation_ok"] = [nation_check(c, t) for c, t in zip(exact["Nation"], exact["country_of_citizenship"])]
exact_check = exact[exact["nation_ok"] == False].assign(status="accepted_exact_check_nation")  # noqa: E712

# 3d. Gộp kết quả ghép
cand = pd.concat([exact, fb[fb["status"].str.startswith("accepted")]])[["fbref_id"] + prof + ["method"]]

# 3e. Sửa tay (nếu có file match_overrides.csv)
ov_all = pd.DataFrame(columns=["fbref_id", "player_id", "reason"])
if OVERRIDES.exists():
    ov = pd.read_csv(OVERRIDES, dtype={"fbref_id": str})
    ov_all = ov.reindex(columns=["fbref_id", "player_id", "reason"])
    cand = cand[~cand["fbref_id"].isin(ov["fbref_id"])]
    ov = ov.dropna(subset=["player_id"]).astype({"player_id": int})
    forced = ov[["fbref_id", "player_id"]].merge(p[prof], on="player_id", how="left")
    forced["method"] = "manual_override"
    cand = pd.concat([cand, forced])
    print(f"Áp dụng {len(ov)} dòng sửa tay từ {OVERRIDES.name}")

# 3f. Một player_id bị ghép cho >1 fbref_id -> không biết ai đúng, bỏ cả hai
dup = cand["player_id"].duplicated(keep=False)
dups = cand[dup].assign(status="rejected_duplicate_player_id")
cand = cand[~dup]

# File kiểm tra: mỗi dòng = 1 ứng viên TỰ ĐỘNG (auto_status, candidate_player_id), gồm ghép dự phòng
# (cả nhận lẫn loại), trường hợp mơ hồ/trùng, và mọi cầu thủ có dòng sửa tay.
# Các cột final_* cho biết cặp ghép CUỐI CÙNG sau sửa tay và sau khi bỏ player_id trùng.
base = df[["fbref_id", "Player", "Born", "Nation", "Squad_latest"]]
keep = ["fbref_id", "player_id", "status", "method", "nation_ok"] + review_cols
ov_ids = set(ov_all["fbref_id"])
exact_ov = exact[exact["fbref_id"].isin(ov_ids) & (exact["nation_ok"] != False)]  # noqa: E712
review = pd.concat([
    fb[keep], exact_check[keep], amb_exact.drop(columns=["Player", "Born", "Nation", "Squad_latest", "key"]),
    exact_ov.assign(status="accepted_exact_name_year")[keep],
    dups[["fbref_id", "player_id", "status", "method"]].merge(p[["player_id"] + review_cols], on="player_id"),
])
no_cand = sorted(ov_ids - set(review["fbref_id"]))   # sửa tay cho cầu thủ không có ứng viên tự động nào
review = pd.concat([review, pd.DataFrame({"fbref_id": no_cand, "status": "no_auto_candidate"})])
review = review.merge(base, on="fbref_id")
review = review.rename(columns={"status": "auto_status", "player_id": "candidate_player_id",
                                "name": "tm_name", "country_of_citizenship": "tm_citizenship"})

final = cand.set_index("fbref_id")
excluded = set(ov_all.loc[ov_all["player_id"].isna(), "fbref_id"])


def final_status(fid):
    if fid in final.index:
        return "matched_override" if final.at[fid, "method"] == "manual_override" else "matched_auto"
    if fid in excluded:
        return "excluded_override"
    if fid in set(dups["fbref_id"]):
        return "dropped_duplicate_player_id"
    return "unmatched"


review["final_status"] = review["fbref_id"].map(final_status)
review["final_player_id"] = review["fbref_id"].map(final["player_id"]).astype("Int64")
review["override_reason"] = review["fbref_id"].map(ov_all.set_index("fbref_id")["reason"])
review["candidate_player_id"] = review["candidate_player_id"].astype("Int64")
review = review[["auto_status", "method", "fbref_id", "Player", "Born", "Nation", "Squad_latest",
                 "candidate_player_id", "tm_name", "tm_citizenship", "nation_ok",
                 "final_status", "final_player_id", "override_reason"]].sort_values(["auto_status", "Player"])
review.to_csv(INTERIM / "match_review.csv", index=False)

print("Kết quả ghép cầu thủ FBref -> Transfermarkt:")
print(f"  ghép chính (tên + năm sinh, duy nhất bên TM): {(cand['method'] == 'exact_name_year').sum()}")
print("  Danh sách kiểm tra (số cầu thủ FBref theo trạng thái tự động -> trạng thái cuối):")
print(review.groupby(["auto_status", "final_status"])["fbref_id"].nunique()
      .to_string().replace("\n", "\n    ").join(["    ", ""]))
print(f"  -> chi tiết: {INTERIM / 'match_review.csv'}")

df = df.merge(cand.drop(columns="method"), on="fbref_id", how="inner").drop(columns=["key", "last_key", "first_key"])
df["player_id"] = df["player_id"].astype(int)
print(f"Ghép được: {len(df)} / {len(info)} cầu thủ FBref")

# ---------- 4. Giá trị thị trường ----------
v = pd.read_csv(VALUES, parse_dates=["date"]).sort_values("date")
v = v[v["player_id"].isin(df["player_id"])]


def end_of_season(year):
    """Lần định giá gần nhất trong cửa sổ cuối mùa [01/05, 15/07] của năm `year`."""
    lo, hi = pd.Timestamp(f"{year}-{END_OF_SEASON[0]}"), pd.Timestamp(f"{year}-{END_OF_SEASON[1]}")
    w = v[(v["date"] >= lo) & (v["date"] <= hi)]
    g = w.groupby("player_id").last()
    return g["market_value_in_eur"], g["date"]


df = df.set_index("player_id")
for sfx, yr in [("2223", 2023), ("2324", 2024), ("2425", 2025)]:
    df[f"mv_{sfx}"] = end_of_season(yr)[0]
df["mv_peak_before"] = v[v["date"] < PRED_DATE].groupby("player_id")["market_value_in_eur"].max()
df["mv_2526"], target_date = end_of_season(TARGET_SEASON_END_YEAR)   # TARGET
df["target_date"] = target_date
df = df.reset_index()
df["mv_growth_2425"] = (np.log1p(df["mv_2425"]) - np.log1p(df["mv_2324"])).round(3)
df["target_log_mv"] = np.log1p(df["mv_2526"])

# ---------- 5. Tuổi tại thời điểm dự đoán ----------
df["age"] = ((PRED_DATE - pd.to_datetime(df["dob"])).dt.days / 365.25).round(1)

# ---------- 6. Làm sạch & chia ----------
n0 = len(df)
df = df[df["mv_2526"].notna() & (df["Min_total"] >= 90)]
print(f"Bỏ {n0 - len(df)} cầu thủ không có định giá trong "
      f"[{TARGET_SEASON_END_YEAR}-{END_OF_SEASON[0]}, {TARGET_SEASON_END_YEAR}-{END_OF_SEASON[1]}] hoặc < 90 phút")
print("Ngày định giá target theo tháng:")
print(df["target_date"].dt.to_period("M").value_counts().sort_index().to_string())

df = df.drop(columns=["dob", "Born", "Squad_latest", "target_date"]).sort_values("Player").reset_index(drop=True)
lead = ["player_id", "fbref_id", "Player", "Nation", "Pos", "position", "foot", "age", "height_in_cm"]
tail = ["mv_2223", "mv_2324", "mv_2425", "mv_growth_2425", "mv_peak_before", "mv_2526", "target_log_mv"]
df = df[lead + [c for c in df.columns if c not in lead + tail] + tail]

bins = pd.qcut(df["target_log_mv"], 10, labels=False)
train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=bins)
train.to_csv(PROCESSED / "train.csv", index=False)
test.to_csv(PROCESSED / "test.csv", index=False)
print(f"Tổng {len(df)} cầu thủ -> train {train.shape}, test {test.shape}")
