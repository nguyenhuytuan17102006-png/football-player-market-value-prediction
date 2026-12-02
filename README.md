# Football Player Market Value Prediction Using Multi-Season Performance Data

## Project Overview

This project predicts a football player's end-of-season 2025/26 market value from information available on **1 September 2025**.

- **Players:** players who appeared in the top five European leagues (Premier League, La Liga, Serie A, Bundesliga, Ligue 1) in 2022/23–2024/25.
- **Features:**
  - FBref performance statistics for 2022/23, 2023/24 and 2024/25 (minutes, starts, goals, assists, cards, per-90 rates, league, multi-season aggregates and trends).
  - Allowed profile attributes: age on 1 September 2025, height, preferred foot, and position from FBref.
  - Transfermarkt valuation history dated before the prediction date.
- **Target (`mv_2526`):** the latest Transfermarkt valuation dated between **1 May 2026 and 15 July 2026**. The valuation data currently ends on **12 June 2026**, so in practice every target date falls in May or June 2026.
- **Training label:** `target_log_mv = log1p(mv_2526)`. Predictions are converted back to euros with `expm1`.
- **Excluded from the features:** both `target_log_mv` and `mv_2526`.
- **Models compared:** Ridge, Random Forest, XGBoost and LightGBM, inside a scikit-learn `Pipeline`. The best model by cross-validation is then tuned with `RandomizedSearchCV`.

## Key Results

### Test set (514 players)

The final model is a tuned Random Forest. "Previous-season price" is a baseline that predicts the 2024/25 end-of-season value unchanged.

| Model / feature set | R² (log) | RMSE (log) | MAE (million €) | Median absolute percentage error (%) |
|---|---|---|---|---|
| Full features | **0.876** | **0.501** | **3.741** | 27.679% |
| Price history + profile | 0.871 | 0.511 | 3.764 | **27.649%** |
| Without price history | 0.659 | 0.830 | 6.273 | 49.703% |
| Previous-season-price baseline | 0.787 | 0.656 | 4.561 | 40.000% |

- **Against the baseline:** the full-feature model lowers MAE by about **18.0%** (3.741 vs 4.561 million €).
- **Full features vs price history + profile:** the full model is only slightly better on R², RMSE and MAE, and essentially tied on median absolute percentage error.
- **Reading R²:** it is the coefficient of determination on the log scale. R² = 0.876 does **not** mean "87.6% accuracy".
- **Reduced feature sets:** these two rows reuse the hyperparameters tuned for the full feature set and were not tuned separately.

![Actual vs predicted values on the test set (log scale)](reports/figures/actual_vs_pred_log.png)

### Model comparison (5-fold CV on the training set, full features, before tuning)

| Model | R² | R² std across folds | RMSE (log) |
|---|---|---|---|
| Random Forest | 0.8588 | 0.0186 | 0.5298 |
| LightGBM | 0.8541 | 0.0167 | 0.5390 |
| XGBoost | 0.8538 | 0.0178 | 0.5391 |
| Ridge | 0.7194 | 0.0355 | 0.7471 |

![Cross-validated R² by model](reports/figures/model_r2_cv.png)

### Feature importance

![Top 10 features by permutation importance](reports/figures/feature_importance_top10.png)

- **How it was measured:** permutation importance on the test set.
- **Ranking:** `mv_2425` (the 2024/25 end-of-season value) has the highest importance, followed by `age` and `mv_2324`.
- **Correlated features:** the price-history columns are strongly correlated with each other, so their individual scores should be read with care.
- **No causal claims:** permutation importance describes how this model uses the features. It does not show a causal relationship.

## Installation and Usage

Verified with Python 3.14.7 and scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.3, matplotlib 3.11.2, seaborn 0.13.2, xgboost 3.4.1, lightgbm 4.7.0 and joblib 1.6.0.

```bash
python -m pip install -r requirements.txt
python src/build_dataset.py
python src/train_model.py
```

Project layout:

```
player-market-value/
├── data/
│   ├── raw/          # original downloads, never edited by hand
│   ├── manual/       # hand-edited files (match_overrides.csv), always committed
│   ├── interim/      # intermediate files for checking (match_review.csv)
│   └── processed/    # model input (train.csv, test.csv)
├── src/
│   ├── build_dataset.py
│   └── train_model.py
├── models/           # best_model.joblib
├── reports/          # figures/ and test_predictions.csv
├── requirements.txt
└── README.md
```

Place these input files in `data/raw/`:

| File | Content |
|---|---|
| `stats_22_23.csv`, `stats_23_24.csv`, `stats_24_25.csv` | FBref standard statistics per season |
| `players.csv` | Transfermarkt player profiles |
| `player_valuations.csv` | Transfermarkt valuation history |

`data/raw/stats_25_26.csv` (FBref statistics for 2025/26) is included **for reference only**. The pipeline does not read it: 2025/26 statistics are not available on the prediction date (1 September 2025), so using them would leak information from the target season.

`data/manual/match_overrides.csv` (columns `fbref_id,player_id`, plus an optional `reason` column that is copied to `override_reason` in `match_review.csv`) forces a match; leave `player_id` empty to exclude a player. The repository version contains the 27 manual corrections described under [Player matching](#player-matching-fbref--transfermarkt).

Outputs:

| Output | Produced by | Description |
|---|---|---|
| `data/processed/train.csv`, `data/processed/test.csv` | `src/build_dataset.py` | Modeling dataset, one row per player |
| `data/interim/match_review.csv` | `src/build_dataset.py` | Automatic match candidates that need review, with the final match after manual overrides |
| `reports/figures/` | `src/train_model.py` | The three figures used in this README |
| `models/best_model.joblib` | `src/train_model.py` | Fitted pipeline and its feature list |
| `reports/test_predictions.csv` | `src/train_model.py` | Actual and predicted values for the test set |

`src/train_model.py` calls `plt.show()` after each chart. With an interactive Matplotlib backend, the script waits until each chart window is closed before it continues. To run it without opening windows, set the environment variable `MPLBACKEND=Agg`; the README figures are still saved to `reports/figures/`.

## Dataset and Evaluation Design

### Dataset and split

- **Rows:** one row per player, 2,569 players in total (2,055 train, 514 test).
- **Split:** random 80/20 split by player, stratified by target-value decile, `random_state=42`. No `player_id` appears in both train and test.
- **Target season:** train and test both use the 2025/26 target.

### Model selection

- **Cross-validation:** hyperparameter search is performed on the training set using 5-fold cross-validation. The held-out test set is used for reporting final metrics and diagnostic analyses.
- **Preprocessing:** done inside a `Pipeline`, so it is fitted within each CV fold. Numeric columns use median imputation and standardisation; categorical columns use most-frequent imputation and one-hot encoding.

### Scope of the evaluation

This setup measures generalisation to **unseen players within the same target season**. It is not yet a test of generalisation to a future season.

### Features excluded for timing reasons

Some Transfermarkt profile fields reflect the profile when the data was collected, and their recording dates cannot be verified. They are excluded so that features are limited to information plausibly available on 1 September 2025:
- `international_caps`, `international_goals`
- `contract_expiration_date`
- Transfermarkt `position` / `sub_position`

Two related choices:
- **Height and preferred foot** are kept on the assumption that they are relatively stable. This assumption is weaker for young players.
- **Position** comes from FBref's most recent season up to 2024/25. For players with more than one club that season, it is the position listed for the club where they played the most minutes.

### Data sources

- **Performance statistics:** FBref "Big 5 European Leagues – Standard Stats" player tables, exported as CSV (one file per season):
  - 2022/23: https://fbref.com/en/comps/Big5/2022-2023/stats/players/2022-2023-Big-5-European-Leagues-Stats
  - 2023/24: https://fbref.com/en/comps/Big5/2023-2024/stats/players/2023-2024-Big-5-European-Leagues-Stats
  - 2024/25: https://fbref.com/en/comps/Big5/2024-2025/stats/players/2024-2025-Big-5-European-Leagues-Stats
- **Player profiles and valuations:** Transfermarkt data from the Kaggle dataset "Football Data from Transfermarkt" (`players.csv`, `player_valuations.csv`): https://www.kaggle.com/datasets/davidcariboo/player-scores. It is built from the open-source scraper at https://github.com/dcaribou/transfermarkt-datasets.
- **Download date:** the original download date was not recorded. The Kaggle dataset is updated regularly, so a later download will contain newer valuations and may give slightly different results.

## Data Preparation

All rules below are implemented in `src/build_dataset.py`.

### Season statistics

1. **Mid-season transfers:** rows for players who changed club during a season are summed into a single season record. The season's league (`Comp_*`), club (`Squad_*`) and position are the ones where the player played the most minutes, with minutes summed per league, club or position first. Ties go to the value with more matches played, then to alphabetical order. Row order is not used, because the FBref table has no transfer dates, so the last row is not necessarily the club at the end of the season.
2. **Per-player record:** seasons are joined horizontally (`_2223`, `_2324`, `_2425` suffixes), then multi-season aggregates and trends are added.
3. **Minimum playing time:** players with fewer than 90 minutes across the three seasons are dropped.

### Name normalisation

Names are lowercased, accents are removed with Unicode NFKD, and letters NFKD cannot decompose (for example `ł`, `đ`, `ø`, `ß`) are transliterated. Hyphens become spaces, and apostrophes and other non-letter characters are removed.

### Player matching (FBref → Transfermarkt)

1. **Primary match:** normalised full name plus birth year, accepted only when that pair is unique in Transfermarkt. If several Transfermarkt players share the same name and birth year, the player is excluded unless resolved by a manual override.
2. **Fallback 1:** for names with three or more parts, drop the final surname (for example, a two-part Spanish surname) and match the remaining name plus birth year (unique in Transfermarkt). The match is rejected if the nationality contradicts.
3. **Fallback 2:** surname plus birth year, unique in Transfermarkt. The FBref nation code is compared with Transfermarkt citizenship, using a mapping learned from primary matches. A candidate is accepted when:
   - **First names are compatible:** identical, or one is a prefix of the other (at least 3 letters). These are accepted even if the nationality contradicts, and flagged for review.
   - **One side has no first name** (mononym) and the nationality does not contradict.
   - **First names differ** but look like a nickname or transliteration (same initial letter or string similarity ≥ 0.6) and the nationality agrees.
   - All other candidates are rejected.
4. **Manual overrides:** rows in `match_overrides.csv` replace the automatic match for that FBref player.
5. **Conflicts:** if one Transfermarkt `player_id` is matched to more than one FBref player, all of those matches are dropped. This check runs after manual overrides.
6. **Manual review:** `match_review.csv` lists all fallback candidates (accepted and rejected), ambiguous names, duplicate `player_id` conflicts, primary matches whose nationality contradicts, and every player with a manual override. Primary matches with contradicting nationality are kept, since they may be dual nationals. Each row is one automatic candidate:
   - `auto_status`, `candidate_player_id`: the automatic rule's decision and the Transfermarkt player it proposed, before manual overrides.
   - `final_status`, `final_player_id`: the match actually used after manual overrides and the duplicate check (`matched_auto`, `matched_override`, `excluded_override`, `dropped_duplicate_player_id` or `unmatched`).
   - `override_reason`: the reason given in `match_overrides.csv`, if any.

   For example, a row with `auto_status = rejected_ambiguous_tm` and `final_status = matched_override` is a name the rules could not resolve and that was matched by hand.

**Club cross-check and manual corrections.** Matched pairs were checked against an independent signal: whether the player's FBref club in some season from 2022/23 to 2024/25 corresponds to a club in the player's Transfermarkt valuation history for that season. The mapping from FBref club names to Transfermarkt clubs was learned from the matched pairs. Of 2,677 checked pairs, 2,600 agreed on club. The other 77 were reviewed by hand:
- Most were youth or reserve teams (for example "Chelsea FC U21" for Chelsea) or club-name variants, so the matches were kept.
- 3 were wrong matches and were corrected in `match_overrides.csv`: Emerson (Tottenham/Milan, now Emerson Royal), Bilal Brahimi (Nice/Brest, now Billal Brahimi) and Henrique (Lyon/Valladolid, now Henrique Silva).

Rejected candidates in `match_review.csv` were checked the same way. When the club history clearly identified the player, they were added to `match_overrides.csv`: all 12 ambiguous names (for example the two players named Vitinha born in 2000) and 12 nickname cases (for example "Chimy" Ávila and "Taty" Castellanos). The remaining rejections (one unverifiable first-name mismatch and three nationality mismatches) were left excluded.

With these 27 overrides, 4,175 of 4,337 FBref players are matched, 4,017 of them by the primary rule. These checks reduce wrong matches but do not guarantee that every match is correct, especially for youth players with little Transfermarkt history.

### Valuation dates

- **Target and seasonal prices:** `mv_2526` and the seasonal price features `mv_2223`, `mv_2324` and `mv_2425` all use the same end-of-season window: the latest valuation dated between 1 May and 15 July of the season's final year.
- **Peak price:** `mv_peak_before` is the highest valuation dated before 1 September 2025.
- **Missing target:** players with no valuation in the 2026 target window are dropped.

## Limitations

- **Large errors for some players:** errors can be large, especially for players whose value changed sharply during 2025/26. Such changes may be difficult to predict from the limited information available at the prediction date.
- **Price history dominates:** previous valuations account for most of the predictive power. In the current experiment, basic performance statistics add only a small improvement in R², RMSE and MAE once price history is included, and no improvement in median absolute percentage error.
- **Limited statistics:** goals and assists say little about goalkeeper and defender performance.
- **Possible sample bias:** players without a valuation in the target window are excluded.
- **Single target season:** the model has not been validated on a new target season.
