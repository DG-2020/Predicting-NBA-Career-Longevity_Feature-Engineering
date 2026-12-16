# 🏀 20 Raw Columns In, 10 Model-Ready Features Out: Predicting NBA Career Longevity

> **Better predictions start before the first `.fit()`.**
> This notebook takes 1,340 NBA players and prepares their stats to answer one question: **who will last at least five years in the league?**

## The question

NBA managers and coaches want to know which players are likely to thrive under professional pressure and help a team succeed over time. The target is `target_5yrs`: **1** if a player's career lasted at least five years, **0** otherwise. In this dataset, **62% of players are class 1 and 38% are class 0**, so no resampling is needed.

This notebook covers feature engineering only. No model is trained yet.

## The transformation

| | Before | After |
|:---|:---|:---|
| **Shape** | 1,340 rows × 21 columns | 1,340 rows × 11 columns (10 features + target) |
| **Player identity** | `name` | Removed |
| **Raw shot and rebound counts** | `fgm`, `fga`, `3p_made`, `3pa`, `ftm`, `fta`, `oreb`, `dreb` | Removed in favour of `fg`, `3p`, `ft`, `reb` |
| **Volume stats** | `gp`, `min`, `pts` | Combined into `Total_Points` and `Efficiency` |
| **Categorical columns** | 1 (`name`) | 0, so no encoding is needed |

## Four decisions worth a look

1. **Drop `name`.** It doesn't help determine career length, and predicting careers from names is neither fair nor ethical.
2. **Prefer percentages to counts.** `fg`, `3p` and `ft` account for both makes and attempts, so players can be compared meaningfully.
3. **Use total rebounds.** `reb` already includes `oreb` and `dreb`.
4. **Build two new signals.**
   - `Total_Points = gp × pts`: total points across the games played
   - `Efficiency = Total_Points / (min × gp)`: points per minute

## The pipeline in one chain

```python
import pandas as pd

data: pd.DataFrame = pd.read_csv("nba-players.csv", index_col=0)

SELECTED: list[str] = [
    "gp", "min", "pts", "fg", "3p", "ft",
    "reb", "ast", "stl", "blk", "tov", "target_5yrs",
]

extracted_data: pd.DataFrame = (
    data[SELECTED]
    .assign(
        Total_Points=lambda d: d["gp"] * d["pts"],
        Efficiency=lambda d: d["Total_Points"] / (d["min"] * d["gp"]),
    )
    .drop(columns=["gp", "pts", "min"])
)

extracted_data.to_csv("Extracted_NBA_Players_Data.csv", index=False)
```

Reload the exported file with `pd.read_csv("Extracted_NBA_Players_Data.csv")`. Passing `index_col=0` would turn `fg` into the index and silently drop it from the features.

## Data checks

- 1,340 rows and 21 columns: 18 float, 2 integer and 1 string (`name`)
- No missing values in any column
- Target split: 62.0% class 1, 38.0% class 0

## Limitations

- Exploratory analysis is light: types, missing values and class balance only.
- `Efficiency` is equal to points per minute, because `gp` cancels out. It is a ratio of two existing columns, so whether it adds signal is still a hypothesis.
- `gp`, `pts` and `min` are dropped after extraction. A model could be tested with them kept.
- `Efficiency` divides by `min × gp`, so check for zero denominators: `(data["min"] * data["gp"]).eq(0).sum()`.
- Check for duplicate players and doubtful labels: `data.duplicated(subset=["name", "gp"]).sum()`.
- Period covered by the stats: [confirm in the data source].

## Next steps

- Stratified train/test split; fit any scaler on the training split only
- Baselines: Gaussian Naive Bayes and logistic regression (check VIF, since `Total_Points` and `Efficiency` share inputs), then tree ensembles
- Evaluate with ROC-AUC, the precision-recall curve, F1 and Cohen's kappa
- Feature importances to see whether the two new features earn their place

## Run it

```bash
pip install pandas jupyter
jupyter notebook Perform_Feature-Engineering.ipynb
```

Put `nba-players.csv` in the same folder as the notebook.

```text
├── Perform_Feature-Engineering.ipynb
├── nba-players.csv                    # add only if the licence allows
├── Extracted_NBA_Players_Data.csv     # output of the notebook
└── README.md
```
