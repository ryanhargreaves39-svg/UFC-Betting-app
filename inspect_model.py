import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from ufc_features import (
    FEATURE_COLS,
    load_and_validate_csv,
    build_fighter_history,
    fit_predict_style_history,
    build_matchup_matrix,
    walk_forward_train_and_eval,
)


def inspect_feature_importance(df_fights: pd.DataFrame) -> None:
    df_hist = build_fighter_history(df_fights)
    clustered = fit_predict_style_history(df_hist, df_hist)
    matchups = build_matchup_matrix(clustered)

    X = matchups[FEATURE_COLS].fillna(0)
    y = matchups["target_A_win"].values

    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
    ])
    xgb = XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=42
    )

    lr_pipe.fit(X, y)
    xgb.fit(X, y)

    imp_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "lr_std_coef": lr_pipe.named_steps["lr"].coef_[0],
        "xgb_importance": xgb.feature_importances_,
    })
    imp_df["abs_lr"] = imp_df["lr_std_coef"].abs()
    imp_df = imp_df.sort_values("xgb_importance", ascending=False).drop(columns=["abs_lr"])

    print("\n=== FEATURE IMPORTANCE (Full 10y Fit) ===")
    print(imp_df.to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) >= 0 else f"{v:.4f}"))


def inspect_calibration(oof_df: pd.DataFrame, n_bins: int = 10) -> None:
    df = oof_df.copy()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df["bin"] = pd.cut(df["cal_prob_A"], bins=bins, include_lowest=True)

    cal = df.groupby("bin", observed=False).agg(
        fights=("actual_A_win", "count"),
        mean_pred=("cal_prob_A", "mean"),
        actual_win_rate=("actual_A_win", "mean"),
    ).reset_index()
    cal["gap"] = cal["actual_win_rate"] - cal["mean_pred"]

    valid = cal[cal["fights"] > 0]
    ece = (valid["fights"] * valid["gap"].abs()).sum() / valid["fights"].sum()

    print("\n=== OUT-OF-SAMPLE CALIBRATION RELIABILITY ===")
    print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nExpected Calibration Error (ECE): {ece:.4f}")


if __name__ == "__main__":
    fights_df = load_and_validate_csv("ufc_fights_10y.csv")
    oof_results = walk_forward_train_and_eval(fights_df)
    inspect_feature_importance(fights_df)
    inspect_calibration(oof_results)
