import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
from xgboost import XGBClassifier

from ufc_features import (
    FEATURE_COLS,
    load_and_validate_csv,
    build_fighter_history,
    fit_predict_style_history,
    build_matchup_matrix,
)

PRUNED_COLS = [
    c for c in FEATURE_COLS
    if c not in {"impact_sos_diff", "eff_strike_gap_A", "eff_strike_gap_B", "win_rate_diff"}
]

CORE_COLS = [
    "elo_diff", "age_diff", "age_35_plus_diff", "reach_diff", "height_diff",
    "net_strike_gap_diff", "td_gap_diff", "ctrl_pct_diff", "sub_att_diff",
    "chin_risk_diff", "layoff_diff", "style_matchup_win_diff",
]


def prepare_folds(df_fights: pd.DataFrame, min_train_events: int = 10, step: int = 15):
    df_hist = build_fighter_history(df_fights)
    event_dates = np.sort(df_hist["event_date"].unique())
    folds = []
    print("Preparing walk-forward folds (runs once)...", flush=True)
    for i in range(min_train_events, len(event_dates), step):
        c_start = event_dates[i]
        c_end = event_dates[min(i + step - 1, len(event_dates) - 1)]
        tr_slice = df_hist[df_hist["event_date"] < c_start]
        up_slice = df_hist[df_hist["event_date"] <= c_end]
        matchups = build_matchup_matrix(fit_predict_style_history(tr_slice, up_slice))
        tr_m = matchups[matchups["event_date"] < c_start]
        te_m = matchups[(matchups["event_date"] >= c_start) & (matchups["event_date"] <= c_end)]
        if not te_m.empty and tr_m["target_A_win"].nunique() == 2:
            folds.append((tr_m, te_m))
    print(f"Prepared {len(folds)} chronological folds.\n", flush=True)
    return folds


def eval_combo(folds, cols: list[str], lr_weights: list[float]) -> list[dict]:
    # Fit LR and XGB once per fold, then score all blend weights
    fold_preds = []
    for tr_m, te_m in folds:
        X_tr, y_tr = tr_m[cols].fillna(0), tr_m["target_A_win"].values
        X_te, y_te = te_m[cols].fillna(0), te_m["target_A_win"].values

        lr = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=42))])
        xgb = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=42)
        lr.fit(X_tr, y_tr)
        xgb.fit(X_tr, y_tr)
        fold_preds.append((lr.predict_proba(X_te)[:, 1], xgb.predict_proba(X_te)[:, 1], y_te))

    out = []
    for w in lr_weights:
        oof_raw, oof_y, cal_p = [], [], []
        for p_lr, p_xgb, y_te in fold_preds:
            p_raw = w * p_lr + (1.0 - w) * p_xgb
            if len(oof_raw) >= 40 and len(np.unique(oof_y)) == 2:
                platt = LogisticRegression(C=1.0).fit(np.array(oof_raw).reshape(-1, 1), np.array(oof_y))
                p_cal = platt.predict_proba(p_raw.reshape(-1, 1))[:, 1]
            else:
                p_cal = p_raw
            oof_raw.extend(p_raw.tolist())
            oof_y.extend(y_te.tolist())
            cal_p.extend(p_cal.tolist())

        y_arr, p_arr = np.array(oof_y), np.array(cal_p)
        out.append({
            "n_feats": len(cols),
            "lr_weight": w,
            "xgb_weight": round(1.0 - w, 2),
            "log_loss": log_loss(y_arr, p_arr),
            "brier": brier_score_loss(y_arr, p_arr),
            "accuracy": accuracy_score(y_arr, p_arr >= 0.5),
        })
    return out


if __name__ == "__main__":
    df = load_and_validate_csv("ufc_fights_10y.csv")
    folds = prepare_folds(df)
    weights = [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]

    results = []
    for label, cols in [("All 22", FEATURE_COLS), ("Pruned 18", PRUNED_COLS), ("Core 12", CORE_COLS)]:
        print(f"Testing {label} ({len(cols)} features)...", flush=True)
        for row in eval_combo(folds, cols, weights):
            row["feature_set"] = label
            results.append(row)

    res_df = pd.DataFrame(results).sort_values("log_loss").reset_index(drop=True)
    print("\n=== TUNING LEADERBOARD (Sorted by Walk-Forward Log Loss) ===")
    print(res_df[["feature_set", "n_feats", "lr_weight", "xgb_weight", "log_loss", "brier", "accuracy"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"
    ))
