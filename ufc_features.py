import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
from xgboost import XGBClassifier

REQUIRED_COLS = [
    "fight_id", "event_date", "fighter_id", "opp_id", "weight_class", "is_five_round", "win",
    "age", "height_in", "reach_in", "fight_mins", "opp_pre_elo",
    "sig_str_landed", "sig_str_att", "sig_str_absorbed", "sig_str_opp_att",
    "head_landed", "body_landed", "leg_landed", "kd_landed", "kd_absorbed",
    "td_landed", "td_att", "td_opp_landed", "td_opp_att", "ctrl_sec", "sub_att",
    "dist_str_att", "clinch_str_att", "ground_str_att", "r1_str_att", "r3_plus_str_att",
]

FEATURE_COLS = [
    "elo_diff", "opp_tier_diff", "age_diff", "age_div_penalty_diff", "reach_diff", "height_diff",
    "net_strike_gap_diff", "td_gap_diff", "ctrl_pct_diff", "sub_att_diff",
    "chin_risk_diff", "layoff_diff", "moved_up_diff", "style_matchup_win_diff", "ctrl_matchup_diff", "late_win_rate_diff", "cum_kd_abs_diff",
]


WEIGHT_MAP = [
    ("light heavyweight", 205.0), ("strawweight", 115.0), ("flyweight", 125.0),
    ("bantamweight", 135.0), ("featherweight", 145.0), ("lightweight", 155.0),
    ("welterweight", 170.0), ("middleweight", 185.0), ("heavyweight", 265.0),
]


def parse_weight_lbs(wc: str) -> float:
    s = str(wc).lower()
    for name, lbs in WEIGHT_MAP:
        if name in s:
            return lbs
    return 170.0


def load_and_validate_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["event_date"])
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    df = df.sort_values(["event_date", "fight_id", "fighter_id"]).reset_index(drop=True)
    # Ensure every fight_id has exactly 2 fighter rows
    counts = df["fight_id"].value_counts()
    valid_ids = counts[counts == 2].index
    return df[df["fight_id"].isin(valid_ids)].reset_index(drop=True)


def bayesian_shrink(obs_rate: pd.Series, sample_n: pd.Series,
                    prior_rate: pd.Series, prior_weight: float = 15.0) -> pd.Series:
    return (sample_n * obs_rate + prior_weight * prior_rate) / (sample_n + prior_weight)


def build_fighter_history(df_fights: pd.DataFrame, ewma_span: int = 4) -> pd.DataFrame:
    df = df_fights.sort_values(["event_date", "fight_id", "fighter_id"]).copy()
    mins = df["fight_mins"].clip(lower=1.0)

    df["slpm"] = df["sig_str_landed"] / mins
    df["slpm_att"] = df["sig_str_att"] / mins
    df["sapm"] = df["sig_str_absorbed"] / mins
    df["str_acc"] = (df["sig_str_landed"] / df["sig_str_att"].clip(lower=1)).clip(0, 1)
    df["str_def"] = (1.0 - df["sig_str_absorbed"] / df["sig_str_opp_att"].clip(lower=1)).clip(0, 1)

    df["impact_pm"] = (
        1.5 * df["head_landed"] + 1.0 * df["body_landed"] + 0.7 * df["leg_landed"] + 3.0 * df["kd_landed"]
    ) / mins
    df["kd_15m"] = (df["kd_landed"] / mins) * 15.0
    df["kd_abs_15m"] = (df["kd_absorbed"] / mins) * 15.0

    df["td_15m"] = (df["td_landed"] / mins) * 15.0
    df["td_att_15m"] = (df["td_att"] / mins) * 15.0
    df["td_acc"] = (df["td_landed"] / df["td_att"].clip(lower=1)).clip(0, 1)
    df["td_def"] = (1.0 - df["td_opp_landed"] / df["td_opp_att"].clip(lower=1)).clip(0, 1)
    df["ctrl_pct"] = (df["ctrl_sec"] / (mins * 60.0)).clip(0, 1)
    df["sub_att_15m"] = (df["sub_att"] / mins) * 15.0
    df["cardio_ratio"] = np.where(df["r1_str_att"] > 0, df["r3_plus_str_att"] / df["r1_str_att"], 1.0)

    total_att = df["sig_str_att"].clip(lower=1)
    df["dist_share"] = df["dist_str_att"] / total_att
    df["clinch_share"] = df["clinch_str_att"] / total_att
    df["ground_share"] = df["ground_str_att"] / total_att

    sos_mult = (df["opp_pre_elo"] / 1500.0).clip(0.80, 1.25)
    for col in ["slpm", "impact_pm", "kd_15m", "td_15m", "ctrl_pct", "sub_att_15m"]:
        df[f"{col}_sos"] = df[col] * sos_mult

    stat_cols = [
        "slpm", "slpm_att", "sapm", "str_acc", "str_def", "impact_pm_sos",
        "kd_15m", "kd_abs_15m", "td_15m", "td_att_15m", "td_acc", "td_def",
        "ctrl_pct", "sub_att_15m", "cardio_ratio", "dist_share", "clinch_share", "ground_share"
    ]

    df["weight_lbs"] = df["weight_class"].apply(parse_weight_lbs)
    g = df.groupby("fighter_id", group_keys=False)
    prev_lbs = g["weight_lbs"].shift(1).fillna(df["weight_lbs"])
    df["moved_up"] = (df["weight_lbs"] > prev_lbs).astype(float)
    df["moved_down"] = (df["weight_lbs"] < prev_lbs).astype(float)
    layoff_days = pd.to_datetime(df["event_date"]).groupby(df["fighter_id"]).diff().dt.days.fillna(180.0).clip(7.0, 1095.0)
    df["log_layoff"] = np.log1p(layoff_days)
    df["ring_rust_365"] = (layoff_days > 365).astype(float)
    def _ls(w):
        out, c = [], 0
        for v in w: out.append(float(c)); c = 0 if v == 1 else c + 1
        return out
    df["loss_streak"] = g["win"].transform(_ls)
    stance_s = df["stance"].astype(str).str.lower() if "stance" in df.columns else pd.Series("orthodox", index=df.index)
    df["is_southpaw"] = stance_s.str.contains("southpaw").astype(float)
    df["ufc_fights"] = g.cumcount()
    df["cum_mins"] = g["fight_mins"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    opp_c = df[["fight_id", "fighter_id", "ctrl_sec"]].rename(columns={"fighter_id": "opp_id", "ctrl_sec": "opp_ctrl_sec"})
    df = df.merge(opp_c, on=["fight_id", "opp_id"], how="left")
    df["ctrl_abs_pct"] = (df["opp_ctrl_sec"].fillna(0.0) / (df["fight_mins"] * 60.0).clip(lower=1.0)).clip(0, 1)
    df["pre_ctrl_abs_pct"] = bayesian_shrink(df.groupby("fighter_id")["ctrl_abs_pct"].transform(lambda x: x.shift(1).ewm(span=ewma_span, min_periods=1).mean()).fillna(0.15), df["cum_mins"], pd.Series(0.15, index=df.index), prior_weight=25.0)
    late = (df["fight_mins"] > 5.0).astype(float)
    lw = (df["win"] * late).groupby(df["fighter_id"]).transform(lambda x: x.shift(1).cumsum()).fillna(0.0)
    lf = late.groupby(df["fighter_id"]).transform(lambda x: x.shift(1).cumsum()).fillna(0.0)
    df["pre_late_win_rate"] = (lw + 3.0 * 0.50) / (lf + 3.0)
    df["cum_kd_abs"] = np.log1p(df.groupby("fighter_id")["kd_absorbed"].transform(lambda x: x.shift(1).cumsum()).fillna(0.0))
    days = (pd.to_datetime(df["event_date"]) - pd.Timestamp("1970-01-01")).dt.days
    df["fights_365d"] = days.groupby(df["fighter_id"]).transform(lambda x: [sum((0 < (x.iloc[i]-x.iloc[:i])) & ((x.iloc[i]-x.iloc[:i]) <= 365)) for i in range(len(x))]).astype(float)
    days = (pd.to_datetime(df["event_date"]) - pd.Timestamp("1970-01-01")).dt.days
    df["fights_365d"] = days.groupby(df["fighter_id"]).transform(lambda x: [sum((0 < (x.iloc[i]-x.iloc[:i])) & ((x.iloc[i]-x.iloc[:i]) <= 365)) for i in range(len(x))]).astype(float)
    div_priors = df.groupby("weight_class")[stat_cols].transform("median")

    for col in stat_cols:
        ewm_raw = g[col].transform(lambda s: s.shift(1).ewm(span=ewma_span, min_periods=1).mean())
        ewm_filled = ewm_raw.fillna(div_priors[col])
        df[f"pre_{col}"] = bayesian_shrink(ewm_filled, df["cum_mins"], div_priors[col], prior_weight=25.0)

    ewm_win = g["win"].transform(lambda s: s.shift(1).ewm(span=6, min_periods=1).mean()).fillna(0.50)
    df["pre_opp_tier"] = bayesian_shrink(g["opp_pre_elo"].transform(lambda s: s.shift(1).ewm(span=6, min_periods=1).mean()).fillna(1500.0), df["ufc_fights"], pd.Series(1500.0, index=df.index), prior_weight=3.0)
    df["pre_q_win_rate"] = bayesian_shrink((df["win"]*(df["opp_pre_elo"]/1500.0)).groupby(df["fighter_id"]).transform(lambda s: s.shift(1).ewm(span=6, min_periods=1).mean()).fillna(0.50), df["ufc_fights"], pd.Series(0.50, index=df.index), prior_weight=3.0)
    df["pre_win_rate"] = bayesian_shrink(ewm_win, df["ufc_fights"], pd.Series(0.50, index=df.index), prior_weight=3.0)

    m_str = df["method"].astype(str).str.upper() if "method" in df.columns else pd.Series("DEC", index=df.index)
    for col, cond, pr in [("ko_win", (df["win"]==1)&(m_str=="KO"), 0.18), ("ko_loss", (df["win"]==0)&(m_str=="KO"), 0.18), ("sub_win", (df["win"]==1)&(m_str=="SUB"), 0.10), ("sub_loss", (df["win"]==0)&(m_str=="SUB"), 0.10)]:
        ewm = cond.astype(float).groupby(df["fighter_id"]).transform(lambda x: x.shift(1).ewm(span=8, min_periods=1).mean()).fillna(pr)
        df[f"pre_{col}_rate"] = bayesian_shrink(ewm, df["ufc_fights"], pd.Series(pr, index=df.index), prior_weight=4.0)
    return df


def fit_predict_style_history(df_train_hist: pd.DataFrame, df_all_upto_test: pd.DataFrame,
                              n_clusters: int = 4) -> pd.DataFrame:
    """Fit GMM strictly on past training fights, then label clusters and vs-style win rates."""
    style_cols = [
        "pre_slpm_att", "pre_td_att_15m", "pre_dist_share",
        "pre_clinch_share", "pre_ground_share", "pre_ctrl_pct"
    ]
    scaler = StandardScaler()
    X_train_style = scaler.fit_transform(df_train_hist[style_cols].fillna(0))
    gmm = GaussianMixture(n_components=n_clusters, random_state=42)
    gmm.fit(X_train_style)

    df_out = df_all_upto_test.copy()
    X_all_style = scaler.transform(df_out[style_cols].fillna(0))
    df_out["style_cluster"] = gmm.predict(X_all_style)

    opp_styles = df_out[["fight_id", "fighter_id", "style_cluster"]].rename(
        columns={"fighter_id": "opp_id", "style_cluster": "opp_style"}
    )
    df_out = df_out.merge(opp_styles, on=["fight_id", "opp_id"], how="left")

    g_style = df_out.groupby(["fighter_id", "opp_style"], group_keys=False)
    prior_wins = g_style["win"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    prior_fights = g_style.cumcount()
    df_out["pre_win_rate_vs_opp_style"] = (prior_wins + 2.0 * 0.50) / (prior_fights + 2.0)
    return df_out


def build_matchup_matrix(df_hist: pd.DataFrame) -> pd.DataFrame:
    fighters_a = df_hist.iloc[::2].copy()
    fighters_b = df_hist.iloc[1::2].copy()
    m = fighters_a.merge(fighters_b, on=["fight_id", "event_date", "weight_class", "is_five_round"],
                         suffixes=("_A", "_B"))

    features = pd.DataFrame({
        "fight_id": m["fight_id"],
        "event_date": m["event_date"],
        "target_A_win": m["win_A"],
        "height_diff": m["height_in_A"] - m["height_in_B"],
        "reach_diff": m["reach_in_A"] - m["reach_in_B"],
        "age_diff": m["age_A"] - m["age_B"],
        "age_35_plus_diff": np.maximum(0, m["age_A"] - 34) - np.maximum(0, m["age_B"] - 34),
        "age_div_penalty_diff": np.maximum(0, m["age_A"] - np.where(m["weight_lbs_A"]<=145, 31.0, np.where(m["weight_lbs_A"]<=185, 33.0, 36.0))) - np.maximum(0, m["age_B"] - np.where(m["weight_lbs_A"]<=145, 31.0, np.where(m["weight_lbs_A"]<=185, 33.0, 36.0))),
        "ko_finish_vs_ko_vuln": (m["pre_ko_win_rate_A"]*m["pre_ko_loss_rate_B"]) - (m["pre_ko_win_rate_B"]*m["pre_ko_loss_rate_A"]),
        "sub_finish_vs_sub_vuln": (m["pre_sub_win_rate_A"]*m["pre_sub_loss_rate_B"]) - (m["pre_sub_win_rate_B"]*m["pre_sub_loss_rate_A"]),
        "exp_fights_diff": m["ufc_fights_A"] - m["ufc_fights_B"],
        "eff_strike_gap_A": m["pre_slpm_att_A"] * m["pre_str_acc_A"] * (1.0 - m["pre_str_def_B"]),
        "eff_strike_gap_B": m["pre_slpm_att_B"] * m["pre_str_acc_B"] * (1.0 - m["pre_str_def_A"]),
        "impact_sos_diff": m["pre_impact_pm_sos_A"] - m["pre_impact_pm_sos_B"],
        "reach_x_dist_diff": (m["reach_in_A"] - m["reach_in_B"]) * (m["pre_dist_share_A"] - m["pre_dist_share_B"]),
        "chin_risk_diff": (m["pre_kd_abs_15m_A"] * m["pre_kd_15m_B"]) - (m["pre_kd_abs_15m_B"] * m["pre_kd_15m_A"]),
        "td_gap_diff": (
            m["pre_td_att_15m_A"] * m["pre_td_acc_A"] * (1.0 - m["pre_td_def_B"])
            - m["pre_td_att_15m_B"] * m["pre_td_acc_B"] * (1.0 - m["pre_td_def_A"])
        ),
        "ctrl_pct_diff": m["pre_ctrl_pct_A"] - m["pre_ctrl_pct_B"],
        "ctrl_matchup_diff": (m["pre_ctrl_pct_A"]*m["pre_ctrl_abs_pct_B"]) - (m["pre_ctrl_pct_B"]*m["pre_ctrl_abs_pct_A"]),
        "late_win_rate_diff": m["pre_late_win_rate_A"] - m["pre_late_win_rate_B"],
        "cum_kd_abs_diff": m["cum_kd_abs_A"] - m["cum_kd_abs_B"],
        "sub_att_diff": m["pre_sub_att_15m_A"] - m["pre_sub_att_15m_B"],
        "five_round_cardio_diff": m["is_five_round"] * (m["pre_cardio_ratio_A"] - m["pre_cardio_ratio_B"]),
        "cardio_diff": m["pre_cardio_ratio_A"] - m["pre_cardio_ratio_B"],
        "fights_365d_diff": m["fights_365d_A"] - m["fights_365d_B"],
        "cardio_diff": m["pre_cardio_ratio_A"] - m["pre_cardio_ratio_B"],
        "fights_365d_diff": m["fights_365d_A"] - m["fights_365d_B"],
        "style_matchup_win_diff": m["pre_win_rate_vs_opp_style_A"] - m["pre_win_rate_vs_opp_style_B"],
        "elo_diff": m["opp_pre_elo_B"] - m["opp_pre_elo_A"],
        "opp_tier_diff": m["pre_opp_tier_A"] - m["pre_opp_tier_B"],
        "q_win_rate_diff": m["pre_q_win_rate_A"] - m["pre_q_win_rate_B"],
        "win_rate_diff": m["pre_win_rate_A"] - m["pre_win_rate_B"],
        "moved_up_diff": m["moved_up_A"] - m["moved_up_B"],
        "moved_down_diff": m["moved_down_A"] - m["moved_down_B"],
        "layoff_diff": m["log_layoff_A"] - m["log_layoff_B"],
        "ring_rust_365_diff": m["ring_rust_365_A"] - m["ring_rust_365_B"],
        "loss_streak_diff": m["loss_streak_A"] - m["loss_streak_B"],
        "open_stance_edge": (m["is_southpaw_A"] * (1.0 - m["is_southpaw_B"])) - (m["is_southpaw_B"] * (1.0 - m["is_southpaw_A"])),
    })
    features["net_strike_gap_diff"] = features["eff_strike_gap_A"] - features["eff_strike_gap_B"]
    if "method_A" in m.columns:
        features["method"] = m["method_A"]
    return features


def walk_forward_train_and_eval(df_fights: pd.DataFrame, min_train_events: int = 10,
                                lr_weight: float = 0.6, lookback_years: int = 5) -> pd.DataFrame:
    if lookback_years and len(df_fights) > 500:
        cut = pd.to_datetime(df_fights["event_date"]).max() - pd.DateOffset(years=lookback_years)
        df_fights = df_fights[pd.to_datetime(df_fights["event_date"]) >= cut].reset_index(drop=True)
    df_hist = build_fighter_history(df_fights)
    event_dates = np.sort(df_hist["event_date"].unique())
    if len(event_dates) <= min_train_events:
        raise ValueError("Not enough unique event dates for walk-forward validation.")

    oof_raw_probs, oof_targets, oof_records = [], [], []

    step = 10
    for i in range(min_train_events, len(event_dates), step):
        cutoff_start = event_dates[i]
        cutoff_end = event_dates[min(i + step - 1, len(event_dates) - 1)]
        train_slice = df_hist[df_hist["event_date"] < cutoff_start]
        upto_test_slice = df_hist[df_hist["event_date"] <= cutoff_end]

        clustered = fit_predict_style_history(train_slice, upto_test_slice)
        matchups = build_matchup_matrix(clustered)

        train_m = matchups[matchups["event_date"] < cutoff_start]
        test_m = matchups[(matchups["event_date"] >= cutoff_start) & (matchups["event_date"] <= cutoff_end)]
        print(f"Evaluating events {i}/{len(event_dates)} ({pd.Timestamp(cutoff_start).date()} -> {pd.Timestamp(cutoff_end).date()})...", flush=True)
        if test_m.empty or train_m["target_A_win"].nunique() < 2:
            continue

        X_train, y_train = train_m[FEATURE_COLS].fillna(0), train_m["target_A_win"].values
        X_test, y_test = test_m[FEATURE_COLS].fillna(0), test_m["target_A_win"].values

        lr_model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ])
        xgb_model = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=42
        )

        lr_model.fit(X_train, y_train)
        xgb_model.fit(X_train, y_train)

        p_raw = lr_weight * lr_model.predict_proba(X_test)[:, 1] + (1.0 - lr_weight) * xgb_model.predict_proba(X_test)[:, 1]

        # Platt scaling (smooths extreme tails better than IsotonicRegression in MMA)
        if len(oof_raw_probs) >= 40 and len(np.unique(oof_targets)) == 2:
            platt = LogisticRegression(C=1.0)
            platt.fit(np.array(oof_raw_probs).reshape(-1, 1), np.array(oof_targets))
            p_cal = platt.predict_proba(p_raw.reshape(-1, 1))[:, 1]
        else:
            p_cal = p_raw

        oof_raw_probs.extend(p_raw.tolist())
        oof_targets.extend(y_test.tolist())

        for fid, dt, y_true, pr, pc in zip(test_m["fight_id"], test_m["event_date"], y_test, p_raw, p_cal):
            oof_records.append({
                "fight_id": fid, "event_date": dt,
                "actual_A_win": int(y_true), "raw_prob_A": pr, "cal_prob_A": pc
            })

    res = pd.DataFrame(oof_records)
    print(f"Walk-forward fights evaluated: {len(res)}")
    print(f"Log Loss (Calibrated): {log_loss(res['actual_A_win'], res['cal_prob_A']):.4f}")
    print(f"Brier Score:           {brier_score_loss(res['actual_A_win'], res['cal_prob_A']):.4f}")
    print(f"Accuracy:              {accuracy_score(res['actual_A_win'], res['cal_prob_A'] >= 0.5):.4f}")
    return res


def evaluate_market_edge(model_prob_a: float, dec_odds_a: float, dec_odds_b: float,
                         min_edge: float = 0.04, kelly_fraction: float = 0.25,
                         model_weight: float = 0.70, ufc_fights_a: int = 4, ufc_fights_b: int = 4) -> dict:
    raw_a, raw_b = 1.0 / dec_odds_a, 1.0 / dec_odds_b
    no_vig_a = raw_a / (raw_a + raw_b)
    blend_a = model_weight * model_prob_a + (1.0 - model_weight) * no_vig_a
    edge_a = blend_a - no_vig_a
    b = dec_odds_a - 1.0
    full_kelly = max(0.0, (b * blend_a - (1.0 - blend_a)) / b)
    scale = max(0.35, min(1.0, min(ufc_fights_a, ufc_fights_b) / 4.0))
    ok = (edge_a >= min_edge) and (min(ufc_fights_a, ufc_fights_b) >= 3) and (abs(model_prob_a - no_vig_a) <= 0.25)
    stake_pct = min(0.03, full_kelly * kelly_fraction * scale) if ok else 0.0
    return {
        "no_vig_prob_A": round(no_vig_a, 4),
        "edge_A": round(edge_a, 4),
        "bet_signal": ok,
        "kelly_stake_pct": round(stake_pct * 100, 2),
    }


def generate_synthetic_fights(n_fights: int = 240) -> pd.DataFrame:
    """Creates a synthetic dataset so you can test the pipeline before loading a real CSV."""
    rng = np.random.default_rng(42)
    rows = []
    dates = pd.date_range("2022-01-01", periods=24, freq="ME")
    for f_idx in range(n_fights):
        dt = dates[f_idx // 10]
        f1, f2 = f"F_{rng.integers(1, 45)}", f"F_{rng.integers(1, 45)}"
        while f2 == f1:
            f2 = f"F_{rng.integers(1, 45)}"
        mins = float(rng.choice([15.0, 25.0], p=[0.85, 0.15]))
        win_a = int(rng.random() < 0.52)
        for fid, oid, w in [(f1, f2, win_a), (f2, f1, 1 - win_a)]:
            att = int(rng.integers(40, 160))
            landed = int(att * rng.uniform(0.35, 0.58))
            opp_att = int(rng.integers(40, 160))
            absorbed = int(opp_att * rng.uniform(0.35, 0.55))
            rows.append({
                "fight_id": f"FIGHT_{f_idx:04d}", "event_date": dt,
                "fighter_id": fid, "opp_id": oid, "weight_class": "Lightweight",
                "is_five_round": int(mins == 25.0), "win": w,
                "age": float(rng.uniform(24, 38)), "height_in": float(rng.uniform(68, 74)),
                "reach_in": float(rng.uniform(69, 77)), "fight_mins": mins,
                "opp_pre_elo": float(rng.uniform(1350, 1680)),
                "sig_str_landed": landed, "sig_str_att": att,
                "sig_str_absorbed": absorbed, "sig_str_opp_att": opp_att,
                "head_landed": int(landed * 0.6), "body_landed": int(landed * 0.2),
                "leg_landed": int(landed * 0.2), "kd_landed": int(rng.poisson(0.3)),
                "kd_absorbed": int(rng.poisson(0.25)), "td_landed": int(rng.integers(0, 5)),
                "td_att": int(rng.integers(1, 9)), "td_opp_landed": int(rng.integers(0, 4)),
                "td_opp_att": int(rng.integers(1, 8)), "ctrl_sec": float(rng.uniform(0, 360)),
                "sub_att": int(rng.integers(0, 3)), "dist_str_att": int(att * 0.7),
                "clinch_str_att": int(att * 0.15), "ground_str_att": int(att * 0.15),
                "r1_str_att": int(att * 0.38), "r3_plus_str_att": int(att * 0.28),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Path to UFC fight-by-fight CSV")
    args = parser.parse_args()

    fights_df = load_and_validate_csv(args.csv) if args.csv else generate_synthetic_fights()
    results = walk_forward_train_and_eval(fights_df)
    print("\nSample predictions:")
    print(results.head())
    print("\nSample bet check:", evaluate_market_edge(results["cal_prob_A"].iloc[0], 1.85, 2.00))
