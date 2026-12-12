import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from ufc_features import (
    FEATURE_COLS, load_and_validate_csv, build_fighter_history,
    fit_predict_style_history, build_matchup_matrix, walk_forward_train_and_eval, evaluate_market_edge,
)

CACHE_FILE = Path("ufc_model_cache.joblib")

LOG_FILE = Path("bet_log.csv")


def log_bet_if_signal(fa: str, fb: str, pa: float, pb: float, da: float, db: float, ea: dict, eb: dict) -> None:
    picks = []
    if ea["bet_signal"]:
        picks.append((fa, fb, pa, ea["no_vig_prob_A"], da, ea["edge_A"], ea["kelly_stake_pct"]))
    if eb["bet_signal"]:
        picks.append((fb, fa, pb, eb["no_vig_prob_A"], db, eb["edge_A"], eb["kelly_stake_pct"]))
    if not picks:
        return

    today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
    cols = [
        "date", "matchup", "bet_fighter", "opponent", "model_prob", "no_vig_prob",
        "odds_taken_dec", "edge_pct", "kelly_stake_pct", "closing_odds_dec", "opp_closing_odds_dec", "won"
    ]
    df_log = pd.read_csv(LOG_FILE) if LOG_FILE.exists() else pd.DataFrame(columns=cols)
    matchup = f"{fa} vs {fb}"

    for bf, opp, mp, nvp, odds_d, edge, stake in picks:
        exists = ((df_log["date"] == today_str) & (df_log["bet_fighter"] == bf) & (df_log["matchup"] == matchup)).any()
        if not exists:
            new_row = {
                "date": today_str, "matchup": matchup, "bet_fighter": bf, "opponent": opp,
                "model_prob": round(mp, 4), "no_vig_prob": nvp, "odds_taken_dec": round(odds_d, 3),
                "edge_pct": round(edge * 100, 2), "kelly_stake_pct": stake,
                "closing_odds_dec": "", "opp_closing_odds_dec": "", "won": "",
            }
            df_log = pd.concat([df_log, pd.DataFrame([new_row])], ignore_index=True)
            print(f"\n[Logged +EV bet -> {LOG_FILE}: {bf} @ {odds_d:.2f} | Kelly {stake:.2f}%]")
    df_log.to_csv(LOG_FILE, index=False)


def to_dec(v: float) -> float:
    if v >= 100: return 1.0 + v / 100.0
    if v <= -100: return 1.0 + 100.0 / abs(v)
    return v

def get_elos(df: pd.DataFrame, k: float = 32.0) -> dict[str, float]:
    s = df.sort_values(["event_date", "fight_id", "fighter_id"]).reset_index(drop=True)
    elos = {}
    for i in range(0, len(s), 2):
        fa, fb = s.loc[i, "fighter_id"], s.loc[i + 1, "fighter_id"]
        ea, eb = elos.get(fa, 1500.0), elos.get(fb, 1500.0)
        exp = 1.0 / (1.0 + 10.0 ** ((eb - ea) / 400.0))
        wa = s.loc[i, "win"]
        elos[fa], elos[fb] = ea + k * (wa - exp), eb + k * ((1 - wa) - (1.0 - exp))
    return elos

def resolve(q: str, names: list[str]) -> str:
    m = [n for n in names if q.lower() in n.lower()]
    if len(m) == 1: return m[0]
    exact = [n for n in names if n.lower() == q.lower()]
    if exact: return exact[0]
    raise SystemExit(f"Matches for '{q}': {m[:8]}" if m else f"No fighter found for '{q}'.")

def style_name(r: pd.Series) -> str:
    if r["pre_td_att_15m"] >= 2.2 or r["pre_ctrl_pct"] >= 0.22: return "Grappler / Control"
    if r["pre_slpm_att"] >= 9.0 and r["pre_dist_share"] >= 0.72: return "High-Pace Striker"
    return "Ground/BJJ Threat" if r["pre_ground_share"] >= 0.18 else "Balanced Striker"

def train_and_cache(csv_path: str) -> dict:
    df = load_and_validate_csv(csv_path)
    oof = walk_forward_train_and_eval(df)
    platt = LogisticRegression(C=1.0).fit(oof["raw_prob_A"].values.reshape(-1, 1), oof["actual_A_win"].values)

    hist = build_fighter_history(df)
    m_all = build_matchup_matrix(fit_predict_style_history(hist, hist))
    X, y = m_all[FEATURE_COLS].fillna(0), m_all["target_A_win"].values

    # Exponential recency weights (half-life = 4 years)
    years_ago = (m_all["event_date"].max() - m_all["event_date"]).dt.days / 365.25
    weights = np.power(0.5, years_ago / 4.0).values

    lr = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=42))])
    lr.fit(X, y, lr__sample_weight=weights)
    xgb = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=42)
    xgb.fit(X, y, sample_weight=weights)

    # Train 3-class Method-of-Victory model oriented Winner -> Loser
    clust_all = fit_predict_style_history(hist, hist)
    wl_sorted = clust_all.sort_values(["event_date", "fight_id", "win"], ascending=[True, True, False]).reset_index(drop=True)
    m_wl = build_matchup_matrix(wl_sorted)
    m_map = {"KO": 0, "SUB": 1, "DEC": 2}
    y_m = m_wl["method"].map(m_map).fillna(2).astype(int).values
    yrs_m = (m_wl["event_date"].max() - m_wl["event_date"]).dt.days / 365.25
    w_m = np.power(0.5, yrs_m / 4.0).values
    xgb_m = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss", n_jobs=-1, random_state=42)
    xgb_m.fit(m_wl[FEATURE_COLS].fillna(0), y_m, sample_weight=w_m)

    bundle = {"df": df, "hist": hist, "elos": get_elos(df), "lr": lr, "xgb": xgb, "platt": platt, "xgb_m": xgb_m}
    joblib.dump(bundle, CACHE_FILE)
    print(f"Saved trained model cache -> {CACHE_FILE}")
    return bundle

def run(csv_path: str, qa: str, qb: str, oa: float, ob: float, five_rnd: int, retrain: bool) -> None:
    bundle = train_and_cache(csv_path) if (retrain or not CACHE_FILE.exists()) else joblib.load(CACHE_FILE)
    df, hist, elos, lr, xgb, platt = bundle["df"], bundle["hist"], bundle["elos"], bundle["lr"], bundle["xgb"], bundle["platt"]
    xgb_m = bundle["xgb_m"]

    names = sorted(df["fighter_id"].unique())
    fa, fb = resolve(qa, names), resolve(qb, names)
    da, db = to_dec(oa), to_dec(ob)

    la, lb = df[df["fighter_id"] == fa].iloc[-1].copy(), df[df["fighter_id"] == fb].iloc[-1].copy()
    today = pd.Timestamp.now().normalize()
    wc_bout = str(lb["weight_class"]).replace("UFC ", "").replace(" Title", "").strip()
    if wc_bout == "Unknown":
        wc_bout = str(la["weight_class"]).replace("UFC ", "").replace(" Title", "").strip()
    for r, opp, o_elo in [(la, fb, elos.get(fb, 1500.0)), (lb, fa, elos.get(fa, 1500.0))]:
        r["age"] = round(float(r["age"]) + max(0, (today - pd.Timestamp(r["event_date"])).days) / 365.25, 2)
        r["fight_id"], r["event_date"], r["opp_id"], r["weight_class"], r["is_five_round"], r["opp_pre_elo"], r["win"] = "UPCOMING", today, opp, wc_bout, five_rnd, o_elo, 0

    clust = fit_predict_style_history(hist, build_fighter_history(pd.concat([df, pd.DataFrame([la, lb])], ignore_index=True)))
    up = clust[clust["fight_id"] == "UPCOMING"]
    up_m = build_matchup_matrix(up)
    Xp = up_m[FEATURE_COLS].fillna(0)
    p_raw = 0.6 * lr.predict_proba(Xp)[:, 1] + 0.4 * xgb.predict_proba(Xp)[:, 1]
    pa = float(platt.predict_proba(p_raw.reshape(-1, 1))[:, 1][0])
    pb = 1.0 - pa

    ea, eb = evaluate_market_edge(pa, da, db), evaluate_market_edge(pb, db, da)
    ra, rb = up[up["fighter_id"] == fa].iloc[0], up[up["fighter_id"] == fb].iloc[0]
    print(f"\n=== {fa} ({elos.get(fa,1500):.0f} | {style_name(ra)}) vs {fb} ({elos.get(fb,1500):.0f} | {style_name(rb)}) ===")
    for c in ["elo_diff", "age_diff", "reach_diff", "net_strike_gap_diff", "td_gap_diff", "ctrl_pct_diff", "style_matchup_win_diff"]:
        print(f"  {c:24s}: {up_m[c].iloc[0]:+.3f}")
    print(f"\n  {fa:22s}: Model {pa*100:5.1f}% | No-Vig {ea['no_vig_prob_A']*100:5.1f}% | Edge {ea['edge_A']*100:+5.1f}% | Kelly: {ea['kelly_stake_pct']:.2f}%")
    print(f"  {fb:22s}: Model {pb*100:5.1f}% | No-Vig {eb['no_vig_prob_A']*100:5.1f}% | Edge {eb['edge_A']*100:+5.1f}% | Kelly: {eb['kelly_stake_pct']:.2f}%")
    log_bet_if_signal(fa, fb, pa, pb, da, db, ea, eb)

    # Method-of-Victory breakdown (A -> B and B -> A)
    p_m_a = xgb_m.predict_proba(Xp)[0]
    Xp_ba = build_matchup_matrix(up.iloc[::-1])[FEATURE_COLS].fillna(0)
    p_m_b = xgb_m.predict_proba(Xp_ba)[0]
    print("\n--- Method of Victory (Overall % | If They Win %) ---")
    for name, pw, pm in [(fa, pa, p_m_a), (fb, pb, p_m_b)]:
        print(f"  {name:22s}: KO/TKO {pw*pm[0]*100:4.1f}% ({pm[0]*100:4.1f}%) | Sub {pw*pm[1]*100:4.1f}% ({pm[1]*100:4.1f}%) | Dec {pw*pm[2]*100:4.1f}% ({pm[2]*100:4.1f}%)")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="ufc_fights_10y.csv")
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--odds_a", type=float, required=True); p.add_argument("--odds_b", type=float, required=True)
    p.add_argument("--five_round", action="store_true"); p.add_argument("--retrain", action="store_true")
    a = p.parse_args()
    run(a.csv, a.a, a.b, a.odds_a, a.odds_b, int(a.five_round), a.retrain)
