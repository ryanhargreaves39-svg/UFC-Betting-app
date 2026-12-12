import argparse
import joblib
import pandas as pd
from ufc_features import FEATURE_COLS, build_fighter_history, fit_predict_style_history, build_matchup_matrix, evaluate_market_edge
from predict_fight import CACHE_FILE, train_and_cache, to_dec, resolve, log_bet_if_signal


def score_card(card_csv: str, data_csv: str, log_bets: bool = True) -> None:
    bundle = joblib.load(CACHE_FILE) if CACHE_FILE.exists() else train_and_cache(data_csv)
    df, hist, elos, lr, xgb, platt, xgb_m = (
        bundle["df"], bundle["hist"], bundle["elos"],
        bundle["lr"], bundle["xgb"], bundle["platt"], bundle["xgb_m"],
    )
    names = sorted(df["fighter_id"].unique())
    card = pd.read_csv(card_csv)
    today = pd.Timestamp.now().normalize()
    results = []

    for _, row in card.iterrows():
        try:
            fa = resolve(str(row["fighter_a"]), names)
            fb = resolve(str(row["fighter_b"]), names)
        except SystemExit as e:
            print(f"[Skipped {row['fighter_a']} vs {row['fighter_b']}]: {e}")
            continue

        da, db = to_dec(float(row["odds_a"])), to_dec(float(row["odds_b"]))
        five_rnd = int(row.get("five_round", 0))
        la, lb = df[df["fighter_id"] == fa].iloc[-1].copy(), df[df["fighter_id"] == fb].iloc[-1].copy()
        wc_bout = str(lb["weight_class"]).replace("UFC ", "").replace(" Title", "").strip()
        if wc_bout == "Unknown":
            wc_bout = str(la["weight_class"]).replace("UFC ", "").replace(" Title", "").strip()

        for r, opp, o_elo in [(la, fb, elos.get(fb, 1500.0)), (lb, fa, elos.get(fa, 1500.0))]:
            r["age"] = round(float(r["age"]) + max(0, (today - pd.Timestamp(r["event_date"])).days) / 365.25, 2)
            r["fight_id"], r["event_date"], r["opp_id"], r["weight_class"], r["is_five_round"], r["opp_pre_elo"], r["win"] = (
                "UPCOMING", today, opp, wc_bout, five_rnd, o_elo, 0
            )

        wcs = {la["weight_class"], lb["weight_class"], wc_bout}
        df_sub = df[df["weight_class"].isin(wcs) | df["fighter_id"].isin([fa, fb])]
        clust = fit_predict_style_history(hist, build_fighter_history(pd.concat([df_sub, pd.DataFrame([la, lb])], ignore_index=True)))
        up = clust[clust["fight_id"] == "UPCOMING"]
        Xp = build_matchup_matrix(up)[FEATURE_COLS].fillna(0)

        p_raw = 0.6 * lr.predict_proba(Xp)[:, 1] + 0.4 * xgb.predict_proba(Xp)[:, 1]
        pa = float(platt.predict_proba(p_raw.reshape(-1, 1))[:, 1][0])
        pb = 1.0 - pa
        nfa, nfb = int(up[up["fighter_id"]==fa].iloc[0]["ufc_fights"]), int(up[up["fighter_id"]==fb].iloc[0]["ufc_fights"])
        ea, eb = evaluate_market_edge(pa, da, db, ufc_fights_a=nfa, ufc_fights_b=nfb), evaluate_market_edge(pb, db, da, ufc_fights_a=nfb, ufc_fights_b=nfa)

        if log_bets:
            log_bet_if_signal(fa, fb, pa, pb, da, db, ea, eb)

        # Pick the higher-edge side for the summary row
        pick_a = ea["edge_A"] >= eb["edge_A"]
        pick_name = fa if pick_a else fb
        pick_prob = pa if pick_a else pb
        pick_edge = ea if pick_a else eb
        pick_odds = da if pick_a else db

        pma = xgb_m.predict_proba(Xp)[0]
        pmb = xgb_m.predict_proba(build_matchup_matrix(up.iloc[::-1])[FEATURE_COLS].fillna(0))[0]
        pm = pma if pick_a else pmb
        p_dec = float(pa * pma[2] + pb * pmb[2])
        fair_itd, fair_dec = round(1.0 / max(0.01, 1.0 - p_dec), 2), round(1.0 / max(0.01, p_dec), 2)
        top_method = ["KO/TKO", "Sub", "Dec"][int(pm.argmax())]

        results.append({
            "matchup": f"{fa} vs {fb}",
            "lean": pick_name,
            "odds": pick_odds,
            "model_%": round(pick_prob * 100, 1),
            "mkt_%": round(pick_edge["no_vig_prob_A"] * 100, 1),
            "edge_%": round(pick_edge["edge_A"] * 100, 1),
            "kelly_%": pick_edge["kelly_stake_pct"],
            "bet": "BET" if pick_edge["bet_signal"] else "PASS",
            "top_method": f"{top_method} ({pm.max()*100:.0f}%)", "fair_itd": fair_itd, "fair_dec": fair_dec,
        })

    if results:
        out_df = pd.DataFrame(results).sort_values("edge_%", ascending=False).reset_index(drop=True)
        print("\n=== UFC CARD EDGE SUMMARY ===")
        print(out_df.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--card", default="upcoming_card.csv")
    p.add_argument("--data", default="ufc_fights_10y.csv")
    p.add_argument("--no_log", action="store_true")
    a = p.parse_args()
    score_card(a.card, a.data, log_bets=not a.no_log)
