import pandas as pd
import streamlit as st

def render_best_bets(cdf, match_name, score_bout, elos):
    st.subheader("Top Ranked +EV Plays")
    mf = st.slider("Min prior UFC fights per fighter", 0, 5, 2)
    me = st.slider("Min Edge %", 1.0, 10.0, 4.0, 0.5)
    picks = []
    for _, r in cdf.iterrows():
        fa, fb = match_name(str(r["fighter_a"])), match_name(str(r["fighter_b"]))
        if not fa or not fb: continue
        pa, pb, da, db, ea, eb, ra, rb, pma, pmb = score_bout(fa, fb, float(r["odds_a"]), float(r["odds_b"]), int(r.get("five_round", 0)))
        if int(ra["ufc_fights"]) < mf or int(rb["ufc_fights"]) < mf: continue
        for s, o, pw, od, ed, pm, rs, ro in [(fa, fb, pa, da, ea, pma, ra, rb), (fb, fa, pb, db, eb, pmb, rb, ra)]:
            ev = (pw * od - 1.0) * 100.0
            if ed["edge_A"] * 100.0 >= me and ev > 0:
                rsn = [x for x in [
                    f"Elo +{elos.get(s,1500)-elos.get(o,1500):.0f}" if elos.get(s,1500)-elos.get(o,1500)>=25 else "",
                    f"{ro['age']-rs['age']:.1f}y younger" if ro["age"]-rs["age"]>=2 else "",
                    f"+{rs['reach_in']-ro['reach_in']:.0f}\" rch" if rs["reach_in"]-ro["reach_in"]>=2 else "",
                    "Ctrl" if rs["pre_ctrl_pct"]-ro["pre_ctrl_pct"]>=0.04 else "",
                ] if x]
                picks.append({"Card": r.get("card_tier","Main Card"), "Pick": s, "vs": o, "Odds": round(od,2), "Model%": round(pw*100,1), "Mkt%": round(ed["no_vig_prob_A"]*100,1), "Edge%": round(ed["edge_A"]*100,1), "EV%": round(ev,1), "Kelly%": ed["kelly_stake_pct"], "Method": ["KO/TKO","Sub","Dec"][int(pm.argmax())], "Why": ", ".join(rsn) or "Balanced edge"})
    if not picks: st.info("No qualifying +EV bets."); return
    bdf = pd.DataFrame(picks).sort_values(["EV%","Edge%"], ascending=False).reset_index(drop=True)
    st.dataframe(bdf, width="stretch", hide_index=True)
    t = bdf.iloc[0]
    st.success(f"Top Play: **{t['Pick']} @ {t['Odds']:.2f}** — **+{t['EV%']:.1f}% EV** ({t['Edge%']:+.1f}% edge, Kelly {t['Kelly%']:.2f}%) • {t['Method']}")
