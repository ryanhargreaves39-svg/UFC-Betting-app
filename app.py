from best_bets import render_best_bets
import re, joblib, requests
import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
from ufc_features import FEATURE_COLS, build_fighter_history, fit_predict_style_history, build_matchup_matrix, evaluate_market_edge
from predict_fight import CACHE_FILE, LOG_FILE, train_and_cache, to_dec, style_name, log_bet_if_signal

st.set_page_config(page_title="UFC Betting Model", page_icon="🥊", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#111318,#2a0a0d 60%,#111318);padding:20px 26px;border-radius:14px;border:1px solid #d20a0a55;margin-bottom:16px}
.hero h1{color:#fff;margin:0;font-size:1.9rem} .hero p{color:#d0d4dc;margin:4px 0 0;font-size:.95rem}
.tape-card{background:#161922;border:1px solid #2b3040;border-radius:12px;padding:14px 18px;margin-bottom:10px;line-height:1.55}
.tape-name{font-size:1.15rem;font-weight:700;color:#fff} .tape-sub{font-size:.82rem;color:#9aa4b2;margin-bottom:6px}
.avatar-box{width:96px;height:96px;border-radius:50%;background:#232836;display:flex;align-items:center;justify-content:center;font-size:1.5rem;font-weight:700;color:#e2e8f0;border:2px solid #d20a0a}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(CACHE_FILE) if CACHE_FILE.exists() else train_and_cache("ufc_fights_10y.csv")

@st.cache_data(ttl=86400)
def fetch_photo(name: str) -> str | None:
    # 1. Official UFC fight-kit headshots via ESPN MMA public search API
    try:
        er = requests.get(
            "https://site.web.api.espn.com/apis/common/v3/search",
            params={"query": name, "limit": 5, "type": "player"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        if er.status_code == 200:
            for item in er.json().get("items", []):
                if item.get("sport") == "mma" or "mma" in str(item.get("league", "")).lower():
                    pid = item.get("id")
                    if pid:
                        return f"https://a.espncdn.com/i/headshots/mma/players/full/{pid}.png"
    except Exception:
        pass

    # 2. UFC.com athlete profile fallback
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    hdrs = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}
    try:
        r = requests.get(f"https://www.ufc.com/athlete/{slug}", headers=hdrs, timeout=5)
        if r.status_code == 200:
            for img in BeautifulSoup(r.text, "html.parser").select("img"):
                c = img.get("src") or img.get("data-src") or ""
                if any(k in c.lower() for k in ("athlete_bio", "headshot", "s3/files/styles")) and "logo" not in c.lower():
                    return c if c.startswith("http") else f"https://www.ufc.com{c}"
    except Exception:
        pass
    return None


@st.cache_data(ttl=86400)
def fetch_pro_wld(name: str) -> str | None:
    try:
        r = requests.get("https://site.web.api.espn.com/apis/common/v3/search", params={"query": name, "limit": 5, "type": "player"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        for it in (r.json().get("items", []) if r.status_code == 200 else []):
            if it.get("sport") == "mma":
                ar = requests.get(f"https://site.web.api.espn.com/apis/common/v3/sports/mma/ufc/athletes/{it['id']}", headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
                if ar.status_code == 200 and ar.json().get("athlete", {}).get("recordSummary"): return ar.json()["athlete"]["recordSummary"]
    except Exception: pass
    return None

def fmt_ht(inches: float) -> str:
    ft, rem = divmod(int(round(inches)), 12)
    return f"{ft}' {rem}\""

bundle = load_bundle()
df, hist, elos, lr, xgb, platt, xgb_m = bundle["df"], bundle["hist"], bundle["elos"], bundle["lr"], bundle["xgb"], bundle["platt"], bundle["xgb_m"]
fighters = sorted(df["fighter_id"].unique())
with st.sidebar:
    st.header("Event Selector")
    ev_choice = st.radio("Card", ["UFC Saudi Arabia (Dec 5)", "UFC 335 (Dec 12)"])
    is_335 = "335" in ev_choice
    active_csv = "ufc_335.csv" if is_335 else "upcoming_card.csv"
    ev_title = st.text_input("Event Title", "UFC 335: Oliveira vs. Lopes" if is_335 else "UFC Fight Night: Adesanya vs. Magomedov")
    ev_sub = st.text_input("Date & Location", "December 12, 2026 • Las Vegas, NV" if is_335 else "December 5, 2026 • Riyadh, Saudi Arabia")
    def_ban = "https://ufc.com/images/styles/background_image_sm/s3/2026-11/121226-ufc-335-oliveira-vs-lopes-EVENT-ART.jpg?h=d1cb525d&itok=LbXfZbZO" if is_335 else "https://ufc.com/images/styles/background_image_sm/s3/2026-11/120526-ufc-fight-night-adesanya-vs-magomedov-EVENT-ART.jpg?h=d1cb525d&itok=XqunhUDk"
    banner_url = st.text_input("Banner Image URL", def_ban)
if banner_url.strip(): st.image(banner_url.strip(), width="stretch")
st.markdown(f'<div class="hero"><h1>{ev_title}</h1><p>{ev_sub}</p></div>', unsafe_allow_html=True)

@st.cache_data(show_spinner='Scoring card...')
def score_bout(fa: str, fb: str, oa: float, ob: float, five_rnd: int):
    da, db = to_dec(oa), to_dec(ob)
    la, lb = df[df["fighter_id"] == fa].iloc[-1].copy(), df[df["fighter_id"] == fb].iloc[-1].copy()
    today = pd.Timestamp.now().normalize()
    wc = str(lb["weight_class"]).replace("UFC ", "").replace(" Title", "").strip()
    if wc == "Unknown": wc = str(la["weight_class"]).replace("UFC ", "").replace(" Title", "").strip()
    for r, opp, oe in [(la, fb, elos.get(fb, 1500.0)), (lb, fa, elos.get(fa, 1500.0))]:
        r["age"] = round(float(r["age"]) + max(0, (today - pd.Timestamp(r["event_date"])).days) / 365.25, 2)
        r["fight_id"], r["event_date"], r["opp_id"], r["weight_class"], r["is_five_round"], r["opp_pre_elo"], r["win"] = "UPCOMING", today, opp, wc, five_rnd, oe, 0
    df_sub = df[df["weight_class"].isin({la["weight_class"], lb["weight_class"], wc}) | df["fighter_id"].isin([fa, fb])]
    up = fit_predict_style_history(hist, build_fighter_history(pd.concat([df_sub, pd.DataFrame([la, lb])], ignore_index=True)))
    up = up[up["fight_id"] == "UPCOMING"]
    Xp = build_matchup_matrix(up)[FEATURE_COLS].fillna(0)
    pa = float(platt.predict_proba((0.6 * lr.predict_proba(Xp)[:, 1] + 0.4 * xgb.predict_proba(Xp)[:, 1]).reshape(-1, 1))[:, 1][0])
    pb = 1.0 - pa
    pma = xgb_m.predict_proba(Xp)[0]
    pmb = xgb_m.predict_proba(build_matchup_matrix(up.iloc[::-1])[FEATURE_COLS].fillna(0))[0]
    return pa, pb, da, db, evaluate_market_edge(pa, da, db, ufc_fights_a=int(up[up["fighter_id"]==fa].iloc[0]["ufc_fights"]), ufc_fights_b=int(up[up["fighter_id"]==fb].iloc[0]["ufc_fights"])), evaluate_market_edge(pb, db, da, ufc_fights_a=int(up[up["fighter_id"]==fb].iloc[0]["ufc_fights"]), ufc_fights_b=int(up[up["fighter_id"]==fa].iloc[0]["ufc_fights"])), up[up["fighter_id"] == fa].iloc[0], up[up["fighter_id"] == fb].iloc[0], pma, pmb

def render_side(col, name, rs, pw, ed, pm, dec_odds, book=""):
    with col:
        st.markdown(f"<div style='text-align:center;font-weight:700;font-size:1.05rem;color:#e2e8f0;margin-bottom:6px;'>Odds: {dec_odds:.2f}{f' ({book})' if book and book not in ('nan','Manual','None','') else ''}</div>", unsafe_allow_html=True)
        ph = fetch_photo(name)
        if ph:
            st.markdown(
                f'<div style="height:210px;width:100%;display:flex;align-items:flex-end;justify-content:center;'
                f'background:radial-gradient(circle at 50% 85%, #2a1215 0%, #111318 75%);'
                f'border:1px solid #2b3040;border-radius:12px;overflow:hidden;margin-bottom:8px;">'
                f'<img src="{ph}" style="max-height:205px;max-width:100%;object-fit:contain;"></div>',
                unsafe_allow_html=True,
            )
        else:
            inits = "".join(w[0] for w in name.split()[:2]).upper()
            st.markdown(
                f'<div style="height:210px;width:100%;display:flex;align-items:center;justify-content:center;'
                f'background:#111318;border:1px solid #2b3040;border-radius:12px;margin-bottom:8px;">'
                f'<div class="avatar-box">{inits}</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div class="tape-card"><div class="tape-name">{name}</div>'
            f'<div class="tape-sub">Record: {fetch_pro_wld(name) or f'{int(df[df["fighter_id"]==name]["win"].sum())}-{int((df["fighter_id"]==name).sum()-df[df["fighter_id"]==name]["win"].sum())}-0 (UFC)'} • Elo {elos.get(name,1500):.0f} • {style_name(rs)} • {int(rs["ufc_fights"])} UFC Fights</div>'
            f'<div><b>Ht:</b> {fmt_ht(rs["height_in"])} &nbsp;|&nbsp; <b>Rch:</b> {rs["reach_in"]:.0f}" &nbsp;|&nbsp; '
            f'<b>Age:</b> {rs["age"]:.1f} &nbsp;|&nbsp; <b>{rs.get("stance","Orthodox")}</b></div>'
            f'<div><b>SLpM:</b> {rs["pre_slpm"]:.2f} &nbsp;|&nbsp; <b>StrDef:</b> {rs["pre_str_def"]*100:.0f}% &nbsp;|&nbsp; '
            f'<b>TD/15m:</b> {rs["pre_td_15m"]:.2f} &nbsp;|&nbsp; <b>TDDef:</b> {rs["pre_td_def"]*100:.0f}%</div></div>',
            unsafe_allow_html=True,
        )
        st.metric("Win Prob", f"{pw*100:.1f}%", f"{ed['edge_A']*100:+.1f}% Edge | Kelly {ed['kelly_stake_pct']:.2f}%")
        methods = ["KO/TKO", "Submission", "Decision"]
        best_idx = int(pm.argmax())
        st.markdown(f"**Expected Win Method:** {methods[best_idx]} ({pm[best_idx]*100:.0f}% if wins)")
        st.caption(f"KO/TKO {pw*pm[0]*100:.1f}% • Sub {pw*pm[1]*100:.1f}% • Dec {pw*pm[2]*100:.1f}%")


def match_name(q: str) -> str | None:
    ql = q.strip().lower()
    for f in fighters:
        if f.lower() == ql: return f
    m = [f for f in fighters if ql in f.lower()]
    return m[0] if len(m) == 1 else None

def render_debut_side(col, name, dec_odds, book=""):
    with col:
        st.markdown(f"<div style='text-align:center;font-weight:700;font-size:1.05rem;color:#e2e8f0;margin-bottom:6px;'>Odds: {dec_odds:.2f}{f' ({book})' if book and book not in ('nan','Manual','None','') else ''}</div>", unsafe_allow_html=True)
        ph = fetch_photo(name)
        if ph: st.markdown(f'<div style="height:210px;width:100%;display:flex;align-items:flex-end;justify-content:center;background:radial-gradient(circle at 50% 85%, #2a1215 0%, #111318 75%);border:1px solid #2b3040;border-radius:12px;overflow:hidden;margin-bottom:8px;"><img src="{ph}" style="max-height:205px;max-width:100%;object-fit:contain;"></div>', unsafe_allow_html=True)
        else: st.markdown(f'<div style="height:210px;width:100%;display:flex;align-items:center;justify-content:center;background:#111318;border:1px solid #2b3040;border-radius:12px;margin-bottom:8px;"><div class="avatar-box">{"".join(w[0] for w in name.split()[:2]).upper()}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="tape-card"><div class="tape-name">{name}</div><div class="tape-sub">Record: {fetch_pro_wld(name) or "N/A"} • UFC Debut / No prior UFCStats box score</div></div>', unsafe_allow_html=True)

def render_bout_card(r):
    fa_raw, fb_raw = str(r["fighter_a"]).strip(), str(r["fighter_b"]).strip()
    fa_q, fb_q = match_name(fa_raw), match_name(fb_raw)
    da, db = to_dec(float(r["odds_a"])), to_dec(float(r["odds_b"]))
    rnd_lbl = "5 Rounds" if int(r.get("five_round", 0)) else "3 Rounds"
    with st.container(border=True):
        st.markdown(f"### {fa_raw} vs. {fb_raw} — **{rnd_lbl}**")
        if not fa_q or not fb_q:
            ca, cb = st.columns(2); render_debut_side(ca, fa_raw, da, str(r.get("book_a",""))); render_debut_side(cb, fb_raw, db, str(r.get("book_b","")))
            st.caption("Model odds skipped: one or both fighters have no prior UFCStats history."); return
        pa, pb, da, db, ea, eb, ra, rb, pma, pmb = score_bout(fa_q, fb_q, da, db, int(r.get("five_round", 0)))
        ca, cb = st.columns(2); render_side(ca, fa_q, ra, pa, ea, pma, da, str(r.get("book_a",""))); render_side(cb, fb_q, rb, pb, eb, pmb, db, str(r.get("book_b","")))
        p_dec = float(pa * pma[2] + pb * pmb[2]); st.caption(f"Fair Props — Inside the Distance: **${1/max(0.01,1-p_dec):.2f}** ({(1-p_dec)*100:.0f}%) • Goes the Distance: **${1/max(0.01,p_dec):.2f}** ({p_dec*100:.0f}%)")
        st.progress(pa, text=f"{fa_q} {pa*100:.1f}% — {pb*100:.1f}% {fb_q}")

page = st.radio("Page", ["Best Bets (+EV)", "Main Card", "Prelims", "Single Matchup", "Bet Log & CLV"], horizontal=True, label_visibility="collapsed")
cdf = pd.read_csv(active_csv) if pd.io.common.file_exists(active_csv) else pd.DataFrame(columns=["fighter_a","fighter_b","odds_a","odds_b","five_round","card_tier"])
if "card_tier" not in cdf.columns: cdf["card_tier"] = "Main Card"
if page == "Best Bets (+EV)":
    st.subheader("Top Ranked +EV Plays")
    min_fights = st.slider("Minimum prior UFC fights per fighter (filters out low-sample traps)", 0, 5, 2)
    min_edge_pct = st.slider("Minimum Edge %", 1.0, 10.0, 4.0, 0.5)
    picks = []
    for _, r in cdf.iterrows():
        fa_q, fb_q = match_name(str(r["fighter_a"])), match_name(str(r["fighter_b"]))
        if not fa_q or not fb_q: continue
        pa, pb, da, db, ea, eb, ra, rb, pma, pmb = score_bout(fa_q, fb_q, float(r["odds_a"]), float(r["odds_b"]), int(r.get("five_round", 0)))
        if int(ra["ufc_fights"]) < min_fights or int(rb["ufc_fights"]) < min_fights: continue
        for side, opp, pw, odds, ed, pm, rs, ro, bk in [
            (fa_q, fb_q, pa, da, ea, pma, ra, rb, str(r.get("book_a",""))), (fb_q, fa_q, pb, db, eb, pmb, rb, ra, str(r.get("book_b","")))
        ]:
            ev_pct = (pw * odds - 1.0) * 100.0
            if ed["edge_A"] * 100.0 >= min_edge_pct and ev_pct > 0:
                reasons = []
                if elos.get(side, 1500) - elos.get(opp, 1500) >= 25: reasons.append(f"Elo +{elos.get(side,1500)-elos.get(opp,1500):.0f}")
                if ro["age"] - rs["age"] >= 2.0: reasons.append(f"{ro['age']-rs['age']:.1f} yrs younger")
                if rs["reach_in"] - ro["reach_in"] >= 2.0: reasons.append(f"+{rs['reach_in']-ro['reach_in']:.0f}\" reach")
                if rs["pre_ctrl_pct"] - ro["pre_ctrl_pct"] >= 0.04: reasons.append("Control edge")
                if rs["pre_slpm"] - ro["pre_slpm"] >= 0.6: reasons.append("Striking pace")
                top_m = ["KO/TKO", "Submission", "Decision"][int(pm.argmax())]
                picks.append({
                    "Card": r.get("card_tier", "Main Card"), "Pick": side, "Opponent": opp,
                    "Odds": round(odds, 2), "Book": bk if bk not in ("nan","None","") else "Manual", "Model %": round(pw * 100, 1),
                    "Mkt %": round(ed["no_vig_prob_A"] * 100, 1), "Edge %": round(ed["edge_A"] * 100, 1),
                    "EV %": round(ev_pct, 1), "Kelly %": ed["kelly_stake_pct"],
                    "Best Method": f"{top_m} ({pm.max()*100:.0f}%)", "Key Edges": ", ".join(reasons) or "Balanced matchup gap",
                })
    if picks:
        best_df = pd.DataFrame(picks).sort_values(["EV %", "Edge %"], ascending=False).reset_index(drop=True)
        st.dataframe(best_df, width="stretch", hide_index=True)
        top = best_df.iloc[0]
        st.success(f"Top Play: **{top['Pick']} @ {top['Odds']:.2f}** — **+{top['EV %']:.1f}% EV** ({top['Edge %']:+.1f}% edge, Kelly {top['Kelly %']:.2f}%) • {top['Best Method']}")
    else:
        st.info("No fights meet your minimum UFC fight count and edge threshold.")

elif page == "Best Bets (+EV)":
    render_best_bets(cdf, match_name, score_bout, elos)
elif page in ("Main Card", "Prelims"):
    with st.expander("Edit / Add Fights on Card"):
        ed = st.data_editor(cdf, num_rows="dynamic", width="stretch")
        if st.button("Save Card"): ed.to_csv(active_csv, index=False); cdf = ed; st.success("Saved!")
    for _, r in cdf[cdf["card_tier"].astype(str).str.strip().str.lower() == page.lower()].iterrows(): render_bout_card(r)
elif page == "Single Matchup":
    c1, c2 = st.columns(2)
    fa = c1.selectbox("Fighter A", fighters, index=fighters.index("Israel Adesanya") if "Israel Adesanya" in fighters else 0)
    fb = c2.selectbox("Fighter B", fighters, index=fighters.index("Shara Magomedov") if "Shara Magomedov" in fighters else 1)
    oa, ob = c1.number_input("Odds A", value=1.60, step=0.05), c2.number_input("Odds B", value=2.36, step=0.05)
    f5 = int(st.checkbox("5-Round Fight", value=True))
    if fa != fb:
        pa, pb, da, db, ea, eb, ra, rb, pma, pmb = score_bout(fa, fb, oa, ob, f5)
        ca, cb = st.columns(2); render_side(ca, fa, ra, pa, ea, pma, da); render_side(cb, fb, rb, pb, eb, pmb, db)
        p_dec = float(pa * pma[2] + pb * pmb[2]); st.caption(f"Fair Props — Inside the Distance: **${1/max(0.01,1-p_dec):.2f}** ({(1-p_dec)*100:.0f}%) • Goes the Distance: **${1/max(0.01,p_dec):.2f}** ({p_dec*100:.0f}%)")
        st.progress(pa, text=f"{fa} {pa*100:.1f}% — {pb*100:.1f}% {fb}")
        if st.button("Log +EV Bet", type="primary") and (ea["bet_signal"] or eb["bet_signal"]): log_bet_if_signal(fa, fb, pa, pb, da, db, ea, eb); st.success("Logged!")
elif page == "Bet Log & CLV" and LOG_FILE.exists():
    edl = st.data_editor(pd.read_csv(LOG_FILE), num_rows="dynamic", width="stretch")
    if st.button("Save Bet Log"): edl.to_csv(LOG_FILE, index=False); st.success("Saved!")
    disp = edl.copy()
    hc = disp["closing_odds_dec"].notna() & disp["opp_closing_odds_dec"].notna()
    disp.loc[hc, "CLV %"] = ((1/disp.loc[hc,"closing_odds_dec"].astype(float)) / (1/disp.loc[hc,"closing_odds_dec"].astype(float) + 1/disp.loc[hc,"opp_closing_odds_dec"].astype(float)) - 1/disp.loc[hc,"odds_taken_dec"].astype(float)) * 100
    hw = disp["won"].notna()
    disp.loc[hw, "Profit (u)"] = (disp.loc[hw,"won"].astype(int)*(disp.loc[hw,"odds_taken_dec"].astype(float)-1) - (1-disp.loc[hw,"won"].astype(int))) * disp.loc[hw,"kelly_stake_pct"].astype(float)
    c1, c2, c3 = st.columns(3)
    c1.metric("Staked", f"{disp['kelly_stake_pct'].astype(float).sum():.2f}u")
    c2.metric("Avg No-Vig CLV", f"{disp['CLV %'].mean():+.2f}%" if hc.any() else "Pending")
    c3.metric("Net Profit", f"{disp['Profit (u)'].sum():+.2f}u" if hw.any() else "Pending")
    st.dataframe(disp[["bet_fighter","odds_taken_dec","kelly_stake_pct","closing_odds_dec","CLV %","won","Profit (u)"]], width="stretch", hide_index=True)
