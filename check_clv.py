import pandas as pd

df = pd.read_csv("bet_log.csv")
print(f"Total +EV bets logged: {len(df)} | Avg model edge: {df['edge_pct'].mean():.2f}%")

has_close = df.dropna(subset=["closing_odds_dec", "opp_closing_odds_dec"]).copy()
if not has_close.empty:
    r1 = 1.0 / has_close["closing_odds_dec"].astype(float)
    r2 = 1.0 / has_close["opp_closing_odds_dec"].astype(float)
    close_nv = r1 / (r1 + r2)
    taken_imp = 1.0 / has_close["odds_taken_dec"].astype(float)
    has_close["clv_pct"] = (close_nv - taken_imp) * 100.0
    print(f"Bets with closing odds: {len(has_close)} | Avg No-Vig CLV: {has_close['clv_pct'].mean():+.2f}%")

settled = df.dropna(subset=["won"]).copy()
if not settled.empty:
    settled["won"] = settled["won"].astype(int)
    stakes = settled["kelly_stake_pct"].astype(float)
    pnl = (settled["won"] * (settled["odds_taken_dec"].astype(float) - 1.0) - (1 - settled["won"])) * stakes
    print(f"Settled: {len(settled)} ({settled['won'].sum()}W-{len(settled)-settled['won'].sum()}L) | ROI: {pnl.sum()/stakes.sum()*100:+.2f}%")
