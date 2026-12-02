import re
from pathlib import Path
import numpy as np
import pandas as pd


def norm_text(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def parse_of_y(val) -> tuple[int, int]:
    m = re.search(r"(\d+)\s+of\s+(\d+)", str(val))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def parse_ctrl_sec(val) -> float:
    m = re.search(r"(\d+):(\d+)", str(val))
    return float(int(m.group(1)) * 60 + int(m.group(2))) if m else 0.0


def parse_height_in(val) -> float:
    m = re.search(r"(\d+)'\s*(\d+)\"", str(val))
    return float(int(m.group(1)) * 12 + int(m.group(2))) if m else np.nan


def parse_reach_in(val) -> float:
    m = re.search(r'(\d+)"', str(val))
    return float(m.group(1)) if m else np.nan


def parse_fight_mins(rnd, time_str) -> float:
    try:
        r = int(rnd)
    except (TypeError, ValueError):
        return 15.0
    m = re.search(r"(\d+):(\d+)", str(time_str))
    mins_in_rnd = (int(m.group(1)) + int(m.group(2)) / 60.0) if m else 5.0
    return round((r - 1) * 5.0 + mins_in_rnd, 2)


def add_chronological_elo(df: pd.DataFrame, k: float = 32.0) -> pd.DataFrame:
    df = df.sort_values(["event_date", "fight_id", "fighter_id"]).reset_index(drop=True)
    elos = {}
    for idx in range(0, len(df), 2):
        fa, fb = df.loc[idx, "fighter_id"], df.loc[idx + 1, "fighter_id"]
        ea, eb = elos.get(fa, 1500.0), elos.get(fb, 1500.0)
        df.loc[idx, "opp_pre_elo"] = eb
        df.loc[idx + 1, "opp_pre_elo"] = ea

        exp_a = 1.0 / (1.0 + 10.0 ** ((eb - ea) / 400.0))
        wa = df.loc[idx, "win"]
        elos[fa] = ea + k * (wa - exp_a)
        elos[fb] = eb + k * ((1 - wa) - (1.0 - exp_a))

    for col in ["height_in", "reach_in"]:
        df[col] = df.groupby("weight_class")[col].transform(lambda s: s.fillna(s.median())).fillna(70.0)
    return df


def main(data_dir: str = "scrape_ufc_stats", years: int = 10, out_csv: str = "ufc_fights_10y.csv"):
    base = Path(data_dir)
    events = pd.read_csv(base / "ufc_event_details.csv")
    results = pd.read_csv(base / "ufc_fight_results.csv")
    stats = pd.read_csv(base / "ufc_fight_stats.csv")
    tott = pd.read_csv(base / "ufc_fighter_tott.csv")

    # Normalize join keys
    for df in (events, results, stats):
        df["EVENT"] = norm_text(df["EVENT"])
    for df in (results, stats):
        df["BOUT"] = norm_text(df["BOUT"])
    stats["FIGHTER"] = norm_text(stats["FIGHTER"])
    tott["FIGHTER"] = norm_text(tott["FIGHTER"])

    # Filter to last N years
    events["event_date"] = pd.to_datetime(events["DATE"], errors="coerce")
    cutoff = pd.Timestamp.now().normalize() - pd.DateOffset(years=years)
    events = events[events["event_date"] >= cutoff][["EVENT", "event_date"]].drop_duplicates("EVENT")

    results = results.merge(events, on="EVENT", how="inner")
    results["OUTCOME"] = norm_text(results["OUTCOME"])
    results = results[results["OUTCOME"].isin(["W/L", "L/W"])].copy()

    # Extract fighter physicals & DOB
    tott["height_in"] = tott["HEIGHT"].apply(parse_height_in)
    tott["reach_in"] = tott["REACH"].apply(parse_reach_in)
    tott["dob"] = pd.to_datetime(tott["DOB"], errors="coerce")
    tott["stance"] = tott["STANCE"].fillna("Orthodox").astype(str).str.strip()
    tott_map = tott.drop_duplicates("FIGHTER").set_index("FIGHTER")[["height_in", "reach_in", "dob", "stance"]].to_dict("index")

    # Parse round-by-round fight stats
    stats["rnd_num"] = stats["ROUND"].astype(str).str.extract(r"(\d+)").astype(float).fillna(1).astype(int)
    for col, prefix in [
        ("SIG.STR.", "sig"), ("TD", "td"), ("HEAD", "head"), ("BODY", "body"),
        ("LEG", "leg"), ("DISTANCE", "dist"), ("CLINCH", "clinch"), ("GROUND", "ground"),
    ]:
        parsed = stats[col].apply(parse_of_y)
        stats[f"{prefix}_landed"] = [p[0] for p in parsed]
        stats[f"{prefix}_att"] = [p[1] for p in parsed]

    stats["kd"] = pd.to_numeric(stats["KD"], errors="coerce").fillna(0).astype(int)
    stats["sub_att"] = pd.to_numeric(stats["SUB.ATT"], errors="coerce").fillna(0).astype(int)
    stats["ctrl_sec"] = stats["CTRL"].apply(parse_ctrl_sec)
    stats["r1_str_att"] = np.where(stats["rnd_num"] == 1, stats["sig_att"], 0)
    stats["r3_plus_str_att"] = np.where(stats["rnd_num"] >= 3, stats["sig_att"], 0)

    agg_cols = [
        "sig_landed", "sig_att", "td_landed", "td_att", "head_landed", "body_landed",
        "leg_landed", "dist_att", "clinch_att", "ground_att", "kd", "sub_att",
        "ctrl_sec", "r1_str_att", "r3_plus_str_att"
    ]
    fight_agg = stats.groupby(["EVENT", "BOUT", "FIGHTER"], as_index=False)[agg_cols].sum()
    stat_lookup = {
        (r["EVENT"], r["BOUT"], r["FIGHTER"]): r
        for r in fight_agg.to_dict("records")
    }

    rows = []
    for idx, r in results.reset_index(drop=True).iterrows():
        parts = [p.strip() for p in r["BOUT"].split(" vs. ")]
        if len(parts) != 2:
            continue
        f0, f1 = parts[0], parts[1]
        s0 = stat_lookup.get((r["EVENT"], r["BOUT"], f0))
        s1 = stat_lookup.get((r["EVENT"], r["BOUT"], f1))
        if not s0 or not s1:
            continue

        fight_id = f"{r['event_date'].strftime('%Y%m%d')}_{idx:05d}"
        wc = str(r.get("WEIGHTCLASS", "Unknown")).replace("Bout", "").strip()
        is_5r = 1 if "5 Rnd" in str(r.get("TIME FORMAT", "")) else 0
        f_mins = parse_fight_mins(r.get("ROUND", 3), r.get("TIME", "5:00"))
        w0 = 1 if r["OUTCOME"] == "W/L" else 0
        m_raw = str(r.get("METHOD", "")).upper()
        m_cat = "KO" if ("KO" in m_raw or "TKO" in m_raw) else ("SUB" if "SUB" in m_raw else "DEC")

        for f_name, o_name, sf, so, w in [(f0, f1, s0, s1, w0), (f1, f0, s1, s0, 1 - w0)]:
            prof = tott_map.get(f_name, {})
            dob = prof.get("dob", pd.NaT)
            age = ((r["event_date"] - dob).days / 365.25) if pd.notna(dob) else 29.0
            rows.append({
                "fight_id": fight_id,
                "event_date": r["event_date"].strftime("%Y-%m-%d"),
                "fighter_id": f_name,
                "opp_id": o_name,
                "weight_class": wc,
                "is_five_round": is_5r,
                "win": w,
                "method": m_cat,
                "age": round(float(age), 2),
                "height_in": prof.get("height_in", np.nan),
                "reach_in": prof.get("reach_in", np.nan),
                "stance": prof.get("stance", "Orthodox"),
                "fight_mins": f_mins,
                "opp_pre_elo": 1500.0,
                "sig_str_landed": int(sf["sig_landed"]),
                "sig_str_att": int(sf["sig_att"]),
                "sig_str_absorbed": int(so["sig_landed"]),
                "sig_str_opp_att": int(so["sig_att"]),
                "head_landed": int(sf["head_landed"]),
                "body_landed": int(sf["body_landed"]),
                "leg_landed": int(sf["leg_landed"]),
                "kd_landed": int(sf["kd"]),
                "kd_absorbed": int(so["kd"]),
                "td_landed": int(sf["td_landed"]),
                "td_att": int(sf["td_att"]),
                "td_opp_landed": int(so["td_landed"]),
                "td_opp_att": int(so["td_att"]),
                "ctrl_sec": float(sf["ctrl_sec"]),
                "sub_att": int(sf["sub_att"]),
                "dist_str_att": int(sf["dist_att"]),
                "clinch_str_att": int(sf["clinch_att"]),
                "ground_str_att": int(sf["ground_att"]),
                "r1_str_att": int(sf["r1_str_att"]),
                "r3_plus_str_att": int(sf["r3_plus_str_att"]),
            })

    df_out = add_chronological_elo(pd.DataFrame(rows))
    df_out.to_csv(out_csv, index=False)
    print(f"Converted {len(df_out) // 2} fights ({len(df_out)} rows) -> {out_csv}")


if __name__ == "__main__":
    main()
