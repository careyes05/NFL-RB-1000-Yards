"""
Build the RB 1,000-yard project dataset from nflverse public releases.

nflverse publishes everything as CSVs on GitHub releases, so pandas can read
them straight from the URL -- no extra packages needed.

Every predictor is drawn from season t-1 or from facts fixed before Week 1 of
season t (draft position, age, size). Nothing from the prediction season leaks in.

Run:  python build_rb_dataset.py
Out:  rb_1000_dataset.csv
"""

import pandas as pd
import warnings

warnings.filterwarnings("ignore")

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
START, END = 2004, 2024          # 2004 exists only to create the t-1 lag for 2005
MIN_PRIOR_CARRIES = 30           # loosen/tighten to trade sample size vs. relevance


# ============================================================ 1. SEASONAL STATS
def load_seasonal_stats(start, end):
    frames = []
    for year in range(start, end + 1):
        df = pd.read_csv(f"{BASE}/player_stats/player_stats_season_{year}.csv",
                         low_memory=False)
        if "season_type" in df.columns:
            df = df[df.season_type == "REG"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


print("1/4  Downloading seasonal player stats...")
raw = load_seasonal_stats(START, END)

KEEP = ["season", "player_id", "player_display_name", "recent_team", "games",
        "carries", "rushing_yards", "rushing_tds", "receptions", "targets",
        "receiving_yards"]
rb = raw[raw.position == "RB"][KEEP].copy()
print(f"     RB player-seasons {START}-{END}: {len(rb):,}")


# ============================================================ 2. TARGET + LAG
rb["hit_1000"] = (rb.rushing_yards >= 1000).astype(int)

# Shift each season forward by one so a player's season t row carries his
# season t-1 production. This is the step that keeps every stat predictor
# ex ante -- it is the piece worth understanding before you defend the model.
LAG = ["games", "carries", "rushing_yards", "rushing_tds",
       "receptions", "targets", "receiving_yards", "hit_1000"]

prior = rb.copy()
prior["season"] = prior["season"] + 1
prior = prior.rename(columns={c: f"prev_{c}" for c in LAG})
prior = prior[["season", "player_id"] + [f"prev_{c}" for c in LAG]]

df = rb.merge(prior, on=["season", "player_id"], how="inner")
df = df[df.season.between(START + 1, END)]

# derived ex ante rate stats
df["prev_ypc"] = df.prev_rushing_yards / df.prev_carries.replace(0, pd.NA)
df["prev_rush_ypg"] = df.prev_rushing_yards / df.prev_games.replace(0, pd.NA)
df["prev_scrimmage_yards"] = df.prev_rushing_yards + df.prev_receiving_yards
df["prev_rec_share"] = df.prev_receiving_yards / df.prev_scrimmage_yards.replace(0, pd.NA)
df["season_index"] = df.season - df.season.min()   # absorbs era drift


# ============================================================ 3. DRAFT + ROSTER
print("2/4  Downloading draft picks...")
draft = pd.read_csv(f"{BASE}/draft_picks/draft_picks.csv", low_memory=False)
draft = draft[draft.gsis_id.notna()]
draft = draft[["gsis_id", "season", "round", "pick"]].rename(
    columns={"season": "draft_year", "round": "draft_round", "pick": "draft_pick"})
draft = draft.drop_duplicates("gsis_id")

print("3/4  Downloading rosters...")
roster_frames = []
for year in range(START + 1, END + 1):
    r = pd.read_csv(f"{BASE}/rosters/roster_{year}.csv", low_memory=False)
    r = r[["season", "gsis_id", "birth_date", "years_exp", "height", "weight"]]
    # A player traded mid-season appears once per team -- collapse to one row.
    roster_frames.append(r.drop_duplicates(subset=["season", "gsis_id"]))
roster = pd.concat(roster_frames, ignore_index=True)

# gsis_id in draft/roster == player_id in the stats file
df = df.merge(roster, left_on=["season", "player_id"],
              right_on=["season", "gsis_id"], how="left")
df = df.merge(draft, on="gsis_id", how="left")

# Age must be computed, not read. The `age` column inside draft_picks is age at
# the DRAFT, not at the season being predicted.
df["birth_date"] = pd.to_datetime(df.birth_date, errors="coerce")
season_start = pd.to_datetime(df.season.astype(str) + "-09-01")
df["age"] = (season_start - df.birth_date).dt.days / 365.25

# ~18% of the pool went undrafted and is absent from draft_picks entirely.
# Don't drop them -- undrafted backs do reach 1,000 yards. Flag and bucket.
df["undrafted"] = df.draft_round.isna().astype(int)
df["draft_round"] = df.draft_round.fillna(8)
df["draft_pick"] = df.draft_pick.fillna(300)


# ============================================================ 4. POOL + REPORT
q = df[df.prev_carries >= MIN_PRIOR_CARRIES].copy()

print(f"\n4/4  Qualifying pool (>= {MIN_PRIOR_CARRIES} prior carries): {len(q):,} rows")
print(f"     Base rate hit_1000: {100 * q.hit_1000.mean():.1f}%")
print(f"     Undrafted share:    {100 * q.undrafted.mean():.1f}%")

tp = ((q.prev_hit_1000 == 1) & (q.hit_1000 == 1)).sum()
fp = ((q.prev_hit_1000 == 1) & (q.hit_1000 == 0)).sum()
fn = ((q.prev_hit_1000 == 0) & (q.hit_1000 == 1)).sum()
tn = ((q.prev_hit_1000 == 0) & (q.hit_1000 == 0)).sum()
print("\n     BENCHMARK -- the league's LTBE rule (prev_hit_1000 -> hit_1000):")
print(f"       TP {tp}   FP {fp}   FN {fn}   TN {tn}")
print(f"       accuracy  {(tp + tn) / len(q):.3f}")
print(f"       precision {tp / (tp + fp):.3f}")
print(f"       recall    {tp / (tp + fn):.3f}")

miss = q.isna().sum()
print("\n     Missing values:")
print("       " + (miss[miss > 0].to_string().replace("\n", "\n       ")
                   if miss.sum() else "none"))

print("\n     hit_1000 rate by draft round (8 = undrafted):")
print("       " + q.groupby("draft_round").hit_1000.agg(["mean", "size"]).round(3)
       .to_string().replace("\n", "\n       "))

q.to_csv("rb_1000_dataset.csv", index=False)
print(f"\n     Saved rb_1000_dataset.csv  ({len(q):,} rows x {q.shape[1]} columns)")


# ---------------------------------------------------------------- still to add
# Team context is the remaining gap and needs separate joins:
#   - offensive line quality / continuity
#   - team pass rate in season t-1 (derivable from nflverse play-by-play)
#   - whether the team drafted an RB in rounds 1-3 that offseason
#     (draft_picks filtered to position == "RB" and draft_year == season)
#   - snap share, via snap_counts/snap_counts_{year}.csv -- 2012 onward only
