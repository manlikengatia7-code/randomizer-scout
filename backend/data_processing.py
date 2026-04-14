import pandas as pd
import numpy as np
from difflib import SequenceMatcher
from pathlib import Path
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

RAW_PATH = Path("data/raw/fifa_fbref_merged.csv")
OUTPUT_PATH = Path("data/processed/cleaned_data.csv")


def load_data(path: Path | str = RAW_PATH):
    """Load CSV with proper dtype handling"""
    print(f"[LOAD] Reading {path}...")
    df = pd.read_csv(path, low_memory=False)

    # Fix mixed types
    numeric_cols_to_fix = ["weak_foot", "skill_moves", "international_reputation"]
    for col in numeric_cols_to_fix:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.columns = (df.columns.str.lower().str.strip()
                  .str.replace(" ", "_").str.replace("[", "")
                  .str.replace("]", "").str.replace("(", "")
                  .str.replace(")", ""))

    print(f"[OK] Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def handle_fifa_versions(df):
    """Track FIFA version"""
    if "fifa_version" in df.columns:
        versions = sorted(df["fifa_version"].unique())
        print(f"[VERSIONS] Found FIFA: {', '.join(map(str, versions))}")
        df["fifa_version"] = df["fifa_version"].astype(str)
    else:
        df["fifa_version"] = "unknown"
    return df


def clean_leagues(df):
    """Standardize league names"""
    league_col = None
    for col in ["league_name", "league"]:
        if col in df.columns:
            league_col = col
            break

    if league_col:
        league_normalized = (df[league_col].astype(str).str.strip()
                             .str.title().fillna("Unknown"))
        print(f"[LEAGUES] Found {league_normalized.nunique()} unique leagues")
    else:
        league_normalized = pd.Series(["Unknown"] * len(df), index=df.index)
    return league_normalized.rename("league_normalized")


def create_player_id(df):
    """Create unique player ID"""
    base_id = (df["long_name"].astype(str).str.lower()
               .str.replace(" ", "_").str.replace(",", ""))

    if "club_name" in df.columns:
        club = (df["club_name"].fillna("").astype(str).str.lower()
                .str.replace(" ", "_").str.replace(",", ""))
        base_id = base_id + "_" + club

    if "fifa_version" in df.columns:
        base_id = base_id + "_v" + df["fifa_version"].astype(str)

    player_id = base_id
    print(f"[PLAYER_ID] Created {player_id.nunique():,} unique IDs")
    return player_id.rename("player_id")


def fuzzy_match_names(df, threshold=0.7):
    """Fuzzy match short to long names"""
    if "long_name" not in df.columns or "short_name" not in df.columns:
        return pd.DataFrame(index=df.index)

    def fuzzy_score(short, long):
        if pd.isna(short) or pd.isna(long):
            return 0.0
        s = str(short).lower().strip()
        l = str(long).lower().strip()
        return SequenceMatcher(None, s, l).ratio()

    name_match_score = df.apply(
        lambda row: fuzzy_score(row["short_name"], row["long_name"]), axis=1)
    name_mismatch = name_match_score < threshold
    mismatches = name_mismatch.sum()
    print(f"[FUZZY_MATCH] {mismatches:,} potential mismatches")
    return pd.DataFrame({
        "name_match_score": name_match_score,
        "name_mismatch": name_mismatch
    })


def clean_positions(df):
    """Clean positions (no grouping, position-specific)"""
    possible_cols = ["player_positions", "pos", "position", "positions"]
    
    position_col = None
    for col in possible_cols:
        if col in df.columns:
            position_col = col
            break

    if position_col is None:
        raise ValueError("No position column found")

    print(f"[POSITIONS] Using column: '{position_col}'")

    position = (df[position_col].astype(str).str.upper()
                .str.strip().fillna("Unknown"))

    all_positions = set()
    for pos_str in position.unique():
        if pos_str not in ["Unknown", "NAN", "UNKNOWN"]:
            positions = [p.strip() for p in str(pos_str).split(",")]
            all_positions.update(positions)

    print(f"[POSITIONS] Found {len(all_positions)} unique positions")
    print(f"  -> {', '.join(sorted(all_positions))}")
    return position.rename("position")


def remove_duplicates(df):
    """Remove duplicates"""
    subset = []
    for col in ["long_name", "club_name", "fifa_version"]:
        if col in df.columns:
            subset.append(col)

    if subset:
        before = len(df)
        df = df.drop_duplicates(subset=subset, keep="first")
        if before - len(df) > 0:
            print(f"[DUPLICATES] Removed {before - len(df)} duplicates")
    return df


def handle_missing_values(df):
    """Fill missing values"""
    for col in ["overall", "potential"]:
        if col in df.columns:
            before = len(df)
            df = df.dropna(subset=[col])
            dropped = before - len(df)
            if dropped > 0:
                print(f"[MISSING] Dropped {dropped} rows missing '{col}'")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")
    return df


def select_columns(df):
    """Select key columns"""
    keep_cols = [
        "fifa_version", "long_name", "short_name", "player_id", "position",
        "overall", "potential", "age_fifa", "club_name", "league_normalized",
        "nationality_name", "value_eur", "wage_eur", "preferred_foot",
        "weak_foot", "skill_moves", "international_reputation",
        "pace", "shooting", "passing", "dribbling", "defending", "physic",
        "height_cm", "weight_kg", "body_type", "name_match_score", "name_mismatch",
        # FBref stats for performance index
        "playing_time_min",  # will be renamed to minutes_played
        "performance_save%",  # save_pct
        "performance_ga90",  # goals_conceded
        "per_90_minutes_performance_cs",  # clean_sheets
        "per_90_minutes_tackles_tklw",  # tackles_won
        "per_90_minutes_int",  # interceptions
        "per_90_minutes_clr",  # aerial_duels_won (approximation)
        "per_90_minutes_blocks_blocks",  # blocks
        "per_90_minutes_blocks_pass",  # progressive_passes_allowed (approximation)
        "total_cmp%",  # pass_completion
        "per_90_minutes_prgp",  # progressive_passes
        "per_90_minutes_xag",  # xa
        "per_90_minutes_prgc",  # progressive_carries
        "sca_sca90",  # shot_creating_actions
        "per_90_minutes_gls",  # goals
        "per_90_minutes_xg",  # xg
        "standard_sot/90",  # shots_on_target
        "standard_g/sot",  # conversion_rate
    ]

    available_cols = [c for c in keep_cols if c in df.columns]
    df = df[available_cols]
    print(f"[COLUMNS] Selected {len(df.columns)} columns")
    
    # Rename columns for consistency
    rename_map = {
        "playing_time_min": "minutes_played",
    }
    df = df.rename(columns=rename_map)
    
    return df


def defragment_df(df):
    """Defragment DataFrame memory after column assignment."""
    return df.copy(deep=True)


def save_processed_data(df, path=OUTPUT_PATH):
    """Save cleaned data"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    size_kb = df.memory_usage(deep=True).sum() / 1024
    print(f"\n[SUCCESS] Saved to {path}")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Size: {size_kb:,.1f} KB")


def run_pipeline():
    """Execute pipeline"""
    print("\n" + "="*60)
    print("FIFA DATA CLEANING PIPELINE")
    print("="*60 + "\n")

    try:
        df = load_data()
        df = handle_fifa_versions(df)
        df = remove_duplicates(df)
        df = handle_missing_values(df)

        new_columns = {
            "league_normalized": clean_leagues(df),
            "position": clean_positions(df),
            "player_id": create_player_id(df)
        }

        fuzzy_cols = fuzzy_match_names(df)
        if not fuzzy_cols.empty:
            new_columns.update({
                "name_match_score": fuzzy_cols["name_match_score"],
                "name_mismatch": fuzzy_cols["name_mismatch"]
            })

        df = df.assign(**new_columns)
        df = select_columns(df)
        df = defragment_df(df)
        save_processed_data(df)
        print("\n" + "="*60)
        print("[DONE] Pipeline completed!")
        print("="*60 + "\n")
        return df
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    run_pipeline()
