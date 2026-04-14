import pandas as pd
import numpy as np

POSITION_ROLE_MAP = [
    (['GK'], 'GK'),
    (['RCB', 'LCB', 'CB', 'CENTER-BACK', 'CENTRE-BACK'], 'CB'),
    (['LWB', 'RWB', 'WB', 'FB', 'LB', 'RB', 'FULLBACK', 'WINGBACK', 'FULL-BACK', 'WING-BACK'], 'FB'),
    (['CDM', 'DM', 'DEFENSIVE MIDFIELD', 'DEF MID'], 'DM'),
    (['CAM', 'AM', 'ATTACKING MIDFIELD', 'ATTACK MID', 'OFFENSIVE MIDFIELD'], 'AM'),
    (['LM', 'RM', 'LW', 'RW', 'WINGER', 'WIDE MID'], 'WINGER'),
    (['CM', 'MC', 'MIDFIELD', 'CENTRAL MID'], 'CM'),
    (['ST', 'CF', 'FORWARD', 'STRIKER', 'SECOND STRIKER', 'SS'], 'ST'),
]

ROLE_FEATURES = {
    'GK': ['performance_save%', 'performance_ga90', 'per_90_minutes_performance_cs'],
    'CB': ['per_90_minutes_tackles_tklw', 'per_90_minutes_int', 'per_90_minutes_clr', 'per_90_minutes_blocks_blocks', 'per_90_minutes_blocks_pass'],
    'FB': ['per_90_minutes_tackles_tklw', 'per_90_minutes_int', 'per_90_minutes_clr', 'per_90_minutes_blocks_blocks', 'per_90_minutes_blocks_pass'],
    'DM': ['total_cmp%', 'per_90_minutes_prgp', 'per_90_minutes_xag', 'per_90_minutes_prgc'],
    'CM': ['total_cmp%', 'per_90_minutes_prgp', 'per_90_minutes_xag', 'per_90_minutes_prgc'],
    'AM': ['total_cmp%', 'per_90_minutes_prgp', 'per_90_minutes_xag', 'per_90_minutes_prgc'],
    'WINGER': ['per_90_minutes_prgc', 'sca_sca90', 'per_90_minutes_xag'],
    'ST': ['per_90_minutes_gls', 'per_90_minutes_xg', 'standard_sot/90', 'standard_g/sot'],
}


def standardize_role(position):
    """Map raw position labels into tactical role clusters."""
    if pd.isna(position):
        return 'UNKNOWN'

    position_str = str(position).upper().strip()
    if not position_str or position_str in {'UNKNOWN', 'NAN'}:
        return 'UNKNOWN'

    for keys, role in POSITION_ROLE_MAP:
        if any(key in position_str for key in keys):
            return role

    for part in [p.strip() for p in position_str.replace('/', ',').split(',') if p.strip()]:
        for keys, role in POSITION_ROLE_MAP:
            if any(key in part for key in keys):
                return role

    return 'UNKNOWN'


def map_position_to_role(df, position_col='position'):
    """Add a normalized tactical role column to the DataFrame."""
    if position_col not in df.columns:
        raise KeyError(f"Position column '{position_col}' not found in DataFrame")

    df = df.copy()
    df['role'] = df[position_col].apply(standardize_role)
    return df


def available_role_features(role, columns):
    """Return the list of valid feature columns for a role."""
    return [col for col in ROLE_FEATURES.get(role, []) if col in columns]


def compute_objective_performance_score(df):
    """Compute a role-aware objective performance score for each player."""
    df = df.copy()
    df['objective_performance_score'] = 0.0

    if 'role' not in df.columns:
        raise KeyError("DataFrame must contain a 'role' column before computing scores")

    for role, feature_list in ROLE_FEATURES.items():
        role_mask = df['role'] == role
        if not role_mask.any():
            continue

        selected = available_role_features(role, df.columns)
        if not selected:
            continue

        role_data = df.loc[role_mask, selected].fillna(0).astype(float)
        means = role_data.mean()
        stds = role_data.std(ddof=0).replace(0, 1)

        normalized = (role_data - means) / stds
        normalized = normalized.replace([np.inf, -np.inf], 0).fillna(0)

        df.loc[role_mask, 'objective_performance_score'] = (
            normalized.sum(axis=1) / max(1, len(selected))
        )

    return df


def build_position_specific_features(df, position_col='position'):
    """Create standardized role assignments and objective performance scores."""
    df = map_position_to_role(df, position_col=position_col)
    df = compute_objective_performance_score(df)
    return df


def describe_role_feature_set(role):
    """Return the feature set used for a tactical role."""
    return ROLE_FEATURES.get(role, [])


def summarize_roles():
    """Return the known tactical role clusters and their standard labels."""
    return {
        'GK': 'Goalkeeper',
        'CB': 'Centre-Back',
        'FB': 'Fullback / Wingback',
        'DM': 'Defensive Midfielder',
        'CM': 'Central Midfielder',
        'AM': 'Attacking Midfielder',
        'WINGER': 'Winger',
        'ST': 'Striker',
    }
