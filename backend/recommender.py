import numpy as np
import pandas as pd
import warnings

try:
    from .feature_engineering import (
        ROLE_FEATURES,
        available_role_features,
        map_position_to_role,
        standardize_role,
    )
    from .rating_engine import (
        ROLE_SCORE_WEIGHTS,
        compute_overall_rating,
        compute_performance_index,
    )
except ImportError:
    from feature_engineering import (
        ROLE_FEATURES,
        available_role_features,
        map_position_to_role,
        standardize_role,
    )
    from rating_engine import (
        ROLE_SCORE_WEIGHTS,
        compute_overall_rating,
        compute_performance_index,
    )

DEFAULT_MINIMUM_MINUTES = 600
RECOMMENDATION_LABELS = [
    (0.85, 'Elite'),
    (0.75, 'High Potential'),
    (0.60, 'Rotation Option'),
    (0.00, 'Risky Pick'),
]
NEGATIVE_FEATURES = {
    'performance_ga90',
    'per_90_minutes_blocks_pass',
}


def _safe_numeric(series, default=0.0):
    return pd.to_numeric(series, errors='coerce').fillna(default)


def _normalize_feature(series: pd.Series, negative: bool = False) -> pd.Series:
    values = _safe_numeric(series)
    if values.nunique(dropna=True) <= 1:
        result = pd.Series(0.0, index=series.index)
    else:
        result = values.rank(pct=True, method='average').fillna(0.0)
    return 1.0 - result if negative else result


def _clean_text(value):
    if pd.isna(value):
        return ''
    return str(value).strip().upper()


def validate_role_weight_coverage(players: pd.DataFrame) -> dict:
    """Verify that each active role has defined, available feature weights."""
    summary = {}
    if 'role' not in players.columns:
        return summary

    roles = players['role'].dropna().unique().tolist()
    for role in roles:
        available_weights = ROLE_SCORE_WEIGHTS.get(role)
        if available_weights is None:
            summary[role] = {
                'status': 'missing_role_weights',
                'required_features': [],
                'available_features': [],
            }
            continue

        available = [feature for feature in available_weights if feature in players.columns]
        missing = [feature for feature in available_weights if feature not in players.columns]
        summary[role] = {
            'status': 'ok' if available else 'missing_all_features',
            'required_features': list(available_weights.keys()),
            'available_features': available,
            'missing_features': missing,
        }
        if not available:
            warnings.warn(
                f"Role '{role}' has ROLE_SCORE_WEIGHTS defined but no matching data columns available.",
                UserWarning,
            )

    return summary


def load_players(dataFrame: pd.DataFrame) -> pd.DataFrame:
    """Normalize player dataset and add role-aware indices for recommendations."""
    if isinstance(dataFrame, str):
        players = pd.read_csv(dataFrame)
    else:
        players = dataFrame.copy()

    if 'role' not in players.columns:
        if 'position' in players.columns:
            players = map_position_to_role(players, position_col='position')
        else:
            players['role'] = 'UNKNOWN'

    if players.empty:
        players = players.copy()
        players['performance_index'] = players.get('performance_index', pd.Series(dtype=float, index=players.index))
        players['rating'] = players.get('rating', pd.Series(dtype=float, index=players.index))
        players['rating_normalized'] = pd.Series(dtype=float, index=players.index)
        players['age'] = players.get('age', players.get('age_fifa', pd.Series(dtype=float, index=players.index)))
        players['minutes_played'] = players.get('minutes_played', pd.Series(dtype=float, index=players.index)).fillna(0.0)
        return players

    for column in ['age', 'age_fifa', 'minutes_played', 'performance_index', 'rating']:
        if column in players.columns:
            players[column] = pd.to_numeric(players[column], errors='coerce')

    if 'performance_index' not in players.columns or players['performance_index'].isna().any():
        players = compute_performance_index(players)

    if 'rating' not in players.columns or players['rating'].isna().any():
        players = compute_overall_rating(players, index_col='performance_index', rating_col='rating')

    players['rating_normalized'] = ((players['rating'] - 45.0) / 50.0).clip(0.0, 1.0)
    players['age'] = players.get('age', players.get('age_fifa', pd.Series(np.nan, index=players.index)))
    players['minutes_played'] = players.get('minutes_played', pd.Series(0.0, index=players.index)).fillna(0.0)

    return players


def _normalize_query_list(values):
    if values is None:
        return []
    if isinstance(values, str):
        return [values.strip().upper()]
    if isinstance(values, (list, tuple, set)):
        return [str(v).strip().upper() for v in values if str(v).strip()]
    return [str(values).strip().upper()]


def _extract_age_bounds(age_range):
    if age_range is None:
        return None, None
    if isinstance(age_range, dict):
        return age_range.get('min'), age_range.get('max')
    if isinstance(age_range, (list, tuple)):
        if len(age_range) >= 2:
            return age_range[0], age_range[1]
        if len(age_range) == 1:
            return age_range[0], None
    return age_range, None


def filter_players(players: pd.DataFrame, query: dict) -> pd.DataFrame:
    """Apply hard constraints and remove invalid scout candidates."""
    if query is None:
        query = {}

    filtered = players.copy()
    if 'role' not in filtered.columns and 'position' in filtered.columns:
        filtered = map_position_to_role(filtered)

    for numeric_column in ['age', 'age_fifa', 'minutes_played', 'performance_index', 'rating']:
        if numeric_column in filtered.columns:
            filtered[numeric_column] = pd.to_numeric(filtered[numeric_column], errors='coerce')

    desired_role = query.get('position') or query.get('role')
    if desired_role:
        desired_role = standardize_role(desired_role)
        if desired_role != 'UNKNOWN':
            filtered = filtered[filtered['role'] == desired_role]

    min_rating = query.get('min_rating') or query.get('minimum_rating')
    if min_rating is not None:
        filtered = filtered[filtered['rating'].astype(float) >= float(min_rating)]

    min_performance = query.get('min_performance_index') or query.get('min_ops')
    if min_performance is not None:
        filtered = filtered[filtered['performance_index'].astype(float) >= float(min_performance)]

    discovery_mode = bool(query.get('discovery_mode', False))
    min_minutes = query.get('min_minutes', 400 if discovery_mode else DEFAULT_MINIMUM_MINUTES)
    if min_minutes is not None:
        filtered = filtered[filtered['minutes_played'].astype(float) >= float(min_minutes)]

    min_age, max_age = _extract_age_bounds(query.get('age_range'))
    min_age = query.get('min_age', min_age)
    max_age = query.get('max_age', max_age)
    if min_age is not None:
        filtered = filtered[filtered['age'].astype(float) >= float(min_age)]
    if max_age is not None:
        filtered = filtered[filtered['age'].astype(float) <= float(max_age)]

    leagues = _normalize_query_list(query.get('leagues') or query.get('league'))
    if leagues:
        league_column = 'league' if 'league' in filtered.columns else 'league_normalized'
        if league_column in filtered.columns:
            filtered = filtered[filtered[league_column].astype(str).str.upper().isin(leagues)]

    clubs = _normalize_query_list(query.get('clubs') or query.get('club'))
    if clubs and 'club' in filtered.columns:
        filtered = filtered[filtered['club'].astype(str).str.upper().isin(clubs)]

    return filtered.reset_index(drop=True)


def _normalize_features_in_candidates(candidates: pd.DataFrame, features: set) -> pd.DataFrame:
    candidates = candidates.copy()
    for feature in features:
        if feature not in candidates.columns:
            continue
        normalized_name = f'normalized_{feature}'
        candidates[normalized_name] = _normalize_feature(
            candidates[feature], negative=(feature in NEGATIVE_FEATURES)
        )
    return candidates


def _score_role_features(candidates: pd.DataFrame, role_weights: dict) -> pd.Series:
    scores = pd.Series(0.0, index=candidates.index)
    for role, weights in role_weights.items():
        mask = candidates['role'] == role
        if not mask.any():
            continue

        available = [feature for feature in weights if f'normalized_{feature}' in candidates.columns]
        if not available:
            continue

        normalized_columns = [f'normalized_{feature}' for feature in available]
        weight_values = np.array([weights[feature] for feature in available], dtype=float)
        weight_values /= weight_values.sum()
        scores.loc[mask] = candidates.loc[mask, normalized_columns].dot(weight_values)

    return scores


def _score_priority_weights(candidates: pd.DataFrame, priority_weights: dict) -> pd.Series:
    if not priority_weights:
        return pd.Series(np.nan, index=candidates.index)

    available = [feature for feature in priority_weights if f'normalized_{feature}' in candidates.columns]
    if not available:
        return pd.Series(np.nan, index=candidates.index)

    normalized_columns = [f'normalized_{feature}' for feature in available]
    weight_values = np.array([priority_weights[feature] for feature in available], dtype=float)
    if weight_values.sum() == 0:
        return pd.Series(np.nan, index=candidates.index)
    weight_values /= weight_values.sum()
    return candidates[normalized_columns].dot(weight_values)


def compute_score(player: pd.Series, role_weights: dict) -> float:
    """Compute a weighted role score for a single player profile."""
    features = [feature for feature in role_weights if feature in player.index]
    if not features:
        return 0.0

    normalized_values = []
    weights = []
    for feature in features:
        normalized_feature = f'normalized_{feature}'
        if normalized_feature in player.index:
            normalized_values.append(float(player[normalized_feature]))
        else:
            normalized_values.append(float(player.get(feature, 0.0)))
        weights.append(float(role_weights[feature]))

    weight_array = np.array(weights, dtype=float)
    if weight_array.sum() == 0:
        return 0.0
    weight_array /= weight_array.sum()
    return float(np.dot(normalized_values, weight_array))


def _label_for_score(score: float) -> str:
    for threshold, label in RECOMMENDATION_LABELS:
        if score >= threshold:
            return label
    return 'Risky Pick'


def _build_strengths_weaknesses(candidate: pd.Series) -> tuple[list[str], list[str]]:
    role = candidate.get('role', 'UNKNOWN')
    role_features = available_role_features(role, candidate.index)
    candidates = []

    for feature in role_features:
        normalized_name = f'normalized_{feature}'
        if normalized_name in candidate.index:
            candidates.append((feature, float(candidate[normalized_name])))

    if not candidates:
        return [], []

    candidates.sort(key=lambda item: item[1], reverse=True)
    strengths = [feature.replace('_', ' ').title() for feature, value in candidates[:2] if value >= 0.20]
    weaknesses = [feature.replace('_', ' ').title() for feature, value in candidates[-2:] if value <= 0.80]
    return strengths or [candidates[0][0].replace('_', ' ').title()], weaknesses or [candidates[-1][0].replace('_', ' ').title()]


def generate_report(candidate: pd.Series, requested_role: str | None = None) -> dict:
    """Create a transparent recommendation summary for a single player."""
    strengths = candidate.get('strengths')
    weaknesses = candidate.get('weaknesses')
    if strengths is None or weaknesses is None:
        strengths, weaknesses = _build_strengths_weaknesses(candidate)

    requested_role = standardize_role(requested_role) if requested_role else None
    suitability = 'Primary fit' if requested_role and candidate.get('role') == requested_role else 'Secondary fit'

    top_features = candidate.get('top_contributing_features', [])

    explanation = {
        'strengths': strengths,
        'weaknesses': weaknesses,
        'role_suitability': suitability,
        'top_contributing_features': top_features,
        'confidence_score': float(round(candidate.get('confidence_score', 0.0), 3)),
        'score_breakdown': {
            'role_score': float(round(candidate.get('role_score', 0.0), 3)),
            'performance_index': float(round(candidate.get('performance_index', 0.0), 3)),
            'fifa_rating': float(round(candidate.get('rating', 0.0), 1)),
            'confidence_score': float(round(candidate.get('confidence_score', 0.0), 3)),
            'final_score': float(round(candidate.get('final_score', 0.0), 3)),
        },
    }

    if top_features:
        explanation['why'] = f"Ranked because of strong {', '.join(top_features)}."

    if candidate.get('rating_normalized', 0.0) > candidate.get('performance_index', 0.0):
        explanation['note'] = 'Subjective rating is stronger than the objective performance index.'
    elif candidate.get('performance_index', 0.0) > candidate.get('rating_normalized', 0.0):
        explanation['note'] = 'Objective performance index exceeds FIFA-style normalized rating.'

    return explanation


def rank_players(players: pd.DataFrame, query: dict | None = None) -> pd.DataFrame:
    """Score candidate players and return a ranking sorted by recommendation strength."""
    if query is None:
        query = {}

    candidates = players.copy()
    query_weights = query.get('priority_weights') or {}
    feature_set = set(ROLE_SCORE_WEIGHTS.keys())
    for role_weights in ROLE_SCORE_WEIGHTS.values():
        feature_set.update(role_weights.keys())
    feature_set.update(query_weights.keys())
    candidates = _normalize_features_in_candidates(candidates, feature_set)

    validate_role_weight_coverage(candidates)
    candidates['role_score'] = _score_role_features(candidates, ROLE_SCORE_WEIGHTS)
    candidates['priority_score'] = _score_priority_weights(candidates, query_weights)
    candidates['performance_index_normalized'] = candidates['performance_index'].clip(0.0, 1.0)
    minutes = candidates['minutes_played'].fillna(0.0)
    percentile_95 = float(np.nanpercentile(minutes, 95)) if len(minutes) else 1.0
    reference_minutes = max(1.0, percentile_95)
    candidates['confidence_score'] = (np.log1p(minutes) / np.log1p(reference_minutes)).clip(0.0, 1.0)

    if candidates['priority_score'].notna().any():
        candidates['base_score'] = (
            candidates['priority_score'].fillna(candidates['role_score']) * 0.55
            + candidates['performance_index_normalized'] * 0.30
            + candidates['rating_normalized'] * 0.15
        )
    else:
        candidates['base_score'] = (
            candidates['role_score'] * 0.55
            + candidates['performance_index_normalized'] * 0.30
            + candidates['rating_normalized'] * 0.15
        )

    confidence_weight = float(query.get('confidence_weight', 0.0))
    confidence_weight = np.clip(confidence_weight, 0.0, 0.3)
    candidates['final_score'] = (
        candidates['base_score'] * (1.0 - confidence_weight)
        + candidates['confidence_score'] * confidence_weight
    ).clip(0.0, 1.0)
    candidates['recommendation_label'] = candidates['final_score'].apply(_label_for_score)

    candidate_qualities = candidates.apply(_build_strengths_weaknesses, axis=1)
    candidates['strengths'] = [qualities[0] for qualities in candidate_qualities]
    candidates['weaknesses'] = [qualities[1] for qualities in candidate_qualities]
    candidates['top_contributing_features'] = candidates.apply(_build_top_contributing_features, axis=1)

    sorted_candidates = candidates.sort_values('final_score', ascending=False).reset_index(drop=True)
    return sorted_candidates


def _build_top_contributing_features(candidate: pd.Series) -> list[str]:
    role = candidate.get('role', 'UNKNOWN')
    role_weights = ROLE_SCORE_WEIGHTS.get(role, {})
    contributions = []
    for feature, weight in role_weights.items():
        normalized_name = f'normalized_{feature}'
        if normalized_name in candidate.index:
            contributions.append((feature.replace('_', ' ').title(), float(candidate[normalized_name]) * float(weight)))
    contributions.sort(key=lambda item: item[1], reverse=True)
    return [feature for feature, _ in contributions[:3]]


def recommend(query: dict, players: pd.DataFrame) -> list[dict]:
    """Main entry: filter candidates, score them, and return the top recommendations."""
    loaded = load_players(players)
    filtered = filter_players(loaded, query)
    ranked = rank_players(filtered, query)
    top_n = int(query.get('top_n', 10))

    results = []
    requested_role = query.get('position') or query.get('role')
    for _, row in ranked.head(top_n).iterrows():
        results.append({
            'player_id': row.get('player_id'),
            'name': row.get('name') or row.get('player_name'),
            'role': row.get('role'),
            'final_score': float(round(row['final_score'] * 100.0, 1)),
            'confidence_score': float(round(row.get('confidence_score', 0.0) * 100.0, 1)),
            'recommendation': row['recommendation_label'],
            'strengths': row['strengths'],
            'weaknesses': row['weaknesses'],
            'recommendation_label': row['recommendation_label'],
            'report': generate_report(row, requested_role),
        })

    return results


if __name__ == '__main__':
    sample_query = {
        'position': 'CB',
        'min_rating': 70,
        'age_range': (18, 24),
        'min_minutes': 800,
        'top_n': 5,
    }
    print('Recommender loaded. Use recommend(query, players) to get ranked candidates.')
