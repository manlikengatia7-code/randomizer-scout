import numpy as np
import pandas as pd

try:
    # Try relative import first (when used as package module)
    from .feature_engineering import map_position_to_role, ROLE_FEATURES
except ImportError:
    # Fall back to absolute import (when run directly)
    from feature_engineering import map_position_to_role, ROLE_FEATURES


ROLE_SCORE_WEIGHTS = {
    'GK': {
        'performance_save%': 0.35,
        'performance_ga90': 0.25,
        'per_90_minutes_performance_cs': 0.40,
    },
    'CB': {
        'per_90_minutes_tackles_tklw': 0.25,
        'per_90_minutes_int': 0.25,
        'per_90_minutes_clr': 0.20,
        'per_90_minutes_blocks_blocks': 0.15,
        'per_90_minutes_blocks_pass': 0.15,
    },
    'FB': {
        'per_90_minutes_tackles_tklw': 0.20,
        'per_90_minutes_int': 0.20,
        'per_90_minutes_clr': 0.15,
        'per_90_minutes_blocks_blocks': 0.15,
        'per_90_minutes_blocks_pass': 0.30,
    },
    'DM': {
        'total_cmp%': 0.25,
        'per_90_minutes_prgp': 0.25,
        'per_90_minutes_xag': 0.20,
        'per_90_minutes_prgc': 0.30,
    },
    'CM': {
        'total_cmp%': 0.20,
        'per_90_minutes_prgp': 0.25,
        'per_90_minutes_xag': 0.20,
        'per_90_minutes_prgc': 0.35,
    },
    'AM': {
        'total_cmp%': 0.15,
        'per_90_minutes_prgp': 0.20,
        'per_90_minutes_xag': 0.25,
        'per_90_minutes_prgc': 0.40,
    },
    'WINGER': {
        'per_90_minutes_prgc': 0.25,
        'sca_sca90': 0.35,
        'per_90_minutes_xag': 0.40,
    },
    'ST': {
        'per_90_minutes_gls': 0.25,
        'per_90_minutes_xg': 0.25,
        'standard_sot/90': 0.20,
        'standard_g/sot': 0.30,
    },
}

NEGATIVE_FEATURES = {
    'performance_ga90',
    'per_90_minutes_blocks_pass',
}


def _scale_0_1(series: pd.Series) -> pd.Series:
    values = series.astype(float)
    minimum = values.min()
    maximum = values.max()
    if pd.isna(minimum) or pd.isna(maximum) or minimum == maximum:
        return pd.Series(0.0, index=series.index)
    scaled = (values - minimum) / (maximum - minimum)
    return scaled.clip(0.0, 1.0)


def _signed_feature(series: pd.Series, feature: str) -> pd.Series:
    scaled = _scale_0_1(series.fillna(0))
    return 1.0 - scaled if feature in NEGATIVE_FEATURES else scaled


def compute_performance_index(
    df: pd.DataFrame,
    position_col: str = 'position',
    role_col: str = 'role',
    role_weights_override: dict | None = None,
) -> pd.DataFrame:
    """Compute a role-aware performance index from FBref/FIFA-derived features."""
    output = df.copy()
    if role_col not in output.columns:
        if position_col not in output.columns:
            raise KeyError(f"Position column '{position_col}' does not exist")
        output = map_position_to_role(output, position_col=position_col)

    # Use provided weights or defaults
    weights_to_use = role_weights_override if role_weights_override is not None else ROLE_SCORE_WEIGHTS

    output['performance_index'] = 0.0

    for role, feature_weights in weights_to_use.items():
        mask = output.get('role') == role
        if not mask.any():
            continue

        available_features = [f for f in feature_weights if f in output.columns]
        if not available_features:
            continue

        role_data = output.loc[mask, available_features].fillna(0).astype(float)
        normalized = pd.DataFrame({
            feature: _signed_feature(role_data[feature], feature)
            for feature in available_features
        }, index=role_data.index)

        weights = np.array([feature_weights[feature] for feature in available_features], dtype=float)
        weights /= weights.sum()
        output.loc[mask, 'performance_index'] = normalized.dot(weights)

    if output['performance_index'].max() > 0:
        output['performance_index'] = output['performance_index'] / output['performance_index'].max()

    return output


def compute_overall_rating(
    df: pd.DataFrame,
    index_col: str = 'performance_index',
    rating_col: str = 'rating',
    floor: int = 45,
    ceiling: int = 95,
) -> pd.DataFrame:
    """Convert a performance index into a FIFA-like 0-100 numeric rating."""
    if index_col not in df.columns:
        raise KeyError(f"Index column '{index_col}' does not exist")

    output = df.copy()
    score = output[index_col].astype(float).fillna(0)
    rank = score.rank(pct=True, method='average')
    output[rating_col] = floor + rank * (ceiling - floor)
    output[rating_col] = output[rating_col].round(1)
    return output


def compute_potential_rating(
    df: pd.DataFrame,
    current_rating_col: str = 'rating',
    age_col: str = 'age_fifa',
    fifa_potential_col: str = 'potential',
    league_col: str = 'league_normalized',
    output_col: str = 'potential_rating',
) -> pd.DataFrame:
    """Estimate a potential score using age, consistency, and available FIFA potential."""
    output = df.copy()
    if current_rating_col not in output.columns:
        raise KeyError(f"Current rating column '{current_rating_col}' is required")

    current = output[current_rating_col].astype(float).fillna(0)
    age = output.get(age_col, pd.Series(np.nan, index=output.index)).astype(float)
    fifa_potential = output.get(fifa_potential_col, pd.Series(np.nan, index=output.index)).astype(float)

    age_factor = np.clip((28 - age) / 15, 0.0, 1.0)
    age_boost = age_factor * 8.0

    if league_col in output.columns:
        minutes_bonus = output.get('minutes_played', pd.Series(0.0, index=output.index)).astype(float)
        match_factor = np.clip(minutes_bonus / 2500.0, 0.0, 1.0)
    else:
        match_factor = pd.Series(1.0, index=output.index)

    projected = current + age_boost * match_factor

    output[output_col] = projected
    if fifa_potential_col in output.columns:
        mask_known = ~fifa_potential.isna() & (fifa_potential > 0)
        output.loc[mask_known, output_col] = (
            current[mask_known] * 0.4
            + fifa_potential[mask_known] * 0.4
            + projected[mask_known] * 0.2
        )

    output[output_col] = output[output_col].clip(0, 100).round(1)
    return output


def _regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true = y_true.astype(float).dropna()
    y_pred = y_pred.astype(float).reindex(y_true.index)

    diff = y_pred - y_true
    mse = np.mean(np.square(diff))
    variance = np.var(y_true)
    r2 = 1 - mse / variance if variance > 0 else 0.0

    true_rank = y_true.rank(pct=True)
    pred_rank = y_pred.rank(pct=True)
    spearman = true_rank.corr(pred_rank)

    return {
        'mae': float(np.mean(np.abs(diff))),
        'rmse': float(np.sqrt(mse)),
        'r2': float(r2),
        'spearman': float(spearman if not pd.isna(spearman) else 0.0),
    }


def precision_at_k(y_true: pd.Series, y_pred: pd.Series, k: int) -> float:
    """Calculate Precision@K: fraction of top-K predicted players that are truly top-K."""
    if len(y_true) < k or len(y_pred) < k:
        return 0.0

    # Get top K by predicted rating (descending)
    top_k_pred_indices = y_pred.nlargest(k).index

    # Get top K by true rating (descending)
    top_k_true_indices = y_true.nlargest(k).index

    # Count how many predicted top-K are in true top-K
    hits = len(set(top_k_pred_indices) & set(top_k_true_indices))

    return hits / k


def ranking_stability_test(
    df: pd.DataFrame,
    weight_variations: dict | None = None,
    k: int = 50,
    perturbation: float = 0.1,
) -> dict:
    """Test ranking stability under weight perturbations."""
    np.random.seed(42)  # For reproducible perturbations
    
    if weight_variations is None:
        weight_variations = ROLE_SCORE_WEIGHTS.copy()

    # Compute baseline ratings
    baseline_df = compute_performance_index(df)
    baseline_df = compute_overall_rating(baseline_df)
    baseline_top_k = baseline_df.nlargest(k, 'rating')['player_id'].tolist()

    stability_results = []

    for role, weights in weight_variations.items():
        # Create perturbed weights for this role
        perturbed_weights = {}
        for feature, weight in weights.items():
            # Add random perturbation
            noise = np.random.normal(0, perturbation)
            perturbed_weights[feature] = max(0.01, weight + noise * weight)

        # Normalize perturbed weights
        total = sum(perturbed_weights.values())
        perturbed_weights = {f: w/total for f, w in perturbed_weights.items()}

        # Create full weights dict with this role's weights perturbed
        full_perturbed_weights = ROLE_SCORE_WEIGHTS.copy()
        full_perturbed_weights[role] = perturbed_weights

        # Compute ratings with perturbed weights
        perturbed_df = compute_performance_index(df, role_weights_override=full_perturbed_weights)
        perturbed_df = compute_overall_rating(perturbed_df)
        perturbed_top_k = perturbed_df.nlargest(k, 'rating')['player_id'].tolist()

        # Calculate rank overlap
        overlap = len(set(baseline_top_k) & set(perturbed_top_k))
        stability_results.append({
            'role': role,
            'overlap_ratio': overlap / k,
            'jaccard_similarity': overlap / (2*k - overlap) if (2*k - overlap) > 0 else 0.0,
        })

    return {
        'average_overlap': np.mean([r['overlap_ratio'] for r in stability_results]),
        'role_stability': stability_results,
        'perturbation_level': perturbation,
    }


def cross_league_bias_detection(
    df: pd.DataFrame,
    epl_leagues: list = ['Premier League'],
    rating_col: str = 'rating',
    league_col: str = 'league_normalized',
) -> dict:
    """Detect cross-league biases and rating inflation."""
    if league_col not in df.columns or rating_col not in df.columns:
        raise KeyError(f"Required columns '{league_col}' or '{rating_col}' not found")

    # Split into EPL and non-EPL
    epl_mask = df[league_col].isin(epl_leagues)
    epl_ratings = df.loc[epl_mask, rating_col]
    non_epl_ratings = df.loc[~epl_mask, rating_col]

    # Basic statistics
    epl_stats = {
        'count': len(epl_ratings),
        'mean': float(epl_ratings.mean()),
        'std': float(epl_ratings.std()),
        'median': float(epl_ratings.median()),
        'min': float(epl_ratings.min()),
        'max': float(epl_ratings.max()),
    }

    non_epl_stats = {
        'count': len(non_epl_ratings),
        'mean': float(non_epl_ratings.mean()),
        'std': float(non_epl_ratings.std()),
        'median': float(non_epl_ratings.median()),
        'min': float(non_epl_ratings.min()),
        'max': float(non_epl_ratings.max()),
    }

    # Rating inflation metrics
    mean_diff = epl_stats['mean'] - non_epl_stats['mean']
    relative_inflation = mean_diff / non_epl_stats['mean'] if non_epl_stats['mean'] > 0 else 0.0

    # Statistical significance (t-test approximation)
    if len(epl_ratings) > 1 and len(non_epl_ratings) > 1:
        pooled_std = np.sqrt(
            (epl_stats['std']**2 / len(epl_ratings)) +
            (non_epl_stats['std']**2 / len(non_epl_ratings))
        )
        t_stat = mean_diff / pooled_std if pooled_std > 0 else 0.0
        # Rough p-value approximation (two-tailed)
        p_value = 2 * (1 - abs(t_stat) / 3.0) if abs(t_stat) < 3.0 else 0.0
    else:
        t_stat = 0.0
        p_value = 1.0

    # Distribution comparison
    epl_percentiles = epl_ratings.quantile([0.25, 0.75, 0.9, 0.95]).to_dict()
    non_epl_percentiles = non_epl_ratings.quantile([0.25, 0.75, 0.9, 0.95]).to_dict()

    return {
        'epl_stats': epl_stats,
        'non_epl_stats': non_epl_stats,
        'rating_inflation': {
            'mean_difference': float(mean_diff),
            'relative_inflation_pct': float(relative_inflation * 100),
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant_inflation': abs(t_stat) > 2.0,  # Rough significance threshold
        },
        'percentile_comparison': {
            'epl': epl_percentiles,
            'non_epl': non_epl_percentiles,
        },
        'recommendation': (
            "EPL ratings appear inflated" if relative_inflation > 0.05 and p_value < 0.05
            else "No significant rating inflation detected"
        ),
    }


def evaluate_rating_model(
    df: pd.DataFrame,
    actual_col: str = 'overall',
    predicted_col: str = 'rating',
    group_col: str = 'league_normalized',
) -> dict:
    """Compute player-level and league-level evaluation metrics."""
    if actual_col not in df.columns or predicted_col not in df.columns:
        raise KeyError(f"Required columns '{actual_col}' or '{predicted_col}' not found")

    metrics = {
        'player_level': _regression_metrics(df[actual_col], df[predicted_col]),
        'league_level': {},
    }

    # Add Precision@K metrics
    metrics['player_level']['precision_at_10'] = precision_at_k(df[actual_col], df[predicted_col], 10)
    metrics['player_level']['precision_at_50'] = precision_at_k(df[actual_col], df[predicted_col], 50)

    if group_col in df.columns:
        league_summary = []
        for league, group in df.groupby(df[group_col].fillna('Unknown')):
            if group.empty:
                continue
            league_metrics = _regression_metrics(group[actual_col], group[predicted_col])
            league_metrics['precision_at_10'] = precision_at_k(group[actual_col], group[predicted_col], 10)
            league_metrics['precision_at_50'] = precision_at_k(group[actual_col], group[predicted_col], 50)
            league_summary.append({
                'league': league,
                'count': int(len(group)),
                **league_metrics,
                'mean_actual': float(group[actual_col].mean()),
                'mean_predicted': float(group[predicted_col].mean()),
            })

        metrics['league_level'] = {
            'summary': sorted(league_summary, key=lambda item: item['rmse']),
            'average_rmse': float(np.mean([item['rmse'] for item in league_summary])) if league_summary else 0.0,
            'average_mae': float(np.mean([item['mae'] for item in league_summary])) if league_summary else 0.0,
            'average_precision_at_10': float(np.mean([item['precision_at_10'] for item in league_summary])) if league_summary else 0.0,
            'average_precision_at_50': float(np.mean([item['precision_at_50'] for item in league_summary])) if league_summary else 0.0,
            'league_count': len(league_summary),
        }

    return metrics


def summarize_by_league(
    df: pd.DataFrame,
    rating_col: str = 'rating',
    league_col: str = 'league_normalized',
) -> pd.DataFrame:
    """Produce an aggregate league-level profile for rating comparison."""
    if league_col not in df.columns or rating_col not in df.columns:
        raise KeyError(f"Required columns '{league_col}' or '{rating_col}' are missing")

    summary = df.groupby(df[league_col].fillna('Unknown')).agg(
        players=('player_id', 'nunique') if 'player_id' in df.columns else ('long_name', 'count'),
        avg_rating=(rating_col, 'mean'),
        avg_overall=('overall', 'mean') if 'overall' in df.columns else (rating_col, 'mean'),
        avg_potential=('potential_rating', 'mean') if 'potential_rating' in df.columns else (rating_col, 'mean'),
    ).reset_index()

    summary['avg_rating'] = summary['avg_rating'].round(1)
    if 'avg_potential' in summary.columns:
        summary['avg_potential'] = summary['avg_potential'].round(1)
    return summary.sort_values('avg_rating', ascending=False)


if __name__ == '__main__':
    print('rating_engine module loaded successfully')
