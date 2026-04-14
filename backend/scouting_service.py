"""
Scouting Service Layer

This module provides a clean API for the scouting system.
It serves as the interface between the frontend and the backend components.
"""

import pandas as pd
from typing import Dict, List, Optional, Any
from pathlib import Path

# Import backend components
try:
    from .data_processing import load_data
    from .recommender import load_players, filter_players, rank_players, recommend
    from .rating_engine import compute_overall_rating, compute_potential_rating
    from .feature_engineering import map_position_to_role
except ImportError:
    from data_processing import load_data
    from recommender import load_players, filter_players, rank_players, recommend
    from rating_engine import compute_overall_rating, compute_potential_rating
    from feature_engineering import map_position_to_role

# Global data cache
_data_cache = None
_processed_cache = None

def _get_data() -> pd.DataFrame:
    """Get raw data with caching"""
    global _data_cache
    if _data_cache is None:
        _data_cache = load_data("data/processed/cleaned_data.csv")
    return _data_cache

def _get_processed_data() -> pd.DataFrame:
    """Get processed player data with caching"""
    global _processed_cache
    if _processed_cache is None:
        raw_data = _get_data()
        _processed_cache = load_players(raw_data)
    return _processed_cache

def get_players(filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Get all players with optional filtering.

    Args:
        filters: Optional filters like {'role': 'CB', 'min_rating': 70}

    Returns:
        List of player dictionaries
    """
    players_df = _get_processed_data()

    if filters:
        players_df = filter_players(players_df, filters)

    # Convert to list of dicts
    players_list = []
    for _, row in players_df.iterrows():
        player_dict = {
            'player_id': row.get('player_id'),
            'name': row.get('name') or row.get('long_name'),
            'role': row.get('role'),
            'overall_rating': float(row.get('rating', 0)),
            'potential_rating': float(row.get('potential_rating', 0)),
            'age': int(row.get('age', 0)),
            'club': row.get('club_name'),
            'league': row.get('league_normalized'),
            'minutes_played': int(row.get('minutes_played', 0)),
            'performance_index': float(row.get('performance_index', 0)),
        }
        players_list.append(player_dict)

    return players_list

def get_player(player_id: str) -> Optional[Dict[str, Any]]:
    """
    Get detailed information for a specific player.

    Args:
        player_id: The player ID to look up

    Returns:
        Player dictionary or None if not found
    """
    players_df = _get_processed_data()
    player_row = players_df[players_df['player_id'] == player_id]

    if player_row.empty:
        return None

    row = player_row.iloc[0]

    # Get strengths and weaknesses
    from recommender import _build_strengths_weaknesses
    strengths, weaknesses = _build_strengths_weaknesses(row)

    player_dict = {
        'player_id': row.get('player_id'),
        'name': row.get('name') or row.get('long_name'),
        'role': row.get('role'),
        'overall_rating': float(row.get('rating', 0)),
        'potential_rating': float(row.get('potential_rating', 0)),
        'age': int(row.get('age', 0)),
        'club': row.get('club_name'),
        'league': row.get('league_normalized'),
        'nationality': row.get('nationality_name'),
        'minutes_played': int(row.get('minutes_played', 0)),
        'performance_index': float(row.get('performance_index', 0)),
        'strengths': strengths,
        'weaknesses': weaknesses,
        'fifa_overall': int(row.get('overall', 0)),
        'fifa_potential': int(row.get('potential', 0)),
        'value_eur': float(row.get('value_eur', 0)),
        'wage_eur': float(row.get('wage_eur', 0)),
    }

    return player_dict

def rank_players(filters: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Rank players based on filters and return ranked list.

    Args:
        filters: Filtering and ranking criteria

    Returns:
        List of ranked player dictionaries
    """
    players_df = _get_processed_data()
    ranked_df = rank_players(players_df, filters)

    ranked_list = []
    for _, row in ranked_df.iterrows():
        player_dict = {
            'player_id': row.get('player_id'),
            'name': row.get('name') or row.get('long_name'),
            'role': row.get('role'),
            'overall_rating': float(row.get('rating', 0)),
            'potential_rating': float(row.get('potential_rating', 0)),
            'final_score': float(row.get('final_score', 0)),
            'confidence_score': float(row.get('confidence_score', 0)),
            'recommendation_label': row.get('recommendation_label'),
            'age': int(row.get('age', 0)),
            'club': row.get('club_name'),
            'league': row.get('league_normalized'),
            'minutes_played': int(row.get('minutes_played', 0)),
            'performance_index': float(row.get('performance_index', 0)),
            'strengths': row.get('strengths', []),
            'weaknesses': row.get('weaknesses', []),
        }
        ranked_list.append(player_dict)

    return ranked_list

def recommend_players(criteria: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Get player recommendations based on criteria.

    Args:
        criteria: Recommendation criteria (same as recommend function)

    Returns:
        List of recommended players with explanations
    """
    players_df = _get_processed_data()
    recommendations = recommend(criteria, players_df)

    # The recommend function already returns the proper format
    return recommendations

def generate_player_card(player_id: str) -> Optional[Dict[str, Any]]:
    """
    Generate a complete player card for display/export.

    Args:
        player_id: The player ID

    Returns:
        Complete player card data or None if not found
    """
    player = get_player(player_id)
    if not player:
        return None

    # Get raw data for additional stats
    raw_df = _get_data()
    player_raw = raw_df[raw_df['player_id'] == player_id]

    if not player_raw.empty:
        raw_row = player_raw.iloc[0]
        # Add FIFA attributes
        player.update({
            'pace': int(raw_row.get('pace', 0)),
            'shooting': int(raw_row.get('shooting', 0)),
            'passing': int(raw_row.get('passing', 0)),
            'dribbling': int(raw_row.get('dribbling', 0)),
            'defending': int(raw_row.get('defending', 0)),
            'physic': int(raw_row.get('physic', 0)),
            'height_cm': int(raw_row.get('height_cm', 0)),
            'weight_kg': int(raw_row.get('weight_kg', 0)),
            'preferred_foot': raw_row.get('preferred_foot'),
            'weak_foot': int(raw_row.get('weak_foot', 0)),
            'skill_moves': int(raw_row.get('skill_moves', 0)),
        })

    # Generate recommendation report
    from recommender import generate_report
    processed_df = _get_processed_data()
    player_row = processed_df[processed_df['player_id'] == player_id]

    if not player_row.empty:
        report = generate_report(player_row.iloc[0])
        player['report'] = report

    return player

def get_available_filters() -> Dict[str, List[str]]:
    """
    Get available filter options for the UI.

    Returns:
        Dictionary of filter options
    """
    players_df = _get_processed_data()

    filters = {
        'roles': sorted(players_df['role'].dropna().unique().tolist()),
        'leagues': sorted(players_df['league_normalized'].dropna().unique().tolist()),
        'clubs': sorted(players_df['club_name'].dropna().unique().tolist())[:100],  # Limit for UI
        'age_range': {
            'min': int(players_df['age'].min()),
            'max': int(players_df['age'].max())
        },
        'rating_range': {
            'min': int(players_df['rating'].min()),
            'max': int(players_df['rating'].max())
        }
    }

    return filters

def search_players(query: str, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Search players by name.

    Args:
        query: Search query (case-insensitive partial match)
        limit: Maximum number of results

    Returns:
        List of matching players
    """
    players_df = _get_processed_data()

    # Search in name and long_name
    mask = (
        players_df['name'].str.lower().str.contains(query.lower(), na=False) |
        players_df['long_name'].str.lower().str.contains(query.lower(), na=False)
    )

    results_df = players_df[mask].head(limit)

    results = []
    for _, row in results_df.iterrows():
        results.append({
            'player_id': row.get('player_id'),
            'name': row.get('name') or row.get('long_name'),
            'role': row.get('role'),
            'overall_rating': float(row.get('rating', 0)),
            'club': row.get('club_name'),
            'league': row.get('league_normalized'),
        })

    return results

# Initialize data on import
try:
    _get_data()
    _get_processed_data()
    print("Scouting service initialized successfully")
except Exception as e:
    print(f"Warning: Could not initialize scouting service: {e}")