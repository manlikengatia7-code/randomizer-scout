"""
Backend module for Randomizer Scout
Contains pure Python business logic (no Streamlit dependencies)
All functions are safe to call from any context without ScriptRunContext warnings
"""

from .data_processing import load_data, run_pipeline, clean_leagues, handle_fifa_versions
from .feature_engineering import (
    build_position_specific_features,
    ROLE_FEATURES,
    map_position_to_role,
    standardize_role,
)
from .rating_engine import (
    compute_performance_index,
    compute_overall_rating,
    compute_potential_rating,
    ROLE_SCORE_WEIGHTS,
)
from .recommender import (
    load_players,
    filter_players,
    rank_players,
)

__all__ = [
    # data_processing
    "load_data",
    "run_pipeline",
    "clean_leagues",
    "handle_fifa_versions",
    # feature_engineering
    "build_position_specific_features",
    "ROLE_FEATURES",
    "map_position_to_role",
    "standardize_role",
    # rating_engine
    "compute_performance_index",
    "compute_overall_rating",
    "compute_potential_rating",
    "ROLE_SCORE_WEIGHTS",
    # recommender
    "load_players",
    "filter_players",
    "rank_players",
]
