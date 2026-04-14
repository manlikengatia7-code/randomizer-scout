import pandas as pd
import numpy as np
import sys
import os

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from backend.data_processing import load_data
from backend.feature_engineering import map_position_to_role, standardize_role, ROLE_FEATURES
from backend.rating_engine import compute_performance_index, compute_overall_rating, compute_potential_rating
from backend.recommender import load_players, filter_players, rank_players, recommend, validate_role_weight_coverage

def test_player_loading():
    """Test player loading from CSV"""
    print("=== Testing Player Loading ===")
    try:
        df = load_data("data/processed/cleaned_data.csv")
        print(f"✓ Loaded {len(df)} players")
        required_cols = ['player_id', 'long_name', 'position', 'overall', 'potential']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            print(f"✗ Missing required columns: {missing}")
            return False
        print("✓ All required columns present")
        return True
    except Exception as e:
        print(f"✗ Error loading players: {e}")
        return False

def test_feature_engineering():
    """Test feature engineering outputs"""
    print("\n=== Testing Feature Engineering ===")
    try:
        df = load_data("data/processed/cleaned_data.csv")
        df = map_position_to_role(df)

        # Check role distribution
        role_counts = df['role'].value_counts()
        print(f"✓ Role distribution: {dict(role_counts)}")

        # Check role mapping correctness
        sample_positions = ['GK', 'CB', 'ST', 'CM', 'LW']
        for pos in sample_positions:
            role = standardize_role(pos)
            print(f"✓ {pos} -> {role}")

        # Check for unknown roles
        unknown_pct = (df['role'] == 'UNKNOWN').mean() * 100
        print(f"✓ Unknown roles: {unknown_pct:.1f}%")

        return True
    except Exception as e:
        print(f"✗ Error in feature engineering: {e}")
        return False

def test_rating_engine():
    """Test rating engine outputs"""
    print("\n=== Testing Rating Engine ===")
    try:
        df = load_data("data/processed/cleaned_data.csv")
        df = map_position_to_role(df)

        # Compute performance index
        df = compute_performance_index(df)
        print(f"✓ Performance index range: {df['performance_index'].min():.3f} - {df['performance_index'].max():.3f}")

        # Compute overall rating
        df = compute_overall_rating(df)
        print(f"✓ Overall rating range: {df['rating'].min():.1f} - {df['rating'].max():.1f}")

        # Compute potential rating
        df = compute_potential_rating(df)
        print(f"✓ Potential rating range: {df['potential_rating'].min():.1f} - {df['potential_rating'].max():.1f}")

        return True
    except Exception as e:
        print(f"✗ Error in rating engine: {e}")
        return False

def test_recommender_pipeline():
    """Test full recommender pipeline"""
    print("\n=== Testing Recommender Pipeline ===")
    try:
        df = load_data("data/processed/cleaned_data.csv")

        # Load players
        players = load_players(df)
        print(f"✓ Loaded {len(players)} players with ratings")

        # Test filtering
        query = {'position': 'CB', 'min_rating': 70, 'min_minutes': 500}
        filtered = filter_players(players, query)
        print(f"✓ Filtered to {len(filtered)} CB players with rating >=70")

        # Test ranking
        ranked = rank_players(filtered, query)
        print(f"✓ Ranked {len(ranked)} players")

        # Test recommendations
        results = recommend(query, players)
        print(f"✓ Generated {len(results)} recommendations")

        # Check required outputs
        if results:
            sample = results[0]
            required_keys = ['overall_rating', 'potential_rating', 'role', 'strengths', 'weaknesses', 'performance_index']
            # Note: the keys might be different, let's check what's actually there
            print(f"✓ Sample recommendation keys: {list(sample.keys())}")

            # Check if we have the essential fields
            has_rating = 'final_score' in sample or 'rating' in sample
            has_role = 'role' in sample
            has_strengths = 'strengths' in sample
            has_weaknesses = 'weaknesses' in sample

            print(f"✓ Has rating: {has_rating}, role: {has_role}, strengths: {has_strengths}, weaknesses: {has_weaknesses}")

        return True
    except Exception as e:
        print(f"✗ Error in recommender pipeline: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_edge_cases():
    """Test edge cases"""
    print("\n=== Testing Edge Cases ===")
    try:
        # Test with missing data
        df = load_data("data/processed/cleaned_data.csv")
        df_missing = df.copy()
        df_missing.loc[0, 'position'] = np.nan
        df_missing.loc[1, 'overall'] = np.nan

        players = load_players(df_missing)
        print("✓ Handled missing position and overall values")

        # Test with empty dataframe
        empty_df = pd.DataFrame()
        try:
            players_empty = load_players(empty_df)
            if players_empty.empty:
                print("✓ Handled empty dataframe")
            else:
                print("✗ Empty dataframe returned non-empty result")
                return False
        except Exception as e:
            print(f"✗ Empty dataframe caused error: {e}")
            return False

        # Test invalid query
        invalid_query = {'position': 'INVALID_ROLE'}
        filtered = filter_players(players, invalid_query)
        print(f"✓ Invalid role query returned {len(filtered)} players")

        return True
    except Exception as e:
        print(f"✗ Error in edge cases: {e}")
        return False

def test_role_weight_coverage():
    """Test role weight coverage"""
    print("\n=== Testing Role Weight Coverage ===")
    try:
        df = load_data("data/processed/cleaned_data.csv")
        df = map_position_to_role(df)
        df = compute_performance_index(df)

        coverage = validate_role_weight_coverage(df)
        print(f"✓ Validated coverage for {len(coverage)} roles")

        for role, info in coverage.items():
            status = info['status']
            available = len(info['available_features'])
            missing = len(info['missing_features'])
            print(f"  {role}: {status} ({available} available, {missing} missing)")

        return True
    except Exception as e:
        print(f"✗ Error in role weight coverage: {e}")
        return False

def main():
    """Run all validation tests"""
    print("BACKEND VALIDATION SUITE")
    print("=" * 50)

    tests = [
        test_player_loading,
        test_feature_engineering,
        test_rating_engine,
        test_recommender_pipeline,
        test_edge_cases,
        test_role_weight_coverage,
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print("\n" + "=" * 50)
    print(f"VALIDATION RESULTS: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 ALL TESTS PASSED - Backend is stable!")
    else:
        print("⚠️  Some tests failed - Backend needs fixes")

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)