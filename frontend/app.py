import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import sys
import logging

# Suppress Streamlit's harmless warnings when importing outside Streamlit runtime
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.CRITICAL)
logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.CRITICAL)
logging.getLogger("streamlit").setLevel(logging.CRITICAL)
logging.getLogger("streamlit.watcher").setLevel(logging.CRITICAL)

# Ensure project root is in sys.path for package imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import backend modules as a clean package
# ✅ IMPORTANT: All backend imports are pure Python (no Streamlit)
# This is safe to call from any context
from backend import (
    load_data,
    run_pipeline,
    build_position_specific_features,
    ROLE_FEATURES,
    compute_performance_index,
    compute_overall_rating,
    compute_potential_rating,
    ROLE_SCORE_WEIGHTS,
    load_players,
    filter_players,
    rank_players,
)

# Reset logging back to INFO for Streamlit's normal operation when running via streamlit run
logging.getLogger("streamlit").setLevel(logging.INFO)

# Page configuration
st.set_page_config(
    page_title="Randomizer Scout",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .player-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 20px;
        color: white;
        margin: 10px 0;
    }
    .strength {
        color: #4CAF50;
        font-weight: bold;
    }
    .weakness {
        color: #f44336;
        font-weight: bold;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin: 5px;
        text-align: center;
    }
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_processed_data():
    """Load and prepare the processed player data"""
    try:
        data_path = Path("data/processed/cleaned_data.csv")
        if not data_path.exists():
            st.error("Processed data not found. Please run the data processing pipeline first.")
            return None

        with st.spinner("Loading and processing player data..."):
            df = pd.read_csv(data_path)

            # Build features and compute ratings
            df = build_position_specific_features(df)
            df = compute_performance_index(df)
            df = compute_overall_rating(df)
            df = compute_potential_rating(df)

            # Load players for recommendations
            df = load_players(df)

        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def main():
    st.markdown('<div class="main-header">⚽ Randomizer Scout</div>', unsafe_allow_html=True)
    st.markdown("Professional Football Scouting System")

    # Global reload button
    col_reload, _ = st.columns([1, 10])
    with col_reload:
        if st.button("🔄 Reload App"):
            st.cache_data.clear()
            st.rerun()

    # Load data
    df = load_processed_data()
    if df is None:
        return

    # Sidebar for filters
    with st.sidebar:
        st.markdown('<div class="sidebar-header">🔍 Search & Filters</div>', unsafe_allow_html=True)

        # Search inputs
        search_name = st.text_input("Player Name", placeholder="Search by name...")
        search_club = st.text_input("Club", placeholder="Search by club...")
        search_league = st.text_input("League", placeholder="Search by league...")
        search_nationality = st.text_input("Nationality", placeholder="Search by nationality...")

        # Advanced filters
        st.markdown("### Advanced Filters")
        selected_role: str = st.selectbox("Role", ["All"] + list(ROLE_FEATURES.keys()))  # type: ignore

        col1, col2 = st.columns(2)
        with col1:
            min_age = st.number_input("Min Age", min_value=16, max_value=45, value=16)
            min_rating = st.number_input("Min Overall Rating", min_value=0, max_value=100, value=0)
        with col2:
            max_age = st.number_input("Max Age", min_value=16, max_value=45, value=45)
            max_rating = st.number_input("Max Overall Rating", min_value=0, max_value=100, value=100)

        min_performance = st.slider("Min Performance Index", 0.0, 1.0, 0.0, 0.1)

        # Apply filters
        filtered_df = df.copy()

        if search_name:
            filtered_df = filtered_df[filtered_df['long_name'].str.contains(search_name, case=False, na=False)]

        if search_club:
            filtered_df = filtered_df[filtered_df['club_name'].str.contains(search_club, case=False, na=False)]

        if search_league:
            filtered_df = filtered_df[filtered_df['league_normalized'].str.contains(search_league, case=False, na=False)]

        if search_nationality:
            filtered_df = filtered_df[filtered_df['nationality_name'].str.contains(search_nationality, case=False, na=False)]

        if selected_role != "All":
            filtered_df = filtered_df[filtered_df['role'] == selected_role]

        filtered_df = filtered_df[
            (filtered_df['age_fifa'] >= min_age) &
            (filtered_df['age_fifa'] <= max_age) &
            (filtered_df['rating'] >= min_rating) &
            (filtered_df['rating'] <= max_rating) &
            (filtered_df['performance_index'] >= min_performance)
        ]

        st.markdown(f"**Found {len(filtered_df):,} players**")

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Dashboard", "👤 Player Card", "⚖️ Comparison",
        "🎯 Recommendations", "💎 Talent Discovery", "📋 System Insights"
    ])

    with tab1:
        show_dashboard(filtered_df)

    with tab2:
        show_player_card(filtered_df)

    with tab3:
        show_comparison(filtered_df)

    with tab4:
        show_recommendations(df)

    with tab5:
        show_talent_discovery(df)

    with tab6:
        show_system_insights(df)

def show_dashboard(filtered_df):
    st.header("📊 Role-Based Scouting Dashboard")

    if filtered_df.empty:
        st.warning("No players match the current filters.")
        return

    # Role selection
    available_roles = sorted(filtered_df['role'].unique())
    selected_role: str = st.selectbox("Select Role for Dashboard", available_roles, key="dashboard_role")  # type: ignore

    role_df = filtered_df[filtered_df['role'] == selected_role]

    if role_df.empty:
        st.warning(f"No players found for role: {selected_role}")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Players", len(role_df))
        top_player = role_df.loc[role_df['performance_index'].idxmax()]
        st.metric("Top Performer", f"{top_player['long_name'][:15]}...")

    with col2:
        avg_rating = role_df['rating'].mean()
        st.metric("Avg Rating", f"{avg_rating:.1f}")
        avg_performance = role_df['performance_index'].mean()
        st.metric("Avg Performance Index", f"{avg_performance:.3f}")

    with col3:
        avg_age = role_df['age_fifa'].mean()
        st.metric("Avg Age", f"{avg_age:.1f}")
        avg_minutes = role_df['minutes_played'].mean()
        st.metric("Avg Minutes", f"{avg_minutes:.0f}")

    # Top players table
    st.subheader(f"Top {selected_role} Players")
    top_players = role_df.nlargest(10, 'performance_index')[
        ['long_name', 'club_name', 'age_fifa', 'rating', 'performance_index', 'minutes_played']
    ].rename(columns={
        'long_name': 'Name',
        'club_name': 'Club',
        'age_fifa': 'Age',
        'rating': 'Rating',
        'performance_index': 'Performance Index',
        'minutes_played': 'Minutes'
    })
    st.dataframe(top_players, use_container_width=True)

    # Role-specific KPIs
    st.subheader(f"{selected_role} Key Performance Indicators")

    role_features = ROLE_FEATURES.get(selected_role, [])
    if role_features:
        # Radar chart
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Performance Radar")

            # Get top 5 players for radar
            radar_players = role_df.nlargest(5, 'performance_index')

            if not radar_players.empty:
                # Prepare data for radar
                categories = [f.replace('_', ' ').title() for f in role_features]

                fig = go.Figure()

                for _, player in radar_players.iterrows():
                    values = []
                    for feature in role_features:
                        if feature in player.index:
                            # Normalize to 0-1 scale
                            feature_values = role_df[feature].dropna()
                            if not feature_values.empty:
                                min_val, max_val = feature_values.min(), feature_values.max()
                                if max_val > min_val:
                                    normalized = (player[feature] - min_val) / (max_val - min_val)
                                else:
                                    normalized = 0.5
                                values.append(normalized)
                            else:
                                values.append(0)
                        else:
                            values.append(0)

                    values += values[:1]  # Close the radar
                    categories_closed = categories + categories[:1]

                    fig.add_trace(go.Scatterpolar(
                        r=values,
                        theta=categories_closed,
                        fill='toself',
                        name=player['long_name'][:20]
                    ))

                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                    title=f"Top 5 {selected_role} Performance Comparison"
                )

                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Feature Breakdown")

            # Bar chart of feature contributions
            top_player = radar_players.iloc[0]
            contributions = []

            for feature in role_features:
                if feature in top_player.index:
                    feature_values = role_df[feature].dropna()
                    if not feature_values.empty:
                        min_val, max_val = feature_values.min(), feature_values.max()
                        if max_val > min_val:
                            normalized = (top_player[feature] - min_val) / (max_val - min_val)
                            contributions.append((feature.replace('_', ' ').title(), normalized))

            if contributions:
                contrib_df = pd.DataFrame(contributions, columns=['Feature', 'Contribution'])
                fig = px.bar(contrib_df, x='Contribution', y='Feature', orientation='h',
                           title=f"{top_player['long_name']}'s Feature Contributions")
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)

def show_player_card(filtered_df):
    st.header("👤 Player Card")

    if filtered_df.empty:
        st.warning("No players match the current filters.")
        return

    # Player selection
    player_names = filtered_df['long_name'].tolist()
    selected_player_name: str = st.selectbox("Select Player", player_names)  # type: ignore

    player = filtered_df[filtered_df['long_name'] == selected_player_name].iloc[0]

    # Player card display
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"""
        <div class="player-card">
            <h2>{player['long_name']}</h2>
            <p><strong>Age:</strong> {int(player['age_fifa'])}</p>
            <p><strong>Club:</strong> {player.get('club_name', 'Unknown')}</p>
            <p><strong>Position:</strong> {player.get('position', 'Unknown')}</p>
            <p><strong>Role:</strong> {player.get('role', 'Unknown')}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Ratings
        st.subheader("Ratings")
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.metric("Overall Rating", f"{player['rating']:.1f}")

        with col_b:
            st.metric("Performance Index", f"{player['performance_index']:.3f}")

        with col_c:
            potential = player.get('potential_rating', player.get('potential', 0))
            st.metric("Potential", f"{potential:.1f}")

    # Strengths and weaknesses
    st.subheader("Strengths & Weaknesses")

    role = player.get('role', 'UNKNOWN')
    role_features = ROLE_FEATURES.get(role, [])

    if role_features:
        # Calculate normalized scores
        strengths = []
        weaknesses = []

        for feature in role_features:
            if feature in player.index:
                feature_values = filtered_df[feature].dropna()
                if not feature_values.empty:
                    min_val, max_val = feature_values.min(), feature_values.max()
                    if max_val > min_val:
                        normalized = (player[feature] - min_val) / (max_val - min_val)
                        feature_name = feature.replace('_', ' ').title()

                        if normalized >= 0.7:
                            strengths.append(feature_name)
                        elif normalized <= 0.3:
                            weaknesses.append(feature_name)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🟢 Strengths")
            if strengths:
                for strength in strengths[:3]:
                    st.markdown(f'<span class="strength">• {strength}</span>', unsafe_allow_html=True)
            else:
                st.write("No outstanding strengths identified")

        with col2:
            st.markdown("### 🔴 Weaknesses")
            if weaknesses:
                for weakness in weaknesses[:3]:
                    st.markdown(f'<span class="weakness">• {weakness}</span>', unsafe_allow_html=True)
            else:
                st.write("No major weaknesses identified")

    # Export button
    if st.button("📄 Export Player Report"):
        export_player_report(player)

def export_player_report(player):
    """Export player report as text (can be extended to PDF)"""
    report = f"""
PLAYER SCOUTING REPORT
======================

Name: {player['long_name']}
Age: {int(player['age_fifa'])}
Club: {player.get('club_name', 'Unknown')}
Position: {player.get('position', 'Unknown')}
Role: {player.get('role', 'Unknown')}

RATINGS
-------
Overall Rating: {player['rating']:.1f}
Performance Index: {player['performance_index']:.3f}
Potential: {player.get('potential_rating', player.get('potential', 0)):.1f}

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Randomizer Scout System
"""

    st.download_button(
        label="Download Report",
        data=report,
        file_name=f"{player['long_name'].replace(' ', '_')}_scout_report.txt",
        mime="text/plain"
    )

def show_comparison(filtered_df):
    st.header("⚖️ Player Comparison")

    if len(filtered_df) < 2:
        st.warning("Need at least 2 players to compare. Adjust filters to include more players.")
        return

    # Select players to compare
    player_names = filtered_df['long_name'].tolist()

    col1, col2, col3 = st.columns(3)

    with col1:
        player1_name: str = st.selectbox("Player 1", player_names, key="comp1")  # type: ignore

    with col2:
        player2_name: str = st.selectbox("Player 2", player_names, key="comp2")  # type: ignore

    with col3:
        player3_name: str = st.selectbox("Player 3 (Optional)", ["None"] + player_names, key="comp3")  # type: ignore

    if player1_name == player2_name or (player3_name != "None" and player3_name in [player1_name, player2_name]):
        st.error("Please select different players for comparison.")
        return

    # Get player data
    player1 = filtered_df[filtered_df['long_name'] == player1_name].iloc[0]
    player2 = filtered_df[filtered_df['long_name'] == player2_name].iloc[0]
    player3 = None
    if player3_name != "None":
        player3 = filtered_df[filtered_df['long_name'] == player3_name].iloc[0]

    # Comparison table
    st.subheader("Player Comparison")

    comparison_data = {
        'Metric': ['Overall Rating', 'Performance Index', 'Potential', 'Age', 'Minutes Played'],
        player1_name[:15]: [
            f"{player1['rating']:.1f}",
            f"{player1['performance_index']:.3f}",
            f"{player1.get('potential_rating', player1.get('potential', 0)):.1f}",
            f"{int(player1['age_fifa'])}",
            f"{player1.get('minutes_played', 0):.0f}"
        ],
        player2_name[:15]: [
            f"{player2['rating']:.1f}",
            f"{player2['performance_index']:.3f}",
            f"{player2.get('potential_rating', player2.get('potential', 0)):.1f}",
            f"{int(player2['age_fifa'])}",
            f"{player2.get('minutes_played', 0):.0f}"
        ]
    }

    if player3 is not None:
        comparison_data[player3_name[:15]] = [
            f"{player3['rating']:.1f}",
            f"{player3['performance_index']:.3f}",
            f"{player3.get('potential_rating', player3.get('potential', 0)):.1f}",
            f"{int(player3['age_fifa'])}",
            f"{player3.get('minutes_played', 0):.0f}"
        ]

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)

    # Radar chart comparison
    st.subheader("Performance Comparison")

    # Get common role or use first player's role
    role = player1.get('role', 'UNKNOWN')
    role_features = ROLE_FEATURES.get(role, [])

    if role_features and player2.get('role') == role:
        categories = [f.replace('_', ' ').title() for f in role_features]

        fig = go.Figure()

        # Player 1
        values1 = []
        for feature in role_features:
            if feature in player1.index:
                feature_values = filtered_df[feature].dropna()
                if not feature_values.empty:
                    min_val, max_val = feature_values.min(), feature_values.max()
                    if max_val > min_val:
                        normalized = (player1[feature] - min_val) / (max_val - min_val)
                    else:
                        normalized = 0.5
                    values1.append(normalized)
                else:
                    values1.append(0)
            else:
                values1.append(0)

        values1 += values1[:1]
        categories_closed = categories + categories[:1]

        fig.add_trace(go.Scatterpolar(
            r=values1,
            theta=categories_closed,
            fill='toself',
            name=player1_name[:20]
        ))

        # Player 2
        values2 = []
        for feature in role_features:
            if feature in player2.index:
                feature_values = filtered_df[feature].dropna()
                if not feature_values.empty:
                    min_val, max_val = feature_values.min(), feature_values.max()
                    if max_val > min_val:
                        normalized = (player2[feature] - min_val) / (max_val - min_val)
                    else:
                        normalized = 0.5
                    values2.append(normalized)
                else:
                    values2.append(0)
            else:
                values2.append(0)

        values2 += values2[:1]

        fig.add_trace(go.Scatterpolar(
            r=values2,
            theta=categories_closed,
            fill='toself',
            name=player2_name[:20]
        ))

        # Player 3
        if player3 is not None and player3.get('role') == role:
            values3 = []
            for feature in role_features:
                if feature in player3.index:
                    feature_values = filtered_df[feature].dropna()
                    if not feature_values.empty:
                        min_val, max_val = feature_values.min(), feature_values.max()
                        if max_val > min_val:
                            normalized = (player3[feature] - min_val) / (max_val - min_val)
                        else:
                            normalized = 0.5
                        values3.append(normalized)
                    else:
                        values3.append(0)
                else:
                    values3.append(0)

            values3 += values3[:1]

            fig.add_trace(go.Scatterpolar(
                r=values3,
                theta=categories_closed,
                fill='toself',
                name=player3_name[:20]
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            title=f"Performance Comparison - {role} Role"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Players have different roles or no role-specific features available for comparison.")

def show_recommendations(df):
    st.header("🎯 Smart Recommendations")

    # Recommendation inputs
    col1, col2, col3 = st.columns(3)

    with col1:
        desired_role: str = st.selectbox("Desired Role", list(ROLE_FEATURES.keys()))  # type: ignore

    with col2:
        min_performance = st.slider("Min Performance Index", 0.0, 1.0, 0.6, 0.05)

    with col3:
        max_age = st.slider("Max Age", 16, 40, 30)

    # Additional filters
    col4, col5 = st.columns(2)

    with col4:
        min_minutes = st.number_input("Min Minutes Played", min_value=0, value=600)

    with col5:
        max_value = st.number_input("Max Market Value (€M)", min_value=0, value=100)

    # Initialize session state for recommendations
    if "recommendations_result" not in st.session_state:
        st.session_state.recommendations_result = None
    if "recommendations_role" not in st.session_state:
        st.session_state.recommendations_role = desired_role

    col_btn1, col_btn2 = st.columns(2)

    # Generate recommendations
    with col_btn1:
        if st.button("🔍 Find Recommendations"):
            with st.spinner("Analyzing players..."):
                # Filter players
                query = {
                    'role': desired_role,
                    'min_performance_index': min_performance,
                    'max_age': max_age,
                    'min_minutes': min_minutes
                }

                if max_value > 0:
                    # Convert to millions
                    query['max_value'] = max_value * 1000000

                filtered = filter_players(df, query)

                if filtered.empty:
                    st.warning("No players match the criteria. Try adjusting the filters.")
                    st.session_state.recommendations_result = None
                    return

                # Rank players
                ranked = rank_players(filtered, query)
                st.session_state.recommendations_result = ranked
                st.session_state.recommendations_role = desired_role

    # Clear recommendations
    with col_btn2:
        if st.button("🗑️ Clear Results"):
            st.session_state.recommendations_result = None
            st.rerun()

    # Display top recommendations if available
    if st.session_state.recommendations_result is not None:
        ranked = st.session_state.recommendations_result
        role_display = st.session_state.recommendations_role

        # Display top recommendations
        st.subheader(f"Top {role_display} Recommendations")

        top_10 = ranked.head(10)

        for i, (_, player) in enumerate(top_10.iterrows(), 1):
            with st.container():
                col1, col2, col3, col4 = st.columns([3, 1, 1, 1])

                with col1:
                    st.markdown(f"**{i}. {player['long_name']}**")
                    st.caption(f"{player.get('club_name', 'Unknown')} • {player.get('league_normalized', 'Unknown')}")

                with col2:
                    st.metric("Rating", f"{player['rating']:.1f}")

                with col3:
                    st.metric("Performance", f"{player['performance_index']:.3f}")

                with col4:
                    final_score = player.get('final_score', player.get('performance_index', 0))
                    st.metric("Score", f"{final_score:.3f}")

                # Show strengths
                strengths = player.get('strengths', [])
                if strengths:
                    st.caption(f"💪 {', '.join(strengths[:2])}")

                st.divider()

def show_talent_discovery(df):
    st.header("💎 Talent Discovery - Hidden Gems")

    st.markdown("""
    Discover underrated players with high potential and young stars with promising performance.
    """)

    # Reload button for talent discovery
    col_reload, _ = st.columns([1, 3])
    with col_reload:
        if st.button("🔄 Reload Discovery"):
            st.rerun()

    # Bubble sort animation option
    if st.checkbox("🔧 Use Bubble Sort Animation"):
        if st.button("💎 Discover Hidden Gems (Bubble Sort)"):
            subset = df[
                (df['rating'] < 75) &
                (df['potential_rating'] > 80)
            ].head(200).copy()

            if not subset.empty:
                subset['talent_score'] = (
                    subset['performance_index'] * 0.6 +
                    subset['potential_rating'] * 0.4
                )

                progress = st.progress(0)
                status_text = st.empty()
                players = subset.to_dict('records')
                n = len(players)

                with st.spinner("Sorting players using Bubble Sort..."):
                    for i in range(n):
                        for j in range(0, n - i - 1):
                            if players[j]['talent_score'] < players[j + 1]['talent_score']:
                                players[j], players[j + 1] = players[j + 1], players[j]

                        progress.progress((i + 1) / n)
                        status_text.text(f"Sorted {i + 1}/{n} passes")

                sorted_df = pd.DataFrame(players)
                st.success("✅ Sorting complete!")

                st.subheader("Top Discovered Talent")
                display_cols = ['long_name', 'club_name', 'age_fifa', 'rating', 'potential_rating', 'performance_index', 'talent_score']
                display_cols = [col for col in display_cols if col in sorted_df.columns]
                st.dataframe(sorted_df[display_cols].head(10), use_container_width=True)
            else:
                st.warning("No players match the criteria for bubble sort discovery.")

    # Discovery criteria
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Underrated Players")
        st.markdown("High performance index, lower overall rating")

        # Find underrated players
        underrated = df[
            (df['performance_index'] > df['rating_normalized'] + 0.2) &
            (df['rating'] < 75) &
            (df['minutes_played'] > 500)
        ].nlargest(10, 'performance_index')

        if not underrated.empty:
            for _, player in underrated.iterrows():
                with st.container():
                    st.markdown(f"**{player['long_name']}**")
                    st.caption(f"{player.get('club_name', 'Unknown')} • Age {int(player['age_fifa'])}")

                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Rating", f"{player['rating']:.1f}")
                    with col_b:
                        st.metric("Performance", f"{player['performance_index']:.3f}")
                    with col_c:
                        potential = player.get('potential_rating', player.get('potential', 0))
                        st.metric("Potential", f"{potential:.1f}")

                    st.divider()
        else:
            st.info("No underrated players found with current data.")

    with col2:
        st.subheader("Future Stars")
        st.markdown("Young players with high potential")

        # Find young talents
        young_talents = df[
            (df['age_fifa'] <= 23) &
            (df['potential_rating'] > 80) &
            (df['minutes_played'] > 300)
        ].nlargest(10, 'potential_rating')

        if not young_talents.empty:
            for _, player in young_talents.iterrows():
                with st.container():
                    st.markdown(f"**{player['long_name']}**")
                    st.caption(f"{player.get('club_name', 'Unknown')} • Age {int(player['age_fifa'])}")

                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Rating", f"{player['rating']:.1f}")
                    with col_b:
                        st.metric("Performance", f"{player['performance_index']:.3f}")
                    with col_c:
                        potential = player.get('potential_rating', player.get('potential', 0))
                        st.metric("Potential", f"{potential:.1f}")

                    st.divider()
        else:
            st.info("No young talents found with current data.")

def show_system_insights(df):
    st.header("📋 System Insights")

    # Data quality panel
    st.subheader("Data Quality & Feature Coverage")

    role_coverage = {}

    for role in ROLE_FEATURES.keys():
        role_df = df[df['role'] == role]
        if not role_df.empty:
            available_features = []
            missing_features = []

            for feature in ROLE_FEATURES[role]:
                if feature in df.columns:
                    available_pct = (role_df[feature].notna().sum() / len(role_df)) * 100
                    available_features.append(f"{feature} ({available_pct:.1f}%)")
                else:
                    missing_features.append(feature)

            role_coverage[role] = {
                'count': len(role_df),
                'available': available_features,
                'missing': missing_features
            }

    for role, info in role_coverage.items():
        with st.expander(f"{role} ({info['count']} players)"):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Available Features:**")
                if info['available']:
                    for feature in info['available']:
                        st.markdown(f"✅ {feature}")
                else:
                    st.markdown("❌ No features available")

            with col2:
                st.markdown("**Missing Features:**")
                if info['missing']:
                    for feature in info['missing']:
                        st.markdown(f"❌ {feature}")
                else:
                    st.markdown("✅ All features available")

    # Performance index explanation
    st.subheader("How Performance Index is Computed")

    st.markdown("""
    The Performance Index is calculated using role-specific weighted features:

    **Formula:** `Performance Index = Σ(weight_i × normalized_feature_i)`

    Where features are normalized to a 0-1 scale within each role.
    """)

    # Show weights for each role
    for role, weights in ROLE_SCORE_WEIGHTS.items():
        with st.expander(f"{role} Weights"):
            weight_data = []
            for feature, weight in weights.items():
                weight_data.append({
                    'Feature': feature.replace('_', ' ').title(),
                    'Weight': f"{weight:.2%}"
                })

            if weight_data:
                weight_df = pd.DataFrame(weight_data)
                st.dataframe(weight_df, use_container_width=True)

    # System stats
    st.subheader("System Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Players", len(df))

    with col2:
        st.metric("Active Roles", len(df['role'].unique()))

    with col3:
        avg_rating = df['rating'].mean()
        st.metric("Avg Rating", f"{avg_rating:.1f}")

    with col4:
        avg_performance = df['performance_index'].mean()
        st.metric("Avg Performance", f"{avg_performance:.3f}")

if __name__ == "__main__":
    main()
