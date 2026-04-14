#!/usr/bin/env python3
"""Test the scouting service layer"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from scouting_service import get_players, get_player, rank_players, recommend_players, generate_player_card, search_players

def test_service_layer():
    print('Testing service layer...')

    # Test get_players
    players = get_players({'role': 'CB', 'min_rating': 80})
    print(f'Found {len(players)} CB players with rating >=80')

    # Test get_player
    if players:
        player_id = players[0]['player_id']
        player = get_player(player_id)
        print(f'Got player: {player["name"]} ({player["role"]})')

    # Test search
    results = search_players('messi')
    print(f'Search results for "messi": {len(results)}')

    # Test recommendations
    recs = recommend_players({'position': 'ST', 'top_n': 3})
    print(f'Got {len(recs)} ST recommendations')

    # Test player card
    if players:
        card = generate_player_card(players[0]['player_id'])
        print(f'Generated card for: {card["name"] if card else "None"}')

    print('Service layer test completed successfully!')

if __name__ == '__main__':
    test_service_layer()