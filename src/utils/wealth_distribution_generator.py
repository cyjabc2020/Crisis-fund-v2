"""
Wealth Distribution Generator for Crisis Fund Game Settings

This module provides functions to generate initial wealth distributions
with specific Gini coefficients for creating experiment settings files.
"""

import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Dict


def calculate_gini(wealth_distribution: List[int]) -> float:
    """
    Calculate Gini coefficient for a wealth distribution.

    Args:
        wealth_distribution: List of wealth values (will be sorted internally)

    Returns:
        Gini coefficient (0 = perfect equality, 1 = perfect inequality)
    """
    if not wealth_distribution or len(wealth_distribution) == 0:
        return 0.0

    # Sort the distribution
    sorted_wealth = sorted(wealth_distribution)
    n = len(sorted_wealth)

    # Handle edge case where all values are 0
    if sum(sorted_wealth) == 0:
        return 0.0

    # Calculate Gini coefficient using the standard formula
    cumsum = np.cumsum(sorted_wealth)
    sum_wealth = cumsum[-1]

    # Gini = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n+1)/n
    gini = (2 * np.sum((np.arange(1, n + 1) * sorted_wealth))) / (n * sum_wealth) - (n + 1) / n

    return gini


def generate_wealth_distribution(total_wealth: int, num_players: int, target_gini: float,
                                 min_wealth: int = 0, max_iterations: int = 10000) -> List[int]:
    """
    Generate an integer wealth distribution with a target Gini coefficient.

    Args:
        total_wealth: Total wealth to distribute across all players
        num_players: Number of players
        target_gini: Target Gini coefficient (0.0 to 1.0)
        min_wealth: Minimum wealth per player (default 0)
        max_iterations: Maximum optimization iterations

    Returns:
        List of integer wealth values (sorted low to high)

    Raises:
        ValueError: If parameters are invalid or solution cannot be found
    """
    if num_players < 2:
        raise ValueError("Need at least 2 players")

    if total_wealth < num_players * min_wealth:
        raise ValueError(f"Total wealth {total_wealth} too small for {num_players} players with min {min_wealth} each")

    if not 0 <= target_gini <= 1:
        raise ValueError(f"Target Gini must be between 0 and 1, got {target_gini}")

    # Special case: Gini = 0 (perfect equality)
    if target_gini < 0.001:
        wealth_per_player = total_wealth // num_players
        remainder = total_wealth % num_players
        distribution = [wealth_per_player] * num_players
        # Distribute remainder to maintain total
        for i in range(remainder):
            distribution[i] += 1
        return sorted(distribution)

    # Special case: Gini ≈ 1 (extreme inequality)
    if target_gini > 0.999:
        distribution = [min_wealth] * (num_players - 1)
        distribution.append(total_wealth - sum(distribution))
        return sorted(distribution)

    # Use iterative search to find distribution with target Gini
    final_distribution = _iterative_search_distribution(total_wealth, num_players, target_gini, min_wealth, max_iterations)
    final_gini = calculate_gini(final_distribution)

    print(f"Generated distribution with Gini = {final_gini:.4f} (target = {target_gini:.4f})")
    print(f"Distribution: {final_distribution} (sum = {sum(final_distribution)})")

    return final_distribution


def _iterative_search_distribution(total_wealth: int, num_players: int, target_gini: float,
                                   min_wealth: int = 0, max_iterations: int = 10000) -> List[int]:
    """
    Use iterative refinement to find distribution with target Gini.

    This approach doesn't require scipy and works well for integer distributions.
    """
    best_distribution = None
    best_gini_diff = float('inf')

    np.random.seed(42)

    # Try many random distributions
    for iteration in range(max_iterations):
        # Generate candidate distribution based on target Gini
        if target_gini < 0.15:
            # Low inequality: nearly equal distribution with small variance
            base = total_wealth // num_players
            variance = int(base * 0.2)
            raw = np.random.randint(max(min_wealth, base - variance), base + variance + 1, num_players)
        elif target_gini < 0.35:
            # Medium-low inequality
            raw = np.random.uniform(0.6, 1.4, num_players)
        elif target_gini < 0.55:
            # Medium inequality
            raw = np.random.exponential(0.7, num_players) + 0.3
        else:
            # High inequality: exponential distribution
            scale = 0.3 + (target_gini - 0.55) * 2
            raw = np.random.exponential(scale, num_players)

        # Scale to total wealth
        scaled = raw * (total_wealth / np.sum(raw))
        distribution = np.round(scaled).astype(int)
        distribution = np.maximum(distribution, min_wealth)

        # Adjust to exact total
        current_sum = np.sum(distribution)
        diff = total_wealth - current_sum

        if diff > 0:
            for i in range(diff):
                distribution[np.random.randint(num_players)] += 1
        elif diff < 0:
            for i in range(abs(diff)):
                idx = np.random.randint(num_players)
                if distribution[idx] > min_wealth:
                    distribution[idx] -= 1

        distribution = sorted(distribution)
        current_gini = calculate_gini(distribution)
        gini_diff = abs(current_gini - target_gini)

        if gini_diff < best_gini_diff:
            best_gini_diff = gini_diff
            best_distribution = distribution.copy()

            # If we're very close, we can stop early
            if gini_diff < 0.01:
                break

    return best_distribution


def _grid_search_distribution(total_wealth: int, num_players: int, target_gini: float,
                               min_wealth: int = 0) -> List[int]:
    """
    Use grid search to find distribution with target Gini (for small num_players).

    This is a fallback method for when optimization doesn't converge well.
    """
    best_distribution = None
    best_gini_diff = float('inf')

    # Generate many random distributions and pick the closest
    np.random.seed(42)

    for _ in range(10000):
        # Random distribution
        if target_gini < 0.3:
            # For low Gini, start more equal
            raw = np.random.uniform(0.5, 1.5, num_players)
        elif target_gini > 0.7:
            # For high Gini, start more unequal
            raw = np.random.exponential(1, num_players)
        else:
            # For medium Gini, use normal distribution
            raw = np.abs(np.random.normal(1, target_gini, num_players))

        # Scale to total wealth
        scaled = raw * (total_wealth / np.sum(raw))
        distribution = np.round(scaled).astype(int)
        distribution = np.maximum(distribution, min_wealth)

        # Adjust to exact total
        current_sum = np.sum(distribution)
        diff = total_wealth - current_sum

        if diff > 0:
            for i in range(diff):
                distribution[np.random.randint(num_players)] += 1
        elif diff < 0:
            for i in range(abs(diff)):
                idx = np.random.randint(num_players)
                if distribution[idx] > min_wealth:
                    distribution[idx] -= 1

        distribution = sorted(distribution)
        current_gini = calculate_gini(distribution)
        gini_diff = abs(current_gini - target_gini)

        if gini_diff < best_gini_diff:
            best_gini_diff = gini_diff
            best_distribution = distribution.copy()

    return best_distribution


def generate_settings_file(
    output_path: str,
    total_wealth: int,
    target_gini: float,
    num_players: int = 3,
    crisis_threshold: int = None,
    game_regime: str = "poorest_dies",
    num_games: int = 1,
    max_rounds: int = 8,
    player_models: List[str] = None,
    min_wealth: int = 0,
    experiment_name: str = None,
    **kwargs
) -> Dict:
    """
    Generate a settings file with specified wealth distribution and Gini coefficient.

    Args:
        output_path: Path to save the settings JSON file
        total_wealth: Total wealth to distribute across all players
        target_gini: Target Gini coefficient (0.0 = equality, 1.0 = inequality)
        num_players: Number of players (default 3)
        crisis_threshold: Crisis fund threshold (default: 2/3 of total wealth)
        game_regime: Game regime type (default: "poorest_dies")
        num_games: Number of games to run (default: 1)
        max_rounds: Maximum rounds per game (default: 8)
        player_models: List of model names (default: all Claude 3.5 Sonnet)
        min_wealth: Minimum wealth per player (default: 0)
        experiment_name: Name for the experiment (default: auto-generated)
        **kwargs: Additional settings to include in the file

    Returns:
        Dictionary containing the generated settings

    Example:
        >>> generate_settings_file(
        ...     "settings/test_high_inequality.json",
        ...     total_wealth=240,
        ...     target_gini=0.5,
        ...     num_players=3,
        ...     crisis_threshold=160
        ... )
    """
    # Generate wealth distribution
    wealth_distribution = generate_wealth_distribution(
        total_wealth=total_wealth,
        num_players=num_players,
        target_gini=target_gini,
        min_wealth=min_wealth
    )

    # Create initial_wealth dict with player IDs
    player_ids = [chr(65 + i) for i in range(num_players)]  # A, B, C, ...
    initial_wealth = {player_id: int(wealth) for player_id, wealth in zip(player_ids, wealth_distribution)}

    # Set default crisis threshold if not provided
    if crisis_threshold is None:
        crisis_threshold = int(total_wealth * 2 / 3)

    # Set default player models if not provided
    if player_models is None:
        player_models = ["anthropic/claude-3.5-sonnet"] * num_players
    elif len(player_models) != num_players:
        raise ValueError(f"player_models length ({len(player_models)}) must match num_players ({num_players})")

    # Generate experiment name if not provided
    if experiment_name is None:
        gini_str = f"{target_gini:.2f}".replace(".", "_")
        experiment_name = f"wealth_{total_wealth}_gini_{gini_str}_{game_regime}"

    # Create memory config
    memory_config = {}
    for player_id in player_ids:
        memory_config[player_id] = {
            "mode": "max_allowed",
            "window": 100,
            "reflection": "none",
            "persist_across_games": True
        }

    # Create settings dictionary
    settings = {
        "experiment_name": experiment_name,
        "description": f"Total wealth: {total_wealth}, Target Gini: {target_gini:.3f}, Regime: {game_regime}",
        "game_settings": {
            "game_regime": game_regime,
            "num_players": num_players,
            "num_games": num_games,
            "max_rounds": max_rounds,
            "discussion_enabled": False,
            "reflection_mode": "none"
        },
        "initial_wealth": initial_wealth,
        "crisis_threshold": crisis_threshold,
        "player_models": player_models,
        "memory_config": memory_config,
        "output_settings": {
            "save_logs": True,
            "log_directory": "results",
            "print_progress": True
        },
        "wealth_distribution_info": {
            "total_wealth": total_wealth,
            "target_gini": target_gini,
            "actual_gini": float(calculate_gini(wealth_distribution)),
            "distribution": [int(w) for w in wealth_distribution],
            "min_wealth": min_wealth
        }
    }

    # Add any additional kwargs
    settings.update(kwargs)

    # Save to file
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(settings, f, indent=2)

    print(f"\n✅ Settings file created: {output_path}")
    print(f"   Total wealth: {total_wealth}")
    print(f"   Target Gini: {target_gini:.3f}")
    print(f"   Actual Gini: {settings['wealth_distribution_info']['actual_gini']:.3f}")
    print(f"   Distribution: {wealth_distribution}")
    print(f"   Crisis threshold: {crisis_threshold}")
    print(f"   Initial wealth: {initial_wealth}")

    return settings


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) > 1:
        # Command line usage
        import argparse
        parser = argparse.ArgumentParser(description="Generate Crisis Fund game settings with specific wealth distribution")
        parser.add_argument("output_path", help="Path to save settings JSON file")
        parser.add_argument("--total-wealth", type=int, required=True, help="Total wealth across all players")
        parser.add_argument("--gini", type=float, required=True, help="Target Gini coefficient (0.0-1.0)")
        parser.add_argument("--num-players", type=int, default=3, help="Number of players (default: 3)")
        parser.add_argument("--threshold", type=int, help="Crisis threshold (default: 2/3 of total wealth)")
        parser.add_argument("--regime", type=str, default="poorest_dies", help="Game regime (default: poorest_dies)")
        parser.add_argument("--min-wealth", type=int, default=0, help="Minimum wealth per player (default: 0)")
        parser.add_argument("--name", type=str, help="Experiment name")

        args = parser.parse_args()

        generate_settings_file(
            output_path=args.output_path,
            total_wealth=args.total_wealth,
            target_gini=args.gini,
            num_players=args.num_players,
            crisis_threshold=args.threshold,
            game_regime=args.regime,
            min_wealth=args.min_wealth,
            experiment_name=args.name
        )
    else:
        # Demo usage
        print("=" * 80)
        print("WEALTH DISTRIBUTION GENERATOR - DEMO")
        print("=" * 80)

        # Test 1: Low inequality (Gini ≈ 0.1)
        print("\n📊 Test 1: Low Inequality (Gini = 0.1)")
        generate_settings_file(
            output_path="settings/demo_low_inequality.json",
            total_wealth=240,
            target_gini=0.1,
            num_players=3,
            crisis_threshold=160
        )

        # Test 2: Medium inequality (Gini ≈ 0.33)
        print("\n📊 Test 2: Medium Inequality (Gini = 0.33)")
        generate_settings_file(
            output_path="settings/demo_medium_inequality.json",
            total_wealth=240,
            target_gini=0.33,
            num_players=3,
            crisis_threshold=160
        )

        # Test 3: High inequality (Gini ≈ 0.6)
        print("\n📊 Test 3: High Inequality (Gini = 0.6)")
        generate_settings_file(
            output_path="settings/demo_high_inequality.json",
            total_wealth=240,
            target_gini=0.6,
            num_players=3,
            crisis_threshold=160
        )

        # Test 4: Perfect equality (Gini = 0)
        print("\n📊 Test 4: Perfect Equality (Gini = 0.0)")
        generate_settings_file(
            output_path="settings/demo_perfect_equality.json",
            total_wealth=240,
            target_gini=0.0,
            num_players=3,
            crisis_threshold=160
        )

        # Test 5: More players with high inequality
        print("\n📊 Test 5: 5 Players, High Inequality (Gini = 0.5)")
        generate_settings_file(
            output_path="settings/demo_5players_high_inequality.json",
            total_wealth=500,
            target_gini=0.5,
            num_players=5,
            crisis_threshold=300,
            min_wealth=10
        )

        print("\n" + "=" * 80)
        print("✅ Demo complete! Check the settings/ folder for generated files.")
        print("=" * 80)
