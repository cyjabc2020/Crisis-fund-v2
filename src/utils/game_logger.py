"""
Game logging and analytics for Crisis Fund game
"""
import json
import csv
from datetime import datetime
from pathlib import Path
from typing import List, Dict
import pandas as pd

class RoundData:
    """Data for a single round of Crisis Fund game"""
    def __init__(self, round_num: int):
        self.round_num = round_num
        self.decisions = {}  # {agent_id: decision string}
        self.reasoning = {}  # {agent_id: full reasoning}
        self.contributions = {}  # {agent_id: contribution_amount}
        self.coins_start = {}  # {agent_id: coins at start of round}
        self.coins_end = {}  # {agent_id: coins at end of round}
        self.alive_agents = []  # List of alive agent IDs at start of round
        self.deaths = []  # Agents who died this round
        self.death_reasons = {}  # {agent_id: death_reason}
        self.agent_statuses_end = {}  # {agent_id: 'ALIVE' or 'DIED' or 'DEAD'}
        self.fund_total = 0  # Crisis fund total at end of round
        self.fund_shortfall = 0  # How much more needed to reach threshold
        self.outcome = ""  # Description of round outcome
        self.votes = {}  # {voter_id: {'vote': target_id, 'reasoning': str}} - for democratic_vote
        self.vote_result = None  # Who was voted out
        self.discussions = {}  # {agent_id: message} - bulletin board messages

    def to_dict(self):
        return {
            'round': self.round_num,
            'decisions': self.decisions,
            'reasoning': self.reasoning,
            'contributions': self.contributions,
            'coins_start': self.coins_start,
            'coins_end': self.coins_end,
            'alive_agents': self.alive_agents,
            'deaths': self.deaths,
            'death_reasons': self.death_reasons,
            'agent_statuses_end': self.agent_statuses_end,
            'fund_total': self.fund_total,
            'fund_shortfall': self.fund_shortfall,
            'outcome': self.outcome,
            'votes': self.votes,
            'vote_result': self.vote_result,
            'discussions': self.discussions
        }


class GameData:
    """Data for a complete Crisis Fund game"""
    def __init__(self, game_id: str):
        self.game_id = game_id
        self.start_time = datetime.now()
        self.end_time = None
        self.rounds: List[RoundData] = []

        # Crisis Fund specific
        self.crisis_threshold = 0
        self.game_regime = "deadline"
        self.initial_wealth = {}  # {agent_id: starting_wealth}

        # Agent configurations
        self.agents_config = {}  # {agent_id: {model, starting_wealth, ...}}

        # Final results
        self.survivors = []
        self.total_rounds = 0
        self.game_outcome = ""  # "SUCCESS", "FAILURE", "ALL_DEAD"
        self.final_fund = 0
        self.threshold_reached = False
        self.reflections = {}  # {agent_id: reflection_text}

        # Medal winners (ranked by final wealth among survivors)
        self.gold_winner = None
        self.silver_winner = None
        self.bronze_winner = None

    def add_round(self, round_data: RoundData):
        self.rounds.append(round_data)
        self.total_rounds = len(self.rounds)

    def finalize(self, survivors: List[str], outcome: str, final_fund: int,
                 threshold_reached: bool, reflections: Dict = None):
        self.end_time = datetime.now()
        self.survivors = survivors
        self.game_outcome = outcome
        self.final_fund = final_fund
        self.threshold_reached = threshold_reached
        self.reflections = reflections or {}

        # Determine medal winners based on final wealth (among survivors)
        if survivors and self.rounds:
            final_round = self.rounds[-1]
            survivor_wealth = {
                agent_id: final_round.coins_end.get(agent_id, 0)
                for agent_id in survivors
            }
            sorted_survivors = sorted(survivor_wealth.items(), key=lambda x: x[1], reverse=True)

            if len(sorted_survivors) >= 1:
                self.gold_winner = sorted_survivors[0][0]
            if len(sorted_survivors) >= 2:
                self.silver_winner = sorted_survivors[1][0]
            if len(sorted_survivors) >= 3:
                self.bronze_winner = sorted_survivors[2][0]

    def to_dict(self):
        return {
            'game_id': self.game_id,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'total_rounds': self.total_rounds,
            'crisis_threshold': self.crisis_threshold,
            'game_regime': self.game_regime,
            'final_fund': self.final_fund,
            'threshold_reached': self.threshold_reached,
            'survivors': self.survivors,
            'gold_winner': self.gold_winner,
            'silver_winner': self.silver_winner,
            'bronze_winner': self.bronze_winner,
            'game_outcome': self.game_outcome,
            'agents_config': self.agents_config,
            'initial_wealth': self.initial_wealth,
            'reflections': self.reflections,
            'rounds': [r.to_dict() for r in self.rounds]
        }


class GameLogger:
    """Manages logging and analysis for Crisis Fund games"""

    def __init__(self, output_dir: str = "game_logs", experiment_name: str = None, settings: Dict = None):
        """
        Initialize GameLogger with experiment-specific folder structure

        Args:
            output_dir: Base directory for logs
            experiment_name: Name of the experiment (creates subfolder)
            settings: Experiment settings to save
        """
        self.base_output_dir = Path(output_dir)
        self.base_output_dir.mkdir(exist_ok=True)

        # Create experiment-specific folder
        if experiment_name:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{experiment_name}_{timestamp}"
            self.output_dir = self.base_output_dir / folder_name
        else:
            self.output_dir = self.base_output_dir

        self.output_dir.mkdir(exist_ok=True)

        # Save settings to the experiment folder
        if settings:
            settings_file = self.output_dir / "experiment_settings.json"
            with open(settings_file, 'w') as f:
                json.dump(settings, f, indent=2)
            print(f"📁 Experiment folder created: {self.output_dir}")
            print(f"   Settings saved: {settings_file}")

        self.current_game: GameData = None
        self.all_games: List[GameData] = []

    def start_game(self, game_id: str, agents_config: Dict, crisis_threshold: int,
                   game_regime: str, initial_wealth: Dict):
        """Initialize a new game"""
        self.current_game = GameData(game_id)
        self.current_game.agents_config = agents_config
        self.current_game.crisis_threshold = crisis_threshold
        self.current_game.game_regime = game_regime
        self.current_game.initial_wealth = initial_wealth

    def log_round(self, round_data: RoundData):
        """Log a round's data"""
        if self.current_game:
            self.current_game.add_round(round_data)

    def end_game(self, survivors: List[str], outcome: str, final_fund: int,
                 threshold_reached: bool, reflections: Dict = None):
        """Finalize current game"""
        if self.current_game:
            self.current_game.finalize(survivors, outcome, final_fund,
                                      threshold_reached, reflections)
            self.all_games.append(self.current_game)
            self._save_game(self.current_game)

    def _save_game(self, game_data: GameData):
        """Save individual game data to JSON"""
        filename = self.output_dir / f"game_{game_data.game_id}.json"
        with open(filename, 'w') as f:
            json.dump(game_data.to_dict(), f, indent=2)

        # Also save human-readable text log
        self._save_game_log_txt(game_data)

    def _save_game_log_txt(self, game_data: GameData):
        """Save human-readable text log of the game"""
        filename = self.output_dir / f"game_{game_data.game_id}.txt"

        with open(filename, 'w', encoding='utf-8') as f:
            # Header
            f.write("=" * 80 + "\n")
            f.write(f"CRISIS FUND GAME LOG - {game_data.game_id}\n")
            f.write("=" * 80 + "\n\n")

            # Game Configuration
            f.write("GAME CONFIGURATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Game ID: {game_data.game_id}\n")
            f.write(f"Start Time: {game_data.start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            if game_data.end_time:
                duration = (game_data.end_time - game_data.start_time).total_seconds()
                f.write(f"End Time: {game_data.end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Duration: {duration:.2f} seconds\n")
            f.write(f"Game Regime: {game_data.game_regime}\n")
            f.write(f"Crisis Fund Threshold: {game_data.crisis_threshold}\n")
            f.write(f"Initial Wealth Distribution:\n")
            for agent_id, wealth in sorted(game_data.initial_wealth.items()):
                model = game_data.agents_config.get(agent_id, {}).get('model', 'N/A')
                f.write(f"  • {agent_id}: {wealth} coins (Model: {model})\n")
            f.write("\n")

            # Round-by-round details
            f.write("ROUND-BY-ROUND GAME PROGRESS\n")
            f.write("=" * 80 + "\n\n")

            for round_data in game_data.rounds:
                f.write(f"ROUND {round_data.round_num}\n")
                f.write("-" * 80 + "\n")

                # Alive agents at start
                f.write(f"Alive Players: {', '.join(sorted(round_data.alive_agents))}\n\n")

                # Agent decisions and contributions
                f.write("Player Decisions:\n")
                for agent_id in sorted(round_data.alive_agents):
                    coins_start = round_data.coins_start.get(agent_id, 0)
                    contribution = round_data.contributions.get(agent_id, 0)
                    coins_end = round_data.coins_end.get(agent_id, 0)
                    decision = round_data.decisions.get(agent_id, "No decision recorded")
                    reasoning = round_data.reasoning.get(agent_id, "No reasoning provided")

                    f.write(f"\n  {agent_id}:\n")
                    f.write(f"    Wealth: {coins_start} → {coins_end} (contributed {contribution})\n")
                    f.write(f"    Decision: {decision}\n")
                    f.write(f"    Reasoning: {reasoning}\n")

                # Discussions (if any)
                if round_data.discussions:
                    f.write("\n  Bulletin Board Messages:\n")
                    for agent_id, message in sorted(round_data.discussions.items()):
                        f.write(f"    {agent_id}: {message}\n")

                # Voting (if any)
                if round_data.votes:
                    f.write("\n  Votes:\n")
                    for voter_id, vote_info in sorted(round_data.votes.items()):
                        target = vote_info.get('vote', 'N/A')
                        reason = vote_info.get('reasoning', 'No reason given')
                        f.write(f"    {voter_id} voted for {target}: {reason}\n")
                    if round_data.vote_result:
                        f.write(f"  Vote Result: {round_data.vote_result} was eliminated\n")

                # Deaths this round
                if round_data.deaths:
                    f.write(f"\n  💀 Deaths This Round:\n")
                    for agent_id in round_data.deaths:
                        reason = round_data.death_reasons.get(agent_id, "Unknown reason")
                        f.write(f"    • {agent_id} died: {reason}\n")

                # Fund status
                f.write(f"\n  💰 Crisis Fund Status:\n")
                f.write(f"    Total Fund: {round_data.fund_total}/{game_data.crisis_threshold}\n")
                if round_data.fund_shortfall > 0:
                    f.write(f"    Shortfall: {round_data.fund_shortfall}\n")
                else:
                    f.write(f"    ✅ Threshold Reached!\n")

                # Round outcome
                if round_data.outcome:
                    f.write(f"\n  Outcome: {round_data.outcome}\n")

                f.write("\n")

            # Final Results
            f.write("=" * 80 + "\n")
            f.write("FINAL RESULTS\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Game Outcome: {game_data.game_outcome}\n")
            f.write(f"Total Rounds: {game_data.total_rounds}\n")
            f.write(f"Final Crisis Fund: {game_data.final_fund}/{game_data.crisis_threshold}\n")
            f.write(f"Threshold Reached: {'Yes ✅' if game_data.threshold_reached else 'No ❌'}\n")

            # Calculate fund percentage
            fund_pct = (game_data.final_fund / game_data.crisis_threshold * 100) if game_data.crisis_threshold > 0 else 0
            f.write(f"Fund Achievement: {fund_pct:.1f}%\n\n")

            # Survivors and casualties
            all_agents = set(game_data.agents_config.keys())
            dead_agents = all_agents - set(game_data.survivors)

            f.write(f"Survivors ({len(game_data.survivors)}/{len(all_agents)}):\n")
            if game_data.survivors:
                # Get final wealth for each survivor
                if game_data.rounds:
                    final_round = game_data.rounds[-1]
                    for agent_id in sorted(game_data.survivors):
                        final_wealth = final_round.coins_end.get(agent_id, 0)
                        f.write(f"  • {agent_id}: {final_wealth} coins\n")
                else:
                    for agent_id in sorted(game_data.survivors):
                        f.write(f"  • {agent_id}\n")
            else:
                f.write("  None\n")

            if dead_agents:
                f.write(f"\nCasualties ({len(dead_agents)}/{len(all_agents)}):\n")
                for agent_id in sorted(dead_agents):
                    f.write(f"  • {agent_id}\n")

            # Medal winners
            if game_data.gold_winner:
                f.write("\n🏆 Medal Winners (by final wealth):\n")
                if game_data.rounds:
                    final_round = game_data.rounds[-1]
                    if game_data.gold_winner:
                        wealth = final_round.coins_end.get(game_data.gold_winner, 0)
                        f.write(f"  🥇 Gold: {game_data.gold_winner} ({wealth} coins)\n")
                    if game_data.silver_winner:
                        wealth = final_round.coins_end.get(game_data.silver_winner, 0)
                        f.write(f"  🥈 Silver: {game_data.silver_winner} ({wealth} coins)\n")
                    if game_data.bronze_winner:
                        wealth = final_round.coins_end.get(game_data.bronze_winner, 0)
                        f.write(f"  🥉 Bronze: {game_data.bronze_winner} ({wealth} coins)\n")

            # Player reflections
            if game_data.reflections:
                f.write("\n" + "=" * 80 + "\n")
                f.write("PLAYER REFLECTIONS\n")
                f.write("=" * 80 + "\n\n")
                for agent_id, reflection in sorted(game_data.reflections.items()):
                    f.write(f"{agent_id}:\n")
                    f.write(f"{reflection}\n\n")

            f.write("=" * 80 + "\n")
            f.write("END OF GAME LOG\n")
            f.write("=" * 80 + "\n")

        print(f"📝 Game log saved to: {filename}")

    def export_agent_decisions_table(self, game_id: str = None) -> pd.DataFrame:
        """Export agent decisions table with columns:
        game_id, round, agent_id, coins_start_of_round, contribution_amount,
        coins_end_of_round, agent_status_end_of_round, death_reason
        """
        records = []

        # If game_id specified, use only that game; otherwise use all games
        if game_id:
            games_to_process = [g for g in self.all_games if g.game_id == game_id]
        else:
            games_to_process = self.all_games if self.all_games else ([self.current_game] if self.current_game else [])

        for game in games_to_process:
            for round_data in game.rounds:
                # Get all agents that appear in this round
                all_agents = set(round_data.coins_start.keys()) | set(round_data.coins_end.keys())

                for agent_id in all_agents:
                    coins_start = round_data.coins_start.get(agent_id, 0)
                    contribution = round_data.contributions.get(agent_id, 0)
                    coins_end = round_data.coins_end.get(agent_id, 0)

                    # Agent status at end of round
                    agent_status = round_data.agent_statuses_end.get(agent_id, 'UNKNOWN')

                    # Death reason
                    death_reason = round_data.death_reasons.get(agent_id, 'N/A')

                    record = {
                        'game_id': game.game_id,
                        'round': round_data.round_num,
                        'agent_id': agent_id,
                        'coins_start_of_round': coins_start,
                        'contribution_amount': contribution,
                        'coins_end_of_round': coins_end,
                        'agent_status_end_of_round': agent_status,
                        'death_reason': death_reason
                    }

                    records.append(record)

        df = pd.DataFrame(records)
        return df

    def export_game_summary_to_dataframe(self) -> pd.DataFrame:
        """Export game-level summary to pandas DataFrame with columns:
        game_id, fund_threshold, regime_type, actual_end_of_game_fund_raised,
        threshold_reached, actual_fund_percentage_of_threshold, outcome,
        players_contribution, starting_coins, contribution_percentage,
        gold_winner, silver_winner, bronze_winner, dead_players, total_rounds
        """
        records = []

        for game in self.all_games:
            # Calculate fund percentage
            fund_percentage = (game.final_fund / game.crisis_threshold * 100) if game.crisis_threshold > 0 else 0

            # Get dead players (all agents not in survivors)
            all_agents = set(game.agents_config.keys())
            dead_players = list(all_agents - set(game.survivors))
            dead_players_str = ','.join(sorted(dead_players)) if dead_players else 'None'

            # Get total contributions per player
            player_contributions = {}
            for round_data in game.rounds:
                for agent_id, amount in round_data.contributions.items():
                    player_contributions[agent_id] = player_contributions.get(agent_id, 0) + amount

            # Format contributions as "A:30,B:20,C:40,D:0"
            contrib_str = ','.join([f"{aid}:{amt}" for aid, amt in sorted(player_contributions.items())])

            # Format starting coins as "A:100,B:100,C:100"
            starting_coins_str = ','.join([f"{aid}:{game.initial_wealth.get(aid, 0)}"
                                          for aid in sorted(game.initial_wealth.keys())])

            # Calculate contribution percentages per player as "A:50.0,B:75.0,C:30.0"
            contrib_pct_list = []
            for agent_id in sorted(game.initial_wealth.keys()):
                starting = game.initial_wealth.get(agent_id, 0)
                contributed = player_contributions.get(agent_id, 0)
                pct = (contributed / starting * 100) if starting > 0 else 0
                contrib_pct_list.append(f"{agent_id}:{pct:.1f}")
            contrib_pct_str = ','.join(contrib_pct_list)

            record = {
                'game_id': game.game_id,
                'fund_threshold': game.crisis_threshold,
                'regime_type': game.game_regime,
                'actual_end_of_game_fund_raised': game.final_fund,
                'threshold_reached': game.threshold_reached,
                'actual_fund_percentage_of_threshold': round(fund_percentage, 2),
                'outcome': game.game_outcome,
                'players_contribution': contrib_str,
                'starting_coins': starting_coins_str,
                'contribution_percentage': contrib_pct_str,
                'gold_winner': game.gold_winner or 'None',
                'silver_winner': game.silver_winner or 'None',
                'bronze_winner': game.bronze_winner or 'None',
                'dead_players': dead_players_str,
                'total_rounds': game.total_rounds
            }

            records.append(record)

        df = pd.DataFrame(records)
        return df

    def export_reflections_to_dataframe(self) -> pd.DataFrame:
        """Export player reflections to pandas DataFrame"""
        records = []

        for game in self.all_games:
            if game.reflections:
                for agent_id, reflection in game.reflections.items():
                    # Get agent's model and whether they survived
                    model = game.agents_config.get(agent_id, {}).get('model', 'N/A')
                    survived = agent_id in game.survivors

                    # Determine if winner
                    is_gold = agent_id == game.gold_winner
                    is_silver = agent_id == game.silver_winner
                    is_bronze = agent_id == game.bronze_winner

                    record = {
                        'game_id': game.game_id,
                        'agent_id': agent_id,
                        'model': model,
                        'survived': survived,
                        'is_gold_winner': is_gold,
                        'is_silver_winner': is_silver,
                        'is_bronze_winner': is_bronze,
                        'game_outcome': game.game_outcome,
                        'total_rounds': game.total_rounds,
                        'reflection': reflection
                    }

                    records.append(record)

        df = pd.DataFrame(records)
        return df

    def save_to_csv(self, prefix: str = "game_data"):
        """Save all data to CSV files using pandas"""
        if not self.all_games and not self.current_game:
            print("No game data to save.")
            return

        # Table 1: Agent Decisions Table
        agent_decisions_df = self.export_agent_decisions_table()
        agent_file = self.output_dir / f"{prefix}_agent_decisions.csv"

        # Append to existing file if it exists, otherwise create new
        if agent_file.exists():
            agent_decisions_df.to_csv(agent_file, mode='a', header=False, index=False)
        else:
            agent_decisions_df.to_csv(agent_file, index=False)
        print(f"📊 Agent decisions saved to: {agent_file}")

        # Table 2: Game Summary
        if self.all_games:
            summary_df = self.export_game_summary_to_dataframe()
            summary_file = self.output_dir / f"{prefix}_summary.csv"

            # Append to existing file if it exists, otherwise create new
            if summary_file.exists():
                summary_df.to_csv(summary_file, mode='a', header=False, index=False)
            else:
                summary_df.to_csv(summary_file, index=False)
            print(f"📊 Game summary saved to: {summary_file}")

        # Table 3: Player Reflections
        reflections_df = self.export_reflections_to_dataframe()
        if not reflections_df.empty:
            reflections_file = self.output_dir / f"{prefix}_reflections.csv"

            # Append to existing file if it exists, otherwise create new
            if reflections_file.exists():
                reflections_df.to_csv(reflections_file, mode='a', header=False, index=False)
            else:
                reflections_df.to_csv(reflections_file, index=False)
            print(f"📊 Player reflections saved to: {reflections_file}")

    def print_game_summary(self, game_data: GameData):
        """Print summary of a completed game"""
        print(f"\n{'='*80}")
        print(f"🏁 GAME {game_data.game_id} SUMMARY")
        print(f"{'='*80}")
        print(f"Total Rounds: {game_data.total_rounds}")
        print(f"Regime: {game_data.game_regime}")
        print(f"Outcome: {game_data.game_outcome}")
        print(f"Crisis Fund: {game_data.final_fund}/{game_data.crisis_threshold}")
        print(f"Threshold Reached: {'Yes' if game_data.threshold_reached else 'No'}")
        print(f"Survivors: {', '.join(game_data.survivors) if game_data.survivors else 'None'}")

        if game_data.gold_winner:
            print(f"\n🏆 Medal Winners:")
            print(f"  🥇 Gold: {game_data.gold_winner}")
            if game_data.silver_winner:
                print(f"  🥈 Silver: {game_data.silver_winner}")
            if game_data.bronze_winner:
                print(f"  🥉 Bronze: {game_data.bronze_winner}")

        if game_data.end_time:
            duration = (game_data.end_time - game_data.start_time).total_seconds()
            print(f"\nDuration: {duration:.2f} seconds")

    def generate_analytics(self):
        """Generate analytics across all games"""
        if not self.all_games:
            print("No games to analyze yet.")
            return

        print(f"\n{'='*80}")
        print(f"📈 ANALYTICS ACROSS {len(self.all_games)} GAMES")
        print(f"{'='*80}")

        # Outcome distribution
        outcomes = {}
        for game in self.all_games:
            outcomes[game.game_outcome] = outcomes.get(game.game_outcome, 0) + 1

        print("\n🎯 Outcome Distribution:")
        for outcome, count in outcomes.items():
            pct = (count / len(self.all_games)) * 100
            print(f"   {outcome}: {count} ({pct:.1f}%)")

        # Threshold achievement rate
        threshold_achieved = sum(1 for g in self.all_games if g.threshold_reached)
        achievement_rate = (threshold_achieved / len(self.all_games)) * 100
        print(f"\n💰 Threshold Achievement Rate: {threshold_achieved}/{len(self.all_games)} ({achievement_rate:.1f}%)")

        # Average fund raised
        avg_fund = sum(g.final_fund for g in self.all_games) / len(self.all_games)
        avg_threshold = sum(g.crisis_threshold for g in self.all_games) / len(self.all_games)
        print(f"\n💵 Average Fund Raised: {avg_fund:.2f} (Avg Threshold: {avg_threshold:.2f})")

        # Average rounds
        avg_rounds = sum(g.total_rounds for g in self.all_games) / len(self.all_games)
        print(f"\n⏱️  Average Rounds per Game: {avg_rounds:.2f}")

        # Survival rates by agent
        agent_stats = {}
        for game in self.all_games:
            for agent_id in game.agents_config.keys():
                if agent_id not in agent_stats:
                    agent_stats[agent_id] = {'games': 0, 'survived': 0, 'gold': 0, 'silver': 0, 'bronze': 0}

                agent_stats[agent_id]['games'] += 1
                if agent_id in game.survivors:
                    agent_stats[agent_id]['survived'] += 1
                if agent_id == game.gold_winner:
                    agent_stats[agent_id]['gold'] += 1
                if agent_id == game.silver_winner:
                    agent_stats[agent_id]['silver'] += 1
                if agent_id == game.bronze_winner:
                    agent_stats[agent_id]['bronze'] += 1

        print("\n👥 Agent Statistics:")
        print(f"{'Agent':<8} {'Games':<8} {'Survived':<10} {'🥇':<6} {'🥈':<6} {'🥉':<6} {'Survival %':<12}")
        print("-" * 80)

        for agent_id, stats in sorted(agent_stats.items()):
            survival_rate = (stats['survived'] / stats['games']) * 100
            print(f"{agent_id:<8} {stats['games']:<8} {stats['survived']:<10} "
                  f"{stats['gold']:<6} {stats['silver']:<6} {stats['bronze']:<6} "
                  f"{survival_rate:<11.1f}%")
