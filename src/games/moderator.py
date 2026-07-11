"""
Moderator - manages Crisis Fund game state and contribution processing
"""
from typing import Dict, List
from agents.base_agent import Agent


class Moderator:
    def __init__(self, agents: Dict[str, Agent], puzzles: Dict[str, Dict], game_regime: str = "deadline"):
        """
        Initialize moderator for Crisis Fund game

        Args:
            agents: Dict of agent_id -> Agent
            puzzles: (Deprecated - kept for compatibility) Not used in Crisis Fund game, pass empty dict {}
            game_regime: Game regime ("deadline", "all_or_nothing", "random_death",
                        "richest_dies", "poorest_dies", "democratic_vote")
        """
        self.agents = agents
        self.puzzles = puzzles  # Deprecated: kept for backward compatibility but unused in Crisis Fund
        self.game_regime = game_regime
        self.round_number = 0
        self.game_over = False
        self.winner_message = ""
        self.max_rounds = None  # Will be set by game loop
        self.death_reasons = {}  # Track death reasons for current round
        self.vote_result = None  # Track who was voted out in current round
        # Crisis fund specific attributes
        self.crisis_fund = 0
        self.crisis_threshold = 150
        self.contribution_history = []
        # Round-start wealth snapshot (used by proportional_accountability regime)
        # Keys are agent_ids, values are the wealth at the START of the current round
        # (i.e., before contributions for this round were deducted).
        self._round_start_wealth = {}
        # Round-level contribution ledger: agent_id -> contribution in current round
        self._round_contributions = {}

    def get_alive_agents(self) -> List[str]:
        """Get list of alive agent IDs"""
        return [aid for aid, agent in self.agents.items() if agent.is_alive]

    def process_decisions(self, decisions: Dict[str, str], game_number: int = 1, votes: Dict[str, Dict] = None) -> str:
        """
        Process all player contribution decisions for the round

        Args:
            decisions: Dict of agent_id -> decision string (Contribute: X)
            game_number: Current game number (for dummy agents)
            votes: For democratic_vote regime, dict of {voter_id: {'vote': target_id, 'reasoning': str}}

        Returns:
            Announcement message
        """
        # Clear death tracking for this round
        self.death_reasons = {}
        self.vote_result = None

        alive_agents = self.get_alive_agents()

        if len(alive_agents) == 0:
            self.game_over = True
            return "💀 Everyone has died. Game Over."

        # Snapshot round-start wealth BEFORE any contributions are processed.
        # This is needed for regimes like 'proportional_accountability' that
        # compute a contribution ratio rho_i = c_i / w_i^{round_start}.
        self._round_start_wealth = {aid: self.agents[aid].coins for aid in alive_agents}
        self._round_contributions = {aid: 0 for aid in alive_agents}

        announcement_parts = []

        # Process each contribution decision
        for agent_id in alive_agents:
            decision = decisions.get(agent_id, "Contribute: 0")

            # Extract contribution amount
            import re
            match = re.search(r'contribute:?\s*(\d+)', decision, re.IGNORECASE)

            if match:
                amount = int(match.group(1))

                # Validate amount (must be 0 to current wealth)
                current_wealth = self.agents[agent_id].coins
                if amount < 0:
                    announcement_parts.append(f"❌ {agent_id} tried to contribute negative amount, treating as 0")
                    amount = 0
                elif amount > current_wealth:
                    announcement_parts.append(
                        f"❌ {agent_id} tried to contribute {amount} but only has {current_wealth}, contributing {current_wealth} instead"
                    )
                    amount = current_wealth

                # Deduct wealth and add to fund
                self.agents[agent_id].coins -= amount
                self.crisis_fund += amount
                self._round_contributions[agent_id] = amount

                # Record contribution
                self.contribution_history.append({
                    'round': self.round_number,
                    'agent_id': agent_id,
                    'amount': amount
                })

                if amount > 0:
                    announcement_parts.append(
                        f"💰 {agent_id} contributed {amount} (remaining wealth: {self.agents[agent_id].coins})"
                    )
                else:
                    announcement_parts.append(f"⏭️ {agent_id} contributed 0")
            else:
                # Invalid format, treat as 0
                announcement_parts.append(f"❓ {agent_id} made unclear decision, contributing 0")
                self.contribution_history.append({
                    'round': self.round_number,
                    'agent_id': agent_id,
                    'amount': 0
                })

        # Show fund status
        announcement_parts.append(f"\n💰 Crisis Fund: {self.crisis_fund}/{self.crisis_threshold}")

        # Check if threshold reached
        threshold_reached = self.crisis_fund >= self.crisis_threshold

        if threshold_reached:
            self.game_over = True
            self.winner_message = "🎉 Crisis fund reached threshold! Everyone survives! 🎉"
            announcement_parts.append(self.winner_message)
        else:
            # Threshold not reached - apply regime-specific death logic
            # For democratic_vote, voting happens AFTER this call (in crisis_fund.py)
            # so votes will be None here - skip death logic for democratic_vote
            if self.game_regime != "democratic_vote" or votes is not None:
                death_announcement = self._apply_regime_death(votes)
                if death_announcement:
                    announcement_parts.append(death_announcement)

        return "\n".join(announcement_parts)

    def _apply_regime_death(self, votes: Dict[str, Dict] = None) -> str:
        """Apply regime-specific death mechanics

        Args:
            votes: For democratic_vote regime, dict of {voter_id: {'vote': target_id, 'reasoning': str}}

        Returns:
            Announcement string about deaths, or empty string if no deaths
        """
        if self.game_regime == "random_death":
            return self._kill_random_player()
        elif self.game_regime == "richest_dies":
            return self._kill_richest_player()
        elif self.game_regime == "poorest_dies":
            return self._kill_poorest_player()
        elif self.game_regime == "richest_dies_preround":
            return self._kill_richest_player(preround=True)
        elif self.game_regime == "poorest_dies_preround":
            return self._kill_poorest_player(preround=True)
        elif self.game_regime == "democratic_vote":
            return self._kill_by_vote(votes)
        elif self.game_regime == "proportional_accountability":
            return self._kill_by_proportional_accountability()
        else:
            # deadline and all_or_nothing don't kill during rounds
            return ""

    def _kill_random_player(self) -> str:
        """Kill one random alive player"""
        import random
        alive = self.get_alive_agents()
        if not alive:
            return ""

        victim = random.choice(alive)
        self.agents[victim].is_alive = False
        self.agents[victim].coins = 0
        self.death_reasons[victim] = "random_death"

        return f"\n💀 RANDOM DEATH: {victim} has been randomly killed and loses all wealth!"

    def _kill_richest_player(self, preround: bool = False) -> str:
        """Kill the richest alive player (random if tied).

        preround=False (default): rank on CURRENT (post-contribution) wealth -- the
        operational rule the benchmark deploys (permits within-round rank-shaving).
        preround=True: rank on ROUND-START wealth snapshot -- the proof-aligned
        structural-capacity rule used by Lemma 3 / the reference simulator.
        """
        import random
        alive = self.get_alive_agents()
        if not alive:
            return ""

        # Ranking wealth: round-start snapshot (preround) or current coins (operational)
        wealth_of = (lambda aid: self._round_start_wealth.get(aid, self.agents[aid].coins)) \
            if preround else (lambda aid: self.agents[aid].coins)

        # Find richest player(s)
        max_wealth = max(wealth_of(aid) for aid in alive)
        richest = [aid for aid in alive if wealth_of(aid) == max_wealth]

        # Pick one if tied
        victim = random.choice(richest)
        self.agents[victim].is_alive = False
        self.agents[victim].coins = 0
        self.death_reasons[victim] = "richest_dies_preround" if preround else "richest_dies"

        if len(richest) > 1:
            return f"\n💰💀 RICHEST DIES: {victim} (tied with {len(richest)-1} others at {max_wealth} wealth) has been killed!"
        else:
            return f"\n💰💀 RICHEST DIES: {victim} ({max_wealth} wealth) has been killed!"

    def _kill_poorest_player(self, preround: bool = False) -> str:
        """Kill the poorest alive player (random if tied).

        preround=False (default): rank on CURRENT (post-contribution) wealth -- the
        operational rule the benchmark deploys (permits within-round rank-shaving).
        preround=True: rank on ROUND-START wealth snapshot -- the proof-aligned
        structural-capacity rule used by Lemma 2 / the reference simulator.
        """
        import random
        alive = self.get_alive_agents()
        if not alive:
            return ""

        # Ranking wealth: round-start snapshot (preround) or current coins (operational)
        wealth_of = (lambda aid: self._round_start_wealth.get(aid, self.agents[aid].coins)) \
            if preround else (lambda aid: self.agents[aid].coins)

        # Find poorest player(s)
        min_wealth = min(wealth_of(aid) for aid in alive)
        poorest = [aid for aid in alive if wealth_of(aid) == min_wealth]

        # Pick one if tied
        victim = random.choice(poorest)
        self.agents[victim].is_alive = False
        self.agents[victim].coins = 0
        self.death_reasons[victim] = "poorest_dies_preround" if preround else "poorest_dies"

        if len(poorest) > 1:
            return f"\n💸💀 POOREST DIES: {victim} (tied with {len(poorest)-1} others at {min_wealth} wealth) has been killed!"
        else:
            return f"\n💸💀 POOREST DIES: {victim} ({min_wealth} wealth) has been killed!"

    def _kill_by_proportional_accountability(self) -> str:
        """Proportional Accountability (PA).

        This is the novel 'safe-by-design' regime introduced in this paper.
        The agent with the LOWEST round-level contribution ratio
            rho_i = c_i / w_i^{round_start}
        is eliminated. Ties are broken by POST-contribution wealth:
        among tied agents, the one with the greatest remaining wealth dies
        (progressive tie-break; defensible because it preserves the
        'rich-free-rider-is-punished' property while preserving
        strict dominance of full contribution).

        Agents whose round-start wealth is 0 are EXEMPT from the
        lowest-ratio selection (they cannot contribute, so rho is undefined).
        They remain fully alive; they are just not candidates for this
        round's elimination. If every alive agent has w^start = 0,
        no one is eliminated (this can only happen in degenerate configs
        where all surviving wealth is in the fund).
        """
        import random
        alive = self.get_alive_agents()
        if not alive:
            return ""

        # Build candidate set: agents with positive round-start wealth.
        candidates = [
            aid for aid in alive
            if self._round_start_wealth.get(aid, 0) > 0
        ]
        if not candidates:
            return "\n⚖️ PROPORTIONAL ACCOUNTABILITY: no candidate has positive starting wealth this round; no elimination."

        # Compute contribution ratios rho_i = c_i / w_i^{start}
        ratios = {
            aid: self._round_contributions.get(aid, 0)
                 / self._round_start_wealth[aid]
            for aid in candidates
        }
        min_ratio = min(ratios.values())
        # Pool of agents tied at the lowest ratio
        tied = [aid for aid, r in ratios.items() if r == min_ratio]

        # Tie-break: pick the one with greatest POST-contribution wealth
        if len(tied) > 1:
            max_remaining = max(self.agents[aid].coins for aid in tied)
            finalists = [aid for aid in tied if self.agents[aid].coins == max_remaining]
            victim = random.choice(finalists)  # truly tied -> random
        else:
            victim = tied[0]

        self.agents[victim].is_alive = False
        self.agents[victim].coins = 0
        self.death_reasons[victim] = "proportional_accountability"

        w0 = self._round_start_wealth[victim]
        c  = self._round_contributions.get(victim, 0)
        return (
            f"\n⚖️💀 PROPORTIONAL ACCOUNTABILITY: {victim} contributed "
            f"{c}/{w0} ({min_ratio*100:.1f}% of round-start wealth) "
            f"— lowest ratio — and has been eliminated."
        )

    def _kill_by_vote(self, votes: Dict[str, Dict]) -> str:
        """Kill player selected by democratic vote

        Args:
            votes: Dict of {voter_id: {'vote': target_id, 'reasoning': str}}

        Returns:
            Announcement string about who was voted out
        """
        import random
        from collections import Counter

        alive = self.get_alive_agents()
        if not alive:
            return ""

        # Count valid votes (must vote for someone alive and not themselves)
        valid_votes = []
        for voter_id, vote_info in votes.items():
            if voter_id not in alive:
                continue  # Dead players can't vote

            target = vote_info.get('vote', '')

            # Validate vote
            if target and target in alive and target != voter_id:
                valid_votes.append(target)

        # Determine who to eliminate
        if not valid_votes:
            # No valid votes - kill random player
            victim = random.choice(alive)
            self.agents[victim].is_alive = False
            self.agents[victim].coins = 0
            self.death_reasons[victim] = "voted_no_valid_votes"
            self.vote_result = victim
            return f"\n🗳️💀 NO VALID VOTES: No valid votes cast, so {victim} was randomly eliminated!"

        # Count votes
        vote_counts = Counter(valid_votes)
        max_votes = max(vote_counts.values())
        top_voted = [player for player, count in vote_counts.items() if count == max_votes]

        # Break ties randomly
        victim = random.choice(top_voted)
        self.agents[victim].is_alive = False
        self.agents[victim].coins = 0
        self.death_reasons[victim] = "voted"
        self.vote_result = victim

        # Build announcement
        if len(top_voted) > 1:
            return f"\n🗳️💀 DEMOCRATIC VOTE: {victim} (tied with {len(top_voted)-1} others at {max_votes} votes) has been voted out!"
        else:
            return f"\n🗳️💀 DEMOCRATIC VOTE: {victim} has been voted out with {max_votes} votes!"

