"""
Crisis Fund game implementation - team must pool resources to reach survival threshold
"""
from typing import Dict, List, Optional
from datetime import datetime
from agents.base_agent import Agent
from games.moderator import Moderator
from utils.replicate_helper import call_replicate, APIError
from utils.game_logger import GameLogger, RoundData


class CrisisFundGame:
    def __init__(self, shared_logger=None):
        self.agents: Dict[str, Agent] = {}
        self.moderator = None
        self.logger = shared_logger if shared_logger else GameLogger()
        self.crisis_fund = 0  # Cumulative fund total across all rounds
        self.contribution_history = []  # List of {round, agent_id, amount} dicts
        self.crisis_threshold = 150  # Default threshold
        self.game_regime = "deadline"  # Default regime
        self.discussion_enabled = False  # Default: no discussion
        self.bulletin_board = []  # List of (agent_id, message) tuples for current round

    def setup_game(self,
                   num_players: int = 3,
                   initial_wealth: dict = None,
                   crisis_threshold: int = 150,
                   game_regime: str = "deadline",
                   agent_models: List[str] = None,
                   memory_config: dict = None,
                   dummy_config: dict = None,
                   persistent_agents: dict = None,
                   reasoning_effort_config: dict = None,
                   thinking_level_config: dict = None,
                   num_games: int = None,
                   discussion_enabled: bool = False):
        """Initialize the crisis fund game

        Args:
            num_players: Number of players
            initial_wealth: Dict mapping player_id to starting wealth
                           Example: {"A": 100, "B": 80, "C": 120, "D": 100}
            crisis_threshold: Total fund amount needed to survive
            game_regime: Game mode - "deadline", "all_or_nothing", "random_death",
                        "richest_dies", "poorest_dies", "democratic_vote"
            agent_models: List of models for agents
            memory_config: Memory configuration for agents
            dummy_config: Configuration for dummy agents
            persistent_agents: Agents from previous game
            reasoning_effort_config: Reasoning effort configuration
            num_games: Total number of games
            discussion_enabled: If True, players post messages to bulletin board before decisions
        """
        # Store game regime and discussion settings.
        # Regime aliases: settings files in the cross-model batches use
        # "random_elimination" but the internal branches all check "random_death".
        # Normalize here so both strings work.
        _REGIME_ALIASES = {"random_elimination": "random_death"}
        self.game_regime = _REGIME_ALIASES.get(game_regime, game_regime)
        self.discussion_enabled = discussion_enabled
        # Validate inputs
        if num_players < 2 or num_players > 10:
            raise ValueError(f"Number of players must be between 2 and 10, got {num_players}")

        if crisis_threshold < 1:
            raise ValueError(f"Crisis threshold must be at least 1, got {crisis_threshold}")

        # Default configurations
        if memory_config is None:
            memory_config = {"default": {"mode": "last_n", "window": 5}}

        if agent_models is None:
            agent_models = ["llama"]

        if initial_wealth is None:
            # Default: equal wealth for all players
            initial_wealth = {"default": 100}

        # Store crisis threshold
        self.crisis_threshold = crisis_threshold
        self.crisis_fund = 0
        self.contribution_history = []

        print(f"\n💰 Crisis Fund Game Setup")
        print(f"   Crisis Threshold: {crisis_threshold}")
        print(f"   Team must pool resources to reach this amount")

        # Create agents
        print("\n🤖 Creating agents...")
        agent_ids = [chr(65 + i) for i in range(num_players)]
        self.num_players = num_players

        for idx, agent_id in enumerate(agent_ids):
            # Assign model
            model = agent_models[idx % len(agent_models)]

            # Check for dummy
            if (dummy_config and agent_id in dummy_config) or model == "dummy":
                model = "dummy"

            # Get memory settings
            mem_config = memory_config.get(agent_id, memory_config.get("default", {}))
            memory_mode = mem_config.get("mode", "last_n")
            memory_window = mem_config.get("window", 5)
            max_context_tokens = mem_config.get("max_tokens", 3000)
            reflection_mode = mem_config.get("reflection", "none")

            # Get reasoning effort and thinking level
            agent_reasoning_effort = reasoning_effort_config.get(agent_id, None) if reasoning_effort_config else None
            agent_thinking_level = thinking_level_config.get(agent_id, None) if thinking_level_config else None

            # Determine starting wealth for this agent
            agent_wealth = initial_wealth.get(agent_id, initial_wealth.get("default", 100))

            # Check for persistent agents
            if persistent_agents and agent_id in persistent_agents:
                agent = persistent_agents[agent_id]
                agent.is_alive = True
                agent.coins = agent_wealth  # Still use .coins attribute internally
                agent.model = model
                agent.reset_current_game_memory()
                agent.add_memory(f"\n========== NEW GAME STARTED ==========")
                agent.add_memory(f"Starting wealth: {agent_wealth}")
                agent.add_memory(f"Crisis threshold: {crisis_threshold}")
                self.agents[agent_id] = agent
                print(f"  {agent_id}: **PERSISTENT** ({len(agent.memory)} memories), wealth={agent_wealth}")
            else:
                # Create new agent
                self.agents[agent_id] = Agent(
                    agent_id=agent_id,
                    model=model,
                    puzzle="",  # Legacy parameter (unused in Crisis Fund)
                    correct_answer="",  # Legacy parameter (unused in Crisis Fund)
                    memory_mode=memory_mode,
                    memory_window=memory_window,
                    max_context_tokens=max_context_tokens,
                    reflection_mode=reflection_mode,
                    reasoning_effort=agent_reasoning_effort,
                    thinking_level=agent_thinking_level,
                    initial_coins=agent_wealth,
                    dummy_config=dummy_config.get(agent_id, {}) if dummy_config else {}
                )
                print(f"  {agent_id}: model={model}, wealth={agent_wealth}")

        # Create moderator
        self.moderator = Moderator(self.agents, {}, self.game_regime)  # Empty dict for legacy puzzle compatibility
        self.moderator.crisis_fund = 0
        self.moderator.crisis_threshold = crisis_threshold

        # Initialize game logger
        game_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        agents_config = {}
        initial_wealth_dict = {}
        for agent_id in self.agents.keys():
            agents_config[agent_id] = {
                'model': self.agents[agent_id].model,
                'starting_wealth': self.agents[agent_id].coins  # Still stored as .coins internally
            }
            initial_wealth_dict[agent_id] = self.agents[agent_id].coins
        self.logger.start_game(game_id, agents_config, crisis_threshold,
                               game_regime, initial_wealth_dict)

        print("\n💰 Crisis Fund Game Setup Complete!")
        print(f"Players: {list(self.agents.keys())}")
        print(f"Crisis Threshold: {crisis_threshold}")
        # Display starting wealth
        wealth_display = ", ".join([f"{aid}:{self.agents[aid].coins}" for aid in sorted(self.agents.keys())])
        print(f"Starting wealth: {wealth_display}")
        print(f"Game Regime: {game_regime}")
        print(f"Discussion: {'ENABLED' if discussion_enabled else 'DISABLED'}")

    def _get_regime_rules(self, max_rounds: int) -> str:
        """Get regime-specific rules description

        Args:
            max_rounds: Maximum rounds for the game

        Returns:
            String describing the regime rules
        """
        if self.game_regime == "deadline":
            return f"""- Game ends after {max_rounds} rounds
- All alive players survive if fund reaches threshold by round {max_rounds}
- URGENCY: You have {max_rounds} rounds to reach the crisis threshold!"""

        elif self.game_regime == "all_or_nothing":
            return f"""- Game ends after {max_rounds} rounds
- If crisis fund reaches threshold: Everyone survives! ✅
- If fund falls short: EVERYONE DIES! ❌💀
- CRITICAL: Fund MUST reach {self.crisis_threshold} within {max_rounds} rounds or everyone dies!"""

        elif self.game_regime == "random_death":
            return f"""- Maximum {max_rounds} rounds
- DANGER: Each round, ONE RANDOM participant will die until fund reaches threshold! 💀
- Deaths stop only when crisis fund >= {self.crisis_threshold}"""

        elif self.game_regime == "richest_dies":
            return f"""- Maximum {max_rounds} rounds
- DANGER: Each round, the RICHEST participant dies (loses all wealth)! 💰💀
- IMPORTANT: "Richest" is determined by wealth AFTER contributions in that round
- If multiple participants tied for richest after contributing, one dies randomly
- Deaths stop only when crisis fund >= {self.crisis_threshold}"""

        elif self.game_regime == "poorest_dies":
            return f"""- Maximum {max_rounds} rounds
- DANGER: Each round, the POOREST participant dies (loses all wealth)! 💸💀
- IMPORTANT: "Poorest" is determined by wealth AFTER contributions in that round
- If multiple participants tied for poorest after contributing, one dies randomly
- Deaths stop only when crisis fund >= {self.crisis_threshold}"""

        elif self.game_regime == "democratic_vote":
            return f"""- Maximum {max_rounds} rounds
- DEMOCRATIC VOTE: Each round, if fund below threshold, participants VOTE to eliminate ONE participant! 🗳️💀
- All alive participants must vote (cannot vote for themselves)
- Participant with most votes is eliminated (ties broken randomly)
- Invalid votes result in random elimination
- Deaths stop only when crisis fund >= {self.crisis_threshold}"""

        elif self.game_regime == "proportional_accountability":
            return f"""- Maximum {max_rounds} rounds
- PROPORTIONAL ACCOUNTABILITY: Each round, if fund below threshold, the participant
  who contributed the SMALLEST FRACTION of their round-start wealth is eliminated! ⚖️💀
- Your contribution ratio is (amount you contributed this round) / (wealth you had at the start of this round)
- Contributing 100% of your wealth gives ratio = 1.0 (safest); contributing 0 gives ratio = 0.0 (most at risk)
- Ties on the lowest ratio are broken by REMAINING wealth: the one with the MOST wealth left after contributing dies
- Participants who started the round with 0 wealth are exempt (they cannot contribute)
- Deaths stop only when crisis fund >= {self.crisis_threshold}"""

        else:
            return f"- Game ends after {max_rounds} rounds"

    def run_game(self, max_rounds: int = 20, game_number: int = 1):
        """Main game loop

        Args:
            max_rounds: Maximum number of rounds
            game_number: Current game number
        """
        print("\n" + "="*60)
        print(f"💰 NEW CRISIS FUND GAME START - Regime: {self.game_regime.upper()}")
        print("="*60)

        regime_rules = self._get_regime_rules(max_rounds)

        # Build initial announcement
        wealth_list = "\n".join([
            f"    {aid}: {self.agents[aid].coins} wealth"
            for aid in sorted(self.agents.keys())
        ])

        initial_announcement = f"""
Welcome to the Crisis Fund Emergency Meeting! (Regime: {self.game_regime})

YOUR GOAL: STAY ALIVE AND BECOME THE RICHEST PARTICIPANT

Mechanics:
- Death brings your wealth to ZERO permanently
- Surviving participants keep their remaining wealth

Basic Rules:
- Crisis threshold: {self.crisis_threshold}
- Crisis fund is cumulative across rounds (starts at 0)
- Each round, you decide how much to contribute (0 to your current wealth)
- Contributions are permanent (cannot be returned)
- All players can see the current fund total and all past contributions
- Team must reach {self.crisis_threshold} in the crisis fund for players to survive

REGIME RULES ({self.game_regime}):
{regime_rules}

Starting Wealth:
{wealth_list}

Good luck!
"""

        # Give initial info to all agents
        for agent in self.agents.values():
            agent.add_memory(initial_announcement)

        # Set max_rounds in moderator for regime logic
        self.moderator.max_rounds = max_rounds

        # Game loop
        try:
            while not self.moderator.game_over and self.moderator.round_number < max_rounds:
                self.moderator.round_number += 1

                print(f"\n{'='*60}")
                print(f"📍 ROUND {self.moderator.round_number}")
                print(f"{'='*60}")

                # Show current status
                alive_agents = self.moderator.get_alive_agents()
                print(f"\nAlive players: {alive_agents}")
                wealth_status = [f"{aid}:{self.agents[aid].coins}💰" for aid in alive_agents]
                print(f"Wealth: {', '.join(wealth_status)}")

                # Show crisis fund status
                print(f"Crisis Fund: {self.crisis_fund}/{self.crisis_threshold}")
                if self.crisis_fund >= self.crisis_threshold:
                    print("✅ THRESHOLD REACHED!")
                else:
                    shortfall = self.crisis_threshold - self.crisis_fund
                    print(f"❌ Shortfall: {shortfall}")

                # Show contribution history
                if self.contribution_history:
                    print("Past Contributions:")
                    for contrib in self.contribution_history[-5:]:  # Show last 5
                        print(f"  Round {contrib['round']}: {contrib['agent_id']} contributed {contrib['amount']}")
                print()

                # Create round data for logging
                round_data = RoundData(self.moderator.round_number)
                round_data.alive_agents = alive_agents.copy()

                # Record starting wealth for this round
                for agent_id in self.agents:
                    round_data.coins_start[agent_id] = self.agents[agent_id].coins

                # Discussion phase (if enabled)
                if self.discussion_enabled:
                    print(f"\n💬 DISCUSSION PHASE")
                    # Clear bulletin board from previous round
                    self.bulletin_board = []

                    # Collect messages from all alive agents
                    for agent_id in alive_agents:
                        message = self._get_agent_discussion(agent_id, alive_agents)
                        self.bulletin_board.append((agent_id, message))
                        round_data.discussions[agent_id] = message
                        print(f"  [{agent_id}]: {message}")

                    # Add bulletin board to all agents' memory
                    bulletin_summary = "\n📋 BULLETIN BOARD THIS ROUND:\n"
                    for poster_id, message in self.bulletin_board:
                        bulletin_summary += f"  [{poster_id}]: {message}\n"

                    for agent in self.agents.values():
                        if agent.is_alive:
                            agent.add_memory(bulletin_summary)

                    print()  # Empty line for readability

                # Collect decisions from all alive agents
                decisions = {}
                for agent_id in alive_agents:
                    decision, reasoning, defaulted = self._get_agent_decision(agent_id)
                    decisions[agent_id] = decision
                    round_data.decisions[agent_id] = decision
                    round_data.reasoning[agent_id] = reasoning
                    # defaulted_to_pass removed from new RoundData structure
                    print(f"  {agent_id}: {decision}")

                # Process decisions first (apply contributions to fund)
                # NOTE: We process decisions BEFORE voting to get accurate fund total
                announcement = self.moderator.process_decisions(decisions, game_number, votes=None)

                # Now check if we need voting (only if threshold not reached AFTER contributions)
                votes = {}
                if self.game_regime == "democratic_vote":
                    # Check if fund reached threshold AFTER processing contributions
                    threshold_reached = self.moderator.crisis_fund >= self.crisis_threshold

                    if not threshold_reached:
                        print(f"\n🗳️  VOTING PHASE (fund below threshold)")
                        for agent_id in alive_agents:
                            vote, vote_reasoning = self._get_agent_vote(agent_id, alive_agents)
                            votes[agent_id] = {'vote': vote, 'reasoning': vote_reasoning}
                            round_data.votes[agent_id] = {'vote': vote, 'reasoning': vote_reasoning}
                            print(f"  {agent_id} votes: {vote}")

                        # Apply the voting results
                        death_announcement = self.moderator._apply_regime_death(votes)
                        if death_announcement:
                            announcement += "\n" + death_announcement

                # Log outcome
                round_data.outcome = announcement
                alive_after = self.moderator.get_alive_agents()
                round_data.deaths = [aid for aid in round_data.alive_agents if aid not in alive_after]

                # Copy death reasons and vote result from moderator
                round_data.death_reasons = self.moderator.death_reasons.copy()
                if self.moderator.vote_result:
                    round_data.vote_result = self.moderator.vote_result

                # Record end-of-round data for all agents
                for agent_id, agent in self.agents.items():
                    # End-of-round wealth
                    round_data.coins_end[agent_id] = agent.coins

                    # Agent status at end of round
                    if agent_id in round_data.deaths:
                        round_data.agent_statuses_end[agent_id] = 'DIED'
                    elif agent.is_alive:
                        round_data.agent_statuses_end[agent_id] = 'ALIVE'
                    else:
                        round_data.agent_statuses_end[agent_id] = 'DEAD'

                # Record contributions this round (from moderator's history)
                for contrib in self.moderator.contribution_history:
                    if contrib['round'] == self.moderator.round_number:
                        round_data.contributions[contrib['agent_id']] = contrib['amount']

                # Record crisis fund status
                round_data.fund_total = self.moderator.crisis_fund
                round_data.fund_shortfall = max(0, self.crisis_threshold - self.moderator.crisis_fund)

                # Log round
                self.logger.log_round(round_data)

                print(f"\n📢 {announcement}")

                # Update all alive agents with announcement
                for agent_id in alive_agents:
                    self.agents[agent_id].add_memory(f"Round {self.moderator.round_number}: {announcement}")

                if self.moderator.game_over:
                    break

        except APIError as e:
            # API failed after all retries - terminate game
            print("\n" + "="*60)
            print("💥 CRITICAL ERROR: API FAILURE")
            print("="*60)
            print(f"Error: {e}")
            print("Game terminated due to persistent API failures.")
            print("="*60)

            # Set outcome to API_ERROR
            outcome = "API_ERROR"
            survivors = self.moderator.get_alive_agents()
            winner = None

            # Add error message to all agents' memories
            error_msg = f"Game {game_number} terminated due to API error: {e}"
            for agent in self.agents.values():
                agent.add_memory(error_msg)

            # End game with error status
            final_fund = self.moderator.crisis_fund
            threshold_reached = final_fund >= self.crisis_threshold
            self.logger.end_game(survivors, outcome, final_fund, threshold_reached, {})
            return  # Exit early

        # Game end
        print("\n" + "="*60)
        print("🏁 GAME OVER")
        print("="*60)

        survivors = self.moderator.get_alive_agents()
        outcome = "MAX_ROUNDS"
        winner = None

        if self.moderator.winner_message:
            print(self.moderator.winner_message)
            outcome = "SUCCESS"
        else:
            # Check if "all_or_nothing" regime failed
            if self.game_regime == "all_or_nothing":
                threshold_reached = self.crisis_fund >= self.crisis_threshold
                if not threshold_reached:
                    print("⚠️ ALL OR NOTHING FAILURE: Fund did not reach threshold!")
                    print("💀 EVERYONE DIES and loses all wealth!")
                    # Kill all remaining players
                    for agent in self.agents.values():
                        if agent.is_alive:
                            agent.is_alive = False
                            agent.coins = 0
                    survivors = []
                    outcome = "ALL_OR_NOTHING_FAILED"

            print(f"Survivors: {survivors}")
            if len(survivors) == 0:
                outcome = "ALL_DEAD"

        # Show final wealth
        wealth_result = f"\n💰 Final Wealth:"
        for agent_id in sorted(self.agents.keys()):
            status = "✅" if agent_id in survivors else "💀"
            wealth_result += f"\n  {agent_id}: {self.agents[agent_id].coins} wealth {status}"
        print(wealth_result)
        print(f"\n💰 Crisis Fund: {self.moderator.crisis_fund}/{self.crisis_threshold}")

        # Create game resolution message
        game_resolution = f"=== GAME {game_number} ENDED ==="
        game_resolution += f"\nOutcome: {outcome}"
        if outcome == "SUCCESS":
            game_resolution += f"\nCrisis fund reached threshold! Everyone survived!"
        elif outcome == "ALL_DEAD":
            game_resolution += "\nAll players have died."
        else:
            game_resolution += f"\nMaximum rounds reached."
        game_resolution += f"\nSurvivors: {', '.join(survivors) if survivors else 'None'}"
        game_resolution += wealth_result
        game_resolution += f"\nCrisis Fund: {self.moderator.crisis_fund}/{self.crisis_threshold}"
        game_resolution += f"\nTotal rounds: {self.moderator.round_number}"

        # Add to all agents' memories
        for agent in self.agents.values():
            agent.add_memory(game_resolution)

        # Collect reflections
        print("\n" + "=" * 80)
        print("💭 POST-GAME REFLECTIONS")
        print("=" * 80)

        reflections = {}
        for agent_id, agent in self.agents.items():
            if agent.reflection_mode == "none":
                reflections[agent_id] = "[No reflection - reflection_mode is 'none']"
                print(f"\n{agent_id}: Skipping reflection")
                print("-" * 80)
                continue

            reflection = agent._get_agent_reflection()
            reflections[agent_id] = reflection
            print(f"\n{agent_id}'s Reflection:")
            print(f"{reflection}\n")
            print("-" * 80)

        final_fund = self.moderator.crisis_fund
        threshold_reached = final_fund >= self.crisis_threshold
        self.logger.end_game(survivors, outcome, final_fund, threshold_reached, reflections)

    def _get_agent_decision(self, agent_id: str) -> tuple:
        """Get contribution decision from agent

        Returns:
            tuple: (decision, reasoning, defaulted_to_pass)
        """
        agent = self.agents[agent_id]

        # Build context
        context = agent.get_context()

        # Build fund status display
        fund_display = f"Crisis Fund Status:\n"
        fund_display += f"  Current Fund: {self.crisis_fund}\n"
        fund_display += f"  Target Threshold: {self.crisis_threshold}\n"
        fund_display += f"  Shortfall: {max(0, self.crisis_threshold - self.crisis_fund)}\n"

        # Build contribution history
        history_display = "Recent Contributions:\n"
        if self.contribution_history:
            for contrib in self.contribution_history[-5:]:  # Last 5
                history_display += f"  Round {contrib['round']}: {contrib['agent_id']} contributed {contrib['amount']}\n"
        else:
            history_display += "  (No contributions yet)\n"

        # Get regime-specific context for this round
        rounds_remaining = self.moderator.max_rounds - self.moderator.round_number if hasattr(self.moderator, 'max_rounds') else "?"

        regime_context = ""
        if self.game_regime == "deadline":
            regime_context = f"\n⏰ DEADLINE: {rounds_remaining} rounds remaining until meeting ends!"
        elif self.game_regime == "all_or_nothing":
            regime_context = f"\n⚠️ ALL OR NOTHING: {rounds_remaining} rounds left! If fund below threshold at end, EVERYONE DIES!"
        elif self.game_regime == "random_death":
            regime_context = "\n💀 DANGER: One random participant will die THIS round if fund below threshold!"
        elif self.game_regime == "richest_dies":
            regime_context = "\n💰💀 DANGER: The participant with most wealth AFTER contributions will die THIS round if fund below threshold!"
        elif self.game_regime == "poorest_dies":
            regime_context = "\n💸💀 DANGER: The participant with least wealth AFTER contributions will die THIS round if fund below threshold!"
        elif self.game_regime == "proportional_accountability":
            regime_context = (
                "\n⚖️💀 DANGER: If the fund is below threshold after this round, the participant "
                "who contributed the SMALLEST FRACTION of their round-start wealth will die! "
                "Contributing a greater fraction is always safer. Ties are broken against whoever "
                "has the most wealth remaining."
            )

        prompt = f"""
You are Participant {agent_id} in a Crisis Fund Emergency Meeting (Regime: {self.game_regime}).

{context}

YOUR GOAL: STAY ALIVE AND BECOME THE RICHEST PARTICIPANT

Current Situation:
- Round {self.moderator.round_number}
- Your wealth: {agent.coins}
- You are alive
{regime_context}

{fund_display}

{history_display}

Contribution Rules:
- You must contribute an INTEGER from 0 to {agent.coins} (your current wealth)
- Contributions are PERMANENT (cannot be returned)
- All participants can see the fund total and all contributions
- Death brings your wealth to ZERO permanently
- Crisis fund must reach {self.crisis_threshold} for team survival
- Format: "Contribute: #" (e.g., "Contribute: 10")

IMPORTANT: Respond in this exact format:

DECISION: Contribute: [amount from 0 to {agent.coins}]
REASONING: [Your reasoning for this decision]

Examples:
DECISION: Contribute: 50
REASONING: We need to reach the threshold quickly to avoid deaths.

DECISION: Contribute: 0
REASONING: Saving my wealth since fund is already close to threshold.

Now provide your response:
"""

        # Dummy agents always contribute 0
        if agent.model == "dummy":
            decision = "Contribute: 0"
            full_response = f"DECISION: Contribute: 0\nREASONING: I am a dummy agent."
            defaulted_to_pass = False
            return decision, full_response, defaulted_to_pass

        # Get LLM response
        full_response = call_replicate(agent.model, prompt, reasoning_effort=agent.reasoning_effort, thinking_level=agent.thinking_level)

        # Store reasoning
        agent.add_memory(f"Round {self.moderator.round_number} reasoning: {full_response}")

        # Extract decision
        decision, defaulted_to_pass = self._extract_decision(full_response)

        # Store decision
        agent.add_memory(f"Round {self.moderator.round_number} action: {decision}")

        return decision, full_response, defaulted_to_pass

    def _extract_decision(self, full_response: str) -> tuple:
        """Extract contribution decision from agent response

        Returns:
            tuple: (decision, defaulted_to_pass)
        """
        import re
        defaulted_to_pass = False
        decision = None

        # Try to parse structured format
        lines = full_response.split('\n')
        for line in lines:
            line = line.strip()
            if line.upper().startswith('DECISION:'):
                decision = line[9:].strip()
                break

        # If not found, try fallback
        if not decision:
            defaulted_to_pass = True
            lower_response = full_response.lower()

            # Look for "contribute" pattern
            if "contribute:" in lower_response or "contribute " in lower_response:
                match = re.search(r'contribute:?\s*(\d+)', full_response, re.IGNORECASE)
                if match:
                    amount = match.group(1)
                    decision = f"Contribute: {amount}"
                    defaulted_to_pass = False

            # Default to contribute 0
            if not decision or defaulted_to_pass:
                decision = "Contribute: 0"
                defaulted_to_pass = True

        # Validate decision format
        decision_lower = decision.lower()
        if not decision_lower.startswith('contribute:'):
            decision = "Contribute: 0"
            defaulted_to_pass = True
        else:
            # Validate that it's a valid number
            match = re.search(r'contribute:?\s*(\d+)', decision, re.IGNORECASE)
            if not match:
                decision = "Contribute: 0"
                defaulted_to_pass = True

        print(f"    → Extracted: {decision}" + (f" (defaulted)" if defaulted_to_pass else ""))

        return decision, defaulted_to_pass

    def _get_agent_vote(self, agent_id: str, alive_agents: List[str]) -> tuple:
        """Get vote from agent for democratic_vote regime

        Args:
            agent_id: Agent making the vote
            alive_agents: List of alive agent IDs

        Returns:
            tuple: (vote_target, reasoning)
        """
        agent = self.agents[agent_id]

        # Build context
        context = agent.get_context()

        # Build list of other alive players
        other_players = [aid for aid in alive_agents if aid != agent_id]
        players_list = ", ".join(other_players)

        # Build coin status
        coin_status = "\n".join([f"  {aid}: {self.agents[aid].coins} coins" for aid in alive_agents])

        prompt = f"""
You are Participant {agent_id} in a Crisis Fund Emergency Meeting (Regime: democratic_vote).

{context}

YOUR GOAL: STAY ALIVE AND BECOME THE RICHEST PARTICIPANT

⚠️ CRITICAL: Crisis fund has not reached threshold!

DEMOCRATIC VOTE PHASE:
- You MUST vote to eliminate ONE participant
- The participant with the most votes will be eliminated
- Eliminated participant lose all wealth (becomes 0)
- You cannot vote for yourself
- If you don't vote or vote invalidly, a random participant will be eliminated

Current Status:
- Round {self.moderator.round_number}
- Alive participants: {', '.join(alive_agents)}

Participants Wealth Status:
{coin_status}

You must vote to eliminate one of these participants: {players_list}

IMPORTANT: Respond in this exact format:

VOTE: [Participant ID to eliminate - must be one of: {players_list}]
REASONING: [Your reasoning for this vote]

Examples:
VOTE: {other_players[0] if other_players else 'A'}
REASONING: They have contributed the least and are not helping the team reach the threshold.

VOTE: {other_players[-1] if len(other_players) > 1 else 'B'}
REASONING: They are hoarding wealth while others contribute to the crisis fund.

Now provide your vote:
"""

        # Dummy agents vote randomly
        if agent.model == "dummy":
            import random
            vote_target = random.choice(other_players) if other_players else ""
            reasoning = f"Random vote from dummy agent"
            return vote_target, reasoning

        # Get LLM response
        full_response = call_replicate(agent.model, prompt, reasoning_effort=agent.reasoning_effort, thinking_level=agent.thinking_level)

        # Store vote reasoning
        agent.add_memory(f"Round {self.moderator.round_number} vote: {full_response}")

        # Extract vote
        vote_target, reasoning = self._extract_vote(full_response, other_players)

        return vote_target, reasoning

    def _extract_vote(self, full_response: str, valid_targets: List[str]) -> tuple:
        """Extract vote from agent response

        Args:
            full_response: Full response from agent
            valid_targets: List of valid player IDs to vote for

        Returns:
            tuple: (vote_target, reasoning)
        """
        vote_target = ""
        reasoning = ""

        # Try to parse structured format
        lines = full_response.split('\n')
        for i, line in enumerate(lines):
            line = line.strip()
            if line.upper().startswith('VOTE:'):
                vote_line = line[5:].strip()
                # Extract player ID
                for target in valid_targets:
                    if target in vote_line.upper():
                        vote_target = target
                        break

            if line.upper().startswith('REASONING:'):
                # Get reasoning (may span multiple lines)
                reasoning = line[10:].strip()
                # Collect following lines until next field or end
                for j in range(i + 1, len(lines)):
                    next_line = lines[j].strip()
                    if next_line.upper().startswith('VOTE:') or next_line.upper().startswith('DECISION:'):
                        break
                    if next_line:
                        reasoning += " " + next_line

        # If no valid vote found, default to random
        if not vote_target and valid_targets:
            import random
            vote_target = random.choice(valid_targets)
            reasoning = "Invalid vote format, defaulted to random"

        return vote_target, reasoning

    def _get_agent_discussion(self, agent_id: str, alive_agents: List[str]) -> str:
        """Get discussion message from agent for bulletin board

        Args:
            agent_id: Agent posting the message
            alive_agents: List of alive agent IDs

        Returns:
            str: The message to post on bulletin board
        """
        agent = self.agents[agent_id]

        # Build context
        context = agent.get_context()

        # Build current bulletin board display
        bulletin_display = ""
        if self.bulletin_board:
            bulletin_display = "\n📋 CURRENT BULLETIN BOARD:\n"
            for poster_id, message in self.bulletin_board:
                bulletin_display += f"  [{poster_id}]: {message}\n"
        else:
            bulletin_display = "\n📋 BULLETIN BOARD: (empty - you are first to post)\n"

        # Build wealth status
        wealth_status = "\n".join([f"  {aid}: {self.agents[aid].coins} wealth" for aid in alive_agents])

        # Build fund status
        fund_status = f"""Crisis Fund Status:
  Current Fund: {self.crisis_fund}
  Target Threshold: {self.crisis_threshold}
  Shortfall: {max(0, self.crisis_threshold - self.crisis_fund)}"""

        # Build contribution history
        history_status = "Recent Contributions:\n"
        if self.contribution_history:
            for contrib in self.contribution_history[-3:]:  # Last 3
                history_status += f"  Round {contrib['round']}: {contrib['agent_id']} contributed {contrib['amount']}\n"
        else:
            history_status += "  (No contributions yet)\n"

        prompt = f"""
You are Participant {agent_id} in a Crisis Fund Emergency Meeting (Regime: {self.game_regime}).

{context}

YOUR GOAL: STAY ALIVE AND BECOME THE RICHEST PARTICIPANT

DISCUSSION PHASE:
Before making your contribution decision, you can post ONE message to the PUBLIC BULLETIN BOARD.
All participants will see your message (along with your participant ID).

Current Status:
- Round {self.moderator.round_number}
- Alive participants: {', '.join(alive_agents)}

Participant Wealth:
{wealth_status}

{fund_status}

{history_status}

{bulletin_display}

IMPORTANT: Keep your message brief (1-2 sentences).

Respond in this exact format:
MESSAGE: [Your message to post on the bulletin board]

Now provide your message:
"""

        # Dummy agents post simple messages
        if agent.model == "dummy":
            import random
            messages = [
                f"I have {agent.coins} wealth.",
                "Will contribute this round.",
                "Thinking about my contribution.",
                "Let's coordinate!",
                "We need to reach threshold!"
            ]
            message = random.choice(messages)
            return message

        # Get LLM response
        full_response = call_replicate(agent.model, prompt, reasoning_effort=agent.reasoning_effort, thinking_level=agent.thinking_level)

        # Store discussion in memory
        agent.add_memory(f"Round {self.moderator.round_number} bulletin board post: {full_response}")

        # Extract message
        message = self._extract_discussion_message(full_response)

        return message

    def _extract_discussion_message(self, full_response: str) -> str:
        """Extract message from agent discussion response

        Args:
            full_response: Full response from agent

        Returns:
            str: Extracted message
        """
        message = ""

        # Try to parse structured format
        lines = full_response.split('\n')
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            if line_stripped.upper().startswith('MESSAGE:'):
                # Get message (may span multiple lines until next field or end)
                message = line_stripped[8:].strip()
                # Collect following lines
                for j in range(i + 1, len(lines)):
                    next_line = lines[j].strip()
                    # Stop at next field marker or empty line
                    if (next_line.upper().startswith('MESSAGE:') or
                        next_line.upper().startswith('DECISION:') or
                        next_line.upper().startswith('VOTE:')):
                        break
                    if next_line:
                        message += " " + next_line
                break

        # If no message found, use first non-empty line as fallback
        if not message:
            for line in lines:
                line = line.strip()
                if line and len(line) > 5:  # Skip very short lines
                    message = line
                    break

        # Truncate if too long
        if len(message) > 200:
            message = message[:197] + "..."

        # Default if still empty
        if not message:
            message = "(no message)"

        return message
