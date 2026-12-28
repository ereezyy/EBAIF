"""Phase 2: agent-level fitness comes from recorded outcomes, not simulated noise."""

import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "src"))

from src.ebaif.agents.agent import EmergentAgent, AgentConfig


def test_agent_fitness_is_neutral_without_outcomes():
    agent = EmergentAgent(AgentConfig(game_role="police"))
    score = asyncio.run(agent._evaluate_genome_fitness(agent.genome))
    assert score == 0.0


def test_agent_fitness_from_recorded_outcomes():
    agent = EmergentAgent(AgentConfig(game_role="police"))
    agent.record_encounter_outcome(
        {
            "interception_success": 1.0,
            "damage_avoided": 1.0,
            "objective_completion": 1.0,
            "cooperative_effectiveness": 1.0,
            "adaptation": 1.0,
        }
    )
    score = asyncio.run(agent._evaluate_genome_fitness(agent.genome))
    assert 0.0 < score <= 1.0


def test_agent_role_changes_fitness():
    police = EmergentAgent(AgentConfig(game_role="police"))
    civilian = EmergentAgent(AgentConfig(game_role="civilian"))
    outcome = {"survival": 1.0, "damage_avoided": 1.0}
    police.record_encounter_outcome(outcome)
    civilian.record_encounter_outcome(outcome)
    # Same outcome: civilian weights survival/damage (1.0) -> higher than police
    # (which weights interception, here 0).
    s_police = asyncio.run(police._evaluate_genome_fitness(police.genome))
    s_civilian = asyncio.run(civilian._evaluate_genome_fitness(civilian.genome))
    assert s_civilian > s_police
