"""Phase 2: outcome-based fitness replaces the simulated parameter-balance score."""

import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "src"))

from src.ebaif.behavior_genome.genome import BehaviorGenome
from src.ebaif.behavior_genome.evaluator import PerformanceEvaluator
from src.ebaif.outcome_fitness import AgentRole, EncounterOutcome


def test_outcome_based_fitness_is_bounded():
    genome = BehaviorGenome()
    ev = PerformanceEvaluator()
    score = ev.evaluate_genome(
        genome,
        {
            "role": "police",
            "interception_success": 1.0,
            "damage_avoided": 1.0,
            "objective_completion": 1.0,
            "cooperative_effectiveness": 1.0,
            "adaptation": 1.0,
            "measured_reward": 0.8,
        },
    )
    assert 0.0 <= score <= 1.0
    assert genome.fitness_score == score
    assert len(ev.evaluation_history) == 1


def test_outcome_based_fitness_accepts_encounter_outcome_object():
    genome = BehaviorGenome()
    ev = PerformanceEvaluator()
    outcome = EncounterOutcome(interception_success=1.0, survival=1.0)
    score = ev.evaluate_genome(genome, outcome)
    assert 0.0 <= score <= 1.0


def test_role_changes_fitness_objective():
    # A merchant values resource efficiency + cooperation; a police officer
    # values interception + damage-avoided. Same outcomes, different scores.
    ev = PerformanceEvaluator()
    merchant_outcome = {
        "role": "merchant",
        "resource_efficiency": 1.0,
        "cooperative_effectiveness": 1.0,
        "objective_completion": 1.0,
        "adaptation": 1.0,
    }
    police_outcome = {
        "role": "police",
        "resource_efficiency": 1.0,
        "cooperative_effectiveness": 1.0,
        "objective_completion": 1.0,
        "adaptation": 1.0,
    }
    s_merchant = ev.evaluate_genome(BehaviorGenome(), merchant_outcome)
    s_police = ev.evaluate_genome(BehaviorGenome(), police_outcome)
    # Merchant's weighted dims (resource/cooperation) are all 1.0 -> higher
    # than police's (which also weights interception/damage-avoided, here 0).
    assert s_merchant > s_police


def test_unknown_role_is_rejected():
    ev = PerformanceEvaluator()
    try:
        ev.evaluate_genome(BehaviorGenome(), {"role": "wizard"})
        assert False, "expected ValueError"
    except ValueError:
        pass
