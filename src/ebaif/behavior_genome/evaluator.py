"""
Performance Evaluator - outcome-based fitness (Phase 2).

Replaces the simulated evaluator that scored a genome from ``accuracy`` plus
behavioral-parameter balance bonuses. Fitness is now computed from measurable
environmental outcomes via the integration layer's GameplayFitnessEvaluator.
"""

from typing import Any, Dict

from .genome import BehaviorGenome
from ..outcome_fitness import AgentRole, EncounterOutcome, GameplayFitnessEvaluator


class PerformanceEvaluator:
    """Evaluates a behavior genome against measurable encounter outcomes."""

    def __init__(self):
        self.evaluation_history = []

    def evaluate_genome(self, genome: BehaviorGenome, outcome: Any) -> float:
        """Score ``genome`` from real environmental outcomes.

        ``outcome`` is an EncounterOutcome, or a dict of its fields plus an
        optional ``role`` (default "civilian") and ``measured_reward``.
        """
        role = AgentRole.CIVILIAN
        measured_reward = None
        if isinstance(outcome, dict):
            data = dict(outcome)  # copy so we don't mutate the caller's dict
            role = AgentRole(data.pop("role", "civilian"))
            measured_reward = data.pop("measured_reward", None)
            outcome = EncounterOutcome(**data)
        elif not isinstance(outcome, EncounterOutcome):
            raise TypeError(f"Unsupported outcome type: {type(outcome)!r}")

        score = GameplayFitnessEvaluator().evaluate(
            role, outcome, measured_reward=measured_reward
        )
        genome.update_fitness(score)
        self.evaluation_history.append(score)
        return score

    def compare_genomes(self, genome1: BehaviorGenome, genome2: BehaviorGenome) -> int:
        """Return 1 if genome1 is fitter, -1 if genome2, 0 if equal."""
        if genome1.fitness_score > genome2.fitness_score:
            return 1
        if genome1.fitness_score < genome2.fitness_score:
            return -1
        return 0
