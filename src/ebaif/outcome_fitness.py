"""Phase 2 bridge: outcome-based fitness evaluator for EBAIF.

Imports the integration layer's torch-free GameplayFitnessEvaluator so EBAIF
can score genomes against measurable environmental outcomes (survival,
interception, damage-avoided, resource efficiency, cooperation, adaptation,
diversity) instead of behavioral-parameter balance + random noise.
"""

import os
import sys

_WORKSPACE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, _WORKSPACE_ROOT)

from integration.fitness import AgentRole, EncounterOutcome, GameplayFitnessEvaluator  # noqa: E402,F401

__all__ = ["AgentRole", "EncounterOutcome", "GameplayFitnessEvaluator"]
