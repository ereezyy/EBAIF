"""
Reputation System Implementation

Trust and reputation management for consensus validators. Validators earn or
lose reputation based on the quality of their validation outcomes.
"""

from typing import Dict


class ReputationSystem:
    """Tracks and updates validator reputation scores in [0, 1]."""

    def __init__(self):
        self._scores: Dict[str, float] = {}

    def get_reputation(self, validator_id: str) -> float:
        """Return a validator's reputation (0.5 when unknown)."""
        return self._scores.get(validator_id, 0.5)

    def update_reputation(self, validator_id: str, delta: float) -> float:
        """Adjust a validator's reputation and return the clamped score."""
        score = max(0.0, min(1.0, self._scores.get(validator_id, 0.5) + delta))
        self._scores[validator_id] = score
        return score
