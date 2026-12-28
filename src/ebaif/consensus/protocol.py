"""
Consensus Protocol Implementation

Communication protocol for distributed behavior validation. Provides
versioned message framing so validators can exchange proposals and votes.
"""

from typing import Any, Dict


class ConsensusProtocol:
    """Encodes and decodes consensus messages between validators."""

    def __init__(self, version: str = "1.0"):
        self.version = version

    def encode_message(self, message_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Frame a typed consensus message."""
        return {"version": self.version, "type": message_type, "payload": payload}

    def decode_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Extract the payload from a framed consensus message."""
        return message.get("payload", {})
