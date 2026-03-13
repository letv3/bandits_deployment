from __future__ import annotations

import uuid
from datetime import datetime, timezone

from simulator.user_generator import User
from simulator.session_simulator import SessionState


class EventGenerator:
    def emit_session_start(self, user: User, session_state: SessionState) -> dict:
        return {
            "event_id": str(uuid.uuid4()),
            "event_type": "session_start",
            "timestamp": self._now(),
            "session_id": session_state.session_id,
            "user_id": user.user_id,
            "segment": user.segment,
            "device": user.device,
            "location": user.location,
        }

    def emit_recommendation_shown(
        self,
        user: User,
        session_state: SessionState,
        action_id: str,
        action_prob: float,
    ) -> dict:
        return {
            "event_id": str(uuid.uuid4()),
            "event_type": "recommendation_shown",
            "timestamp": self._now(),
            "session_id": session_state.session_id,
            "user_id": user.user_id,
            "action_id": action_id,
            "action_prob": action_prob,
            "current_page": session_state.current_page,
        }

    def emit_reward(
        self,
        user: User,
        session_state: SessionState,
        action_id: str,
        reward: int,
    ) -> dict:
        return {
            "event_id": str(uuid.uuid4()),
            "event_type": "reward",
            "timestamp": self._now(),
            "session_id": session_state.session_id,
            "user_id": user.user_id,
            "action_id": action_id,
            "reward": reward,
        }

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()
