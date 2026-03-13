from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from simulator.user_generator import User


@dataclass
class SessionState:
    session_id: str
    user: User
    current_page: str
    pages_viewed: int = 0
    products_viewed: int = 0
    cart_size: int = 0
    purchased: bool = False
    events: list[dict] = field(default_factory=list)


class SessionSimulator:
    def __init__(self, config: dict, rng: np.random.Generator) -> None:
        self._rng = rng
        self._session_cfg = config["session"]
        self._length_cfg = config["simulation"]["session_length"]
        self._decision_states: set[str] = set(self._session_cfg["decision_states"])

        # Precompute transition matrices
        self._transitions: dict[str, tuple[list[str], list[float]]] = {}
        for state, nexts in self._session_cfg["transitions"].items():
            successors = list(nexts.keys())
            probs = np.array(list(nexts.values()), dtype=float)
            probs /= probs.sum()
            self._transitions[state] = (successors, probs.tolist())

    def simulate(self, user: User, session_idx: int) -> SessionState:
        session_id = f"{user.user_id}_s{session_idx:04d}"
        state = SessionState(
            session_id=session_id,
            user=user,
            current_page="home",
        )
        max_steps = self._sample_session_length()

        for _ in range(max_steps):
            state.events.append({"page": state.current_page, "session_id": session_id})
            if state.current_page == "exit":
                break
            if state.current_page == "purchase":
                state.purchased = True
                state.events.append({"page": "exit", "session_id": session_id})
                break
            if state.current_page == "product":
                state.products_viewed += 1
            if state.current_page == "cart":
                state.cart_size += 1
            state.pages_viewed += 1
            next_page = self._next_state(state.current_page)
            state.current_page = next_page

        return state

    def _sample_session_length(self) -> int:
        dist = self._length_cfg["distribution"]
        lo = self._length_cfg["min"]
        hi = self._length_cfg["max"]
        if dist == "poisson":
            length = int(self._rng.poisson(self._length_cfg["mean"]))
        else:  # uniform
            length = int(self._rng.integers(lo, hi + 1))
        return max(lo, min(hi, length))

    def _next_state(self, current: str) -> str:
        successors, probs = self._transitions[current]
        return str(self._rng.choice(successors, p=probs))

    def is_decision_point(self, state: str) -> bool:
        return state in self._decision_states
