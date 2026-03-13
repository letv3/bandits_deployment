from __future__ import annotations

import numpy as np


class RewardModel:
    def __init__(self, config: dict, rng: np.random.Generator) -> None:
        self._rng = rng
        rm_cfg = config["reward_model"]
        self._affinity: dict[str, dict[str, float]] = rm_cfg["affinity_matrix"]
        self._noise_std: float = float(rm_cfg["noise_std"])
        # Precompute oracle best actions per segment
        self._best_actions: dict[str, str] = {
            segment: max(actions, key=lambda a: actions[a])
            for segment, actions in self._affinity.items()
        }

    def expected_reward(self, segment: str, action_id: str) -> float:
        """Raw affinity value — no noise. Used by oracle."""
        return self._affinity[segment][action_id]

    def sample_reward(self, segment: str, action_id: str) -> int:
        """Bernoulli draw with small Gaussian noise on the probability."""
        p = self._affinity[segment][action_id]
        p_noisy = float(np.clip(p + self._rng.normal(0.0, self._noise_std), 0.0, 1.0))
        return int(self._rng.random() < p_noisy)

    def best_action(self, segment: str) -> str:
        """Cached oracle action for the segment."""
        return self._best_actions[segment]

    def all_expected_rewards(self, segment: str) -> dict[str, float]:
        return dict(self._affinity[segment])
