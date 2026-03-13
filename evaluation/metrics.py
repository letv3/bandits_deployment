from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from bandit.action_space import ActionSpace
from simulator.reward_model import RewardModel


class MetricsTracker:
    def __init__(
        self,
        reward_model: RewardModel,
        action_space: ActionSpace,
        config: dict,
    ) -> None:
        self._reward_model = reward_model
        self._action_space = action_space

        self._total_steps = 0
        self._total_reward = 0
        self._cumulative_regret = 0.0
        self._oracle_total_reward = 0.0

        # Rolling 100-step CTR window
        self._ctr_window: deque[int] = deque(maxlen=100)

        # Per-action stats
        self._action_counts: dict[str, int] = defaultdict(int)
        self._action_rewards: dict[str, int] = defaultdict(int)

        # Step-level log for CSV export
        self._step_log: list[dict] = []

    def update(
        self,
        step: int,
        user_segment: str,
        chosen_action_id: str,
        reward: int,
    ) -> None:
        best_action = self._reward_model.best_action(user_segment)
        best_mu = self._reward_model.expected_reward(user_segment, best_action)
        chosen_mu = self._reward_model.expected_reward(user_segment, chosen_action_id)
        delta = best_mu - chosen_mu

        self._total_steps += 1
        self._total_reward += reward
        self._cumulative_regret += delta
        self._oracle_total_reward += best_mu
        self._ctr_window.append(reward)
        self._action_counts[chosen_action_id] += 1
        self._action_rewards[chosen_action_id] += reward

        rolling_ctr = sum(self._ctr_window) / len(self._ctr_window)
        self._step_log.append(
            {
                "step": step,
                "segment": user_segment,
                "chosen_action": chosen_action_id,
                "reward": reward,
                "cumulative_reward": self._total_reward,
                "cumulative_regret": round(self._cumulative_regret, 6),
                "rolling_ctr_100": round(rolling_ctr, 6),
            }
        )

    def summary(self) -> dict:
        overall_ctr = self._total_reward / self._total_steps if self._total_steps else 0.0
        per_action = {
            aid: {
                "count": self._action_counts[aid],
                "total_reward": self._action_rewards[aid],
                "ctr": (
                    self._action_rewards[aid] / self._action_counts[aid]
                    if self._action_counts[aid]
                    else 0.0
                ),
            }
            for aid in [a.action_id for a in self._action_space.actions]
        }
        return {
            "total_steps": self._total_steps,
            "total_reward": self._total_reward,
            "overall_ctr": round(overall_ctr, 6),
            "cumulative_regret": round(self._cumulative_regret, 6),
            "average_regret_per_step": round(
                self._cumulative_regret / self._total_steps if self._total_steps else 0.0, 6
            ),
            "per_action_stats": per_action,
            "oracle_total_reward": round(self._oracle_total_reward, 6),
        }

    def to_csv(self, path: Path) -> None:
        df = pd.DataFrame(self._step_log)
        df.to_csv(path, index=False)
