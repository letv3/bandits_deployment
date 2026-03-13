from __future__ import annotations

import numpy as np
import vowpalwabbit

from bandit.action_space import ActionSpace


class VWClient:
    def __init__(self, config: dict, action_space: ActionSpace) -> None:
        self._action_space = action_space
        vw_args = self._build_vw_args(config)
        self._vw = vowpalwabbit.Workspace(vw_args)

    def _build_vw_args(self, config: dict) -> str:
        bandit_cfg = config["bandit"]
        lr = bandit_cfg["learning_rate"]
        pt = bandit_cfg["power_t"]
        loss = bandit_cfg["loss_function"]
        exploration = bandit_cfg["exploration"]
        strategy = exploration["strategy"]

        # All strategies use cb_explore_adf (action-dependent features with multiline format)
        base = f"--cb_explore_adf --cb_type ips --learning_rate {lr} --power_t {pt} --loss_function {loss} --quiet"

        if strategy == "epsilon_greedy":
            eps = exploration["epsilon"]
            return f"{base} --epsilon {eps}"
        elif strategy == "softmax":
            lam = exploration["lambda"]
            return f"{base} --softmax --lambda {lam}"
        elif strategy == "cover":
            cover = exploration["cover_size"]
            return f"{base} --cover {cover}"
        else:
            raise ValueError(f"Unknown exploration strategy: {strategy}")

    def predict(self, shared_context: str) -> tuple[int, float]:
        """Returns (0-based action index, probability)."""
        ex_list = self._build_predict_lines(shared_context)
        multi_ex = self._vw.parse(ex_list)
        pmf: list[float] = self._vw.predict(multi_ex)
        self._vw.finish_example(multi_ex)

        # pmf is a probability distribution over actions (indexed 0-based by position)
        chosen_index = int(np.argmax(pmf))
        prob = float(pmf[chosen_index])
        return chosen_index, prob

    def learn(
        self,
        shared_context: str,
        action_index: int,
        probability: float,
        reward: float,
    ) -> None:
        """Submit a labeled CB-ADF example for online learning."""
        cost = -reward
        ex_list = self._build_learn_lines(shared_context, action_index, probability, cost)
        multi_ex = self._vw.parse(ex_list)
        self._vw.learn(multi_ex)
        self._vw.finish_example(multi_ex)

    def _build_predict_lines(self, shared_context: str) -> list[str]:
        lines = [shared_context]
        for action in self._action_space.actions:
            lines.append(action.vw_feature_str)
        return lines

    def _build_learn_lines(
        self,
        shared_context: str,
        action_index: int,
        probability: float,
        cost: float,
    ) -> list[str]:
        """Only the chosen action line gets the cost:prob label."""
        lines = [shared_context]
        for action in self._action_space.actions:
            if action.index == action_index:
                lines.append(f"{cost}:{probability} {action.vw_feature_str}")
            else:
                lines.append(action.vw_feature_str)
        return lines

    def close(self) -> None:
        self._vw.finish()
