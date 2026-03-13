from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    index: int          # 0-based
    action_id: str
    category: str
    display_name: str
    vw_feature_str: str


class ActionSpace:
    def __init__(self, config: dict) -> None:
        actions_cfg = config["actions"]
        num_actions = config["bandit"]["num_actions"]
        if len(actions_cfg) != num_actions:
            raise ValueError(
                f"actions list has {len(actions_cfg)} entries but bandit.num_actions={num_actions}"
            )
        self._actions: list[Action] = [
            Action(
                index=i,
                action_id=a["id"],
                category=a["category"],
                display_name=a["id"].replace("_", " ").title(),
                vw_feature_str=f"|action category={a['category']}",
            )
            for i, a in enumerate(actions_cfg)
        ]
        self._by_id: dict[str, Action] = {a.action_id: a for a in self._actions}

    @property
    def actions(self) -> list[Action]:
        return self._actions

    @property
    def num_actions(self) -> int:
        return len(self._actions)

    def get_by_id(self, action_id: str) -> Action:
        return self._by_id[action_id]

    def get_by_index(self, index: int) -> Action:
        return self._actions[index]
