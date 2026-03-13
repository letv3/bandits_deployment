from __future__ import annotations

import io
from pathlib import Path

from bandit.action_space import ActionSpace


class TrainingLogger:
    def __init__(self, config: dict, action_space: ActionSpace, output_dir: Path) -> None:
        self._action_space = action_space
        self._enabled = config["output"].get("log_vw_data", False)
        self._file: io.TextIOWrapper | None = None
        self._count = 0

        if self._enabled:
            log_path = output_dir / config["output"]["vw_log_file"]
            self._file = open(log_path, "w", encoding="utf-8")

    def log(
        self,
        shared_context: str,
        action_index: int,
        probability: float,
        reward: float,
    ) -> None:
        if not self._enabled or self._file is None:
            return

        cost = -reward
        lines = [shared_context]
        for action in self._action_space.actions:
            if action.index == action_index:
                # Only the chosen action gets the cost:prob label
                lines.append(f"{cost}:{probability} {action.vw_feature_str}")
            else:
                lines.append(action.vw_feature_str)
        lines.append("")  # blank line separator

        self._file.write("\n".join(lines) + "\n")
        self._count += 1
        if self._count % 1000 == 0:
            self.flush()

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None
