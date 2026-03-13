from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class User:
    user_id: str
    segment: str
    device: str
    location: str
    purchase_propensity: float
    vw_feature_str: str


class UserGenerator:
    def __init__(self, config: dict, rng: np.random.Generator) -> None:
        self._rng = rng
        self._segments_cfg = config["user_segments"]
        segment_names = list(self._segments_cfg.keys())
        weights = np.array([self._segments_cfg[s]["weight"] for s in segment_names], dtype=float)
        weights /= weights.sum()  # normalize
        self._segment_names = segment_names
        self._segment_weights = weights

    def generate_population(self, n: int) -> list[User]:
        users: list[User] = []
        for i in range(n):
            segment = self._rng.choice(self._segment_names, p=self._segment_weights)
            seg_cfg = self._segments_cfg[segment]
            device = self._sample_from_probs(seg_cfg["device_probs"])
            location = self._sample_from_probs(seg_cfg["location_probs"])
            users.append(
                User(
                    user_id=f"u_{i:06d}",
                    segment=segment,
                    device=device,
                    location=location,
                    purchase_propensity=seg_cfg["purchase_propensity"],
                    vw_feature_str=self._render_vw_features(segment, device, location),
                )
            )
        return users

    def _sample_from_probs(self, probs_dict: dict[str, float]) -> str:
        keys = list(probs_dict.keys())
        probs = np.array(list(probs_dict.values()), dtype=float)
        probs /= probs.sum()
        return str(self._rng.choice(keys, p=probs))

    def _render_vw_features(self, segment: str, device: str, location: str) -> str:
        return f"|user segment={segment} device={device} location={location}"
