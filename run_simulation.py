from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from bandit.action_space import ActionSpace
from bandit.vw_client import VWClient
from evaluation.metrics import MetricsTracker
from pipeline.context_builder import ContextBuilder
from pipeline.training_logger import TrainingLogger
from simulator.reward_model import RewardModel
from simulator.session_simulator import SessionSimulator
from simulator.user_generator import UserGenerator


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_config(config: dict) -> None:
    # Segment weights must sum to ~1.0
    weights = [v["weight"] for v in config["user_segments"].values()]
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"user_segments weights sum to {sum(weights)}, expected 1.0")

    # Number of actions must match bandit.num_actions
    if len(config["actions"]) != config["bandit"]["num_actions"]:
        raise ValueError(
            f"actions has {len(config['actions'])} entries but bandit.num_actions="
            f"{config['bandit']['num_actions']}"
        )

    # Affinity matrix keys must match segments and action ids
    segment_names = set(config["user_segments"].keys())
    action_ids = {a["id"] for a in config["actions"]}
    affinity = config["reward_model"]["affinity_matrix"]

    if set(affinity.keys()) != segment_names:
        raise ValueError(
            f"Affinity matrix segments {set(affinity.keys())} != user_segments {segment_names}"
        )
    for seg, actions in affinity.items():
        if set(actions.keys()) != action_ids:
            raise ValueError(
                f"Affinity matrix actions for '{seg}' {set(actions.keys())} != {action_ids}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contextual Bandit E-Commerce Simulation")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/scenario.yaml"),
        help="Path to scenario YAML config",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override total number of episodes (num_users × sessions_per_user)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument(
        "--output", type=Path, default=None, help="Override results JSON file path"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    validate_config(config)

    # Apply CLI overrides
    if args.seed is not None:
        config["simulation"]["seed"] = args.seed

    output_dir = Path(".")
    if args.output is not None:
        output_dir = args.output.parent
        config["output"]["results_file"] = args.output.name
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = config["simulation"]["seed"]
    rng = np.random.default_rng(seed)

    num_users = config["simulation"]["num_users"]
    sessions_per_user = config["simulation"]["sessions_per_user"]

    # Handle --episodes override: recalculate num_users
    if args.episodes is not None:
        num_users = max(1, args.episodes // sessions_per_user)
        config["simulation"]["num_users"] = num_users

    # Build components
    action_space = ActionSpace(config)
    reward_model = RewardModel(config, rng)
    user_gen = UserGenerator(config, rng)
    session_sim = SessionSimulator(config, rng)
    ctx_builder = ContextBuilder()
    vw_client = VWClient(config, action_space)
    metrics = MetricsTracker(reward_model, action_space, config)
    logger = TrainingLogger(config, action_space, output_dir)

    # Generate user population
    users = user_gen.generate_population(num_users)

    total_episodes = num_users * sessions_per_user
    step = 0
    all_events: list[dict] = []

    print(
        f"Starting simulation: {num_users} users × {sessions_per_user} sessions "
        f"= {total_episodes} episodes | seed={seed}"
    )

    with tqdm(total=total_episodes, desc="Simulating", unit="session") as pbar:
        for user in users:
            for session_idx in range(sessions_per_user):
                session_state = session_sim.simulate(user, session_idx)

                for event in session_state.events:
                    page = event.get("page", "")
                    if not session_sim.is_decision_point(page):
                        continue

                    shared_ctx = ctx_builder.build_shared_context(user, session_state)
                    action_index, prob = vw_client.predict(shared_ctx)
                    action = action_space.get_by_index(action_index)
                    reward = reward_model.sample_reward(user.segment, action.action_id)

                    logger.log(shared_ctx, action_index, prob, reward)
                    vw_client.learn(shared_ctx, action_index, prob, reward)
                    metrics.update(step, user.segment, action.action_id, reward)

                    all_events.append(
                        {
                            "step": step,
                            "session_id": session_state.session_id,
                            "user_id": user.user_id,
                            "segment": user.segment,
                            "page": page,
                            "action_id": action.action_id,
                            "prob": round(prob, 6),
                            "reward": reward,
                        }
                    )
                    step += 1

                pbar.update(1)

    vw_client.close()
    logger.close()

    summary = metrics.summary()
    print(f"\nSimulation complete. Total decision steps: {step}")
    print(f"Overall CTR: {summary['overall_ctr']:.4f}")
    print(f"Cumulative Regret: {summary['cumulative_regret']:.2f}")

    # Write results JSON
    results = {
        "config_summary": {
            "num_users": num_users,
            "sessions_per_user": sessions_per_user,
            "seed": seed,
            "strategy": config["bandit"]["exploration"]["strategy"],
        },
        "summary": summary,
    }
    results_path = output_dir / config["output"]["results_file"]
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to: {results_path}")

    # Write per-step CSV
    metrics_path = output_dir / config["output"]["metrics_csv"]
    metrics.to_csv(metrics_path)
    print(f"Metrics CSV written to: {metrics_path}")


if __name__ == "__main__":
    main()
