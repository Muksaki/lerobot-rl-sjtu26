"""Unified evaluation: python -m starter.evaluation.evaluate --checkpoint PATH"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

from starter.config import PROJECT_ROOT, add_common_args, apply_common_overrides, get_device, resolve_config
from starter.envs.container import ensure_in_leisaac_container
from starter.envs.factory import make_env
from starter.envs.pick_place_cube import shutdown_sim_app
from starter.interfaces.model import SmallCNNPolicy
from starter.interfaces.observation import Observation
from starter.interfaces.policy import PolicyModel
from starter.logging.metrics import EpisodeRecord, RunManifest, try_git_hash, write_eval_outputs
from starter.utils import seed_all


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved PickPlaceMulti-Cube policy and write JSON/CSV metrics."
    )
    add_common_args(parser, default_config=str(PROJECT_ROOT / "configs" / "eval_pick_place_cube.yaml"))
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--deterministic", action="store_true", default=None)
    parser.add_argument(
        "--layout-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit layout IDs to evaluate (e.g. 50 51 ... 59 for held-out layouts).",
    )
    parser.add_argument("--policy-class", type=str, default=None,
                        help="Custom policy loader as package.module:ClassName; defaults to SmallCNNPolicy.")
    return parser.parse_args(argv)


def load_policy(
    path: str, device: str, policy_class: str | None = None
) -> PolicyModel:
    if not policy_class:
        return SmallCNNPolicy.load(path, device=device)
    try:
        module_name, class_name = policy_class.rsplit(":", 1)
        cls = getattr(importlib.import_module(module_name), class_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ValueError(
            "--policy-class must name an importable package.module:ClassName"
        ) from exc
    return cls.load(path, device=device)


def run_episode(
    env: Any,
    policy: PolicyModel,
    *,
    seed: int,
    episode_id: int,
    deterministic: bool,
    checkpoint: str | None,
    max_episode_steps: int = 900,
    layout_id: int | None = None,
) -> EpisodeRecord:
    if max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive")
    try:
        obs, info = env.reset(seed=seed, layout_id=layout_id)
    except TypeError:
        obs, info = env.reset(seed=seed)
    if not isinstance(obs, Observation):
        raise TypeError("env.reset must return Observation")
    ep_layout_id = info.get("layout_id", layout_id)
    if ep_layout_id is not None:
        ep_layout_id = int(ep_layout_id)
    total = 0.0
    length = 0
    terminated = False
    truncated = False
    reason = ""
    success = False
    failure_class = "unknown"
    while True:
        action = policy.act(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        length += 1
        success = bool(info.get("success", False))
        reason = str(info.get("termination_reason") or "")
        failure_class = str(info.get("failure_class") or reason or "unknown")
        if length >= max_episode_steps and not (terminated or truncated):
            truncated = True
            reason = "timeout"
            failure_class = "timeout"
        if terminated or truncated:
            break
    if success:
        reason = "success"
        failure_class = "success"
    elif truncated and not reason:
        reason = "timeout"
        failure_class = "timeout"
    elif terminated and not reason:
        reason = "failed"
    return EpisodeRecord(
        episode_id=episode_id,
        seed=seed,
        success=success,
        length=length,
        return_sum=float(total),
        termination_reason=reason,
        failure_class=failure_class,
        env_name=getattr(env, "name", "unknown"),
        checkpoint=checkpoint,
        truncated=bool(truncated),
        terminated=bool(terminated),
        layout_id=ep_layout_id,
    )


def evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    device = get_device(cfg.get("device"))
    ckpt = cfg.get("checkpoint", {}).get("path")
    if not ckpt:
        raise ValueError("--checkpoint / checkpoint.path is required")
    policy = load_policy(str(ckpt), device, cfg.get("eval", {}).get("policy_class"))
    return evaluate_policy(policy, cfg, checkpoint=str(ckpt))


def evaluate_policy(
    policy: PolicyModel, cfg: dict[str, Any], *, checkpoint: str | None = None,
    shutdown: bool = True,
) -> dict[str, Any]:
    """Evaluate an already constructed policy with the shared PickPlaceMulti-Cube protocol.

    The checkpoint loader is deliberately separate: student policy classes can
    use their own serialization, while this function keeps episode seeds,
    layout IDs, success criteria and JSON/CSV output identical across policies.
    Set shutdown=False when consuming the returned summary before closing Isaac.
    """
    seed = int(cfg.get("seed", 0))
    seed_all(seed)
    env = make_env(cfg)
    eval_cfg = cfg.get("eval", {})
    raw_layout_ids = eval_cfg.get("layout_ids")
    if raw_layout_ids is not None:
        layout_ids: list[int | None] = [int(x) for x in raw_layout_ids]
        n_ep = len(layout_ids)
    else:
        n_ep = int(eval_cfg.get("num_episodes", 10))
        layout_ids = [None] * n_ep
    deterministic = bool(eval_cfg.get("deterministic", True))
    records: list[EpisodeRecord] = []
    for i in range(n_ep):
        rec = run_episode(
            env,
            policy,
            seed=seed + i,
            episode_id=i,
            deterministic=deterministic,
            checkpoint=checkpoint,
            max_episode_steps=int(cfg.get("env", {}).get("max_episode_steps", 900)),
            layout_id=layout_ids[i],
        )
        records.append(rec)
    env.close()
    log_dir = Path(cfg.get("logging", {}).get("dir", "outputs/eval"))
    manifest = RunManifest.build(
        seed=seed,
        env_name=getattr(env, "name", cfg.get("env", {}).get("id", "unknown")),
        env_backend="pick_place_cube",
        config_path=cfg.get("_config_path"),
        checkpoint=checkpoint,
        extra={
            "git": try_git_hash(),
            "deterministic": deterministic,
            "layout_ids": raw_layout_ids,
        },
    )
    paths = write_eval_outputs(
        log_dir,
        manifest=manifest,
        records=records,
        config_copy=cfg if cfg.get("logging", {}).get("save_config_copy", True) else None,
        write_json=bool(cfg.get("logging", {}).get("write_json", True)),
        write_csv=bool(cfg.get("logging", {}).get("write_csv", True)),
    )
    summary = None
    json_path = paths.get("json")
    if json_path:
        import json

        summary = json.loads(json_path.read_text(encoding="utf-8"))["summary"]
        print(json.dumps({"summary": summary, "outputs": {k: str(v) for k, v in paths.items()}}, indent=2), flush=True)
    if shutdown:
        shutdown_sim_app()
    return {"paths": {k: str(v) for k, v in paths.items()}, "records": records, "summary": summary}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    if argv is None:
        ensure_in_leisaac_container()
    args = parse_args(argv)
    cfg = apply_common_overrides(resolve_config(args.config), args)
    if args.num_episodes is not None:
        cfg.setdefault("eval", {})["num_episodes"] = args.num_episodes
        if args.layout_ids is None and cfg["eval"].get("layout_ids") is not None:
            cfg["eval"]["layout_ids"] = list(cfg["eval"]["layout_ids"])[: int(args.num_episodes)]
    if args.layout_ids is not None:
        cfg.setdefault("eval", {})["layout_ids"] = list(args.layout_ids)
    if args.deterministic:
        cfg.setdefault("eval", {})["deterministic"] = True
    if args.policy_class:
        cfg.setdefault("eval", {})["policy_class"] = args.policy_class
    return evaluate(cfg)


if __name__ == "__main__":
    main()
