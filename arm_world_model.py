"""Train the reward-free half of FPagent on arm rollouts: pixel encoder + ensemble world model.

Consumes the arrays written by ``SO101-simulator/scripts/collect_pixel_rollouts.py``
(``obs``, ``next_obs``, ``actions``, ``dones``, ``episode``) and fits only the
action-conditioned latent dynamics model — SIGReg anti-collapse plus the
stop-gradient forward loss. No reward head, no viability head, no planner: this
answers "can the model learn what a joint command does to the arm", nothing else.

Pairs whose successor falls in the next episode are excluded from training, so
the model never learns transitions that did not happen.

Run from the parent directory (imports are `FPagent.*`), with the `behavior` conda
env, which is the only one here with torch + gymnasium + pygame:

    cd ~/Projects_ema && /home/ares/miniconda3/envs/behavior/bin/python \
        -m FPagent.arm_world_model \
        --data /media/hdd-1/fpagent_arm_data/rollouts_v1/rollouts.npz \
        --train_steps 1500 --device cuda
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from FPagent.losses import SIGReg, compute_latent_metrics
from FPagent.networks import PixelEncoder, PredictorEnsemble


def load_rollouts(path: Path) -> dict:
    with np.load(path) as archive:
        data = {
            "obs": torch.from_numpy(archive["obs"]).float().div_(255.0).permute(0, 3, 1, 2),
            "next_obs": torch.from_numpy(archive["next_obs"]).float().div_(255.0).permute(0, 3, 1, 2),
            "actions": torch.from_numpy(archive["actions"]).float(),
            "dones": torch.from_numpy(archive["dones"]).float(),
            "episode": torch.from_numpy(archive["episode"]).long(),
        }
    return data


def valid_pairs(episode: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
    """Indices whose (obs_t, obs_t+1) pair stays inside one episode."""
    same_episode = torch.zeros_like(dones, dtype=torch.bool)
    same_episode[:-1] = episode[1:] == episode[:-1]
    return torch.nonzero(same_episode & (dones == 0.0)).flatten()


def action_windows(actions: torch.Tensor, episode: torch.Tensor, history: int) -> torch.Tensor:
    """Stack the last ``history`` commands per step, clamped to the episode start.

    Row t holds ``[a_{t-history+1}, ..., a_t]`` flattened, oldest first. Early
    steps of an episode repeat that episode's first command instead of borrowing
    from the previous episode, so no window ever crosses a boundary.
    """
    if history < 1:
        raise ValueError("history must be >= 1")
    n = actions.shape[0]
    ids, inverse = torch.unique(episode, return_inverse=True)
    starts = torch.full((ids.numel(),), n, dtype=torch.long)
    starts.scatter_reduce_(0, inverse, torch.arange(n), reduce="amin")
    first = starts[inverse]  # (N,) first row of each row's episode

    offsets = torch.arange(history - 1, -1, -1)  # oldest -> newest
    window_index = torch.arange(n).unsqueeze(1) - offsets.unsqueeze(0)  # (N, history)
    window_index = torch.maximum(window_index, first.unsqueeze(1))
    return actions[window_index].reshape(n, history * actions.shape[1])


@torch.no_grad()
def evaluate(encoder, ensemble, batch, indices, device, queries=512):
    """Held-out dynamics loss plus action-conditioned retrieval.

    Retrieval ranks the predicted latent against *every* held-out successor
    latent, so chance is 1/len(indices); ``shuffled`` repeats it with the actions
    permuted, which isolates how much the prediction actually depends on the
    command rather than on ``z_t`` alone.
    """
    obs = batch["obs"][indices].to(device)
    commands = batch["commands"][indices].to(device)
    next_obs = batch["next_obs"][indices].to(device)

    z_t = encoder(obs)
    z_next = encoder(next_obs)
    predictions = torch.stack([p(z_t, commands) for p in ensemble.predictors])
    mean_prediction = predictions.mean(0)
    loss_dyn = F.mse_loss(mean_prediction, z_next)
    epistemic = predictions.var(0).mean()

    # Permuting whole windows keeps the marginal command distribution identical
    # while destroying the (state, command history) pairing.
    shuffled_commands = commands[torch.randperm(commands.size(0), device=device)]
    shuffled_prediction = torch.stack(
        [p(z_t, shuffled_commands) for p in ensemble.predictors]).mean(0)

    n = z_next.size(0)
    q = min(queries, n)
    rows = torch.arange(q, device=device)
    def retrieval(predicted: torch.Tensor) -> float:
        distances = torch.cdist(predicted[:q], z_next)
        return (distances.argmin(1) == rows).float().mean().item()

    return {
        "val_dyn": loss_dyn.item(),
        "val_epi": epistemic.item(),
        "retrieval": retrieval(mean_prediction),
        "retrieval_shuffled": retrieval(shuffled_prediction),
        "chance": 1.0 / n,
        "candidates": n,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="rollouts.npz")
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--ensemble_size", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_steps", type=int, default=1500)
    parser.add_argument("--action_history", type=int, default=1,
                        help="Commands fed to the predictor: the last N (1 = current only)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=1.0, help="SIGReg weight")
    parser.add_argument("--sigreg_knots", type=int, default=17)
    parser.add_argument("--sigreg_num_proj", type=int, default=1024)
    parser.add_argument("--val_episodes", type=int, default=2)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save", type=Path, default=None,
                        help="Checkpoint path (default: <data dir>/world_model.pt)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate_only", action="store_true",
                        help="Skip training; load --save and report held-out metrics")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    data = load_rollouts(args.data)
    pairs = valid_pairs(data["episode"], data["dones"])

    episodes = torch.unique(data["episode"])
    if episodes.numel() < 2:
        raise SystemExit("need at least 2 episodes to hold any out for validation")
    n_val = min(args.val_episodes, episodes.numel() - 1)
    val_episodes = episodes[-n_val:]
    is_val = torch.isin(data["episode"], val_episodes)
    train_idx = pairs[~is_val[pairs]]
    val_idx = pairs[is_val[pairs]]
    if train_idx.numel() == 0 or val_idx.numel() == 0:
        raise SystemExit("no usable (obs, action, next_obs) pairs in one of the splits")

    raw_act_dim = int(data["actions"].shape[1])
    data["commands"] = action_windows(data["actions"], data["episode"], args.action_history)
    command_dim = int(data["commands"].shape[1])
    encoder = PixelEncoder(
        in_channels=int(data["obs"].shape[1]), latent_dim=args.latent_dim
    ).to(args.device)
    ensemble = PredictorEnsemble(
        num_models=args.ensemble_size, latent_dim=args.latent_dim,
        act_dim=command_dim, hidden_dim=args.hidden_dim,
    ).to(args.device)
    sigreg = SIGReg(knots=args.sigreg_knots, num_proj=args.sigreg_num_proj).to(args.device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(ensemble.parameters()),
        lr=args.lr, weight_decay=1e-5,
    )

    save_path = args.save or args.data.parent / "world_model.pt"
    if args.evaluate_only:
        checkpoint = torch.load(save_path, map_location=args.device)
        encoder.load_state_dict(checkpoint["encoder"])
        ensemble.load_state_dict(checkpoint["predictor_ensemble"])
        encoder.eval(), ensemble.eval()
        report = evaluate(encoder, ensemble, data, val_idx, args.device)
        (save_path.parent / "world_model_metrics.json").write_text(
            json.dumps(report, indent=2) + "\n")
        print(f"evaluating {save_path}" + " " + json.dumps(report, indent=2))
        return 0

    print(f"steps: {train_idx.numel()} train / {val_idx.numel()} val "
          f"(held-out episodes {val_episodes.tolist()}) | joints={raw_act_dim} "
          f"| history={args.action_history} -> command_dim={command_dim} "
          f"| latent={args.latent_dim} | ensemble={args.ensemble_size} | {args.device}")

    started = time.time()
    for step in range(1, args.train_steps + 1):
        batch_idx = train_idx[torch.randint(0, train_idx.numel(), (args.batch_size,))]
        obs = data["obs"][batch_idx].to(args.device)
        next_obs = data["next_obs"][batch_idx].to(args.device)
        commands = data["commands"][batch_idx].to(args.device)

        z_t = encoder(obs)
        z_next_target = encoder(next_obs).detach()

        loss_dyn = torch.stack(
            [F.mse_loss(predictor(z_t, commands), z_next_target)
             for predictor in ensemble.predictors]
        ).mean()
        loss_reg = sigreg(z_t)
        loss = loss_dyn + args.gamma * loss_reg

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0 or step == 1:
            health = compute_latent_metrics(z_t.detach())
            report = evaluate(encoder, ensemble, data, val_idx, args.device)
            print(
                f"step {step:5d} | dyn {loss_dyn.item():.4f} | reg {loss_reg.item():.3f} "
                f"| std {health['std_mean']:.2f} | off-diag {health['off_diag_mean']:.3f} "
                f"| val_dyn {report['val_dyn']:.4f} | val_epi {report['val_epi']:.4f} "
                f"| retrieval {report['retrieval']:.3f} vs shuffled "
                f"{report['retrieval_shuffled']:.3f} (chance {report['chance']:.4f}) "
                f"| {step / (time.time() - started):.0f} it/s"
            )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "predictor_ensemble": ensemble.state_dict(),
            "meta": {
                "latent_dim": args.latent_dim,
                "ensemble_size": args.ensemble_size,
                "act_dim": raw_act_dim,
                "action_history": args.action_history,
                "command_dim": command_dim,
                "in_channels": int(data["obs"].shape[1]),
                "train_pairs": int(train_idx.numel()),
                "val_pairs": int(val_idx.numel()),
                "val_episodes": [int(e) for e in val_episodes],
                "data": str(args.data),
            },
        },
        save_path,
    )
    metrics = {
        "val_dyn": report["val_dyn"],
        "val_epi": report["val_epi"],
        "retrieval": report["retrieval"],
        "retrieval_shuffled": report["retrieval_shuffled"],
        "retrieval_chance": report["chance"],
        "retrieval_candidates": report["candidates"],
        "std_mean": health["std_mean"],
        "off_diag_mean": health["off_diag_mean"],
        "train_pairs": int(train_idx.numel()),
        "val_pairs": int(val_idx.numel()),
        "train_steps": args.train_steps,
        "wall_seconds": round(time.time() - started, 1),
    }
    (save_path.parent / "world_model_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n")
    print(f"saved {save_path}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
