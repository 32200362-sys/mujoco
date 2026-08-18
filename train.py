"""LeKiwi + SO-101 팔 조작 강화학습 학습 스크립트.

사용 예:
    python train.py --stage lift  --timesteps 2_000_000
    python train.py --stage place --timesteps 2_000_000 --resume-from runs/lift/best_model.zip

--resume-from 은 SB3 정책 가중치를 불러와 이어서 학습한다 (커리큘럼 warm-start).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from sim.envs import make_env

ALGOS = {"ppo": PPO, "sac": SAC}


def build_vec_env(stage: str, n_envs: int, max_episode_steps: int):
    return make_vec_env(
        lambda: make_env(stage, max_episode_steps=max_episode_steps),
        n_envs=n_envs,
        vec_env_cls=DummyVecEnv,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["lift", "place"], required=True)
    parser.add_argument("--algo", choices=list(ALGOS), default="ppo")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--resume-from", type=str, default=None, help="이전 stage 정책 zip 경로 (warm-start)")
    parser.add_argument("--logdir", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = os.path.join(args.logdir, args.stage)
    os.makedirs(run_dir, exist_ok=True)

    n_envs = 1 if args.algo == "sac" else args.n_envs
    env = build_vec_env(args.stage, n_envs, args.max_episode_steps)
    eval_env = build_vec_env(args.stage, 1, args.max_episode_steps)

    algo_cls = ALGOS[args.algo]

    if args.resume_from:
        print(f"[train] resuming/warm-starting from {args.resume_from}")
        model = algo_cls.load(args.resume_from, env=env, tensorboard_log=run_dir)
    else:
        kwargs = dict(policy="MlpPolicy", env=env, verbose=1, tensorboard_log=run_dir, seed=args.seed)
        if args.algo == "ppo":
            kwargs.update(n_steps=1024 // n_envs if n_envs <= 1024 else 1, batch_size=256, gamma=0.98)
        model = algo_cls(**kwargs)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(50_000 // n_envs, 1), save_path=run_dir, name_prefix=f"{args.stage}_ckpt"
    )
    eval_cb = EvalCallback(
        eval_env, best_model_save_path=run_dir, log_path=run_dir, eval_freq=max(20_000 // n_envs, 1),
        n_eval_episodes=5, deterministic=True,
    )

    model.learn(total_timesteps=args.timesteps, callback=[checkpoint_cb, eval_cb], progress_bar=True)
    final_path = os.path.join(run_dir, f"{args.stage}_final.zip")
    model.save(final_path)
    print(f"[train] saved final model to {final_path}")
    print(f"[train] best model (by eval) saved to {os.path.join(run_dir, 'best_model.zip')}")


if __name__ == "__main__":
    main()
