"""학습된 정책을 시각적으로 재생하거나 성공률을 측정한다.

사용 예:
    python play.py --model runs/lift/best_model.zip --stage lift --episodes 5 --render human
    python play.py --model runs/lift/best_model.zip --stage lift --episodes 1 --render rgb_array --save-image snapshot.png
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from stable_baselines3 import PPO, SAC

from sim.envs import make_env

ALGOS = {"ppo": PPO, "sac": SAC}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage", choices=["lift", "place"], required=True)
    parser.add_argument("--algo", choices=list(ALGOS), default="ppo")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", choices=["none", "human", "rgb_array"], default="human")
    parser.add_argument("--save-image", type=str, default=None, help="rgb_array 모드일 때 마지막 프레임 저장 경로")
    parser.add_argument("--max-episode-steps", type=int, default=200)
    args = parser.parse_args()

    render_mode = None if args.render == "none" else args.render
    env = make_env(args.stage, render_mode=render_mode, max_episode_steps=args.max_episode_steps)
    model = ALGOS[args.algo].load(args.model)

    successes = 0
    last_frame = None
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            if render_mode == "human":
                env.render()
            elif render_mode == "rgb_array":
                last_frame = env.render()
        success = info.get("success", False)
        successes += int(success)
        print(f"[play] episode {ep + 1}/{args.episodes} reward={ep_reward:.2f} success={success}")

    print(f"[play] success rate: {successes}/{args.episodes}")

    if args.save_image and last_frame is not None:
        from PIL import Image

        Image.fromarray(np.asarray(last_frame)).save(args.save_image)
        print(f"[play] saved snapshot to {args.save_image}")

    env.close()


if __name__ == "__main__":
    main()
