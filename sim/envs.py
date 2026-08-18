"""SB3 VecEnv용 팩토리 함수."""

from __future__ import annotations

from sim.tasks import PickLiftTask, PickPlaceTask

STAGES = {
    "lift": PickLiftTask,
    "place": PickPlaceTask,
}


def make_env(stage: str, render_mode: str | None = None, max_episode_steps: int = 200):
    if stage not in STAGES:
        raise ValueError(f"unknown stage '{stage}', expected one of {list(STAGES)}")
    return STAGES[stage](render_mode=render_mode, max_episode_steps=max_episode_steps)
