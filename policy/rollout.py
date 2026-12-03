"""Shared stopping and success rules for policy control steps."""

import numpy as np
import torch


def any_done(value):
    if isinstance(value, torch.Tensor):
        return bool(value.any().item())
    if isinstance(value, np.ndarray):
        return bool(value.any())
    return bool(value)


def policy_step_succeeded(env, truncated, info):
    # Reaching the policy budget still permits success on its last step.
    native_truncation = info.get("environment_truncated", truncated)
    return not any_done(native_truncation) and any_done(env.unwrapped.is_task_success())


def policy_step_done(env, terminated, truncated, info):
    return any_done(terminated) or any_done(truncated) or policy_step_succeeded(env, truncated, info)
