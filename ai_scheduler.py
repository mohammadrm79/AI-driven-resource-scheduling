#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = "none"

"""
===========================================================
NEXT-GEN RL RESOURCE SCHEDULER
===========================================================

Features
--------
✅ Realistic scheduling environment
✅ Heterogeneous cluster nodes
✅ Dynamic workloads
✅ Job durations
✅ Resource release
✅ Queue management
✅ Rich observations
✅ Better reward shaping
✅ PPO-LSTM support
✅ Proper evaluation
✅ Vectorized environments
✅ Training/Evaluation consistency
✅ Stable inference
✅ Extensive logging
✅ Curriculum-ready structure

Author:
-------
Research-grade RL Scheduling Example

===========================================================
INSTALL
===========================================================

pip install numpy pandas matplotlib gymnasium
pip install stable-baselines3 sb3-contrib

===========================================================
"""

import logging
import random
import importlib.util
import time
from dataclasses import dataclass
from collections import deque

import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from gymnasium import spaces

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.env_checker import check_env
from sb3_contrib import RecurrentPPO
try:
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
except Exception:  # pragma: no cover - optional dependency path
    MaskablePPO = None
    get_action_masks = None

# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("rl_scheduler")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
torch.set_num_interop_threads(1)
logger.info("Detected torch device: cpu-only enforced, cuda_available=%s", False)

DEBUG_PROFILING = False


def _ts_log(message):
    if DEBUG_PROFILING:
        stamp = time.strftime("%H:%M:%S.") + f"{int((time.time() % 1) * 1000):03d}"
        logger.info("[%s] %s", stamp, message)


class ProfileTimer:
    def __init__(self):
        self.data = {}

    def add(self, key, duration):
        stats = self.data.setdefault(key, [0.0, 0])
        stats[0] += duration
        stats[1] += 1

    def summary(self):
        out = {}
        for key, (total, count) in self.data.items():
            out[key] = (total / max(count, 1)) * 1000.0
        return out


def _tensorboard_available():
    return importlib.util.find_spec("tensorboard") is not None


class ProgressLogCallback(BaseCallback):
    def __init__(self, total_timesteps, log_every_steps=10_000, verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.log_every_steps = log_every_steps
        self.start_time = None
        self.last_log_step = 0

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        self.last_log_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_log_step < self.log_every_steps and self.num_timesteps < self.total_timesteps:
            return True

        elapsed = max(time.time() - self.start_time, 1e-8)
        progress = min(self.num_timesteps / max(self.total_timesteps, 1), 1.0)
        remaining = max(self.total_timesteps - self.num_timesteps, 0)
        steps_per_sec = self.num_timesteps / elapsed
        eta_sec = remaining / max(steps_per_sec, 1e-8)

        logger.info(
            "Training progress | done=%s/%s (%.1f%%) | left=%s | elapsed=%.1fs | eta=%.1fs | speed=%.1f steps/s",
            self.num_timesteps,
            self.total_timesteps,
            progress * 100.0,
            remaining,
            elapsed,
            eta_sec,
            steps_per_sec,
        )
        self.last_log_step = self.num_timesteps
        return True


def linear_warmup_decay(initial_value, final_value, warmup_fraction=0.1):
    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        if progress < warmup_fraction:
            return initial_value
        decay_progress = (progress - warmup_fraction) / max(1.0 - warmup_fraction, 1e-8)
        return float(initial_value + (final_value - initial_value) * decay_progress)

    return schedule


def cosine_schedule(start_value, end_value, total_fraction=1.0):
    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        progress = min(max(progress / max(total_fraction, 1e-8), 0.0), 1.0)
        cosine_term = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(end_value + (start_value - end_value) * cosine_term)

    return schedule


class StabilityDiagnosticsCallback(BaseCallback):
    def __init__(self, warn_kl=0.05, warn_clip=0.25, warn_entropy=0.15, log_every_rollouts=5, verbose=0):
        super().__init__(verbose)
        self.warn_kl = warn_kl
        self.warn_clip = warn_clip
        self.warn_entropy = warn_entropy
        self.log_every_rollouts = log_every_rollouts
        self.history = []
        self.reward_history = deque(maxlen=20)
        self._rollout_count = 0
        self._train_time_start = None
        self._last_rollout_time = None

    def _extract_scalar(self, key):
        value = self.model.logger.name_to_value.get(key)
        if value is None:
            return None
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return None
            value = value[-1]
        try:
            return float(value)
        except Exception:
            return None

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        if rewards is not None and np.any(~np.isfinite(rewards)):
            logger.warning("NaN/inf reward detected during training.")
            return False

        if rewards is not None:
            self.reward_history.append(float(np.mean(rewards)))
            if len(self.reward_history) == self.reward_history.maxlen:
                recent = np.array(self.reward_history, dtype=np.float32)
                if np.nanstd(recent) < 1e-3:
                    logger.warning("Reward appears to be stagnating across recent rollouts.")

        if hasattr(self.model, "policy"):
            for param in self.model.policy.parameters():
                if not torch.isfinite(param).all():
                    logger.warning("Non-finite policy parameters detected. Stopping training early.")
                    return False
        return True

    def _on_training_start(self) -> None:
        self._train_time_start = time.time()
        self._last_rollout_time = self._train_time_start

    def _on_rollout_start(self) -> None:
        self._rollout_start_time = time.time()

    def _on_training_end(self) -> None:
        if self._train_time_start is None:
            return
        elapsed = time.time() - self._train_time_start
        logger.info("Training completed in %.1fs", elapsed)

    def _on_rollout_end(self) -> None:
        self._rollout_count += 1
        approx_kl = self._extract_scalar("train/approx_kl")
        clip_fraction = self._extract_scalar("train/clip_fraction")
        entropy_loss = self._extract_scalar("train/entropy_loss")
        policy_loss = self._extract_scalar("train/policy_gradient_loss")
        value_loss = self._extract_scalar("train/value_loss")
        grad_norm = self._extract_scalar("train/grad_norm")
        entropy = None
        if entropy_loss is not None:
            entropy = -entropy_loss

        row = {
            "timesteps": self.num_timesteps,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "entropy": entropy,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "grad_norm": grad_norm,
        }
        self.history.append(row)

        if approx_kl is not None and approx_kl > self.warn_kl:
            logger.warning("High KL divergence detected: %.4f", approx_kl)
        if clip_fraction is not None and clip_fraction > self.warn_clip:
            logger.warning("High clip fraction detected: %.4f", clip_fraction)
        if entropy is not None and entropy < self.warn_entropy:
            logger.warning("Entropy appears to be collapsing: %.4f", entropy)

        if hasattr(self.training_env, "env_method"):
            try:
                metrics = self.training_env.env_method("get_metrics")
                if isinstance(metrics, list) and metrics:
                    metrics = metrics[0]
                if isinstance(metrics, dict):
                    noop_when_valid = float(metrics.get("noop_when_valid", 0))
                    valid_ratio = float(metrics.get("valid_action_exists_ratio", 0.0))
                    utilization = float(metrics.get("utilization", 0.0))
                    if valid_ratio > 0.1 and noop_when_valid > 0:
                        logger.warning(
                            "Noop when valid actions exist is being observed (noop_when_valid=%s, valid_ratio=%.3f, utilization=%.3f).",
                            int(noop_when_valid),
                            valid_ratio,
                            utilization,
                        )
            except Exception:
                pass

        if self._rollout_count % self.log_every_rollouts == 0:
            logger.info(
                "PPO diagnostics | kl=%s | clip=%s | entropy=%s | policy_loss=%s | value_loss=%s | grad_norm=%s",
                "n/a" if approx_kl is None else f"{approx_kl:.4f}",
                "n/a" if clip_fraction is None else f"{clip_fraction:.4f}",
                "n/a" if entropy is None else f"{entropy:.4f}",
                "n/a" if policy_loss is None else f"{policy_loss:.4f}",
                "n/a" if value_loss is None else f"{value_loss:.4f}",
                "n/a" if grad_norm is None else f"{grad_norm:.4f}",
            )


class EntropyScheduleCallback(BaseCallback):
    def __init__(self, initial_ent_coef=0.015, final_ent_coef=0.003, warmup_fraction=0.10, verbose=0):
        super().__init__(verbose)
        self.initial_ent_coef = initial_ent_coef
        self.final_ent_coef = final_ent_coef
        self.warmup_fraction = warmup_fraction

    def _on_rollout_end(self) -> None:
        if self.model is None or self.model._total_timesteps <= 0:
            return
        progress = min(self.num_timesteps / max(self.model._total_timesteps, 1), 1.0)
        if progress < self.warmup_fraction:
            value = self.initial_ent_coef
        else:
            decay_progress = (progress - self.warmup_fraction) / max(1.0 - self.warmup_fraction, 1e-8)
            value = self.initial_ent_coef + (self.final_ent_coef - self.initial_ent_coef) * decay_progress
        self.model.ent_coef = float(value)
        if self.verbose > 0:
            logger.info("Entropy coefficient updated to %.6f", self.model.ent_coef)

    def _on_step(self) -> bool:
        return True


class ProfilingCallback(BaseCallback):
    def __init__(self, print_every_rollouts=10, verbose=0):
        super().__init__(verbose)
        self.print_every_rollouts = print_every_rollouts
        self.rollout_count = 0
        self._rollout_start = None
        self._rollout_end = None
        self._update_start = None
        self.history = []
        self._last_step_count = 0

    def _on_rollout_start(self) -> None:
        if self._rollout_end is not None:
            update_duration = time.time() - self._rollout_end
            self.history.append({
                "phase": "ppo_update",
                "seconds": update_duration,
                "timesteps": self.num_timesteps,
            })
        self._rollout_start = time.time()

    def _on_rollout_end(self) -> None:
        self.rollout_count += 1
        self._rollout_end = time.time()
        rollout_time = None if self._rollout_start is None else time.time() - self._rollout_start
        if rollout_time is not None:
            self.history.append({
                "phase": "rollout_collection",
                "seconds": rollout_time,
                "timesteps": self.num_timesteps,
            })
        if self.rollout_count % self.print_every_rollouts == 0 and rollout_time is not None:
            logger.info("Profiling | rollout_time=%.3fs | timesteps=%s", rollout_time, self.num_timesteps)

    def summarize_env(self, env):
        if hasattr(env, "env_method"):
            try:
                stats = env.env_method("get_profiling_stats")
                if stats:
                    logger.info("Env profiling | %s", stats[0])
            except Exception:
                pass

    def _on_step(self) -> bool:
        return True


class CurriculumCallback(BaseCallback):
    def __init__(self, schedule, verbose=0):
        super().__init__(verbose)
        self.manager = CurriculumManager(schedule)
        self._current_stage = None

    def _apply_stage(self, stage):
        if hasattr(self.training_env, "env_method"):
            try:
                self.training_env.env_method(
                    "set_curriculum_params",
                    queue_limit=stage.queue_limit,
                    max_steps=stage.max_steps,
                    workload_pattern=stage.workload_pattern
                )
            except Exception:
                pass

    def _on_training_start(self) -> None:
        if self.manager.stages:
            self._current_stage = self.manager.current_stage
            self._apply_stage(self._current_stage)

    def _on_step(self) -> bool:
        if not self.manager.stages:
            return True
        progress = self.num_timesteps / max(self.model._total_timesteps, 1)
        chosen = self.manager.stages[-1]
        for stage in self.manager.stages:
            if progress <= stage.completion_threshold:
                chosen = stage
                break
        if chosen != self._current_stage:
            self._current_stage = chosen
            self._apply_stage(chosen)
            logger.info("Curriculum stage -> %s", chosen.name)
        return True

# =========================================================
# JOB OBJECT
# =========================================================

@dataclass
class Job:

    cpu: float
    memory: float
    duration: int
    remaining: int
    priority: int
    waiting_time: int = 0


@dataclass
class CurriculumStage:
    name: str
    n_nodes: int
    queue_limit: int
    max_steps: int
    workload_pattern: str
    completion_threshold: float
    invalid_threshold: float


class CurriculumManager:
    def __init__(self, stages):
        self.stages = stages
        self.index = 0

    @property
    def current_stage(self):
        return self.stages[self.index]

    def get_env_config(self):
        stage = self.current_stage
        return {
            "queue_limit": stage.queue_limit,
            "max_steps": stage.max_steps,
            "workload_pattern": stage.workload_pattern,
        }

    def advance_if_ready(self, metrics):
        if self.index >= len(self.stages) - 1:
            return False
        stage = self.current_stage
        reward = float(metrics.get("reward_mean", 0.0))
        completion = float(metrics.get("completed_jobs", 0.0))
        invalid_rate = float(metrics.get("invalid_action_rate", 1.0))
        if reward >= stage.completion_threshold and completion > 0 and invalid_rate <= stage.invalid_threshold:
            self.index += 1
            logger.info("Curriculum advanced to stage=%s", self.current_stage.name)
            return True
        return False

# =========================================================
# ENVIRONMENT
# =========================================================

class AdvancedSchedulingEnv(gym.Env):

    """
    Advanced Resource Scheduling Environment
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_nodes=8,
        max_steps=400,
        queue_limit=64,
        workload_pattern="mixed"
    ):

        super().__init__()

        self.n_nodes = n_nodes
        self.max_steps = max_steps
        self.queue_limit = queue_limit
        self.workload_pattern = workload_pattern

        # -------------------------------------------------
        # Heterogeneous cluster
        # -------------------------------------------------

        self.node_capacities = np.array([

            [1.0, 1.0],
            [1.5, 1.0],
            [1.0, 1.5],
            [2.0, 1.5],
            [1.2, 2.0],
            [2.0, 2.0],
            [3.0, 2.5],
            [2.5, 3.0]

        ], dtype=np.float32)

        # Current node usage
        self.node_usage = np.zeros(
            (self.n_nodes, 2),
            dtype=np.float32
        )

        # Running jobs per node
        self.running_jobs = [
            [] for _ in range(self.n_nodes)
        ]

        # Waiting queue
        self.queue = deque(maxlen=self.queue_limit)

        self.current_job = None

        self.current_step = 0

        # -------------------------------------------------
        # Action Space
        # -------------------------------------------------
        #
        # 0..N-1 -> schedule to node
        # N      -> reject job
        #
        # -------------------------------------------------

        self.action_space = spaces.Discrete(
            self.n_nodes + 1
        )

        # -------------------------------------------------
        # Observation Space
        # -------------------------------------------------

        # Observation layout:
        # node features (7 each) + current job (6) + queue/fit/temporal stats (20)
        obs_size = self.n_nodes * 7 + 26

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_size,),
            dtype=np.float32
        )

        # -------------------------------------------------
        # Statistics
        # -------------------------------------------------

        self.total_completed_jobs = 0
        self.total_rejected_jobs = 0
        self.total_scheduled_jobs = 0
        self.total_waiting_time = 0
        self._max_duration = 30.0
        self.profile_step_time = 0.0
        self.profile_obs_time = 0.0
        self.profile_obs_calls = 0
        self.profile_step_calls = 0
        self.profile_update_running_jobs_time = 0.0
        self.profile_can_schedule_time = 0.0
        self.profile_queue_retry_time = 0.0
        self.profile_reward_time = 0.0
        self.profile_fallback_count = 0
        self.profile_overload_count = 0
        self.profile_rejected_count = 0
        self.profile_retry_success = 0
        self.profile_retry_failure = 0
        self.profile_best_fit_count = 0
        self.profile_saturation_count = 0
        self.profile_invalid_action_count = 0
        self.profile_timer = ProfileTimer()
        self._prev_utilization = 0.0
        self._noop_streak = 0
        self._last_scheduled_step = -1
        self._pending_jobs = 0
        self._last_reward_components = {}
        self._step_utilization_sum = 0.0
        self._step_utilization_count = 0
        self._valid_action_exists_sum = 0
        self._valid_action_exists_count = 0
        self._noop_when_valid = 0
        self._noop_when_invalid_only = 0
        self._action_histogram = np.zeros(self.n_nodes + 1, dtype=np.int64)
        self._node_selection_histogram = np.zeros(self.n_nodes, dtype=np.int64)
        self._repeat_invalid_streak = 0
        self._last_action = self.n_nodes
        self.invalid_reason_counts = {
            "masked": 0,
            "reject_when_valid": 0,
            "reject_when_invalid_only": 0,
            "overload": 0,
        }
        self.top_k_candidates = 5
        self.soft_feasibility_margin = 0.18
        self.feasible_action_floor = 1
        self._recent_utilization = 0.0
        self._recent_rejection_rate = 0.0
        self._recent_invalid_rate = 0.0
        self._recent_fragmentation = 0.0
        self._reward_ema = 0.0
        self._reward_ema_beta = 0.95
        self.reward_weights = {
            "direct_agent_schedules": 3.0,
            "retry_schedules": 0.30,
            "fallback_schedules": 0.08,
            "completed": 2.0,
            "utilization": 1.00,
            "utilization_delta": 0.50,
            "active_nodes": 0.02,
            "fragmentation": -0.20,
            "rejected": -0.55,
            "overload": -0.80,
            "invalid_action": -0.50,
            "queue_penalty": -0.015,
            "balance": 0.03,
            "no_direct_schedule": -0.40,
            "noop_when_valid": -1.00,
            "noop_when_invalid_only": -0.05,
            "valid_action_exists_bonus": 0.12,
            "no_completion": -0.10,
            "low_util_collapse": -0.25,
            "noop_streak": -0.35,
            "success_bonus": 0.15,
            "expert_match": 0.20,
        }

    def _scale_capacity(self, value, capacity):
        return float(np.clip(value / max(capacity, 1e-8), 0.0, 1.0))

    def _scale_duration(self, duration):
        return float(np.clip(duration / self._max_duration, 0.0, 1.0))

    def _scale_priority(self, priority):
        return float(np.clip((priority - 1) / 2.0, 0.0, 1.0))

    def _scale_queue_size(self):
        return float(np.clip(len(self.queue) / max(self.queue_limit, 1), 0.0, 1.0))

    def _workload_profile(self, job=None):
        job = self.current_job if job is None else job
        if job is None:
            return 0.5, 0.5, 0.0
        total = max(job.cpu + job.memory, 1e-8)
        cpu_ratio = float(np.clip(job.cpu / total, 0.0, 1.0))
        mem_ratio = float(np.clip(job.memory / total, 0.0, 1.0))
        intensity = float(np.clip(total / 3.0, 0.0, 1.0))
        return cpu_ratio, mem_ratio, intensity

    def compute_utilization(self):
        cpu_util = float(np.mean(np.clip(self.node_usage[:, 0] / self.node_capacities[:, 0], 0.0, 1.0)))
        mem_util = float(np.mean(np.clip(self.node_usage[:, 1] / self.node_capacities[:, 1], 0.0, 1.0)))
        utilization = float(np.clip((cpu_util + mem_util) / 2.0, 0.0, 1.0))
        return utilization, cpu_util, mem_util

    def compute_fragmentation(self):
        free_cpu = np.clip(self.node_capacities[:, 0] - self.node_usage[:, 0], 0.0, self.node_capacities[:, 0])
        free_mem = np.clip(self.node_capacities[:, 1] - self.node_usage[:, 1], 0.0, self.node_capacities[:, 1])
        free_total = np.maximum(self.node_capacities.sum(axis=1), 1e-8)
        frag = np.mean(np.minimum(free_cpu, free_mem) / free_total)
        imbalance = np.var((self.node_usage[:, 0] / np.maximum(self.node_capacities[:, 0], 1e-8)) - (self.node_usage[:, 1] / np.maximum(self.node_capacities[:, 1], 1e-8)))
        return float(np.clip(frag + imbalance, 0.0, 1.0))

    def compute_queue_stats(self):
        if not self.queue:
            return 0.0, 0.0, 0.0, 0.0
        avg_wait = float(np.mean([job.waiting_time for job in self.queue])) / max(self.max_steps, 1)
        oldest_wait = float(max(job.waiting_time for job in self.queue)) / max(self.max_steps, 1)
        pending_cpu = float(sum(job.cpu for job in self.queue)) / (self.n_nodes * 3.0)
        pending_mem = float(sum(job.memory for job in self.queue)) / (self.n_nodes * 3.0)
        return avg_wait, oldest_wait, pending_cpu, pending_mem

    def compute_cluster_stats(self):
        utilization, cpu_util, mem_util = self.compute_utilization()
        util_per_node = np.clip(np.mean(self.node_usage / np.maximum(self.node_capacities, 1e-8), axis=1), 0.0, 1.0)
        util_std = float(np.std(util_per_node))
        queue_pressure = float(np.clip(len(self.queue) / max(self.queue_limit, 1), 0.0, 1.0))
        workload_cpu_ratio, workload_mem_ratio, workload_intensity = self._workload_profile()
        return utilization, util_std, queue_pressure, workload_cpu_ratio, workload_mem_ratio, workload_intensity

    def compute_feasible_action_stats(self, job=None):
        job = self.current_job if job is None else job
        if job is None:
            return 0.0, 0.0, 0.0
        free_cpu = np.clip(self.node_capacities[:, 0] - self.node_usage[:, 0], 0.0, self.node_capacities[:, 0])
        free_mem = np.clip(self.node_capacities[:, 1] - self.node_usage[:, 1], 0.0, self.node_capacities[:, 1])
        exact_feasible = (free_cpu >= job.cpu) & (free_mem >= job.memory)
        soft_feasible = ((free_cpu + self.soft_feasibility_margin) >= job.cpu) & ((free_mem + self.soft_feasibility_margin) >= job.memory)
        scores = []
        for node_id in np.flatnonzero(soft_feasible):
            scores.append(self.compute_node_fit_score(node_id, job))
        if not scores:
            return 0.0, 1.0, 1.0
        scores = np.asarray(scores, dtype=np.float32)
        feasible_ratio = float(len(scores) / max(self.n_nodes, 1))
        best_score = float(np.min(scores))
        mean_score = float(np.mean(scores))
        return feasible_ratio, best_score, mean_score

    def compute_node_fit_score(self, node_id, job=None):
        job = self.current_job if job is None else job
        if job is None or not self._can_schedule(node_id, job):
            return 1.0
        free_cpu = self.node_capacities[node_id][0] - self.node_usage[node_id][0]
        free_mem = self.node_capacities[node_id][1] - self.node_usage[node_id][1]
        residual_cpu = abs(free_cpu - job.cpu) / max(self.node_capacities[node_id][0], 1e-8)
        residual_mem = abs(free_mem - job.memory) / max(self.node_capacities[node_id][1], 1e-8)
        dom_job = job.cpu / max(job.cpu + job.memory, 1e-8)
        dom_node = self.node_capacities[node_id][0] / max(self.node_capacities[node_id].sum(), 1e-8)
        workload_bias = abs(dom_job - dom_node)
        fragmentation = self.compute_fragmentation()
        packing_score = 0.48 * residual_cpu + 0.32 * residual_mem + 0.10 * workload_bias + 0.10 * fragmentation
        if job.cpu > job.memory:
            packing_score += 0.12 * residual_cpu
        elif job.memory > job.cpu:
            packing_score += 0.12 * residual_mem
        if free_cpu >= free_mem:
            packing_score += 0.04 * abs(dom_job - 0.65)
        else:
            packing_score += 0.04 * abs(dom_job - 0.35)
        return float(np.clip(packing_score, 0.0, 1.0))

    def _schedule_job_on_node(self, node_id, job, source="agent"):
        before_cpu = float(self.node_usage[node_id][0])
        before_mem = float(self.node_usage[node_id][1])
        self.running_jobs[node_id].append(job)
        self.node_usage[node_id][0] += job.cpu
        self.node_usage[node_id][1] += job.memory
        after_cpu = float(self.node_usage[node_id][0])
        after_mem = float(self.node_usage[node_id][1])
        assert after_cpu >= before_cpu and after_mem >= before_mem
        self._pending_jobs = max(self._pending_jobs - 1, 0)
        if source == "agent":
            self._last_scheduled_step = self.current_step
        return {
            "before_cpu": before_cpu,
            "before_mem": before_mem,
            "after_cpu": after_cpu,
            "after_mem": after_mem,
        }

    def _register_rejection(self):
        self.total_rejected_jobs += 1
        self.profile_rejected_count += 1
        self._noop_streak += 1

    def _register_invalid_action(self):
        self.profile_invalid_action_count += 1
        self._noop_streak += 1
        if self._last_action == self.n_nodes:
            self._repeat_invalid_streak += 1
        else:
            self._repeat_invalid_streak = 1
        self._last_action = self.n_nodes

    def _register_schedule(self, source):
        self.total_scheduled_jobs += 1
        if source == "agent":
            self._last_scheduled_step = self.current_step
            self._noop_streak = 0
            self._repeat_invalid_streak = 0

    def _update_step_utilization_stats(self):
        utilization, cpu_util, mem_util = self.compute_utilization()
        self._step_utilization_sum += utilization
        self._step_utilization_count += 1
        return utilization, cpu_util, mem_util

    def _track_action_behavior(self, action, valid_action_exists):
        self._valid_action_exists_count += 1
        self._valid_action_exists_sum += int(bool(valid_action_exists))
        self._action_histogram[action] += 1
        if action < self.n_nodes:
            self._node_selection_histogram[action] += 1
        if action == self.n_nodes:
            if valid_action_exists:
                self._noop_when_valid += 1
            else:
                self._noop_when_invalid_only += 1
        self._last_action = action

    def _get_valid_action_mask(self):
        mask = np.zeros(self.n_nodes + 1, dtype=bool)
        if self.current_job is None:
            mask[-1] = True
            assert mask.shape[0] == self.action_space.n
            return mask

        feasible_nodes = []
        workload_cpu_ratio, workload_mem_ratio, workload_intensity = self._workload_profile(self.current_job)
        queue_pressure = float(np.clip(len(self.queue) / max(self.queue_limit, 1), 0.0, 1.0))
        for node_id in range(self.n_nodes):
            feasible = self._can_schedule(node_id, self.current_job)
            if feasible:
                fit_score = self.compute_node_fit_score(node_id, self.current_job)
                feasible_nodes.append((fit_score, node_id))
            else:
                free_cpu = self.node_capacities[node_id][0] - self.node_usage[node_id][0]
                free_mem = self.node_capacities[node_id][1] - self.node_usage[node_id][1]
                soft_margin = self.soft_feasibility_margin * (1.0 + 0.5 * queue_pressure + 0.25 * workload_intensity)
                cpu_margin = (free_cpu + soft_margin) / max(self.node_capacities[node_id][0], 1e-8)
                mem_margin = (free_mem + soft_margin) / max(self.node_capacities[node_id][1], 1e-8)
                if cpu_margin >= self.current_job.cpu / max(self.node_capacities[node_id][0], 1e-8) and mem_margin >= self.current_job.memory / max(self.node_capacities[node_id][1], 1e-8):
                    fit_score = self.compute_node_fit_score(node_id, self.current_job)
                    affinity = abs(workload_cpu_ratio - (self.node_capacities[node_id][0] / max(self.node_capacities[node_id].sum(), 1e-8)))
                    feasible_nodes.append((fit_score + 0.10 + 0.15 * affinity, node_id))
        if feasible_nodes:
            feasible_nodes.sort(key=lambda item: item[0])
            best_score = feasible_nodes[0][0]
            fit_margin = 0.15 if self.current_job.priority >= 3 else 0.24
            dynamic_k = self.top_k_candidates + int(queue_pressure * 2.0) + int(workload_intensity * 2.0)
            top_k = int(np.clip(dynamic_k, 1, self.n_nodes))
            shortlisted = feasible_nodes[:top_k]
            for score, node_id in shortlisted:
                mask[node_id] = score <= best_score + fit_margin
            if not mask[:-1].any():
                _, best_node = min(feasible_nodes, key=lambda item: item[0])
                mask[best_node] = True
            mask[self.n_nodes] = False
        else:
            mask[self.n_nodes] = True
        assert mask.shape[0] == self.action_space.n
        assert mask.any(), "At least one valid action must exist."
        return mask

    def action_masks(self):
        mask = self._get_valid_action_mask()
        valid_count = int(mask.sum())
        mask_prob = mask.astype(np.float32) / max(valid_count, 1)
        mask_entropy = float(-np.sum(mask_prob[mask] * np.log(mask_prob[mask] + 1e-8))) if valid_count > 0 else 0.0
        self.profile_timer.add("valid_actions", valid_count)
        self.profile_timer.add("invalid_actions", int((~mask).sum()))
        self.profile_timer.add("mask_entropy", mask_entropy)
        return mask

    def set_workload_pattern(self, workload_pattern):
        self.workload_pattern = workload_pattern

    def set_curriculum_params(self, n_nodes=None, queue_limit=None, max_steps=None, workload_pattern=None):
        if n_nodes is not None and n_nodes != self.n_nodes:
            logger.warning(
                "Ignoring curriculum n_nodes change from %s to %s to keep action space fixed.",
                self.n_nodes,
                n_nodes
            )
        if queue_limit is not None:
            self.queue_limit = queue_limit
            self.queue = deque(self.queue, maxlen=self.queue_limit)
        if max_steps is not None:
            self.max_steps = max_steps
        if workload_pattern is not None:
            self.workload_pattern = workload_pattern

    # =====================================================
    # WORKLOAD GENERATION
    # =====================================================

    def _generate_job(self):

        t = self.current_step / self.max_steps

        pattern = self.workload_pattern

        if pattern == "cpu_heavy":

            cpu = np.random.uniform(0.8, 2.0)
            mem = np.random.uniform(0.1, 0.6)

        elif pattern == "memory_heavy":

            cpu = np.random.uniform(0.2, 0.7)
            mem = np.random.uniform(0.8, 2.0)

        elif pattern == "burst":

            if random.random() < 0.35:

                cpu = np.random.uniform(1.2, 2.5)
                mem = np.random.uniform(1.0, 2.0)

            else:

                cpu = np.random.uniform(0.1, 0.5)
                mem = np.random.uniform(0.1, 0.5)

        elif pattern == "periodic":

            cpu = (
                1.0
                + 0.8 * np.sin(2 * np.pi * 4 * t)
                + np.random.uniform(0.0, 0.2)
            )

            mem = (
                0.7
                + 0.3 * np.cos(2 * np.pi * 2 * t)
            )

        else:

            cpu = np.random.uniform(0.2, 1.5)
            mem = np.random.uniform(0.2, 1.5)

        duration = np.random.randint(3, 30)

        priority = np.random.randint(1, 4)

        return Job(
            cpu=max(cpu, 0.1),
            memory=max(mem, 0.1),
            duration=duration,
            remaining=duration,
            priority=priority
        )

    def _queue_job(self, job):
        if len(self.queue) < self.queue_limit:
            self.queue.append(job)
            self._pending_jobs += 1
            return True
        return False

    def _queue_waiting_time_step(self):
        for queued_job in self.queue:
            queued_job.waiting_time += 1
            self.total_waiting_time += 1

    def _record_profile_summary(self):
        if not DEBUG_PROFILING:
            return
        summary = self.profile_timer.summary()
        if summary:
            logger.info("Profile summary | %s", summary)

    # =====================================================
    # RESOURCE RELEASE
    # =====================================================

    def _update_running_jobs(self):
        update_start = time.perf_counter() if DEBUG_PROFILING else None
        completed = 0

        for node_id in range(self.n_nodes):

            remaining_jobs = []

            for job in self.running_jobs[node_id]:

                job.remaining -= 1

                if job.remaining <= 0:

                    self.node_usage[node_id][0] -= job.cpu
                    self.node_usage[node_id][1] -= job.memory

                    completed += 1

                else:

                    remaining_jobs.append(job)

            self.running_jobs[node_id] = remaining_jobs

        if DEBUG_PROFILING and update_start is not None:
            duration = time.perf_counter() - update_start
            self.profile_update_running_jobs_time += duration
            self.profile_timer.add("update_running_jobs", duration)
        return completed

    # =====================================================
    # VALIDATION
    # =====================================================

    def _can_schedule(self, node_id, job):
        can_start = time.perf_counter() if DEBUG_PROFILING else None
        future_cpu = (
            self.node_usage[node_id][0]
            + job.cpu
        )

        future_mem = (
            self.node_usage[node_id][1]
            + job.memory
        )

        result = (
            future_cpu <= self.node_capacities[node_id][0]
            and
            future_mem <= self.node_capacities[node_id][1]
        )
        if DEBUG_PROFILING and can_start is not None:
            duration = time.perf_counter() - can_start
            self.profile_can_schedule_time += duration
            self.profile_timer.add("can_schedule", duration)
        return result

    # =====================================================
    # OBSERVATION
    # =====================================================

    def _get_obs(self):
        obs_start = time.perf_counter()
        obs = np.empty(self.observation_space.shape[0], dtype=np.float32)
        index = 0
        capacities = self.node_capacities
        usage = self.node_usage
        util_ratio = np.clip(usage / np.maximum(capacities, 1e-8), 0.0, 1.0)
        util_per_node = np.mean(util_ratio, axis=1)
        util_mean = float(np.mean(util_per_node))
        util_std = float(np.std(util_per_node))
        util_min = float(np.min(util_per_node))
        util_max = float(np.max(util_per_node))
        cluster_imbalance = float(np.var(util_per_node))
        recent_rej = float(self._recent_rejection_rate)
        recent_invalid = float(self._recent_invalid_rate)
        recent_util = float(self._recent_utilization)
        workload_cpu_ratio, workload_mem_ratio, workload_intensity = self._workload_profile()

        for node_id in range(self.n_nodes):
            cpu_cap = capacities[node_id, 0]
            mem_cap = capacities[node_id, 1]
            cpu_use = usage[node_id, 0]
            mem_use = usage[node_id, 1]
            free_cpu = max(cpu_cap - cpu_use, 0.0)
            free_mem = max(mem_cap - mem_use, 0.0)
            cpu_util = cpu_use / max(cpu_cap, 1e-8)
            mem_util = mem_use / max(mem_cap, 1e-8)
            frag = abs(free_cpu - free_mem) / max(cpu_cap + mem_cap, 1e-8)
            active_jobs = len(self.running_jobs[node_id]) / max(self.queue_limit, 1)
            dom_type = 0.5 + 0.5 * np.clip(cpu_util - mem_util, -1.0, 1.0)

            obs[index] = free_cpu / max(cpu_cap, 1e-8)
            obs[index + 1] = free_mem / max(mem_cap, 1e-8)
            obs[index + 2] = cpu_util
            obs[index + 3] = mem_util
            obs[index + 4] = np.clip(frag, 0.0, 1.0)
            obs[index + 5] = np.clip(active_jobs, 0.0, 1.0)
            obs[index + 6] = np.clip(dom_type, 0.0, 1.0)
            index += 7

        total_free_cpu = float(np.sum(np.clip(capacities[:, 0] - usage[:, 0], 0.0, capacities[:, 0])))
        total_free_mem = float(np.sum(np.clip(capacities[:, 1] - usage[:, 1], 0.0, capacities[:, 1])))
        utilization, _, _ = self.compute_utilization()
        avg_wait, oldest_wait, pending_cpu, pending_mem = self.compute_queue_stats()
        frag_score = self.compute_fragmentation()
        feasible_ratio, best_fit_score, mean_fit_score = self.compute_feasible_action_stats(self.current_job)
        exact_feasible_ratio = float(self._exact_feasible_count / max(self.n_nodes, 1)) if hasattr(self, "_exact_feasible_count") else feasible_ratio
        current_job = self.current_job
        if current_job is not None:
            obs[index] = current_job.cpu / 3.0
            obs[index + 1] = current_job.memory / 3.0
            obs[index + 2] = current_job.duration / self._max_duration
            obs[index + 3] = (current_job.priority - 1) / 2.0
            obs[index + 4] = current_job.waiting_time / max(self.max_steps, 1)
            obs[index + 5] = workload_cpu_ratio
        else:
            obs[index:index + 6] = 0.0
        index += 6

        obs[index] = self._scale_queue_size()
        obs[index + 1] = avg_wait
        obs[index + 2] = oldest_wait
        obs[index + 3] = np.clip((pending_cpu + pending_mem) / 2.0, 0.0, 1.0)
        obs[index + 4] = np.clip(frag_score, 0.0, 1.0)
        obs[index + 5] = np.clip(cluster_imbalance, 0.0, 1.0)
        obs[index + 6] = np.clip(total_free_cpu / max(np.sum(capacities[:, 0]), 1e-8), 0.0, 1.0)
        obs[index + 7] = np.clip(total_free_mem / max(np.sum(capacities[:, 1]), 1e-8), 0.0, 1.0)
        obs[index + 8] = np.clip(feasible_ratio, 0.0, 1.0)
        obs[index + 9] = np.clip(best_fit_score, 0.0, 1.0)
        obs[index + 10] = np.clip(mean_fit_score, 0.0, 1.0)
        obs[index + 11] = np.clip(util_mean, 0.0, 1.0)
        obs[index + 12] = np.clip(util_std, 0.0, 1.0)
        obs[index + 13] = np.clip(util_min, 0.0, 1.0)
        obs[index + 14] = np.clip(util_max, 0.0, 1.0)
        obs[index + 15] = np.clip(recent_rej, 0.0, 1.0)
        obs[index + 16] = np.clip(recent_invalid, 0.0, 1.0)
        obs[index + 17] = np.clip(recent_util, 0.0, 1.0)
        obs[index + 18] = np.clip(workload_mem_ratio, 0.0, 1.0)
        obs[index + 19] = np.clip(workload_intensity, 0.0, 1.0)

        assert len(obs) == self.observation_space.shape[0]
        assert np.all(np.isfinite(obs))
        assert obs.shape == self.observation_space.shape
        obs_duration = time.perf_counter() - obs_start
        self.profile_obs_time += obs_duration
        self.profile_obs_calls += 1
        if DEBUG_PROFILING:
            self.profile_timer.add("get_obs", obs_duration)
        return obs

    # =====================================================
    # REWARD
    # =====================================================

    def _calculate_reward(
        self,
        scheduled,
        rejected,
        overload,
        invalid_action,
        direct_agent_schedules,
        retry_schedules,
        fallback_schedules,
        completed,
        action_taken=None,
        valid_action_exists=False,
    ):
        reward_start = time.perf_counter() if DEBUG_PROFILING else None
        if DEBUG_PROFILING:
            _ts_log("reward_calc_start")
        reward = 0.0
        reward_components = {}

        # Reward must be causally tied to PPO-driven scheduling.
        reward_components["direct_agent_schedules"] = direct_agent_schedules * self.reward_weights["direct_agent_schedules"]
        reward_components["retry_schedules"] = retry_schedules * self.reward_weights["retry_schedules"]
        reward_components["fallback_schedules"] = fallback_schedules * self.reward_weights["fallback_schedules"]
        reward_components["completed"] = completed * self.reward_weights["completed"]
        reward += sum(reward_components.values())

        # Utilization reward.
        utilization, _, _ = self.compute_utilization()

        utilization_delta = utilization - self._prev_utilization
        reward_components["utilization"] = utilization * self.reward_weights["utilization"]
        reward_components["utilization_delta"] = max(utilization_delta, 0.0) * self.reward_weights["utilization_delta"]
        reward_components["active_nodes"] = np.sum(np.sum(self.node_usage, axis=1) > 0) * self.reward_weights["active_nodes"]
        reward += reward_components["utilization"] + reward_components["utilization_delta"] + reward_components["active_nodes"]

        cpu_var = np.var(
            self.node_usage[:, 0]
            /
            self.node_capacities[:, 0]
        )

        mem_var = np.var(
            self.node_usage[:, 1]
            /
            self.node_capacities[:, 1]
        )

        fragmentation = self.compute_fragmentation()
        reward_components["fragmentation"] = -(cpu_var + mem_var) * 0.18 - fragmentation * 0.22 - self._recent_fragmentation * 0.12
        reward_components["rejected"] = rejected * self.reward_weights["rejected"]
        reward_components["overload"] = overload * self.reward_weights["overload"]
        reward_components["invalid_action"] = invalid_action * self.reward_weights["invalid_action"]
        reward_components["queue_penalty"] = -len(self.queue) * abs(self.reward_weights["queue_penalty"])
        avg_wait, oldest_wait, _, _ = self.compute_queue_stats()
        reward_components["queue_latency"] = -(avg_wait * 0.10 + oldest_wait * 0.15)
        reward += reward_components["fragmentation"] + reward_components["rejected"] + reward_components["overload"] + reward_components["invalid_action"] + reward_components["queue_penalty"]
        reward += reward_components["queue_latency"]

        active_nodes = np.sum(
            np.sum(self.node_usage, axis=1) > 0
        )

        reward_components["balance"] = active_nodes * self.reward_weights["balance"]
        reward += reward_components["balance"]
        reward_components["future_capacity"] = -(self._pending_jobs / max(self.queue_limit, 1)) * 0.05
        reward += reward_components["future_capacity"]

        noop_taken = int(action_taken == self.n_nodes) if action_taken is not None else 0
        if direct_agent_schedules == 0:
            reward_components["no_direct_schedule"] = self.reward_weights["no_direct_schedule"]
            reward += reward_components["no_direct_schedule"]
        if noop_taken and valid_action_exists:
            reward_components["noop_when_valid"] = self.reward_weights["noop_when_valid"]
            reward += reward_components["noop_when_valid"]
        elif noop_taken and not valid_action_exists:
            reward_components["noop_when_invalid_only"] = self.reward_weights["noop_when_invalid_only"]
            reward += reward_components["noop_when_invalid_only"]
        if valid_action_exists:
            reward_components["valid_action_exists_bonus"] = self.reward_weights["valid_action_exists_bonus"]
            reward += reward_components["valid_action_exists_bonus"]
        if completed == 0 and self.current_step > 20:
            reward_components["no_completion"] = self.reward_weights["no_completion"]
            reward += reward_components["no_completion"]
        if utilization < 0.05 and direct_agent_schedules == 0:
            reward_components["low_util_collapse"] = self.reward_weights["low_util_collapse"]
            reward += reward_components["low_util_collapse"]
        if self._noop_streak >= 10:
            reward_components["noop_streak"] = self.reward_weights["noop_streak"]
            reward += reward_components["noop_streak"]

        if direct_agent_schedules > 0 and completed > 0:
            reward_components["success_bonus"] = self.reward_weights["success_bonus"]
            reward += reward_components["success_bonus"]

        expert_best_fit = self.heuristic_action("best_fit")
        expert_sjf = self.heuristic_action("shortest_job_first")
        if action_taken is not None and action_taken in (expert_best_fit, expert_sjf) and action_taken != self.n_nodes:
            reward_components["expert_match"] = self.reward_weights["expert_match"]
            reward += reward_components["expert_match"]
        if action_taken is not None and action_taken != self.n_nodes and valid_action_exists:
            chosen_fit = self.compute_node_fit_score(action_taken)
            best_fit_reward = max(0.0, 1.0 - chosen_fit)
            reward_components["packing_quality"] = 0.40 * best_fit_reward
            reward += reward_components["packing_quality"]
            job = self.current_job
            if job is not None:
                workload_cpu_ratio, workload_mem_ratio, _ = self._workload_profile(job)
                node_dom = self.node_capacities[action_taken][0] / max(self.node_capacities[action_taken].sum(), 1e-8)
                affinity = 1.0 - abs(workload_cpu_ratio - node_dom)
                reward_components["workload_affinity"] = 0.12 * np.clip(affinity, 0.0, 1.0)
                reward += reward_components["workload_affinity"]
        if self._repeat_invalid_streak >= 2:
            reward_components["repeat_invalid"] = -0.15 * self._repeat_invalid_streak
            reward += reward_components["repeat_invalid"]

        reward = np.clip(reward, -2.0, 4.0)

        self._prev_utilization = utilization
        self._reward_ema = self._reward_ema_beta * self._reward_ema + (1.0 - self._reward_ema_beta) * float(reward)
        reward = float(reward)
        self._last_reward_components = reward_components
        if DEBUG_PROFILING and reward_start is not None:
            duration = time.perf_counter() - reward_start
            self.profile_reward_time += duration
            self.profile_timer.add("reward_calc", duration)
            _ts_log(f"reward_calc_end duration={duration * 1000.0:.3f}ms")
        return reward

    # =====================================================
    # RESET
    # =====================================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        self.node_usage = np.zeros(
            (self.n_nodes, 2),
            dtype=np.float32
        )

        self.running_jobs = [
            [] for _ in range(self.n_nodes)
        ]

        self.queue.clear()

        self.current_job = self._generate_job()

        self.total_completed_jobs = 0
        self.total_rejected_jobs = 0
        self.total_scheduled_jobs = 0
        self.total_waiting_time = 0
        self._prev_utilization = 0.0
        self._noop_streak = 0
        self._last_scheduled_step = -1
        self._pending_jobs = 0
        self._recent_utilization = 0.0
        self._recent_rejection_rate = 0.0
        self._recent_invalid_rate = 0.0
        self._recent_fragmentation = 0.0

        return self._get_obs(), {}

    # =====================================================
    # STEP
    # =====================================================

    def step(self, action):
        step_start = time.perf_counter()
        if DEBUG_PROFILING:
            _ts_log("step_start")

        self.current_step += 1
        self._queue_waiting_time_step()

        scheduled = 0
        rejected = 0
        overload = 0
        invalid_action = 0
        direct_agent_schedules = 0
        retry_schedules = 0
        fallback_schedules = 0

        # -------------------------------------------------
        # Release completed jobs
        # -------------------------------------------------

        completed = self._update_running_jobs()

        self.total_completed_jobs += completed

        # -------------------------------------------------
        # Current job
        # -------------------------------------------------

        job = self.current_job

        raw_action = int(action)
        action = raw_action
        valid_mask = self._get_valid_action_mask()
        valid_action_exists = bool(valid_mask[:-1].any())
        self._track_action_behavior(action if action < self.action_space.n else self.n_nodes, valid_action_exists)
        if not valid_mask[:-1].any():
            self.profile_saturation_count += 1
        if not valid_mask[action]:
            action = self.n_nodes
            invalid_action = 1
            self._register_invalid_action()

        # Reject action
        if action == self.n_nodes:

            rejected = 1
            self._register_rejection()

        else:

            node_id = int(action)

            if self._can_schedule(node_id, job):
                scheduled = 1
                direct_agent_schedules += 1
                self._register_schedule("agent")
                schedule_meta = self._schedule_job_on_node(node_id, job, source="agent")
                if DEBUG_PROFILING:
                    _ts_log(
                        f"agent_schedule raw={raw_action} node={node_id} "
                        f"before=({schedule_meta['before_cpu']:.3f},{schedule_meta['before_mem']:.3f}) "
                        f"after=({schedule_meta['after_cpu']:.3f},{schedule_meta['after_mem']:.3f})"
                    )

            else:

                overload = 1
                self.profile_overload_count += 1

                # Queue fallback
                if not self._queue_job(job):
                    rejected = 1
                    self._register_rejection()
                else:
                    self.profile_fallback_count += 1
                    fallback_schedules += 1
                self._noop_streak += 1

        # -------------------------------------------------
        # Queue retry scheduling
        # -------------------------------------------------

        queue_retry_start = time.perf_counter() if DEBUG_PROFILING else None
        if DEBUG_PROFILING:
            _ts_log("queue_retry_start")
        if len(self.queue) > 0:
            queued_jobs = list(self.queue)
            queue_size = len(queued_jobs)
            retry_limit = 3 if queue_size > 3 else queue_size
            for queue_index in range(retry_limit):
                queued_job = queued_jobs[queue_index]
                best_node = -1
                best_score = np.inf

                for node_id in range(self.n_nodes):
                    if self._can_schedule(node_id, queued_job):
                        free_cpu = self.node_capacities[node_id][0] - self.node_usage[node_id][0]
                        free_mem = self.node_capacities[node_id][1] - self.node_usage[node_id][1]
                        score = free_cpu + free_mem - (queued_job.waiting_time * 0.05)
                        if score < best_score:
                            best_score = score
                            best_node = node_id

                if best_node >= 0:
                    schedule_meta = self._schedule_job_on_node(best_node, queued_job, source="retry")
                    self.queue.remove(queued_job)
                    queued_job.waiting_time = 0
                    scheduled += 1
                    self._register_schedule("retry")
                    self.profile_retry_success += 1
                    self.profile_best_fit_count += 1
                    retry_schedules += 1
                    if DEBUG_PROFILING:
                        _ts_log(
                            f"retry_schedule node={best_node} "
                            f"before=({schedule_meta['before_cpu']:.3f},{schedule_meta['before_mem']:.3f}) "
                            f"after=({schedule_meta['after_cpu']:.3f},{schedule_meta['after_mem']:.3f})"
                        )
                else:
                    self.profile_retry_failure += 1
                    break

        if DEBUG_PROFILING and queue_retry_start is not None:
            duration = time.perf_counter() - queue_retry_start
            self.profile_queue_retry_time += duration
            self.profile_timer.add("queue_retry", duration)
            _ts_log(f"queue_retry_end duration={duration * 1000.0:.3f}ms")

        # -------------------------------------------------
        # Generate next job
        # -------------------------------------------------

        self.current_job = self._generate_job()

        # -------------------------------------------------
        # Reward
        # -------------------------------------------------

        reward = self._calculate_reward(
            scheduled,
            rejected,
            overload,
            invalid_action,
            direct_agent_schedules,
            retry_schedules,
            fallback_schedules,
            completed,
            action_taken=action,
            valid_action_exists=valid_action_exists,
        )

        # -------------------------------------------------
        # Termination
        # -------------------------------------------------

        terminated = (
            self.current_step >= self.max_steps
        )

        truncated = False

        utilization, cpu_util, mem_util = self._update_step_utilization_stats()
        assert 0.0 <= utilization <= 1.0
        assert self.total_scheduled_jobs >= self.total_completed_jobs
        self._recent_utilization = 0.9 * self._recent_utilization + 0.1 * utilization
        self._recent_rejection_rate = 0.9 * self._recent_rejection_rate + 0.1 * float(rejected > 0 or overload > 0)
        self._recent_invalid_rate = 0.9 * self._recent_invalid_rate + 0.1 * float(invalid_action > 0)
        self._recent_fragmentation = 0.9 * self._recent_fragmentation + 0.1 * self.compute_fragmentation()

        step_duration = time.perf_counter() - step_start
        self.profile_step_time += step_duration
        self.profile_step_calls += 1
        self.profile_timer.add("env_step", step_duration)
        if DEBUG_PROFILING and self.profile_step_calls % 1000 == 0:
            self._record_profile_summary()

        # -------------------------------------------------
        # Info
        # -------------------------------------------------

        info = {
            "scheduled": scheduled,
            "direct_agent_schedules": direct_agent_schedules,
            "retry_schedules": retry_schedules,
            "fallback_schedules": fallback_schedules,
            "completed": completed,
            "rejected": rejected,
            "overload": overload,
            "invalid_action": invalid_action,
            "noop_streak": self._noop_streak,
            "queue_size": len(self.queue),
            "active_nodes": int(np.sum(np.sum(self.node_usage, axis=1) > 0)),
            "pending_jobs": self._pending_jobs,
        }
        action_mask = self._get_valid_action_mask()
        info.update({
            "avg_cpu_util": cpu_util,
            "avg_mem_util": mem_util,
            "utilization": utilization,
            "step_utilization": float(self._step_utilization_sum / max(self._step_utilization_count, 1)),
            "total_completed_jobs": self.total_completed_jobs,
            "total_rejected_jobs": self.total_rejected_jobs,
            "total_scheduled_jobs": self.total_scheduled_jobs,
            "mean_waiting_time": float(np.mean([job.waiting_time for job in self.queue])) if len(self.queue) else 0.0,
            "action_mask": action_mask.astype(np.int8),
            "reward_components": self._last_reward_components,
            "valid_action_count": int(action_mask.sum()),
            "invalid_action_count": int((~action_mask).sum()),
            "masked_action_ratio": float((~action_mask).sum() / max(self.action_space.n, 1)),
            "valid_action_exists": valid_action_exists,
            "noop_when_valid": self._noop_when_valid,
            "noop_when_invalid_only": self._noop_when_invalid_only,
            "action_histogram": self._action_histogram.copy(),
            "node_selection_histogram": self._node_selection_histogram.copy(),
            "candidate_action_ratio": float(np.sum(action_mask[:-1]) / max(self.n_nodes, 1)),
            "mask_entropy": float(-(np.mean(action_mask[:-1].astype(np.float32)) * np.log(np.mean(action_mask[:-1].astype(np.float32)) + 1e-8))) if self.n_nodes > 0 else 0.0,
            "feasible_action_ratio": float(np.sum(action_mask[:-1]) / max(self.n_nodes, 1)),
            "exact_feasible_action_ratio": float(np.sum([self._can_schedule(i, job) for i in range(self.n_nodes)]) / max(self.n_nodes, 1)),
            "repeat_invalid_streak": self._repeat_invalid_streak,
        })

        return (
            self._get_obs(),
            reward,
            terminated,
            truncated,
            info
        )

    # =====================================================
    # RENDER
    # =====================================================

    def render(self):

        cpu_util = np.mean(
            self.node_usage[:, 0]
            /
            self.node_capacities[:, 0]
        )

        mem_util = np.mean(
            self.node_usage[:, 1]
            /
            self.node_capacities[:, 1]
        )

        logger.info(
            f"Step={self.current_step} | "
            f"Queue={len(self.queue)} | "
            f"CPU={cpu_util:.2f} | "
            f"MEM={mem_util:.2f}"
        )

    def get_metrics(self):
        utilization, cpu_util, mem_util = self.compute_utilization()
        rejection_rate = self.total_rejected_jobs / max(self.total_scheduled_jobs + self.total_rejected_jobs, 1)
        feasible_ratio, best_fit_score, mean_fit_score = self.compute_feasible_action_stats()
        exact_feasible_ratio = float(np.sum([self._can_schedule(i, self.current_job) if self.current_job is not None else False for i in range(self.n_nodes)]) / max(self.n_nodes, 1))
        active_nodes = int(np.sum(np.sum(self.node_usage, axis=1) > 0))
        return {
            "utilization": utilization,
            "cpu_util": cpu_util,
            "mem_util": mem_util,
            "rejection_rate": float(rejection_rate),
            "queue_size": len(self.queue),
            "completed_jobs": self.total_completed_jobs,
            "step_utilization": float(self._step_utilization_sum / max(self._step_utilization_count, 1)),
            "valid_action_exists_ratio": float(self._valid_action_exists_sum / max(self._valid_action_exists_count, 1)),
            "noop_when_valid": int(self._noop_when_valid),
            "noop_when_invalid_only": int(self._noop_when_invalid_only),
            "fragmentation": float(self.compute_fragmentation()),
            "feasible_action_ratio": feasible_ratio,
            "exact_feasible_action_ratio": exact_feasible_ratio,
            "best_fit_score": best_fit_score,
            "mean_fit_score": mean_fit_score,
            "mask_entropy": float(np.log(max(self._valid_action_exists_count, 1))) if self._valid_action_exists_count else 0.0,
            "active_nodes": active_nodes,
            "noop_streak": int(self._noop_streak),
            "repeat_invalid_streak": int(self._repeat_invalid_streak),
            "recent_utilization": float(self._recent_utilization),
            "recent_rejection_rate": float(self._recent_rejection_rate),
            "recent_invalid_rate": float(self._recent_invalid_rate),
            "recent_fragmentation": float(self._recent_fragmentation),
            "reward_ema": float(self._reward_ema),
        }

    def get_profiling_stats(self):
        obs_avg = self.profile_obs_time / max(self.profile_obs_calls, 1)
        step_avg = self.profile_step_time / max(self.profile_step_calls, 1)
        return {
            "step_avg_ms": step_avg * 1000.0,
            "obs_avg_ms": obs_avg * 1000.0,
            "update_running_jobs_ms": (self.profile_update_running_jobs_time / max(self.profile_step_calls, 1)) * 1000.0,
            "can_schedule_ms": (self.profile_can_schedule_time / max(self.profile_step_calls, 1)) * 1000.0,
            "queue_retry_ms": (self.profile_queue_retry_time / max(self.profile_step_calls, 1)) * 1000.0,
            "reward_calc_ms": (self.profile_reward_time / max(self.profile_step_calls, 1)) * 1000.0,
            "step_calls": self.profile_step_calls,
            "obs_calls": self.profile_obs_calls,
            "fallback_count": self.profile_fallback_count,
            "overload_count": self.profile_overload_count,
            "rejected_count": self.profile_rejected_count,
            "retry_success": self.profile_retry_success,
            "retry_failure": self.profile_retry_failure,
            "best_fit_count": self.profile_best_fit_count,
            "saturation_count": self.profile_saturation_count
        }

    def heuristic_action(self, strategy="first_fit"):
        job = self.current_job
        if job is None:
            return self.n_nodes

        valid_nodes = []
        for node_id in range(self.n_nodes):
            if self._can_schedule(node_id, job):
                free_cpu = self.node_capacities[node_id][0] - self.node_usage[node_id][0]
                free_mem = self.node_capacities[node_id][1] - self.node_usage[node_id][1]
                free_total = free_cpu + free_mem
                valid_nodes.append((free_total, node_id))

        if not valid_nodes:
            return self.n_nodes

        if strategy == "first_fit":
            return valid_nodes[0][1]
        if strategy == "best_fit":
            if job.cpu >= job.memory:
                return min(valid_nodes, key=lambda item: (self.compute_node_fit_score(item[1], job), item[0]))[1]
            return min(valid_nodes, key=lambda item: (self.compute_node_fit_score(item[1], job), item[0]))[1]
        if strategy == "least_loaded":
            return max(valid_nodes, key=lambda item: item[0])[1]
        if strategy == "shortest_job_first":
            return min(valid_nodes, key=lambda item: (job.duration, self.compute_node_fit_score(item[1], job)))[1]
        return valid_nodes[0][1]

# =========================================================
# HEURISTIC BASELINES
# =========================================================

class FirstFitScheduler:

    def __init__(self, env):

        self.env = env

    def predict(self, obs):

        job = self.env.current_job

        for node_id in range(self.env.n_nodes):

            if self.env._can_schedule(
                node_id,
                job
            ):

                return node_id

        return self.env.n_nodes


class RoundRobinScheduler:

    def __init__(self, env):

        self.env = env
        self.current = -1

    def predict(self, obs):

        job = self.env.current_job

        for _ in range(self.env.n_nodes):

            self.current = (
                self.current + 1
            ) % self.env.n_nodes

            if self.env._can_schedule(
                self.current,
                job
            ):

                return self.current

        return self.env.n_nodes


class BestFitScheduler:

    def __init__(self, env):

        self.env = env

    def predict(self, obs):
        return self.env.heuristic_action("best_fit")


class LeastLoadedScheduler:

    def __init__(self, env):

        self.env = env

    def predict(self, obs):
        return self.env.heuristic_action("least_loaded")


class ShortestJobFirstScheduler:

    def __init__(self, env):

        self.env = env

    def predict(self, obs):
        return self.env.heuristic_action("shortest_job_first")


class BackfillingScheduler:

    def __init__(self, env):

        self.env = env

    def predict(self, obs):
        return self.env.heuristic_action("best_fit")


class DRFScheduler:

    def __init__(self, env):

        self.env = env

    def predict(self, obs):
        job = self.env.current_job
        best_node = self.env.n_nodes
        best_share = np.inf
        if job is None:
            return best_node
        for node_id in range(self.env.n_nodes):
            if self.env._can_schedule(node_id, job):
                cpu_share = (self.env.node_usage[node_id][0] + job.cpu) / max(self.env.node_capacities[node_id][0], 1e-8)
                mem_share = (self.env.node_usage[node_id][1] + job.memory) / max(self.env.node_capacities[node_id][1], 1e-8)
                dom = max(cpu_share, mem_share)
                if dom < best_share:
                    best_share = dom
                    best_node = node_id
        return best_node

# =========================================================
# EVALUATION
# =========================================================

def evaluate_policy(policy, env, episodes=5):
    rewards = []
    episode_metrics = []
    action_stats = {
        "reject_actions": 0,
        "node_actions": 0,
        "invalid_actions": 0,
        "per_node": {},
    }
    behavior_totals = {
        "scheduled_jobs": 0,
        "direct_agent_schedules": 0,
        "retry_schedules": 0,
        "fallback_schedules": 0,
        "completed_jobs": 0,
        "rejected_jobs": 0,
        "overload_events": 0,
        "active_nodes": 0,
        "invalid_actions": 0,
        "reject_actions": 0,
        "noop_streak_sum": 0,
        "steps": 0,
        "noop_when_valid": 0,
        "noop_when_invalid_only": 0,
        "valid_action_exists_sum": 0,
        "valid_action_exists_count": 0,
    }
    is_vec_env = hasattr(env, "num_envs")
    is_maskable_policy = "maskable" in policy.__class__.__name__.lower()
    reject_action = None
    if is_vec_env:
        try:
            reject_action = safe_env_method(env, "action_space").n - 1
        except Exception:
            reject_action = None
    else:
        reject_action = env.action_space.n - 1

    def _reset_compat(environment):
        result = environment.reset()
        if is_vec_env:
            return result, {}
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], result[1]
        return result, {}

    def _step_compat(environment, action):
        if is_vec_env:
            vec_action = np.array([action], dtype=np.int64)
            obs, step_rewards, dones, infos = environment.step(vec_action)
            return obs, step_rewards, dones, infos
        result = environment.step(action)
        if isinstance(result, tuple) and len(result) == 5:
            return result
        if isinstance(result, tuple) and len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info
        raise ValueError("Unsupported environment step() return format.")

    def _get_action_mask(environment):
        try:
            if hasattr(environment, "num_envs"):
                mask_list = safe_env_method(environment, "action_masks")
                if isinstance(mask_list, np.ndarray):
                    mask_array = np.asarray(mask_list, dtype=bool)
                    if mask_array.ndim == 1:
                        return mask_array.reshape(1, -1)
                    return mask_array
                if isinstance(mask_list, list):
                    if len(mask_list) == 1 and isinstance(mask_list[0], np.ndarray):
                        return np.asarray(mask_list[0], dtype=bool).reshape(1, -1)
                    return np.stack([np.asarray(mask, dtype=bool) for mask in mask_list], axis=0)
                if get_action_masks is not None:
                    mask_array = np.asarray(get_action_masks(environment), dtype=bool)
                    if mask_array.ndim == 1:
                        return mask_array.reshape(1, -1)
                    return mask_array
            mask = environment.action_masks()
            mask_array = np.asarray(mask, dtype=bool)
            if mask_array.ndim == 1:
                return mask_array.reshape(1, -1)
            return mask_array
        except Exception:
            return None

    for episode in range(episodes):
        obs, _ = _reset_compat(env)

        done = False

        total_reward = 0

        lstm_states = None

        episode_starts = np.ones((1,), dtype=bool)

        while not done:

            # -------------------------------------------------
            # RL policy
            # -------------------------------------------------

            if hasattr(policy, "policy"):
                action_mask = _get_action_mask(env) if is_maskable_policy else None

                predict_kwargs = dict(
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True,
                )
                if action_mask is not None:
                    predict_kwargs["action_masks"] = action_mask
                action, lstm_states = policy.predict(
                    obs,
                    **predict_kwargs
                )

                if isinstance(action, np.ndarray):

                    action = int(action.item())

            # -------------------------------------------------
            # Heuristic
            # -------------------------------------------------

            else:

                action = policy.predict(obs)

            action_int = int(action.item() if isinstance(action, np.ndarray) else action)

            if reject_action is not None and action_int == reject_action:
                action_stats["reject_actions"] += 1
                behavior_totals["reject_actions"] += 1
            else:
                action_stats["node_actions"] += 1
                action_stats["per_node"][action_int] = action_stats["per_node"].get(action_int, 0) + 1

            if is_vec_env:
                obs, step_rewards, dones, infos = _step_compat(env, action)
                reward = float(step_rewards[0])
                done = bool(dones[0])
                info = infos[0]
                invalid_action_flag = bool(info[0].get("invalid_action", 0)) if isinstance(info, list) else bool(info.get("invalid_action", 0))
            else:
                obs, reward, term, trunc, info = _step_compat(env, action)

                if isinstance(reward, np.ndarray):
                    reward = float(reward.reshape(-1)[0])
                if isinstance(term, np.ndarray):
                    done = bool(term.reshape(-1)[0] or trunc.reshape(-1)[0])
                else:
                    done = bool(term or trunc)
                invalid_action_flag = bool(info.get("invalid_action", 0))
                if info.get("action_mask") is not None and 0 <= action_int < len(info["action_mask"]) and not bool(info["action_mask"][action_int]):
                    invalid_action_flag = True

            episode_starts = np.array([done], dtype=bool)

            total_reward += reward
            behavior_totals["steps"] += 1
            behavior_totals["scheduled_jobs"] += int(info.get("scheduled", 0))
            behavior_totals["direct_agent_schedules"] += int(info.get("direct_agent_schedules", 0))
            behavior_totals["retry_schedules"] += int(info.get("retry_schedules", 0))
            behavior_totals["fallback_schedules"] += int(info.get("fallback_schedules", 0))
            behavior_totals["completed_jobs"] += int(info.get("completed", 0))
            behavior_totals["rejected_jobs"] += int(info.get("rejected", 0))
            behavior_totals["overload_events"] += int(info.get("overload", 0))
            behavior_totals["active_nodes"] += int(info.get("active_nodes", 0))
            behavior_totals["invalid_actions"] += int(invalid_action_flag)
            behavior_totals["noop_streak_sum"] += int(info.get("noop_streak", 0))
            behavior_totals["noop_when_valid"] += int(info.get("noop_when_valid", 0))
            behavior_totals["noop_when_invalid_only"] += int(info.get("noop_when_invalid_only", 0))
            behavior_totals["valid_action_exists_sum"] += int(bool(info.get("valid_action_exists", False)))
            behavior_totals["valid_action_exists_count"] += 1
            if invalid_action_flag:
                action_stats["invalid_actions"] += 1

        rewards.append(total_reward)
        episode_metrics.append(safe_env_method(env, "get_metrics"))

    summary = {
        "episode_metrics": episode_metrics,
        "rewards": rewards,
        "action_stats": action_stats,
        "behavior_totals": behavior_totals,
        "reward_mean": float(np.mean(rewards)) if rewards else 0.0,
        "reward_std": float(np.std(rewards, ddof=0)) if rewards else 0.0,
        "episode_count": episodes,
    }
    return summary["reward_mean"], summary


def make_vec_env(workload_pattern="mixed", n_envs=4):
    def make_env(rank):
        def _init():
            env = AdvancedSchedulingEnv(workload_pattern=workload_pattern)
            return Monitor(env)
        return _init

    env_fns = [make_env(i) for i in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)

    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0
    )
    return vec_env


def make_eval_env(workload_pattern="mixed", n_envs=1):
    def _init():
        return Monitor(AdvancedSchedulingEnv(workload_pattern=workload_pattern))

    eval_env = DummyVecEnv([_init for _ in range(n_envs)])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0
    )
    eval_env.training = False
    eval_env.norm_reward = False
    return eval_env


def parse_cli_args():
    parser = argparse.ArgumentParser(description="RL scheduler training")
    parser.add_argument("--total-timesteps", type=int, default=80_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def summarize_evaluation(df):
    action_stats = df.get("action_stats", {})
    behavior_totals = df.get("behavior_totals", {})
    steps = max(int(behavior_totals.get("steps", 0)), 1)
    episode_metrics = df.get("episode_metrics", [])
    scheduled = int(behavior_totals.get("scheduled_jobs", 0))
    direct_agent_schedules = int(behavior_totals.get("direct_agent_schedules", 0))
    completed = int(behavior_totals.get("completed_jobs", 0))
    utilization = float(np.mean([m.get("step_utilization", m.get("utilization", 0.0)) for m in episode_metrics])) if episode_metrics else 0.0
    queue_size = float(np.mean([m.get("queue_size", 0.0) for m in episode_metrics])) if episode_metrics else 0.0
    scheduled_any = direct_agent_schedules > 0
    collapse_detected = (direct_agent_schedules <= 0) and (completed <= 0) and (utilization <= 0.01)
    return {
        "mean_reward": float(df.get("reward_mean", 0.0)),
        "std_reward": float(df.get("reward_std", 0.0)),
        "mean_queue_size": queue_size,
        "rejection_rate": float(behavior_totals.get("rejected_jobs", 0) / max(behavior_totals.get("rejected_jobs", 0) + behavior_totals.get("direct_agent_schedules", 0), 1)),
        "utilization": utilization,
        "scheduling_success_rate": float(scheduled / max(scheduled + int(behavior_totals.get("rejected_jobs", 0)), 1)),
        "overload_frequency": float(behavior_totals.get("overload_events", 0) / steps),
        "reject_action_rate": float(action_stats.get("reject_actions", 0) / max(action_stats.get("reject_actions", 0) + action_stats.get("node_actions", 0), 1)),
        "invalid_action_rate": float(action_stats.get("invalid_actions", 0) / max(action_stats.get("reject_actions", 0) + action_stats.get("node_actions", 0), 1)),
        "avg_scheduled_jobs": float(scheduled / max(df.get("episode_count", 1), 1)),
        "avg_completed_jobs": float(completed / max(df.get("episode_count", 1), 1)),
        "avg_rejected_jobs": float(behavior_totals.get("rejected_jobs", 0) / max(df.get("episode_count", 1), 1)),
        "avg_overload_events": float(behavior_totals.get("overload_events", 0) / max(df.get("episode_count", 1), 1)),
        "avg_active_nodes": float(behavior_totals.get("active_nodes", 0) / max(behavior_totals.get("steps", 1), 1)),
        "direct_agent_schedules": int(behavior_totals.get("direct_agent_schedules", 0)),
        "retry_schedules": int(behavior_totals.get("retry_schedules", 0)),
        "fallback_schedules": int(behavior_totals.get("fallback_schedules", 0)),
        "completed_jobs": int(completed),
        "noop_rate": float(behavior_totals.get("noop_streak_sum", 0) / max(behavior_totals.get("steps", 1), 1)),
        "noop_when_valid": int(behavior_totals.get("noop_when_valid", 0)),
        "noop_when_invalid_only": int(behavior_totals.get("noop_when_invalid_only", 0)),
        "valid_action_exists_ratio": float(behavior_totals.get("valid_action_exists_sum", 0) / max(behavior_totals.get("valid_action_exists_count", 1), 1)),
        "recent_utilization": float(np.mean([m.get("recent_utilization", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "recent_rejection_rate": float(np.mean([m.get("recent_rejection_rate", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "recent_invalid_rate": float(np.mean([m.get("recent_invalid_rate", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "recent_fragmentation": float(np.mean([m.get("recent_fragmentation", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "collapse_detected": collapse_detected,
        "schedules_any_jobs": scheduled_any,
        "fragmentation": float(np.mean([m.get("fragmentation", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "feasible_action_ratio": float(np.mean([m.get("feasible_action_ratio", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "exact_feasible_action_ratio": float(np.mean([m.get("exact_feasible_action_ratio", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "best_fit_score": float(np.mean([m.get("best_fit_score", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
        "mean_fit_score": float(np.mean([m.get("mean_fit_score", 0.0) for m in episode_metrics])) if episode_metrics else 0.0,
    }


def reset_env_compat(environment):
    result = environment.reset()
    if hasattr(environment, "num_envs"):
        return result, {}
    if isinstance(result, tuple) and len(result) == 2:
        return result[0], result[1]
    return result, {}


def step_env_compat(environment, action):
    if hasattr(environment, "num_envs"):
        vec_action = np.array([action], dtype=np.int64)
        return environment.step(vec_action)
    result = environment.step(action)
    if isinstance(result, tuple) and len(result) == 5:
        return result
    if isinstance(result, tuple) and len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, done, False, info
    raise ValueError("Unsupported environment step() return format.")


def safe_env_method(environment, method_name, *args, **kwargs):
    if hasattr(environment, "env_method"):
        result = environment.env_method(method_name, *args, **kwargs)
        if isinstance(result, list) and len(result) == 1:
            return result[0]
        return result
    method = getattr(environment, method_name)
    if callable(method):
        return method(*args, **kwargs)
    return method


def collect_heuristic_demos(env, policy_name="best_fit", episodes=20):
    demos = []
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_start = True
        while not done:
            action = env.heuristic_action(policy_name)
            demos.append({
                "obs": obs.copy(),
                "action": int(action),
                "episode_start": episode_start,
                "weight": float(1.0 + 1.5 * (env._scale_queue_size() + env.compute_fragmentation())),
            })
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            episode_start = done
    return demos


def pretrain_policy_from_demos(model, demos, epochs=2, batch_size=64, learning_rate=1e-4):
    if not demos:
        return False
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=learning_rate)
    obs_array = np.asarray([item["obs"] for item in demos], dtype=np.float32)
    action_array = np.asarray([item["action"] for item in demos], dtype=np.int64)
    episode_start_array = np.asarray([item["episode_start"] for item in demos], dtype=bool)
    weight_array = np.asarray([item.get("weight", 1.0) for item in demos], dtype=np.float32)

    model.policy.train()
    final_accuracy = 0.0
    for _ in range(epochs):
        permutation = np.random.permutation(len(demos))
        for start in range(0, len(demos), batch_size):
            batch_indices = permutation[start:start + batch_size]
            obs_tensor = torch.as_tensor(obs_array[batch_indices], device=model.device)
            action_tensor = torch.as_tensor(action_array[batch_indices], device=model.device)
            episode_start_tensor = torch.as_tensor(episode_start_array[batch_indices], device=model.device)

            try:
                lstm_states = None
                values, log_prob, entropy = model.policy.evaluate_actions(
                    obs_tensor,
                    action_tensor,
                    lstm_states=lstm_states,
                    episode_starts=episode_start_tensor,
                )
            except TypeError:
                values, log_prob, entropy = model.policy.evaluate_actions(obs_tensor, action_tensor)

            batch_weights = torch.as_tensor(weight_array[batch_indices], device=model.device)
            loss = -(log_prob * batch_weights).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
            optimizer.step()
        with torch.no_grad():
            logits = None
            try:
                obs_tensor = torch.as_tensor(obs_array[:batch_size], device=model.device)
                action_tensor = torch.as_tensor(action_array[:batch_size], device=model.device)
                values, log_prob, entropy = model.policy.evaluate_actions(obs_tensor, action_tensor)
                final_accuracy = float((log_prob > log_prob.mean()).float().mean().item())
            except Exception:
                final_accuracy = 0.0
    model.policy.eval()
    logger.info("BC warm-start complete | approx_accuracy=%.3f", final_accuracy)
    return True


def build_model(env, use_masking=False):
    tensorboard_log = "./tb_logs" if _tensorboard_available() else None
    learning_rate = cosine_schedule(1e-4, 3e-5)
    clip_range = cosine_schedule(0.15, 0.10)
    policy_kwargs = dict(
        lstm_hidden_size=128,
        n_lstm_layers=1,
        shared_lstm=False,
        enable_critic_lstm=True,
    )

    if use_masking and MaskablePPO is not None:
        logger.info("Initializing MaskablePPO with action masks...")
        return MaskablePPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=4096,
            batch_size=512,
            n_epochs=15,
            gamma=0.995,
            gae_lambda=0.98,
            ent_coef=0.015,
            clip_range=clip_range,
            target_kl=0.03,
            max_grad_norm=0.5,
            vf_coef=0.7,
            verbose=1,
            tensorboard_log=tensorboard_log,
            device="cpu"
        )

    logger.info("Initializing RecurrentPPO...")
    return RecurrentPPO(
        policy="MlpLstmPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=4096,
        batch_size=512,
        n_epochs=15,
        gamma=0.995,
        gae_lambda=0.98,
        ent_coef=0.015,
        clip_range=clip_range,
        target_kl=0.03,
        max_grad_norm=0.5,
        vf_coef=0.7,
        verbose=1,
        tensorboard_log=tensorboard_log,
        policy_kwargs=policy_kwargs,
        device="cpu"
    )

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    args = parse_cli_args()
    if args.debug:
        globals()["DEBUG_PROFILING"] = True

    os.makedirs("./sb3_logs", exist_ok=True)
    os.makedirs("./tb_logs", exist_ok=True)

    logger.info("Running environment check...")
    check_env(AdvancedSchedulingEnv())

    logger.info("Creating vectorized environment...")
    env = make_vec_env(workload_pattern="mixed", n_envs=args.num_envs)
    eval_env = make_eval_env(workload_pattern="mixed", n_envs=1)
    try:
        eval_env.obs_rms = env.obs_rms
        eval_env.ret_rms = env.ret_rms
    except Exception:
        pass

    # =====================================================
    # MODEL
    # =====================================================

    model = build_model(env, use_masking=True if MaskablePPO is not None else False)
    sb3_logger = configure("./sb3_logs", ["stdout", "csv", "json"])
    model.set_logger(sb3_logger)

    checkpoint_callback = CheckpointCallback(
        save_freq=20_000,
        save_path="./checkpoints",
        name_prefix="scheduler"
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_model",
        log_path="./eval_logs",
        eval_freq=20_000,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False
    )

    diagnostics_callback = StabilityDiagnosticsCallback()
    entropy_callback = EntropyScheduleCallback()
    profiling_callback = ProfilingCallback(print_every_rollouts=10)
    curriculum_schedule = [
        CurriculumStage("cpu_easy", 8, 32, 200, "cpu_heavy", 0.18, 0.22),
        CurriculumStage("mem_easy", 8, 32, 220, "memory_heavy", 0.28, 0.20),
        CurriculumStage("mixed_small", 8, 48, 280, "mixed", 0.42, 0.18),
        CurriculumStage("burst", 8, 64, 360, "burst", 0.60, 0.15),
        CurriculumStage("heterogeneous", 8, 64, 400, "mixed", 0.78, 0.12),
        CurriculumStage("adversarial", 8, 64, 400, "periodic", 1.00, 0.10),
    ]
    curriculum_callback = CurriculumCallback(curriculum_schedule)

    # -----------------------------------------------------
    # Optional imitation warm-start
    # -----------------------------------------------------
    demos = []
    for demo_pattern in ("cpu_heavy", "memory_heavy", "mixed"):
        demos.extend(collect_heuristic_demos(AdvancedSchedulingEnv(workload_pattern=demo_pattern), policy_name="best_fit", episodes=6))
        demos.extend(collect_heuristic_demos(AdvancedSchedulingEnv(workload_pattern=demo_pattern), policy_name="shortest_job_first", episodes=6))
    torch.save(demos, "expert_dataset.pt")
    pretrain_policy_from_demos(model, demos, epochs=1, batch_size=64, learning_rate=1e-4)

    # =====================================================
    # TRAINING
    # =====================================================

    logger.info("Training started...")

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_callback, eval_callback, diagnostics_callback, entropy_callback, profiling_callback, curriculum_callback],
        progress_bar=False
    )

    logger.info("Saving model...")

    model.save("next_gen_scheduler")
    env.save("vecnormalize_stats.pkl")
    pd.DataFrame(diagnostics_callback.history).to_csv("ppo_diagnostics.csv", index=False)

    if hasattr(env, "env_method"):
        try:
            profiling_stats = env.env_method("get_profiling_stats")
            if profiling_stats:
                logger.info("Average env profiling stats: %s", profiling_stats[0])
        except Exception:
            pass

    if profiling_callback.history:
        profiling_df = pd.DataFrame(profiling_callback.history)
        profiling_df.to_csv("ppo_profile_timing.csv", index=False)
        if "phase" in profiling_df.columns:
            summary = profiling_df.groupby("phase")["seconds"].mean().to_dict()
            logger.info("Training timing summary (avg seconds): %s", summary)

    try:
        hotspot_stats = safe_env_method(env, "get_profiling_stats")
        if isinstance(hotspot_stats, list):
            hotspot_stats = hotspot_stats[0] if hotspot_stats else {}
        if isinstance(hotspot_stats, dict):
            hotspot_items = [
                ("observation_generation", hotspot_stats.get("obs_avg_ms", 0.0)),
                ("queue_retry", hotspot_stats.get("queue_retry_ms", 0.0)),
                ("reward_calculation", hotspot_stats.get("reward_calc_ms", 0.0)),
                ("env_step", hotspot_stats.get("step_avg_ms", 0.0)),
                ("update_running_jobs", hotspot_stats.get("update_running_jobs_ms", 0.0)),
                ("can_schedule", hotspot_stats.get("can_schedule_ms", 0.0)),
            ]
            hotspot_items.sort(key=lambda item: item[1], reverse=True)
            logger.info("Top environment hotspots by total runtime:")
            for rank, (name, value) in enumerate(hotspot_items, start=1):
                logger.info("%s. %s: %.6f ms", rank, name, value)
    except Exception:
        pass

    # =====================================================
    # EVALUATION
    # =====================================================

    logger.info("Running evaluation...")

    patterns = [

        "mixed",
        "burst",
        "cpu_heavy",
        "memory_heavy",
        "periodic"

    ]

    results = []

    for pattern in patterns:

        logger.info(
            f"Evaluating pattern={pattern}"
        )

        eval_env = make_eval_env(workload_pattern=pattern, n_envs=1)
        eval_env = VecNormalize.load("vecnormalize_stats.pkl", eval_env)
        eval_env.training = False
        eval_env.norm_reward = False

        raw_eval_env = AdvancedSchedulingEnv(workload_pattern=pattern)

        # PPO-LSTM
        ppo_reward, ppo_metrics = evaluate_policy(
            model,
            eval_env
        )

        ppo_summary = summarize_evaluation(ppo_metrics)
        logger.info("Evaluation summary for %s / PPO: %s", pattern, ppo_summary)
        logger.info("Policy sanity for %s / PPO: %s", pattern, {
            "schedules_any_jobs": ppo_summary["schedules_any_jobs"],
            "utilization_nonzero": ppo_summary["utilization"] > 0,
            "collapse_detected": ppo_summary["collapse_detected"],
        })

        results.append({

            "Pattern": pattern,
            "Policy": "RecurrentPPO",
            "Reward": ppo_reward,
            "Utilization": float(ppo_summary["utilization"]),
            "RejectionRate": float(ppo_summary["rejection_rate"]),
            "QueueSize": float(ppo_summary["mean_queue_size"]),
            "CompletedJobs": float(ppo_summary["completed_jobs"]),
            "OverloadFrequency": float(ppo_summary["overload_frequency"])

        })

        # FirstFit
        ff = FirstFitScheduler(raw_eval_env)

        ff_reward, ff_metrics = evaluate_policy(
            ff,
            raw_eval_env
        )

        ff_summary = summarize_evaluation(ff_metrics)
        logger.info("Evaluation summary for %s / FirstFit: %s", pattern, ff_summary)

        results.append({

            "Pattern": pattern,
            "Policy": "FirstFit",
            "Reward": ff_reward,
            "Utilization": float(ff_summary["utilization"]),
            "RejectionRate": float(ff_summary["rejection_rate"]),
            "QueueSize": float(ff_summary["mean_queue_size"]),
            "CompletedJobs": float(ff_summary["completed_jobs"]),
            "OverloadFrequency": float(ff_summary["overload_frequency"])

        })

        # BestFit
        bf = BestFitScheduler(raw_eval_env)
        bf_reward, bf_metrics = evaluate_policy(bf, raw_eval_env)
        bf_summary = summarize_evaluation(bf_metrics)
        logger.info("Evaluation summary for %s / BestFit: %s", pattern, bf_summary)
        results.append({
            "Pattern": pattern,
            "Policy": "BestFit",
            "Reward": bf_reward,
            "Utilization": float(bf_summary["utilization"]),
            "RejectionRate": float(bf_summary["rejection_rate"]),
            "QueueSize": float(bf_summary["mean_queue_size"]),
            "CompletedJobs": float(bf_summary["completed_jobs"]),
            "OverloadFrequency": float(bf_summary["overload_frequency"])
        })

        # LeastLoaded
        ll = LeastLoadedScheduler(raw_eval_env)
        ll_reward, ll_metrics = evaluate_policy(ll, raw_eval_env)
        ll_summary = summarize_evaluation(ll_metrics)
        logger.info("Evaluation summary for %s / LeastLoaded: %s", pattern, ll_summary)
        results.append({
            "Pattern": pattern,
            "Policy": "LeastLoaded",
            "Reward": ll_reward,
            "Utilization": float(ll_summary["utilization"]),
            "RejectionRate": float(ll_summary["rejection_rate"]),
            "QueueSize": float(ll_summary["mean_queue_size"]),
            "CompletedJobs": float(ll_summary["completed_jobs"]),
            "OverloadFrequency": float(ll_summary["overload_frequency"])
        })

        # ShortestJobFirst
        sjf = ShortestJobFirstScheduler(raw_eval_env)
        sjf_reward, sjf_metrics = evaluate_policy(sjf, raw_eval_env)
        sjf_summary = summarize_evaluation(sjf_metrics)
        logger.info("Evaluation summary for %s / ShortestJobFirst: %s", pattern, sjf_summary)
        results.append({
            "Pattern": pattern,
            "Policy": "ShortestJobFirst",
            "Reward": sjf_reward,
            "Utilization": float(sjf_summary["utilization"]),
            "RejectionRate": float(sjf_summary["rejection_rate"]),
            "QueueSize": float(sjf_summary["mean_queue_size"]),
            "CompletedJobs": float(sjf_summary["completed_jobs"]),
            "OverloadFrequency": float(sjf_summary["overload_frequency"])
        })

        # Backfilling
        bfk = BackfillingScheduler(raw_eval_env)
        bfk_reward, bfk_metrics = evaluate_policy(bfk, raw_eval_env)
        bfk_summary = summarize_evaluation(bfk_metrics)
        logger.info("Evaluation summary for %s / Backfilling: %s", pattern, bfk_summary)
        results.append({
            "Pattern": pattern,
            "Policy": "Backfilling",
            "Reward": bfk_reward,
            "Utilization": float(bfk_summary["utilization"]),
            "RejectionRate": float(bfk_summary["rejection_rate"]),
            "QueueSize": float(bfk_summary["mean_queue_size"]),
            "CompletedJobs": float(bfk_summary["completed_jobs"]),
            "OverloadFrequency": float(bfk_summary["overload_frequency"])
        })

        # DRF
        drf = DRFScheduler(raw_eval_env)
        drf_reward, drf_metrics = evaluate_policy(drf, raw_eval_env)
        drf_summary = summarize_evaluation(drf_metrics)
        logger.info("Evaluation summary for %s / DRF: %s", pattern, drf_summary)
        results.append({
            "Pattern": pattern,
            "Policy": "DRF",
            "Reward": drf_reward,
            "Utilization": float(drf_summary["utilization"]),
            "RejectionRate": float(drf_summary["rejection_rate"]),
            "QueueSize": float(drf_summary["mean_queue_size"]),
            "CompletedJobs": float(drf_summary["completed_jobs"]),
            "OverloadFrequency": float(drf_summary["overload_frequency"])
        })

        # RoundRobin
        rr = RoundRobinScheduler(raw_eval_env)

        rr_reward, rr_metrics = evaluate_policy(
            rr,
            raw_eval_env
        )

        rr_summary = summarize_evaluation(rr_metrics)
        logger.info("Evaluation summary for %s / RoundRobin: %s", pattern, rr_summary)

        results.append({

            "Pattern": pattern,
            "Policy": "RoundRobin",
            "Reward": rr_reward,
            "Utilization": float(rr_summary["utilization"]),
            "RejectionRate": float(rr_summary["rejection_rate"]),
            "QueueSize": float(rr_summary["mean_queue_size"]),
            "CompletedJobs": float(rr_summary["completed_jobs"]),
            "OverloadFrequency": float(rr_summary["overload_frequency"])

        })

        pattern_results = results[-8:]
        pattern_eval = {
            "episode_metrics": ppo_metrics["episode_metrics"] + ff_metrics["episode_metrics"] + bf_metrics["episode_metrics"] + ll_metrics["episode_metrics"] + sjf_metrics["episode_metrics"] + bfk_metrics["episode_metrics"] + drf_metrics["episode_metrics"] + rr_metrics["episode_metrics"],
            "action_stats": {
                "reject_actions": ppo_metrics["action_stats"]["reject_actions"] + ff_metrics["action_stats"]["reject_actions"] + bf_metrics["action_stats"]["reject_actions"] + ll_metrics["action_stats"]["reject_actions"] + sjf_metrics["action_stats"]["reject_actions"] + bfk_metrics["action_stats"]["reject_actions"] + drf_metrics["action_stats"]["reject_actions"] + rr_metrics["action_stats"]["reject_actions"],
                "node_actions": ppo_metrics["action_stats"]["node_actions"] + ff_metrics["action_stats"]["node_actions"] + bf_metrics["action_stats"]["node_actions"] + ll_metrics["action_stats"]["node_actions"] + sjf_metrics["action_stats"]["node_actions"] + bfk_metrics["action_stats"]["node_actions"] + drf_metrics["action_stats"]["node_actions"] + rr_metrics["action_stats"]["node_actions"],
                "invalid_actions": ppo_metrics["action_stats"]["invalid_actions"] + ff_metrics["action_stats"]["invalid_actions"] + bf_metrics["action_stats"]["invalid_actions"] + ll_metrics["action_stats"]["invalid_actions"] + sjf_metrics["action_stats"]["invalid_actions"] + bfk_metrics["action_stats"]["invalid_actions"] + drf_metrics["action_stats"]["invalid_actions"] + rr_metrics["action_stats"]["invalid_actions"],
            },
            "behavior_totals": {
                "scheduled_jobs": ppo_metrics["behavior_totals"]["scheduled_jobs"] + ff_metrics["behavior_totals"]["scheduled_jobs"] + bf_metrics["behavior_totals"]["scheduled_jobs"] + ll_metrics["behavior_totals"]["scheduled_jobs"] + sjf_metrics["behavior_totals"]["scheduled_jobs"] + bfk_metrics["behavior_totals"]["scheduled_jobs"] + drf_metrics["behavior_totals"]["scheduled_jobs"] + rr_metrics["behavior_totals"]["scheduled_jobs"],
                "direct_agent_schedules": ppo_metrics["behavior_totals"]["direct_agent_schedules"] + ff_metrics["behavior_totals"]["direct_agent_schedules"] + bf_metrics["behavior_totals"]["direct_agent_schedules"] + ll_metrics["behavior_totals"]["direct_agent_schedules"] + sjf_metrics["behavior_totals"]["direct_agent_schedules"] + bfk_metrics["behavior_totals"]["direct_agent_schedules"] + drf_metrics["behavior_totals"]["direct_agent_schedules"] + rr_metrics["behavior_totals"]["direct_agent_schedules"],
                "retry_schedules": ppo_metrics["behavior_totals"]["retry_schedules"] + ff_metrics["behavior_totals"]["retry_schedules"] + bf_metrics["behavior_totals"]["retry_schedules"] + ll_metrics["behavior_totals"]["retry_schedules"] + sjf_metrics["behavior_totals"]["retry_schedules"] + bfk_metrics["behavior_totals"]["retry_schedules"] + drf_metrics["behavior_totals"]["retry_schedules"] + rr_metrics["behavior_totals"]["retry_schedules"],
                "fallback_schedules": ppo_metrics["behavior_totals"]["fallback_schedules"] + ff_metrics["behavior_totals"]["fallback_schedules"] + bf_metrics["behavior_totals"]["fallback_schedules"] + ll_metrics["behavior_totals"]["fallback_schedules"] + sjf_metrics["behavior_totals"]["fallback_schedules"] + bfk_metrics["behavior_totals"]["fallback_schedules"] + drf_metrics["behavior_totals"]["fallback_schedules"] + rr_metrics["behavior_totals"]["fallback_schedules"],
                "completed_jobs": ppo_metrics["behavior_totals"]["completed_jobs"] + ff_metrics["behavior_totals"]["completed_jobs"] + bf_metrics["behavior_totals"]["completed_jobs"] + ll_metrics["behavior_totals"]["completed_jobs"] + sjf_metrics["behavior_totals"]["completed_jobs"] + bfk_metrics["behavior_totals"]["completed_jobs"] + drf_metrics["behavior_totals"]["completed_jobs"] + rr_metrics["behavior_totals"]["completed_jobs"],
                "rejected_jobs": ppo_metrics["behavior_totals"]["rejected_jobs"] + ff_metrics["behavior_totals"]["rejected_jobs"] + bf_metrics["behavior_totals"]["rejected_jobs"] + ll_metrics["behavior_totals"]["rejected_jobs"] + sjf_metrics["behavior_totals"]["rejected_jobs"] + bfk_metrics["behavior_totals"]["rejected_jobs"] + drf_metrics["behavior_totals"]["rejected_jobs"] + rr_metrics["behavior_totals"]["rejected_jobs"],
                "overload_events": ppo_metrics["behavior_totals"]["overload_events"] + ff_metrics["behavior_totals"]["overload_events"] + bf_metrics["behavior_totals"]["overload_events"] + ll_metrics["behavior_totals"]["overload_events"] + sjf_metrics["behavior_totals"]["overload_events"] + bfk_metrics["behavior_totals"]["overload_events"] + drf_metrics["behavior_totals"]["overload_events"] + rr_metrics["behavior_totals"]["overload_events"],
                "active_nodes": ppo_metrics["behavior_totals"]["active_nodes"] + ff_metrics["behavior_totals"]["active_nodes"] + bf_metrics["behavior_totals"]["active_nodes"] + ll_metrics["behavior_totals"]["active_nodes"] + sjf_metrics["behavior_totals"]["active_nodes"] + bfk_metrics["behavior_totals"]["active_nodes"] + drf_metrics["behavior_totals"]["active_nodes"] + rr_metrics["behavior_totals"]["active_nodes"],
                "noop_streak_sum": ppo_metrics["behavior_totals"]["noop_streak_sum"] + ff_metrics["behavior_totals"]["noop_streak_sum"] + bf_metrics["behavior_totals"]["noop_streak_sum"] + ll_metrics["behavior_totals"]["noop_streak_sum"] + sjf_metrics["behavior_totals"]["noop_streak_sum"] + bfk_metrics["behavior_totals"]["noop_streak_sum"] + drf_metrics["behavior_totals"]["noop_streak_sum"] + rr_metrics["behavior_totals"]["noop_streak_sum"],
                "steps": ppo_metrics["behavior_totals"]["steps"] + ff_metrics["behavior_totals"]["steps"] + bf_metrics["behavior_totals"]["steps"] + ll_metrics["behavior_totals"]["steps"] + sjf_metrics["behavior_totals"]["steps"] + bfk_metrics["behavior_totals"]["steps"] + drf_metrics["behavior_totals"]["steps"] + rr_metrics["behavior_totals"]["steps"],
            },
            "reward_mean": float(np.mean([ppo_metrics["reward_mean"], ff_metrics["reward_mean"], bf_metrics["reward_mean"], ll_metrics["reward_mean"], sjf_metrics["reward_mean"], bfk_metrics["reward_mean"], drf_metrics["reward_mean"], rr_metrics["reward_mean"]])),
            "reward_std": float(np.mean([ppo_metrics["reward_std"], ff_metrics["reward_std"], bf_metrics["reward_std"], ll_metrics["reward_std"], sjf_metrics["reward_std"], bfk_metrics["reward_std"], drf_metrics["reward_std"], rr_metrics["reward_std"]])),
            "episode_count": 8,
        }
        pattern_summary = summarize_evaluation(pattern_eval)
        logger.info("Combined policy summary for %s: %s", pattern, pattern_summary)
        sanity = {
            "schedules_any_jobs": pattern_summary["schedules_any_jobs"],
            "utilization_nonzero": pattern_summary["utilization"] > 0,
            "collapse_detected": pattern_summary["collapse_detected"],
        }
        logger.info("Policy sanity for %s: %s", pattern, sanity)

    # =====================================================
    # RESULTS
    # =====================================================

    df = pd.DataFrame(results)

    final_summary = {
        "mean_reward": float(df["Reward"].mean()),
        "std_reward": float(df["Reward"].std(ddof=0)),
        "mean_queue_size": float(df["QueueSize"].mean()),
        "rejection_rate": float(df["RejectionRate"].mean()),
        "utilization": float(df["Utilization"].mean()),
        "overload_frequency": float(df["OverloadFrequency"].mean()),
        "scheduling_success_rate": float(1.0 - df["RejectionRate"].mean()),
    }
    logger.info("Final evaluation summary: %s", final_summary)

    df.to_csv("benchmark_results.csv", index=False)

    if diagnostics_callback.history:
        diag_df = pd.DataFrame(diagnostics_callback.history)
        diag_df.to_csv("ppo_diagnostics.csv", index=False)
        plt.figure(figsize=(10, 5))
        if "approx_kl" in diag_df:
            plt.plot(diag_df["timesteps"], diag_df["approx_kl"], label="approx_kl")
        if "clip_fraction" in diag_df:
            plt.plot(diag_df["timesteps"], diag_df["clip_fraction"], label="clip_fraction")
        if "entropy" in diag_df:
            plt.plot(diag_df["timesteps"], diag_df["entropy"], label="entropy")
        plt.title("PPO training diagnostics")
        plt.xlabel("Timesteps")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("ppo_training_curves.png", dpi=200)
        plt.close()

    try:
        if "ppo_metrics" in locals():
            action_hist = np.asarray(ppo_metrics["action_stats"].get("per_node", {}), dtype=float)
            if action_hist.size > 0:
                plt.figure(figsize=(10, 4))
                keys = list(ppo_metrics["action_stats"].get("per_node", {}).keys())
                vals = list(ppo_metrics["action_stats"].get("per_node", {}).values())
                plt.bar([str(k) for k in keys], vals)
                plt.title("PPO action frequency by node")
                plt.xlabel("Node")
                plt.ylabel("Count")
                plt.tight_layout()
                plt.savefig("ppo_action_frequency.png", dpi=200)
                plt.close()
    except Exception:
        pass

    print("\n")
    print("=" * 80)
    print(df)
    print("=" * 80)

    # =====================================================
    # PLOT
    # =====================================================

    plt.figure(figsize=(14, 7))

    for policy in df["Policy"].unique():

        subset = df[
            df["Policy"] == policy
        ]

        plt.plot(

            subset["Pattern"],
            subset["Reward"],

            marker="o",

            linewidth=2,

            label=policy

        )

    plt.title(
        "Advanced RL Scheduling Comparison"
    )

    plt.xlabel("Workload Pattern")

    plt.ylabel("Average Reward")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "scheduler_results.png",
        dpi=300
    )

    plt.show()

    logger.info("Finished.")
