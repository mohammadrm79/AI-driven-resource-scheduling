from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .core import logger
from .environment import CurriculumManager


class ProgressLogCallback(BaseCallback):
    """Progress logger / ثبت روند آموزش"""

    def __init__(self, total_timesteps, log_every_steps=10_000, verbose=0):
        # This callback reports long-running training progress in human terms.
        # این callback پیشرفت آموزش طولانی را به زبان قابل‌فهم گزارش می‌کند.
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.log_every_steps = log_every_steps
        self.start_time = None
        self.last_log_step = 0

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        self.last_log_step = 0

    def _on_step(self) -> bool:
        # Only log when enough steps have passed or training is nearly done.
        # فقط وقتی به آستانهٔ step رسیده باشیم یا آموزش نزدیک پایان باشد لاگ می‌زنیم.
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


class StabilityDiagnosticsCallback(BaseCallback):
    """Training stability guard / نگهبان پایداری آموزش"""

    def __init__(self, warn_kl=0.05, warn_clip=0.25, warn_entropy=0.15, log_every_rollouts=5, verbose=0):
        # The callback watches for collapse signals such as exploding KL,
        # overly aggressive clipping, or near-zero entropy.
        # این callback نشانه‌های ناپایداری مثل KL زیاد، clipping شدید،
        # یا collapse شدن entropy را زیر نظر می‌گیرد.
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
        # Guard against invalid rewards and invalid policy parameters.
        # محافظت در برابر reward نامعتبر و پارامترهای غیرمعتبر policy.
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
        # Capture PPO statistics at the end of each rollout so the training
        # trace can be inspected later.
        # آمار PPO را در پایان هر rollout ذخیره می‌کنیم تا بعداً قابل بررسی باشد.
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
    """Entropy annealing / کاهش تدریجی entropy"""

    def __init__(self, initial_ent_coef=0.015, final_ent_coef=0.003, warmup_fraction=0.10, verbose=0):
        # Keep exploration stronger early and reduce it as training matures.
        # در ابتدای آموزش exploration را بیشتر نگه می‌داریم و بعد کاهش می‌دهیم.
        super().__init__(verbose)
        self.initial_ent_coef = initial_ent_coef
        self.final_ent_coef = final_ent_coef
        self.warmup_fraction = warmup_fraction

    def _on_rollout_end(self) -> None:
        # Update the entropy coefficient using training progress.
        # ضریب entropy بر اساس پیشرفت آموزش به‌روزرسانی می‌شود.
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
    """Timing profiler / پروفایل زمانی"""

    def __init__(self, print_every_rollouts=10, verbose=0):
        # Collect coarse timing data for rollout collection and PPO updates.
        # داده‌های زمانی تقریبی برای جمع‌آوری rollout و به‌روزرسانی PPO ثبت می‌شوند.
        super().__init__(verbose)
        self.print_every_rollouts = print_every_rollouts
        self.rollout_count = 0
        self._rollout_start = None
        self._rollout_end = None
        self._update_start = None
        self.history = []
        self._last_step_count = 0

    def _on_rollout_start(self) -> None:
        # Measure the gap between training update and next rollout collection.
        # فاصلهٔ بین update قبلی و rollout بعدی اندازه‌گیری می‌شود.
        if self._rollout_end is not None:
            update_duration = time.time() - self._rollout_end
            self.history.append({"phase": "ppo_update", "seconds": update_duration, "timesteps": self.num_timesteps})
        self._rollout_start = time.time()

    def _on_rollout_end(self) -> None:
        self.rollout_count += 1
        self._rollout_end = time.time()
        rollout_time = None if self._rollout_start is None else time.time() - self._rollout_start
        if rollout_time is not None:
            self.history.append({"phase": "rollout_collection", "seconds": rollout_time, "timesteps": self.num_timesteps})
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
    """Curriculum adjustment / تنظیم curriculum"""

    def __init__(self, schedule, verbose=0):
        # Curriculum progressively changes queue size, max steps, and workload.
        # curriculum به‌تدریج اندازهٔ صف، max steps و الگوی workload را تغییر می‌دهد.
        super().__init__(verbose)
        self.manager = CurriculumManager(schedule)
        self._current_stage = None

    def _apply_stage(self, stage):
        # Push stage parameters into the environment instances.
        # پارامترهای هر stage به نمونه‌های محیط اعمال می‌شوند.
        if hasattr(self.training_env, "env_method"):
            try:
                self.training_env.env_method(
                    "set_curriculum_params",
                    queue_limit=stage.queue_limit,
                    max_steps=stage.max_steps,
                    workload_pattern=stage.workload_pattern,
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
