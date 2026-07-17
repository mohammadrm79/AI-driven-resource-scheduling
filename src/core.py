from __future__ import annotations

import importlib.util
import logging
import os
import time

import numpy as np
import torch

from .paths import ensure_generated_dirs

# Force CPU execution / اجرای اجباری روی CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = "none"

ensure_generated_dirs()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("rl_scheduler")

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
torch.set_num_interop_threads(1)
logger.info("Detected torch device: cpu-only enforced, cuda_available=%s", False)

DEBUG_PROFILING = False


def _ts_log(message: str) -> None:
    if DEBUG_PROFILING:
        stamp = time.strftime("%H:%M:%S.") + f"{int((time.time() % 1) * 1000):03d}"
        logger.info("[%s] %s", stamp, message)


class ProfileTimer:
    # Lightweight timer aggregation / تجمیع زمان‌سنجی سبک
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


def linear_warmup_decay(initial_value, final_value, warmup_fraction=0.1):
    # Linear warmup then decay / گرم‌کردن خطی و سپس کاهش
    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        if progress < warmup_fraction:
            return initial_value
        decay_progress = (progress - warmup_fraction) / max(1.0 - warmup_fraction, 1e-8)
        return float(initial_value + (final_value - initial_value) * decay_progress)

    return schedule


def cosine_schedule(start_value, end_value, total_fraction=1.0):
    # Cosine annealing schedule / زمان‌بند کسینوسی
    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        progress = min(max(progress / max(total_fraction, 1e-8), 0.0), 1.0)
        cosine_term = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(end_value + (start_value - end_value) * cosine_term)

    return schedule

