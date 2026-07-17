from __future__ import annotations

import importlib.util
import logging
import os
import time

import numpy as np
import torch

from .paths import ensure_generated_dirs

# Force CPU execution / اجرای اجباری روی CPU
# The project is designed to be reproducible on commodity hardware,
# so the default runtime avoids accidental GPU usage.
# این پروژه برای اجرای پایدار روی سخت‌افزار معمولی طراحی شده،
# بنابراین به‌صورت پیش‌فرض از GPU استفاده نمی‌کند.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = "none"

# Create the output tree once at import time so every module can rely on it.
# ساخت پوشه‌های خروجی در زمان import تا همهٔ ماژول‌ها بتوانند روی آن حساب کنند.
ensure_generated_dirs()

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
# Single shared logger for all scheduler modules.
# یک logger مشترک برای تمام بخش‌های زمان‌بند.
logger = logging.getLogger("rl_scheduler")

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
torch.set_num_interop_threads(1)
logger.info("Detected torch device: cpu-only enforced, cuda_available=%s", False)

# Profiling is opt-in because it adds overhead and extra log volume.
# پروفایل‌گیری اختیاری است چون سربار اجرایی و لاگ اضافی ایجاد می‌کند.
DEBUG_PROFILING = False


def _ts_log(message: str) -> None:
    # Timestamped debug helper used only when profiling is enabled.
    # این تابع فقط در حالت profiling برای ثبت لاگ زمان‌دار استفاده می‌شود.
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
    # Keep TensorBoard optional so the project still runs without it.
    # TensorBoard را اختیاری نگه می‌داریم تا پروژه بدون آن هم اجرا شود.
    return importlib.util.find_spec("tensorboard") is not None


def linear_warmup_decay(initial_value, final_value, warmup_fraction=0.1):
    # Linear warmup then decay / گرم‌کردن خطی و سپس کاهش
    # Useful when a parameter should stay high early in training and
    # then move toward a more conservative value later.
    # وقتی یک پارامتر در ابتدای آموزش باید بالا باشد و بعد آهسته کاهش پیدا کند.
    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        if progress < warmup_fraction:
            return initial_value
        decay_progress = (progress - warmup_fraction) / max(1.0 - warmup_fraction, 1e-8)
        return float(initial_value + (final_value - initial_value) * decay_progress)

    return schedule


def cosine_schedule(start_value, end_value, total_fraction=1.0):
    # Cosine annealing schedule / زمان‌بند کسینوسی
    # A smooth schedule helps avoid abrupt optimization jumps.
    # این الگو تغییرات ناگهانی در آموزش را کمتر می‌کند.
    def schedule(progress_remaining):
        progress = 1.0 - progress_remaining
        progress = min(max(progress / max(total_fraction, 1e-8), 0.0), 1.0)
        cosine_term = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(end_value + (start_value - end_value) * cosine_term)

    return schedule
