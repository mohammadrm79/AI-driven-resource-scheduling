from __future__ import annotations

from pathlib import Path

# Project root / ریشهٔ پروژه
# All runtime paths are derived from this location to avoid hard-coded
# relative paths inside training code.
# همهٔ مسیرهای اجرایی از این نقطه مشتق می‌شوند تا کد training وابسته به
# مسیرهای نسبیِ پراکنده نباشد.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Generated artifacts / فایل‌های تولیدی
# The repository keeps outputs separate from source code so that repeated
# training runs do not clutter the root directory.
# خروجی‌ها از کد جدا شده‌اند تا اجرای مجدد training روت پروژه را شلوغ نکند.
GENERATED_DIR = PROJECT_ROOT / "generated"
SB3_LOGS_DIR = GENERATED_DIR / "sb3_logs"
TB_LOGS_DIR = GENERATED_DIR / "tb_logs"
CHECKPOINTS_DIR = GENERATED_DIR / "checkpoints"
BEST_MODEL_DIR = GENERATED_DIR / "best_model"
EVAL_LOGS_DIR = GENERATED_DIR / "eval_logs"

# Model and dataset / مدل و دیتاست
MODEL_BASE_PATH = GENERATED_DIR / "next_gen_scheduler"
EXPERT_DATASET_PATH = GENERATED_DIR / "expert_dataset.pt"
VECNORMALIZE_PATH = GENERATED_DIR / "vecnormalize_stats.pkl"

# Training diagnostics / گزارش‌های آموزش
PPO_DIAGNOSTICS_PATH = GENERATED_DIR / "ppo_diagnostics.csv"
PPO_PROFILE_TIMING_PATH = GENERATED_DIR / "ppo_profile_timing.csv"
BENCHMARK_RESULTS_PATH = GENERATED_DIR / "benchmark_results.csv"

# Plots / نمودارها
PPO_TRAINING_CURVES_PATH = GENERATED_DIR / "ppo_training_curves.png"
PPO_ACTION_FREQUENCY_PATH = GENERATED_DIR / "ppo_action_frequency.png"
SCHEDULER_RESULTS_PATH = GENERATED_DIR / "scheduler_results.png"


def ensure_generated_dirs() -> None:
    # Ensure all runtime output folders exist / ساخت پوشه‌های خروجی زمان اجرا
    for path in (
        GENERATED_DIR,
        SB3_LOGS_DIR,
        TB_LOGS_DIR,
        CHECKPOINTS_DIR,
        BEST_MODEL_DIR,
        EVAL_LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
