from __future__ import annotations

import argparse

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

try:
    from sb3_contrib import MaskablePPO
except Exception:  # pragma: no cover - optional dependency path
    MaskablePPO = None

from .core import _tensorboard_available, cosine_schedule, logger
from .environment import AdvancedSchedulingEnv
from .paths import TB_LOGS_DIR


def make_vec_env(workload_pattern="mixed", n_envs=4):
    # Create parallel training environments and normalize observations/rewards.
    # محیط‌های موازی برای آموزش ساخته می‌شوند و observation/reward نرمال می‌شوند.
    def make_env(rank):
        def _init():
            env = AdvancedSchedulingEnv(workload_pattern=workload_pattern)
            return Monitor(env)

        return _init

    env_fns = [make_env(i) for i in range(n_envs)]
    vec_env = DummyVecEnv(env_fns)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    return vec_env


def make_eval_env(workload_pattern="mixed", n_envs=1):
    # Evaluation uses the same environment logic but no reward normalization.
    # ارزیابی از همان منطق محیط استفاده می‌کند ولی reward normalization ندارد.
    def _init():
        return Monitor(AdvancedSchedulingEnv(workload_pattern=workload_pattern))

    eval_env = DummyVecEnv([_init for _ in range(n_envs)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
    eval_env.training = False
    eval_env.norm_reward = False
    return eval_env


def parse_cli_args():
    # Minimal CLI so the training run can be parameterized without editing code.
    # یک CLI حداقلی تا اجرای آموزش بدون تغییر کد قابل تنظیم باشد.
    parser = argparse.ArgumentParser(description="RL scheduler training")
    parser.add_argument("--total-timesteps", type=int, default=80_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def build_model(env, use_masking=False):
    # Configure schedules and policy kwargs once so training stays reproducible.
    # زمان‌بندها و policy kwargs یک‌بار تنظیم می‌شوند تا آموزش قابل بازتولید بماند.
    tensorboard_log = str(TB_LOGS_DIR) if _tensorboard_available() else None
    learning_rate = cosine_schedule(1e-4, 3e-5)
    clip_range = cosine_schedule(0.15, 0.10)
    policy_kwargs = dict(lstm_hidden_size=128, n_lstm_layers=1, shared_lstm=False, enable_critic_lstm=True)

    if use_masking and MaskablePPO is not None:
        # Action masking is preferred when the policy library supports it.
        # وقتی کتابخانه از action masking پشتیبانی می‌کند، همین مسیر ترجیح دارد.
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
            device="cpu",
        )

    logger.info("Initializing RecurrentPPO...")
    # Fallback path when masking is unavailable.
    # مسیر جایگزین در صورت نبود پشتیبانی masking.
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
        device="cpu",
    )
