#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os

import numpy as np
import torch
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from src.callbacks import CurriculumCallback, EntropyScheduleCallback, ProfilingCallback, StabilityDiagnosticsCallback
import src.core as core
from src.environment import AdvancedSchedulingEnv, CurriculumStage
from src.evaluation import (
    collect_heuristic_demos,
    evaluate_policy,
    pretrain_policy_from_demos,
    safe_env_method,
    summarize_evaluation,
)
from src.heuristics import (
    BackfillingScheduler,
    BestFitScheduler,
    DRFScheduler,
    FirstFitScheduler,
    LeastLoadedScheduler,
    RoundRobinScheduler,
    ShortestJobFirstScheduler,
)
from src.modeling import MaskablePPO, build_model, make_eval_env, make_vec_env, parse_cli_args
from src.paths import (
    BENCHMARK_RESULTS_PATH,
    BEST_MODEL_DIR,
    CHECKPOINTS_DIR,
    EVAL_LOGS_DIR,
    EXPERT_DATASET_PATH,
    GENERATED_DIR,
    MODEL_BASE_PATH,
    PPO_ACTION_FREQUENCY_PATH,
    PPO_DIAGNOSTICS_PATH,
    PPO_PROFILE_TIMING_PATH,
    PPO_TRAINING_CURVES_PATH,
    SCHEDULER_RESULTS_PATH,
    SB3_LOGS_DIR,
    TB_LOGS_DIR,
    VECNORMALIZE_PATH,
    ensure_generated_dirs,
)


def run() -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    # Parse runtime options once so the rest of the pipeline can stay pure.
    # پارامترهای اجرا فقط یک‌بار خوانده می‌شوند تا بقیهٔ pipeline تمیز بماند.
    args = parse_cli_args()
    if args.debug:
        # Toggle verbose profiling globally because many modules consult this flag.
        # این flag به‌صورت سراسری فعال می‌شود چون چند ماژول مختلف از آن استفاده می‌کنند.
        core.DEBUG_PROFILING = True

    # Ensure the output tree exists before any model, log, or plot is written.
    # قبل از نوشتن هر فایل، ساختار خروجی آماده می‌شود.
    ensure_generated_dirs()
    os.makedirs(SB3_LOGS_DIR, exist_ok=True)
    os.makedirs(TB_LOGS_DIR, exist_ok=True)

    # Environment check / بررسی محیط
    # We validate the custom Gymnasium env before launching a long training run.
    # قبل از شروع آموزش طولانی، محیط سفارشی با check_env بررسی می‌شود.
    core.logger.info("Running environment check...")
    check_env(AdvancedSchedulingEnv())

    # Vectorized env setup / تنظیم محیط‌های برداری
    # VecEnv speeds up experience collection and keeps training stable.
    # VecEnv جمع‌آوری تجربه را سریع‌تر و پایدارتر می‌کند.
    core.logger.info("Creating vectorized environment...")
    env = make_vec_env(workload_pattern="mixed", n_envs=args.num_envs)
    eval_env = make_eval_env(workload_pattern="mixed", n_envs=1)
    try:
        eval_env.obs_rms = env.obs_rms
        eval_env.ret_rms = env.ret_rms
    except Exception:
        pass

    # Model / مدل
    # The model factory hides the PPO variant selection and optimizer schedule.
    # factory مدل، انتخاب نوع PPO و زمان‌بند optimizer را پنهان می‌کند.
    model = build_model(env, use_masking=True if MaskablePPO is not None else False)
    sb3_logger = configure(str(SB3_LOGS_DIR), ["stdout", "csv", "json"])
    model.set_logger(sb3_logger)

    # Callbacks are stacked so each one handles a separate concern:
    # checkpointing, eval, stability, entropy, timing, and curriculum.
    # callbackها به‌صورت لایه‌ای چیده شده‌اند تا هرکدام یک وظیفهٔ جدا داشته باشند:
    # ذخیرهٔ checkpoint، ارزیابی، پایداری، entropy، زمان‌سنجی و curriculum.
    checkpoint_callback = CheckpointCallback(save_freq=20_000, save_path=str(CHECKPOINTS_DIR), name_prefix="scheduler")
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(BEST_MODEL_DIR),
        log_path=str(EVAL_LOGS_DIR),
        eval_freq=20_000,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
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

    # Optional imitation warm-start / گرم‌کردن اختیاری با imitation
    # We bootstrap the agent from heuristic behavior to reduce random exploration cost.
    # با رفتار heuristic مدل را warm-start می‌کنیم تا هزینهٔ exploration تصادفی کمتر شود.
    demos = []
    for demo_pattern in ("cpu_heavy", "memory_heavy", "mixed"):
        demos.extend(
            collect_heuristic_demos(
                AdvancedSchedulingEnv(workload_pattern=demo_pattern),
                policy_name="best_fit",
                episodes=6,
            )
        )
        demos.extend(
            collect_heuristic_demos(
                AdvancedSchedulingEnv(workload_pattern=demo_pattern),
                policy_name="shortest_job_first",
                episodes=6,
            )
        )
    torch.save(demos, EXPERT_DATASET_PATH)
    pretrain_policy_from_demos(model, demos, epochs=1, batch_size=64, learning_rate=1e-4)

    # Training / آموزش
    # The core RL loop now consumes the environment and callback stack above.
    # حلقهٔ اصلی RL حالا از محیط و callbackهای بالا استفاده می‌کند.
    core.logger.info("Training started...")
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=[checkpoint_callback, eval_callback, diagnostics_callback, entropy_callback, profiling_callback, curriculum_callback],
        progress_bar=False,
    )

    # Save outputs / ذخیرهٔ خروجی‌ها
    # Runtime artifacts are always written under generated/ for a clean root tree.
    # همهٔ خروجی‌های زمان اجرا زیر generated/ ذخیره می‌شوند تا روت تمیز بماند.
    core.logger.info("Saving model...")
    model.save(MODEL_BASE_PATH)
    env.save(VECNORMALIZE_PATH)
    pd.DataFrame(diagnostics_callback.history).to_csv(PPO_DIAGNOSTICS_PATH, index=False)

    if hasattr(env, "env_method"):
        try:
            profiling_stats = env.env_method("get_profiling_stats")
            if profiling_stats:
                core.logger.info("Average env profiling stats: %s", profiling_stats[0])
        except Exception:
            pass

    if profiling_callback.history:
        profiling_df = pd.DataFrame(profiling_callback.history)
        profiling_df.to_csv(PPO_PROFILE_TIMING_PATH, index=False)
        if "phase" in profiling_df.columns:
            summary = profiling_df.groupby("phase")["seconds"].mean().to_dict()
            core.logger.info("Training timing summary (avg seconds): %s", summary)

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
            core.logger.info("Top environment hotspots by total runtime:")
            for rank, (name, value) in enumerate(hotspot_items, start=1):
                core.logger.info("%s. %s: %.6f ms", rank, name, value)
    except Exception:
        pass

    # Evaluation / ارزیابی
    # Use the trained agent and classical baselines on multiple workload patterns.
    # عامل آموزش‌دیده و baselineها روی چند الگوی workload سنجیده می‌شوند.
    core.logger.info("Running evaluation...")
    patterns = ["mixed", "burst", "cpu_heavy", "memory_heavy", "periodic"]
    results = []

    for pattern in patterns:
        # Each pattern probes a different workload regime so the benchmark is not one-dimensional.
        # هر pattern یک regime متفاوت را می‌سنجد تا benchmark تک‌بعدی نباشد.
        core.logger.info("Evaluating pattern=%s", pattern)
        eval_env = make_eval_env(workload_pattern=pattern, n_envs=1)
        eval_env = VecNormalize.load(str(VECNORMALIZE_PATH), eval_env)
        eval_env.training = False
        eval_env.norm_reward = False

        raw_eval_env = AdvancedSchedulingEnv(workload_pattern=pattern)

        # Learned policy evaluation / ارزیابی policy یادگرفته‌شده
        ppo_reward, ppo_metrics = evaluate_policy(model, eval_env)
        ppo_summary = summarize_evaluation(ppo_metrics)
        core.logger.info("Evaluation summary for %s / PPO: %s", pattern, ppo_summary)
        core.logger.info(
            "Policy sanity for %s / PPO: %s",
            pattern,
            {
                "schedules_any_jobs": ppo_summary["schedules_any_jobs"],
                "utilization_nonzero": ppo_summary["utilization"] > 0,
                "collapse_detected": ppo_summary["collapse_detected"],
            },
        )
        results.append(
            {
                "Pattern": pattern,
                "Policy": "RecurrentPPO",
                "Reward": ppo_reward,
                "Utilization": float(ppo_summary["utilization"]),
                "RejectionRate": float(ppo_summary["rejection_rate"]),
                "QueueSize": float(ppo_summary["mean_queue_size"]),
                "CompletedJobs": float(ppo_summary["completed_jobs"]),
                "OverloadFrequency": float(ppo_summary["overload_frequency"]),
            }
        )

        # Heuristic baselines are evaluated on the same pattern and same env class.
        # baselineهای heuristic روی همان الگو و همان کلاس محیط ارزیابی می‌شوند.
        ff = FirstFitScheduler(raw_eval_env)
        ff_reward, ff_metrics = evaluate_policy(ff, raw_eval_env)
        ff_summary = summarize_evaluation(ff_metrics)
        core.logger.info("Evaluation summary for %s / FirstFit: %s", pattern, ff_summary)
        results.append({"Pattern": pattern, "Policy": "FirstFit", "Reward": ff_reward, "Utilization": float(ff_summary["utilization"]), "RejectionRate": float(ff_summary["rejection_rate"]), "QueueSize": float(ff_summary["mean_queue_size"]), "CompletedJobs": float(ff_summary["completed_jobs"]), "OverloadFrequency": float(ff_summary["overload_frequency"])})

        bf = BestFitScheduler(raw_eval_env)
        bf_reward, bf_metrics = evaluate_policy(bf, raw_eval_env)
        bf_summary = summarize_evaluation(bf_metrics)
        core.logger.info("Evaluation summary for %s / BestFit: %s", pattern, bf_summary)
        results.append({"Pattern": pattern, "Policy": "BestFit", "Reward": bf_reward, "Utilization": float(bf_summary["utilization"]), "RejectionRate": float(bf_summary["rejection_rate"]), "QueueSize": float(bf_summary["mean_queue_size"]), "CompletedJobs": float(bf_summary["completed_jobs"]), "OverloadFrequency": float(bf_summary["overload_frequency"])})

        ll = LeastLoadedScheduler(raw_eval_env)
        ll_reward, ll_metrics = evaluate_policy(ll, raw_eval_env)
        ll_summary = summarize_evaluation(ll_metrics)
        core.logger.info("Evaluation summary for %s / LeastLoaded: %s", pattern, ll_summary)
        results.append({"Pattern": pattern, "Policy": "LeastLoaded", "Reward": ll_reward, "Utilization": float(ll_summary["utilization"]), "RejectionRate": float(ll_summary["rejection_rate"]), "QueueSize": float(ll_summary["mean_queue_size"]), "CompletedJobs": float(ll_summary["completed_jobs"]), "OverloadFrequency": float(ll_summary["overload_frequency"])})

        sjf = ShortestJobFirstScheduler(raw_eval_env)
        sjf_reward, sjf_metrics = evaluate_policy(sjf, raw_eval_env)
        sjf_summary = summarize_evaluation(sjf_metrics)
        core.logger.info("Evaluation summary for %s / ShortestJobFirst: %s", pattern, sjf_summary)
        results.append({"Pattern": pattern, "Policy": "ShortestJobFirst", "Reward": sjf_reward, "Utilization": float(sjf_summary["utilization"]), "RejectionRate": float(sjf_summary["rejection_rate"]), "QueueSize": float(sjf_summary["mean_queue_size"]), "CompletedJobs": float(sjf_summary["completed_jobs"]), "OverloadFrequency": float(sjf_summary["overload_frequency"])})

        bfk = BackfillingScheduler(raw_eval_env)
        bfk_reward, bfk_metrics = evaluate_policy(bfk, raw_eval_env)
        bfk_summary = summarize_evaluation(bfk_metrics)
        core.logger.info("Evaluation summary for %s / Backfilling: %s", pattern, bfk_summary)
        results.append({"Pattern": pattern, "Policy": "Backfilling", "Reward": bfk_reward, "Utilization": float(bfk_summary["utilization"]), "RejectionRate": float(bfk_summary["rejection_rate"]), "QueueSize": float(bfk_summary["mean_queue_size"]), "CompletedJobs": float(bfk_summary["completed_jobs"]), "OverloadFrequency": float(bfk_summary["overload_frequency"])})

        drf = DRFScheduler(raw_eval_env)
        drf_reward, drf_metrics = evaluate_policy(drf, raw_eval_env)
        drf_summary = summarize_evaluation(drf_metrics)
        core.logger.info("Evaluation summary for %s / DRF: %s", pattern, drf_summary)
        results.append({"Pattern": pattern, "Policy": "DRF", "Reward": drf_reward, "Utilization": float(drf_summary["utilization"]), "RejectionRate": float(drf_summary["rejection_rate"]), "QueueSize": float(drf_summary["mean_queue_size"]), "CompletedJobs": float(drf_summary["completed_jobs"]), "OverloadFrequency": float(drf_summary["overload_frequency"])})

        rr = RoundRobinScheduler(raw_eval_env)
        rr_reward, rr_metrics = evaluate_policy(rr, raw_eval_env)
        rr_summary = summarize_evaluation(rr_metrics)
        core.logger.info("Evaluation summary for %s / RoundRobin: %s", pattern, rr_summary)
        results.append({"Pattern": pattern, "Policy": "RoundRobin", "Reward": rr_reward, "Utilization": float(rr_summary["utilization"]), "RejectionRate": float(rr_summary["rejection_rate"]), "QueueSize": float(rr_summary["mean_queue_size"]), "CompletedJobs": float(rr_summary["completed_jobs"]), "OverloadFrequency": float(rr_summary["overload_frequency"])})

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
        core.logger.info("Combined policy summary for %s: %s", pattern, pattern_summary)
        core.logger.info("Policy sanity for %s: %s", pattern, {"schedules_any_jobs": pattern_summary["schedules_any_jobs"], "utilization_nonzero": pattern_summary["utilization"] > 0, "collapse_detected": pattern_summary["collapse_detected"]})

    df = pd.DataFrame(results)
    # Aggregate all benchmarks into a single table for CSV export and plotting.
    # همهٔ benchmarkها در یک جدول جمع می‌شوند تا هم CSV و هم نمودار ساخته شود.
    final_summary = {
        "mean_reward": float(df["Reward"].mean()),
        "std_reward": float(df["Reward"].std(ddof=0)),
        "mean_queue_size": float(df["QueueSize"].mean()),
        "rejection_rate": float(df["RejectionRate"].mean()),
        "utilization": float(df["Utilization"].mean()),
        "overload_frequency": float(df["OverloadFrequency"].mean()),
        "scheduling_success_rate": float(1.0 - df["RejectionRate"].mean()),
    }
    core.logger.info("Final evaluation summary: %s", final_summary)
    df.to_csv(BENCHMARK_RESULTS_PATH, index=False)

    if diagnostics_callback.history:
        # Diagnostic curves help spot training instability after the run.
        # نمودارهای diagnostics برای تشخیص ناپایداری آموزش بعد از اجرا مفیدند.
        diag_df = pd.DataFrame(diagnostics_callback.history)
        diag_df.to_csv(PPO_DIAGNOSTICS_PATH, index=False)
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
        plt.savefig(PPO_TRAINING_CURVES_PATH, dpi=200)
        plt.close()

    try:
        if "ppo_metrics" in locals():
            # Node-frequency bars give a quick view of placement bias.
            # نمودار فراوانی nodeها یک نمای سریع از سوگیری placement می‌دهد.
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
                plt.savefig(PPO_ACTION_FREQUENCY_PATH, dpi=200)
                plt.close()
    except Exception:
        pass

    print("\n")
    print("=" * 80)
    print(df)
    print("=" * 80)

    plt.figure(figsize=(14, 7))
    # Final comparison plot: reward per policy over workload patterns.
    # نمودار نهایی: reward هر policy روی الگوهای مختلف workload.
    for policy in df["Policy"].unique():
        subset = df[df["Policy"] == policy]
        plt.plot(subset["Pattern"], subset["Reward"], marker="o", linewidth=2, label=policy)
    plt.title("Advanced RL Scheduling Comparison")
    plt.xlabel("Workload Pattern")
    plt.ylabel("Average Reward")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(SCHEDULER_RESULTS_PATH, dpi=300)
    plt.show()
    core.logger.info("Finished.")


if __name__ == "__main__":
    run()
