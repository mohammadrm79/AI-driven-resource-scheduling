from __future__ import annotations

import numpy as np
import torch

try:
    from sb3_contrib.common.maskable.utils import get_action_masks
except Exception:  # pragma: no cover - optional dependency path
    get_action_masks = None

from .core import logger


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
    # Wrapper that works both for plain envs and VecEnv containers.
    # wrapper سازگار با env ساده و VecEnv است.
    if hasattr(environment, "env_method"):
        result = environment.env_method(method_name, *args, **kwargs)
        if isinstance(result, list) and len(result) == 1:
            return result[0]
        return result
    method = getattr(environment, method_name)
    if callable(method):
        return method(*args, **kwargs)
    return method


def evaluate_policy(policy, env, episodes=5):
    # Evaluate either a learned policy or a heuristic baseline with the same loop.
    # هم policy یادگرفته‌شده و هم baseline heuristic با یک حلقه ارزیابی می‌شوند.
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
        # Masking logic is needed for MaskablePPO and also for diagnostics.
        # منطق masking هم برای MaskablePPO و هم برای گزارش‌گیری لازم است.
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
        # Each episode gives one trajectory under the current workload pattern.
        # هر episode یک trajectory در workload فعلی می‌سازد.
        obs, _ = _reset_compat(env)
        done = False
        total_reward = 0
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)

        while not done:
            if hasattr(policy, "policy"):
                # Learned policy path: the model predicts directly from observations.
                # مسیر policy یادگرفته‌شده: مدل مستقیماً از observation تصمیم می‌گیرد.
                action_mask = _get_action_mask(env) if is_maskable_policy else None
                predict_kwargs = dict(state=lstm_states, episode_start=episode_starts, deterministic=True)
                if action_mask is not None:
                    predict_kwargs["action_masks"] = action_mask
                action, lstm_states = policy.predict(obs, **predict_kwargs)
                if isinstance(action, np.ndarray):
                    action = int(action.item())
            else:
                # Heuristic path: the policy object exposes a simple predict(obs).
                # مسیر heuristic: شیء policy یک predict ساده ارائه می‌دهد.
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


def summarize_evaluation(df):
    # Convert raw episode traces into comparable aggregate metrics.
    # traceهای خام episode به شاخص‌های تجمیعی قابل‌مقایسه تبدیل می‌شوند.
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


def collect_heuristic_demos(env, policy_name="best_fit", episodes=20):
    # Generate imitation-learning samples from a strong heuristic baseline.
    # نمونه‌های imitation learning از یک heuristic قوی تولید می‌شوند.
    demos = []
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        episode_start = True
        while not done:
            action = env.heuristic_action(policy_name)
            demos.append(
                {
                    "obs": obs.copy(),
                    "action": int(action),
                    "episode_start": episode_start,
                    "weight": float(1.0 + 1.5 * (env._scale_queue_size() + env.compute_fragmentation())),
                }
            )
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            episode_start = done
    return demos


def pretrain_policy_from_demos(model, demos, epochs=2, batch_size=64, learning_rate=1e-4):
    # Lightweight warm-start so the RL agent does not start from random actions.
    # warm-start سبک تا عامل RL از صفرِ کاملاً تصادفی شروع نکند.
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
            batch_indices = permutation[start : start + batch_size]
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
