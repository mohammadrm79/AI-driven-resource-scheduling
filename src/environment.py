from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import core

logger = core.logger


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
    # Curriculum manager / مدیر curriculum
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


class AdvancedSchedulingEnv(gym.Env):
    """Advanced Resource Scheduling Environment / محیط پیشرفتهٔ زمان‌بندی منابع"""

    metadata = {"render_modes": ["human"]}

    def __init__(self, n_nodes=8, max_steps=400, queue_limit=64, workload_pattern="mixed"):
        # The environment state tracks a small heterogeneous cluster and its job queue.
        # state محیط یک کلاستر ناهمگن کوچک و صف کارهای آن را نگه می‌دارد.
        super().__init__()

        self.n_nodes = n_nodes
        self.max_steps = max_steps
        self.queue_limit = queue_limit
        self.workload_pattern = workload_pattern

        # Heterogeneous cluster / کلاستر ناهمگن
        # Node capacities are intentionally non-uniform so placement decisions matter.
        # ظرفیت نودها عمداً یکنواخت نیست تا تصمیم‌گیری placement مهم بماند.
        self.node_capacities = np.array(
            [
                [1.0, 1.0],
                [1.5, 1.0],
                [1.0, 1.5],
                [2.0, 1.5],
                [1.2, 2.0],
                [2.0, 2.0],
                [3.0, 2.5],
                [2.5, 3.0],
            ],
            dtype=np.float32,
        )

        # Current allocated resources per node.
        # منابع تخصیص‌یافتهٔ فعلی برای هر نود.
        self.node_usage = np.zeros((self.n_nodes, 2), dtype=np.float32)
        self.running_jobs = [[] for _ in range(self.n_nodes)]
        # Waiting jobs are stored in a bounded queue to model admission pressure.
        # کارهای در انتظار در یک صف محدود نگه‌داری می‌شوند تا فشار admission شبیه‌سازی شود.
        self.queue = deque(maxlen=self.queue_limit)
        self.current_job = None
        self.current_step = 0

        # Action space / فضای عمل
        # N nodes plus one reject action.
        # n نود به‌علاوهٔ یک عمل reject.
        self.action_space = spaces.Discrete(self.n_nodes + 1)

        # Observation space / فضای مشاهده
        # Observation layout packs node state, job state, and global cluster stats.
        # ساختار observation شامل وضعیت نودها، وضعیت job و آمار کلی کلاستر است.
        obs_size = self.n_nodes * 7 + 26
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32)

        # Statistics / آمار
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
        self.profile_timer = core.ProfileTimer()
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
        # Reward weights encode the optimization priorities of the scheduler.
        # وزن‌های reward اولویت‌های بهینه‌سازی زمان‌بند را مشخص می‌کنند.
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
        # Average normalized CPU and memory usage across nodes.
        # میانگین استفادهٔ نرمال‌شدهٔ CPU و memory در همهٔ نودها.
        cpu_util = float(np.mean(np.clip(self.node_usage[:, 0] / self.node_capacities[:, 0], 0.0, 1.0)))
        mem_util = float(np.mean(np.clip(self.node_usage[:, 1] / self.node_capacities[:, 1], 0.0, 1.0)))
        utilization = float(np.clip((cpu_util + mem_util) / 2.0, 0.0, 1.0))
        return utilization, cpu_util, mem_util

    def compute_fragmentation(self):
        # Fragmentation grows when free resources are split unevenly across nodes.
        # fragmentation وقتی منابع آزاد بین نودها ناهمگون پخش شوند بیشتر می‌شود.
        free_cpu = np.clip(self.node_capacities[:, 0] - self.node_usage[:, 0], 0.0, self.node_capacities[:, 0])
        free_mem = np.clip(self.node_capacities[:, 1] - self.node_usage[:, 1], 0.0, self.node_capacities[:, 1])
        free_total = np.maximum(self.node_capacities.sum(axis=1), 1e-8)
        frag = np.mean(np.minimum(free_cpu, free_mem) / free_total)
        imbalance = np.var(
            (self.node_usage[:, 0] / np.maximum(self.node_capacities[:, 0], 1e-8))
            - (self.node_usage[:, 1] / np.maximum(self.node_capacities[:, 1], 1e-8))
        )
        return float(np.clip(frag + imbalance, 0.0, 1.0))

    def compute_queue_stats(self):
        # Queue statistics summarize waiting pressure and backlog size.
        # آمار صف فشار انتظار و اندازهٔ backlog را خلاصه می‌کند.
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
        # Estimate how many nodes could host the current job and how good the fit is.
        # تخمین می‌زند چند نود می‌توانند job فعلی را بپذیرند و fit چقدر خوب است.
        job = self.current_job if job is None else job
        if job is None:
            return 0.0, 0.0, 0.0
        free_cpu = np.clip(self.node_capacities[:, 0] - self.node_usage[:, 0], 0.0, self.node_capacities[:, 0])
        free_mem = np.clip(self.node_capacities[:, 1] - self.node_usage[:, 1], 0.0, self.node_capacities[:, 1])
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
        # Lower score means a better packing decision for the given node.
        # امتیاز کمتر یعنی تصمیم packing بهتر برای آن نود.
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
        # Apply placement and update both resource counters and running-job lists.
        # placement اعمال می‌شود و هم شمارندهٔ منابع و هم فهرست jobهای در حال اجرا به‌روزرسانی می‌شوند.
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
        return {"before_cpu": before_cpu, "before_mem": before_mem, "after_cpu": after_cpu, "after_mem": after_mem}

    def _register_rejection(self):
        # Rejection also increases no-op streak pressure.
        # reject کردن هم فشار no-op را بیشتر می‌کند.
        self.total_rejected_jobs += 1
        self.profile_rejected_count += 1
        self._noop_streak += 1

    def _register_invalid_action(self):
        # Invalid action tracking helps detect policy collapse or mask misuse.
        # رهگیری action نامعتبر به تشخیص collapse policy یا استفادهٔ نادرست از mask کمک می‌کند.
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
        # Running averages are used later for info dicts and evaluation summaries.
        # میانگین‌های جاری بعداً برای info dict و خلاصهٔ ارزیابی استفاده می‌شوند.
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
        # Mask invalid placements so the RL agent can focus on viable choices.
        # عمل‌های نامعتبر mask می‌شوند تا عامل RL فقط روی گزینه‌های معتبر تمرکز کند.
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
        # Exposed for MaskablePPO and for downstream diagnostics.
        # برای MaskablePPO و همچنین برای diagnostics در دسترس قرار می‌گیرد.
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
            logger.warning("Ignoring curriculum n_nodes change from %s to %s to keep action space fixed.", self.n_nodes, n_nodes)
        if queue_limit is not None:
            self.queue_limit = queue_limit
            self.queue = deque(self.queue, maxlen=self.queue_limit)
        if max_steps is not None:
            self.max_steps = max_steps
        if workload_pattern is not None:
            self.workload_pattern = workload_pattern

    # Workload generation / تولید workload
    def _generate_job(self):
        # Synthetic workload generation creates several demand regimes.
        # تولید synthetic workload چند رژیم تقاضا ایجاد می‌کند.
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
            cpu = 1.0 + 0.8 * np.sin(2 * np.pi * 4 * t) + np.random.uniform(0.0, 0.2)
            mem = 0.7 + 0.3 * np.cos(2 * np.pi * 2 * t)
        else:
            cpu = np.random.uniform(0.2, 1.5)
            mem = np.random.uniform(0.2, 1.5)
        duration = np.random.randint(3, 30)
        priority = np.random.randint(1, 4)
        return Job(cpu=max(cpu, 0.1), memory=max(mem, 0.1), duration=duration, remaining=duration, priority=priority)

    def _queue_job(self, job):
        # Queue admission models temporary buffering when direct placement fails.
        # ورود به صف، بافر موقت هنگام شکست placement مستقیم را مدل می‌کند.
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
        if not core.DEBUG_PROFILING:
            return
        summary = self.profile_timer.summary()
        if summary:
            logger.info("Profile summary | %s", summary)

    def _update_running_jobs(self):
        # Decrement remaining times and release resources when jobs complete.
        # remaining time کم می‌شود و با اتمام job، منابع آزاد می‌گردند.
        update_start = time.perf_counter() if core.DEBUG_PROFILING else None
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
        if core.DEBUG_PROFILING and update_start is not None:
            duration = time.perf_counter() - update_start
            self.profile_update_running_jobs_time += duration
            self.profile_timer.add("update_running_jobs", duration)
        return completed

    def _can_schedule(self, node_id, job):
        can_start = time.perf_counter() if core.DEBUG_PROFILING else None
        future_cpu = self.node_usage[node_id][0] + job.cpu
        future_mem = self.node_usage[node_id][1] + job.memory
        result = future_cpu <= self.node_capacities[node_id][0] and future_mem <= self.node_capacities[node_id][1]
        if core.DEBUG_PROFILING and can_start is not None:
            duration = time.perf_counter() - can_start
            self.profile_can_schedule_time += duration
            self.profile_timer.add("can_schedule", duration)
        return result

    def _get_obs(self):
        # Build a dense normalized observation vector for the policy network.
        # یک بردار observation نرمال‌شده و فشرده برای policy ساخته می‌شود.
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
        if hasattr(self, "_exact_feasible_count"):
            exact_feasible_ratio = float(self._exact_feasible_count / max(self.n_nodes, 1))
        else:
            exact_feasible_ratio = feasible_ratio
        current_job = self.current_job
        if current_job is not None:
            obs[index] = current_job.cpu / 3.0
            obs[index + 1] = current_job.memory / 3.0
            obs[index + 2] = current_job.duration / self._max_duration
            obs[index + 3] = (current_job.priority - 1) / 2.0
            obs[index + 4] = current_job.waiting_time / max(self.max_steps, 1)
            obs[index + 5] = workload_cpu_ratio
        else:
            obs[index : index + 6] = 0.0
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
        if core.DEBUG_PROFILING:
            self.profile_timer.add("get_obs", obs_duration)
        return obs

    def _calculate_reward(self, scheduled, rejected, overload, invalid_action, direct_agent_schedules, retry_schedules, fallback_schedules, completed, action_taken=None, valid_action_exists=False):
        # The reward balances utilization, feasibility, packing quality, and stability.
        # reward بین utilization، feasibility، کیفیت packing و پایداری توازن برقرار می‌کند.
        reward_start = time.perf_counter() if core.DEBUG_PROFILING else None
        if core.DEBUG_PROFILING:
            core._ts_log("reward_calc_start")
        reward = 0.0
        reward_components = {}

        reward_components["direct_agent_schedules"] = direct_agent_schedules * self.reward_weights["direct_agent_schedules"]
        reward_components["retry_schedules"] = retry_schedules * self.reward_weights["retry_schedules"]
        reward_components["fallback_schedules"] = fallback_schedules * self.reward_weights["fallback_schedules"]
        reward_components["completed"] = completed * self.reward_weights["completed"]
        reward += sum(reward_components.values())

        utilization, _, _ = self.compute_utilization()
        utilization_delta = utilization - self._prev_utilization
        reward_components["utilization"] = utilization * self.reward_weights["utilization"]
        reward_components["utilization_delta"] = max(utilization_delta, 0.0) * self.reward_weights["utilization_delta"]
        reward_components["active_nodes"] = np.sum(np.sum(self.node_usage, axis=1) > 0) * self.reward_weights["active_nodes"]
        reward += reward_components["utilization"] + reward_components["utilization_delta"] + reward_components["active_nodes"]

        cpu_var = np.var(self.node_usage[:, 0] / self.node_capacities[:, 0])
        mem_var = np.var(self.node_usage[:, 1] / self.node_capacities[:, 1])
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

        active_nodes = np.sum(np.sum(self.node_usage, axis=1) > 0)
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
        if core.DEBUG_PROFILING and reward_start is not None:
            duration = time.perf_counter() - reward_start
            self.profile_reward_time += duration
            self.profile_timer.add("reward_calc", duration)
            core._ts_log(f"reward_calc_end duration={duration * 1000.0:.3f}ms")
        return reward

    def reset(self, seed=None, options=None):
        # Reset returns the environment to a clean initial scheduling episode.
        # reset محیط را به یک episode تازه و تمیز برمی‌گرداند.
        super().reset(seed=seed)
        self.current_step = 0
        self.node_usage = np.zeros((self.n_nodes, 2), dtype=np.float32)
        self.running_jobs = [[] for _ in range(self.n_nodes)]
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

    def step(self, action):
        # One step = consume one job arrival, place or reject it, then advance time.
        # هر step یعنی دریافت یک job، placement یا reject، و سپس جلو رفتن زمان.
        step_start = time.perf_counter()
        if core.DEBUG_PROFILING:
            core._ts_log("step_start")
        self.current_step += 1
        self._queue_waiting_time_step()

        scheduled = 0
        rejected = 0
        overload = 0
        invalid_action = 0
        direct_agent_schedules = 0
        retry_schedules = 0
        fallback_schedules = 0

        # First release any jobs that finished at the beginning of this tick.
        # ابتدا jobهایی که در این tick تمام شده‌اند آزاد می‌شوند.
        completed = self._update_running_jobs()
        self.total_completed_jobs += completed

        job = self.current_job
        raw_action = int(action)
        action = raw_action
        valid_mask = self._get_valid_action_mask()
        valid_action_exists = bool(valid_mask[:-1].any())
        self._track_action_behavior(action if action < self.action_space.n else self.n_nodes, valid_action_exists)
        if not valid_mask[:-1].any():
            self.profile_saturation_count += 1
        # If the chosen action is invalid under the current state, replace it with reject.
        # اگر action انتخاب‌شده در وضعیت فعلی نامعتبر باشد، با reject جایگزین می‌شود.
        if not valid_mask[action]:
            action = self.n_nodes
            invalid_action = 1
            self._register_invalid_action()

        # Reject branch / شاخهٔ reject
        if action == self.n_nodes:
            rejected = 1
            self._register_rejection()
        else:
            # Placement branch / شاخهٔ placement
            node_id = int(action)
            if self._can_schedule(node_id, job):
                scheduled = 1
                direct_agent_schedules += 1
                self._register_schedule("agent")
                schedule_meta = self._schedule_job_on_node(node_id, job, source="agent")
                if core.DEBUG_PROFILING:
                    core._ts_log(
                        f"agent_schedule raw={raw_action} node={node_id} "
                        f"before=({schedule_meta['before_cpu']:.3f},{schedule_meta['before_mem']:.3f}) "
                        f"after=({schedule_meta['after_cpu']:.3f},{schedule_meta['after_mem']:.3f})"
                    )
            else:
                overload = 1
                self.profile_overload_count += 1
                if not self._queue_job(job):
                    rejected = 1
                    self._register_rejection()
                else:
                    self.profile_fallback_count += 1
                    fallback_schedules += 1
                self._noop_streak += 1

        queue_retry_start = time.perf_counter() if core.DEBUG_PROFILING else None
        if core.DEBUG_PROFILING:
            core._ts_log("queue_retry_start")
        # Retry queued jobs with a small budget so backlog does not grow forever.
        # کارهای صف‌شده با یک بودجهٔ کوچک دوباره امتحان می‌شوند تا backlog بی‌نهایت نشود.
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
                    if core.DEBUG_PROFILING:
                        core._ts_log(
                            f"retry_schedule node={best_node} "
                            f"before=({schedule_meta['before_cpu']:.3f},{schedule_meta['before_mem']:.3f}) "
                            f"after=({schedule_meta['after_cpu']:.3f},{schedule_meta['after_mem']:.3f})"
                        )
                else:
                    self.profile_retry_failure += 1
                    break
        if core.DEBUG_PROFILING and queue_retry_start is not None:
            duration = time.perf_counter() - queue_retry_start
            self.profile_queue_retry_time += duration
            self.profile_timer.add("queue_retry", duration)
            core._ts_log(f"queue_retry_end duration={duration * 1000.0:.3f}ms")

        # Sample the next incoming job before computing reward for this transition.
        # job بعدی قبل از محاسبهٔ reward برای این transition نمونه‌برداری می‌شود.
        self.current_job = self._generate_job()

        # Reward is computed after state transition so it reflects the full outcome.
        # reward بعد از transition حالت محاسبه می‌شود تا نتیجهٔ کامل را منعکس کند.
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

        terminated = self.current_step >= self.max_steps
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
        if core.DEBUG_PROFILING and self.profile_step_calls % 1000 == 0:
            self._record_profile_summary()

        # Info contains debugging, diagnostics, and evaluation-time statistics.
        # info شامل اطلاعات debug، diagnostics و آمار ارزیابی است.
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
        info.update(
            {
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
            }
        )

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        # Simple textual render for quick inspection during debugging.
        # render متنی ساده برای بررسی سریع هنگام debugging.
        cpu_util = np.mean(self.node_usage[:, 0] / self.node_capacities[:, 0])
        mem_util = np.mean(self.node_usage[:, 1] / self.node_capacities[:, 1])
        logger.info(f"Step={self.current_step} | Queue={len(self.queue)} | CPU={cpu_util:.2f} | MEM={mem_util:.2f}")

    def get_metrics(self):
        # Aggregate metrics used by evaluation and callbacks.
        # شاخص‌های تجمیعی برای ارزیابی و callbackها.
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
        # Runtime hotspots are exposed here for a quick performance summary.
        # نقاط داغ اجرایی برای خلاصهٔ سریع عملکرد از اینجا خوانده می‌شوند.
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
            "saturation_count": self.profile_saturation_count,
        }

    def heuristic_action(self, strategy="first_fit"):
        # Internal expert policy used both for baselines and imitation warm-start.
        # policy خبرهٔ داخلی هم برای baselineها و هم برای warm-start imitation استفاده می‌شود.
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
            return min(valid_nodes, key=lambda item: (self.compute_node_fit_score(item[1], job), item[0]))[1]
        if strategy == "least_loaded":
            return max(valid_nodes, key=lambda item: item[0])[1]
        if strategy == "shortest_job_first":
            return min(valid_nodes, key=lambda item: (job.duration, self.compute_node_fit_score(item[1], job)))[1]
        return valid_nodes[0][1]
