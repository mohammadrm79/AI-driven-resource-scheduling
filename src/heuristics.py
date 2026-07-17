from __future__ import annotations

import numpy as np


class FirstFitScheduler:
    def __init__(self, env):
        # Heuristic baseline over the same environment interface as the RL agent.
        # baseline heuristic با همان interface محیطی عامل RL.
        self.env = env

    def predict(self, obs):
        job = self.env.current_job
        for node_id in range(self.env.n_nodes):
            if self.env._can_schedule(node_id, job):
                return node_id
        return self.env.n_nodes


class RoundRobinScheduler:
    def __init__(self, env):
        # Rotate across nodes to avoid bias toward a single machine.
        # چرخش بین نودها برای جلوگیری از سوگیری به یک ماشین خاص.
        self.env = env
        self.current = -1

    def predict(self, obs):
        job = self.env.current_job
        for _ in range(self.env.n_nodes):
            self.current = (self.current + 1) % self.env.n_nodes
            if self.env._can_schedule(self.current, job):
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
        # Dominant Resource Fairness baseline.
        # baseline مبتنی بر عدالت منبع غالب (DRF).
        self.env = env

    def predict(self, obs):
        # Choose the node that minimizes the dominant resource share after placement.
        # نودی انتخاب می‌شود که بیشترین سهم منبع پس از استقرار را حداقل کند.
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
