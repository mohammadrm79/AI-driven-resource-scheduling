# AI-Driven Resource Scheduling

An end-to-end reinforcement learning simulation for cloud resource scheduling.

The project models a heterogeneous cluster, generates synthetic workloads, and trains an RL agent to decide where jobs should run or whether they should be rejected. It also benchmarks the learned policy against classic heuristic schedulers.

## What This Project Is

This repository is a research-style simulation of resource management in cloud/cluster environments.

It is designed to answer a practical question:

> Can a learning-based scheduler outperform static heuristics when resource demand, workload shape, and queue pressure change over time?

The answer is explored through:

- A custom Gymnasium environment
- PPO / RecurrentPPO-based training
- Optional action masking support
- Heuristic baselines such as First Fit, Best Fit, Round Robin, DRF, and Shortest Job First
- Training diagnostics and evaluation plots

## How It Starts

The main entry point is:

- [`main.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/main.py)

That script does the following:

1. Creates the training and evaluation environments
2. Builds the RL model
3. Generates imitation warm-start data
4. Trains the policy
5. Saves checkpoints and diagnostics into `generated/`
6. Evaluates the trained model against baseline schedulers
7. Writes final plots and benchmark results

The core simulation logic lives in `src/`:

- [`src/environment.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/environment.py)
- [`src/modeling.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/modeling.py)
- [`src/evaluation.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/evaluation.py)
- [`src/callbacks.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/callbacks.py)
- [`src/heuristics.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/heuristics.py)
- [`src/paths.py`](/home/mohammadreza/projects/AI-driven-resource-scheduling/src/paths.py)

## Method Used

The project uses reinforcement learning with a scheduling environment.

### Environment

The environment simulates:

- Heterogeneous nodes with different CPU and memory capacities
- A job queue
- Running jobs and resource release
- Workload patterns such as:
  - CPU-heavy
  - Memory-heavy
  - Burst
  - Periodic
  - Mixed

### Agent

The agent is trained with:

- `RecurrentPPO` when masking is not used
- `MaskablePPO` when action masking is available

Why this matters:

- Scheduling has temporal structure
- A recurrent policy can remember recent cluster state
- Action masking prevents invalid scheduling choices

### Reward Design

The reward encourages:

- Higher utilization
- Fewer invalid or wasteful actions
- Better packing and lower fragmentation
- Lower queue pressure
- Successful scheduling of jobs

It penalizes:

- Rejection
- Overload
- Invalid actions
- No-op behavior when valid actions exist

### Baselines

The project also evaluates non-learning schedulers:

- First Fit
- Round Robin
- Best Fit
- Least Loaded
- Shortest Job First
- Backfilling
- DRF

This makes the comparison more meaningful than looking only at training reward.

## Project Goal

The goal is not just to train a policy that gets a high score in simulation.

The real goal is to build a scheduling system that:

- Adapts to changing workloads
- Uses limited resources more efficiently
- Reduces queue congestion
- Avoids invalid decisions
- Produces measurable scheduling behavior that can be studied and improved

In other words, this is a prototype for intelligent scheduling in cloud-like systems.

## Repository Structure

```text
.
├── main.py
├── src/
│   ├── callbacks.py
│   ├── core.py
│   ├── environment.py
│   ├── evaluation.py
│   ├── heuristics.py
│   ├── modeling.py
│   └── paths.py
└── generated/
    ├── benchmark_results.csv
    ├── best_model/
    ├── checkpoints/
    ├── eval_logs/
    ├── expert_dataset.pt
    ├── next_gen_scheduler.zip
    ├── ppo_diagnostics.csv
    ├── ppo_profile_timing.csv
    ├── ppo_training_curves.png
    ├── sb3_logs/
    ├── scheduler_results.png
    └── vecnormalize_stats.pkl
```

## Output Directory

All runtime artifacts are stored in `generated/`.

This includes:

- Trained models
- Vector normalization statistics
- Checkpoints
- Evaluation logs
- Diagnostic CSV files
- Final benchmark plots
- Imitation warm-start dataset

Keeping outputs in one directory makes the repository cleaner and the paths easier to manage.

## Installation From Scratch

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 3. Install the runtime dependencies

The project relies on the following core packages:

- `numpy`
- `gymnasium`
- `torch`
- `stable-baselines3`
- `sb3-contrib`
- `matplotlib`
- `pandas`

Recommended install:

```bash
pip install numpy gymnasium torch stable-baselines3 sb3-contrib matplotlib pandas
```

If your platform needs a specific PyTorch build, install PyTorch first using the official selector, then install the rest.

### 4. Optional: install from `requirements.txt`

This repository also contains a broad `requirements.txt`, but it includes many environment-specific packages that are not needed for this project alone.

If you want to use the repository exactly as-is in the current environment, you can still run:

```bash
pip install -r requirements.txt
```

For a clean fresh setup, the minimal install above is usually better.

## Running the Project

From the repository root:

```bash
python main.py
```

Common optional arguments:

```bash
python main.py --total-timesteps 80000 --num-envs 4 --eval-episodes 5
```

Debug/profiling mode:

```bash
python main.py --debug
```

## What Happens During Execution

The run flow is:

1. Verify the environment with `check_env`
2. Build vectorized training and evaluation environments
3. Generate heuristic demonstrations
4. Warm-start the policy with imitation data
5. Train the RL agent
6. Save model and normalization state
7. Run benchmark evaluation on multiple workload patterns
8. Save CSV files and plots into `generated/`

## Main Outputs

After a successful run, you should see:

- `generated/next_gen_scheduler.zip`
- `generated/vecnormalize_stats.pkl`
- `generated/expert_dataset.pt`
- `generated/benchmark_results.csv`
- `generated/ppo_diagnostics.csv`
- `generated/ppo_profile_timing.csv`
- `generated/ppo_training_curves.png`
- `generated/scheduler_results.png`
- `generated/checkpoints/`
- `generated/best_model/`
- `generated/eval_logs/`
- `generated/sb3_logs/`

## Practical Impact

This project can be useful in domains where scheduling decisions matter:

- Cloud infrastructure management
- Cluster orchestration
- Batch job systems
- HPC-style workload allocation
- Edge computing resource allocation
- Capacity planning research

### Why It Matters

Traditional schedulers are usually rule-based. They work well only when workloads behave in expected ways.

A learned scheduler can, in principle:

- Adapt to changing traffic patterns
- Learn hidden workload structure
- Reduce manual tuning
- Balance utilization against fairness and queue delay

This can improve efficiency in real systems or serve as a research testbed for new scheduling ideas.

## Potential Industry Transformations

If extended carefully, this type of system can influence:

- Dynamic resource orchestration
- Cost-aware cloud scheduling
- Data center efficiency
- Automated workload balancing
- Elastic scaling decisions
- SLA-aware scheduling strategies

It can also reduce the gap between scheduling theory and practical operations by turning the scheduling problem into a measurable learning problem.

## Future Directions

Here are strong next steps for this project:

### 1. Add real trace replay

Use real cluster traces instead of only synthetic workloads.

### 2. Multi-objective optimization

Add explicit objectives for:

- Fairness
- Cost
- Energy consumption
- Deadline satisfaction

### 3. Partial observability and prediction

Let the agent predict future job arrivals and durations.

### 4. Hierarchical scheduling

Split the problem into:

- High-level policy
- Low-level placement policy

### 5. Multi-agent extension

Model multiple schedulers or multiple tenants competing for resources.

### 6. Stronger reward design

Reward functions can be made more stable by combining:

- Long-horizon returns
- Constraint penalties
- Fairness terms
- Queue-time objectives

### 7. Explainability layer

Add reporting so the scheduler can explain why a job was placed on a node.

### 8. Deployment interface

Expose the scheduler behind an API so it can be tested like a real orchestration service.

### 9. Visualization dashboard

Add a web dashboard to inspect:

- Cluster state
- Job queue
- Reward curves
- Node utilization

### 10. Robustness testing

Test the policy against:

- Noisy measurements
- Delayed updates
- Sudden bursts
- Node failures

## Notes

- The current environment is a simulation, not a production orchestrator.
- Training is CPU-only by design in this repository.
- The project is structured so that the main behavior stays in `src/`, while generated artifacts stay in `generated/`.

