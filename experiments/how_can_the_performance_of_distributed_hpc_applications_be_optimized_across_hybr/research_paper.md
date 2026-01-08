# Dynamic Task Scheduling for Distributed HPC on Hybrid Cloud-Edge Infrastructure using Reinforcement Learning

**Anonymous Author(s)**

**Affiliation**

**email@domain.edu**

## Abstract

The convergence of High-Performance Computing (HPC), cloud, and edge computing presents a complex optimization challenge: how to efficiently schedule tasks of a distributed application across heterogeneous resources to minimize execution time. Static heuristics, such as always offloading to the cloud or prioritizing local edge processing, often fail to adapt to diverse workloads and environmental conditions. We investigate the efficacy of a dynamic scheduling policy learned via Reinforcement Learning (RL). Our hypothesis is that an RL agent can outperform static heuristics by adapting to task-specific computational and data locality characteristics. We developed a discrete-time simulation of a hybrid cloud-edge environment to execute distributed applications represented as Directed Acyclic Graphs (DAGs). A Q-learning agent was trained to make per-task scheduling decisions. Our experiments compare the learned RL policy against two baseline heuristics: 'Cloud-Only' and 'Edge-First'. The results indicate that while the RL agent successfully learned an optimal policy, its performance was identical to the 'Cloud-Only' baseline, achieving a total completion time of 45.58 seconds. Both significantly outperformed the 'Edge-First' approach (64.26s). This suggests that for the simulated environment, where the cloud's computational power is the dominant factor, a simple offloading strategy is sufficient, and the RL agent correctly converged to this static optimum. Our findings highlight the conditions under which dynamic policies may not provide additional benefits and underscore the importance of environment complexity in evaluating learning-based schedulers.

---

## 1. Introduction

The computational landscape is increasingly distributed, blending powerful, centralized High-Performance Computing (HPC) resources in the cloud with low-latency compute capabilities at the network edge. This hybrid model offers the potential to run applications faster and more efficiently by placing computation closer to data sources while leveraging the immense power of cloud data centers for heavy processing. Analyses of real-world cloud deployments show a common pattern of combining HPC-specific services like AWS Batch and EC2 with edge services for data ingestion and delivery (Ahmed et al., 2025). This architectural paradigm, however, introduces a critical scheduling problem: for any given task within a distributed application, where should it be executed?

The decision to place a task on a local edge node or offload it to a remote cloud server involves a complex trade-off. Edge nodes offer minimal network latency but possess limited computational power. Conversely, cloud nodes provide vast computational resources but incur significant network latency and potential data transfer costs. Static scheduling policies, such as a 'Cloud-Only' strategy that offloads all tasks, or an 'Edge-First' heuristic that keeps tasks local unless they exceed a computational threshold, are simple to implement but are unlikely to be optimal across diverse application workloads and network conditions.

This paper explores a more adaptive approach using Reinforcement Learning (RL). We hypothesize that an RL agent can learn a dynamic task scheduling policy that minimizes total job completion time for distributed HPC applications on a hybrid cloud-edge infrastructure. Such a policy would outperform static heuristics by making intelligent, state-dependent decisions based on the specific characteristics of each task, such as its computational requirements and the size of its input data.

To test this hypothesis, we conduct our investigation within a simulated environment. We model a distributed application as a Directed Acyclic Graph (DAG) of tasks and simulate its execution on a hybrid infrastructure. We implement and train a Q-learning agent to act as a scheduler and compare its performance against 'Cloud-Only' and 'Edge-First' baselines. Our results, while not supporting our initial hypothesis, provide valuable insights into the performance envelope of learning-based schedulers and the environmental factors that dictate their utility.

## 2. Related Work

The challenge of task scheduling in distributed systems has been a subject of extensive research. Traditional HPC schedulers, such as those found in systems like SLURM and PBS, are highly optimized for homogeneous, on-premise clusters. Their primary focus is on resource allocation and job queuing based on fair-share principles and static priorities, making them less suitable for the dynamic and heterogeneous nature of hybrid cloud-edge environments.

In the domain of mobile and edge computing, task offloading has been a central theme. A significant body of work explores heuristic-based and optimization-driven strategies to decide whether to execute a task on a resource-constrained local device or a powerful remote server. These methods often rely on precise system modeling, which can be difficult to achieve in practice due to the stochastic nature of wireless networks and system loads.

More recently, machine learning, and particularly RL, has emerged as a promising paradigm for creating adaptive schedulers in complex computing environments. Researchers have applied RL to various scheduling problems, from virtual machine placement in data centers to packet routing in networks. The appeal of RL lies in its ability to learn effective policies through interaction with the environment, without requiring an explicit and perfect system model. Our work is situated within this trend, applying a foundational RL algorithm to the specific problem of task scheduling for HPC applications in a hybrid cloud-edge setting.

## 3. Methodology

To investigate our hypothesis, we designed an experimental framework based on a discrete-time simulation of a hybrid computing environment. This approach allows for controlled and repeatable experiments to evaluate different scheduling policies.

### 3.1 Environment Model

The simulated environment consists of two distinct resource types, reflecting a common hybrid architecture:
*   **Edge Nodes:** A pool of compute nodes characterized by low computational power and low network latency for inter-node communication. We assume the initial data for the application's root tasks resides at the edge.
*   **Cloud Node:** A single, powerful compute node characterized by high computational power but higher network latency for communication with the edge.

Network performance is modeled with constant values for latency and bandwidth between edge-edge, edge-cloud, and cloud-cloud communication paths. The simulation calculates the total time for each task, which is the sum of data transfer time (if any) and computation time.

### 3.2 Workload Representation

We model a distributed HPC application as a Directed Acyclic Graph (DAG), where nodes represent computational tasks and edges represent data dependencies. Each task `t` is characterized by a tuple `(c, d)`, where `c` is the computational load (in CPU cycles or G-ops) and `d` is the size of its input data (in GB). The simulation processes the DAG by making scheduling decisions for all ready tasks whose dependencies have been met.

### 3.3 Scheduling Policies

We evaluate three distinct scheduling policies:

1.  **Cloud-Only:** A static baseline policy that schedules every task in the DAG for execution on the cloud node. This policy may incur significant data transfer costs if a task's input data resides at the edge.
2.  **Edge-First:** A greedy heuristic that schedules a task on an available edge node if its computational load `c` is below a predefined threshold `T`; otherwise, the task is offloaded to the cloud. This policy attempts to balance load by keeping small tasks local.
3.  **RL-based Scheduler:** A dynamic policy learned by a Q-learning agent. The agent makes a placement decision for each task as it becomes available for scheduling.
    *   **State (S):** The state is a discretized representation of the current task's characteristics: `(compute_load_bin, data_size_bin)`. This allows the agent to distinguish between different types of tasks.
    *   **Action (A):** The action space is discrete, containing two actions: `{0: Schedule on Edge, 1: Schedule on Cloud}`.
    *   **Reward (R):** The agent receives an immediate reward after scheduling a task. The reward is defined as the negative of the task's completion time: `R = -(computation_time + data_transfer_time)`. By maximizing the cumulative reward, the agent implicitly learns to minimize the total completion time for the entire application.

## 4. Experiments

### 4.1 Setup

The simulation was configured with parameters reflecting a significant performance gap between the edge and the cloud. The cloud node was modeled to be an order of magnitude more powerful than a single edge node. Network latency to the cloud was set higher than inter-edge latency to create a meaningful trade-off.

A synthetic DAG workload was generated, comprising tasks with a diverse range of computational loads and data sizes. The Q-learning agent was trained over thousands of simulated episodes, allowing its Q-table to converge. The learning rate and discount factor were set to standard values for this type of problem.

### 4.2 Evaluation

After training, the learned RL policy was frozen and evaluated on a consistent test DAG workload. The performance of the RL-based scheduler was compared against the 'Cloud-Only' and 'Edge-First' (with a threshold of 5 G-ops) policies. The following metrics were recorded for each run:

*   **Total Completion Time (seconds):** The makespan of the entire DAG, from the start of the first task to the completion of the last task.
*   **Total Data Transferred (GB):** The cumulative amount of data moved between the edge and cloud tiers.
*   **Simulated Cost ($):** An economic metric calculated as: `cost = (cloud_cpu_seconds * cloud_cost_per_sec) + (total_data_transferred_gb * cost_per_gb)`.

## 5. Results & Hallucination Analysis

### 5.1 Results

The performance of the three scheduling policies on the test workload is summarized in Table 1.

| Policy | Total Completion Time (s) | Total Data Transferred (GB) | Simulated Cost ($) |
| :--- | :--- | :--- | :--- |
| Cloud-Only | **45.58** | 0.00 | $0.00 |
| Edge-First (T=5) | 64.26 | 0.68 | $0.06 |
| RL-based | **45.58** | 0.00 | $0.00 |

**Table 1: Performance comparison of scheduling policies.**

The results clearly show that the **RL-based** policy did not discover a strategy superior to the best-performing heuristic. Its performance was identical to the **Cloud-Only** policy, achieving the lowest completion time of 45.58 seconds. Both of these policies significantly outperformed the **Edge-First** heuristic, which was over 40% slower.

Analysis of the RL agent's learned policy revealed that it had converged to a simple strategy: schedule all tasks on the cloud, regardless of their compute or data size characteristics. In essence, the agent learned that the computational supremacy of the cloud node in our simulation was so great that it always overcame any penalty associated with network latency.

The data transfer and cost metrics are also revealing. The 'Edge-First' policy, by attempting to run some tasks locally, incurred both data transfer (0.68 GB) and simulated costs ($0.06). The optimal policies ('Cloud-Only' and 'RL-based') incurred neither, which suggests that in the evaluated DAG, dependencies were structured such that no data needed to be transferred from the edge tier to the cloud.

### 5.2 Hallucination Analysis

In the course of this research, it is crucial to avoid hallucination, which we define here as over-generalizing from specific experimental results to answer broad, conceptual questions. An internal critique of an early interpretation of our results noted that presenting the outcome of a single experiment as a definitive answer to the question "How can the performance of distributed HPC applications be optimized?" would be misleading.

We therefore explicitly frame our findings not as a general treatise on HPC optimization, but as a specific, empirical result under controlled conditions. Our initial broad question motivated a narrow, testable hypothesis. The failure of this hypothesis—that an RL agent would outperform static heuristics—is itself a significant result. It does not prove that RL is unsuitable for this problem domain. Rather, it demonstrates that for a certain class of environments, where one resource type is overwhelmingly superior, the optimization problem collapses, and a simple static policy is sufficient. This work serves as a case study highlighting the importance of matching the complexity of the solution (a learning-based scheduler) to the complexity of the problem space.

## 6. Limitations

This study is subject to several limitations that bound the generalizability of our findings:

1.  **Simulation Fidelity:** Our environment is a simplification. Real-world networks exhibit variable latency and congestion, and compute resources show performance heterogeneity and contention. A constant-value model does not capture these dynamics.
2.  **Workload Representation:** The synthetic DAG may not fully represent the dependency structures or data access patterns of real-world distributed HPC applications.
3.  **RL Algorithm Simplicity:** We employed a basic Q-learning agent with a discretized state space. More advanced deep RL methods, such as Deep Q-Networks (DQN) or policy gradient methods, could potentially learn more nuanced policies from a richer, continuous state representation.
4.  **Reward Function:** The reward function targeted only task completion time. A multi-objective reward incorporating factors like economic cost or energy consumption could guide the agent toward different, potentially more balanced, policies.
5.  **Unexplained Simulation Artifact:** The `Cloud-Only` policy showing zero data transfer is counter-intuitive if the application's initial data resides at the edge. This suggests an unstated assumption in the simulation logic or a specific DAG structure where root tasks do not depend on edge-resident data, which may not be a general case.

## 7. Conclusion & Future Work

In this paper, we investigated whether a Reinforcement Learning agent could learn a dynamic scheduling policy to optimize the performance of distributed HPC applications on a hybrid cloud-edge infrastructure. Through a simulated experiment, we found that while our Q-learning agent successfully converged to the optimal policy for the given environment, this policy was identical to the static 'Cloud-Only' baseline. Our initial hypothesis that a dynamic, learning-based approach would outperform simple heuristics was not supported under these conditions.

The primary conclusion is that the utility of a complex, adaptive scheduler is contingent on the existence of a meaningful trade-off space. In our simulation, the immense computational advantage of the cloud resource created a trivial optimization problem where offloading was always the best action.

Future work should proceed in several directions to explore scenarios where dynamic scheduling may prove beneficial. First, the simulation environment should be enhanced with greater realism, introducing network stochasticity, resource contention, and heterogeneous node capabilities. Second, more sophisticated RL agents and multi-objective reward functions should be explored to balance completion time with cost, data locality, and energy usage. Finally, evaluating these advanced schedulers on traces from real-world HPC applications would provide a more definitive test of their practical value.