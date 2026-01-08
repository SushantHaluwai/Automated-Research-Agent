import numpy as np
import collections

# --- Simulation Environment Configuration ---
# Based on Senior Scientist Feedback to increase complexity and realism.

# 1. Increased Environmental Complexity
EDGE_COMPUTE_POWER = 2e9    # 2 G-ops/sec
CLOUD_COMPUTE_POWER = 20e9  # 20 G-ops/sec (10x edge)

EDGE_CLOUD_LATENCY = 0.1   # 100ms latency (increased from 50ms)
EDGE_CLOUD_BANDWIDTH = 5e7 # 50 MBytes/sec, or 400 Mbps (decreased from 800 Mbps)

# 2. Realistic, Multi-Factor Cost Model
CLOUD_CPU_COST_PER_SEC = 0.000012   # Approx $0.043/hr, a typical on-demand instance price
CLOUD_EGRESS_COST_PER_GB = 0.09     # Typical cloud egress cost

# 3. Multi-Objective Reward Function Weights
W_TIME = 0.6
W_DATA = 0.2
W_COST = 0.2

class HybridHPCEnv:
    """Simulates time/cost of executing a task within a DAG on a hybrid platform."""
    def __init__(self, workload):
        self.max_time = 1.0
        self.max_data = 1.0
        self.max_cost = 1.0
        if workload:
            self._precompute_normalization_factors(workload)

    def _precompute_normalization_factors(self, workload):
        """Estimate max values for normalization by simulating worst-case scenarios."""
        max_input_data = 0
        for task_info in workload.values():
            input_data = sum(workload[dep]['output_data_bytes'] for dep in task_info['deps'])
            if input_data > max_input_data:
                max_input_data = input_data

        worst_ops = max(t['ops'] for t in workload.values()) if workload else 0

        # Worst-case Edge: Slowest compute, max data transfer from Cloud
        edge_transfer_time = self._calculate_transfer_time(max_input_data)
        edge_compute_time = worst_ops / EDGE_COMPUTE_POWER
        edge_time = edge_transfer_time + edge_compute_time
        edge_data_gb = max_input_data / 1e9
        edge_cost = edge_data_gb * CLOUD_EGRESS_COST_PER_GB

        # Worst-case Cloud: Fastest compute, but max data transfer from Edge
        cloud_transfer_time = self._calculate_transfer_time(max_input_data)
        cloud_compute_time = worst_ops / CLOUD_COMPUTE_POWER
        cloud_time = cloud_transfer_time + cloud_compute_time
        cloud_data_gb = max_input_data / 1e9
        cloud_cost = (cloud_compute_time * CLOUD_CPU_COST_PER_SEC) + (cloud_data_gb * CLOUD_EGRESS_COST_PER_GB)

        self.max_time = max(edge_time, cloud_time, 1.0)
        self.max_data = max(edge_data_gb, cloud_data_gb, 1.0)
        self.max_cost = max(edge_cost, cloud_cost, 1.0)

    def _calculate_transfer_time(self, data_size_bytes):
        if data_size_bytes == 0:
            return 0
        return EDGE_CLOUD_LATENCY + (data_size_bytes / EDGE_CLOUD_BANDWIDTH)

    def step(self, action, task_info, parent_locations, workload):
        """
        Calculates outcome of placing a task within a DAG.
        Action 0: Execute on Edge
        Action 1: Execute on Cloud
        Returns: (metrics_dict), reward
        """
        compute_ops = task_info['ops']
        input_data_to_transfer = 0

        if action == 0:  # To Edge: transfer data from Cloud parents
            for parent_id in task_info['deps']:
                if parent_locations.get(parent_id) == 1:
                    input_data_to_transfer += workload[parent_id]['output_data_bytes']
            transfer_time = self._calculate_transfer_time(input_data_to_transfer)
            compute_time = compute_ops / EDGE_COMPUTE_POWER
            total_time = compute_time + transfer_time
            data_transferred_gb = input_data_to_transfer / 1e9
            cost = data_transferred_gb * CLOUD_EGRESS_COST_PER_GB
        elif action == 1:  # To Cloud: transfer data from Edge parents
            for parent_id in task_info['deps']:
                if parent_locations.get(parent_id) == 0:
                    input_data_to_transfer += workload[parent_id]['output_data_bytes']
            transfer_time = self._calculate_transfer_time(input_data_to_transfer)
            compute_time = compute_ops / CLOUD_COMPUTE_POWER
            total_time = transfer_time + compute_time
            data_transferred_gb = input_data_to_transfer / 1e9
            cost = (compute_time * CLOUD_CPU_COST_PER_SEC) + (data_transferred_gb * CLOUD_EGRESS_COST_PER_GB)
        else:
            raise ValueError("Invalid action")

        # Multi-objective reward function using normalized values
        norm_time = total_time / self.max_time
        norm_data = data_transferred_gb / self.max_data
        norm_cost = cost / self.max_cost
        reward = -(W_TIME * norm_time + W_DATA * norm_data + W_COST * norm_cost)

        metrics = (total_time, data_transferred_gb, cost)
        return metrics, reward

class QLearningAgent:
    """A tabular Q-Learning agent for DAG scheduling."""
    def __init__(self, actions, learning_rate=0.1, discount_factor=0.9, exploration_rate=1.0, exploration_decay=0.995):
        self.q_table = collections.defaultdict(lambda: np.zeros(len(actions)))
        self.actions = actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_decay = exploration_decay
        self.min_epsilon = 0.01

    def get_state(self, task_info, parent_locations):
        """Discretize task and data locality properties to create a state."""
        compute_ops = task_info['ops']
        # Bin 1: Compute (Low/Med/High)
        compute_bin = 0 if compute_ops < 5e9 else 1 if compute_ops < 15e9 else 2
        # Bin 2: Parent Data Locality (All Edge / All Cloud / Mixed)
        if not task_info['deps']:
            parent_loc_bin = 0  # No parents, data originates at edge
        else:
            locations = {parent_locations[pid] for pid in task_info['deps']}
            if len(locations) == 1:
                parent_loc_bin = 0 if 0 in locations else 1
            else:
                parent_loc_bin = 2
        return (compute_bin, parent_loc_bin)

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        return np.argmax(self.q_table[state])

    def learn(self, state, action, reward):
        old_value = self.q_table[state][action]
        new_value = old_value + self.lr * (reward - old_value)
        self.q_table[state][action] = new_value

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

def generate_dag_workload(num_tasks, max_deps=3):
    """Generates a Directed Acyclic Graph (DAG) of tasks."""
    np.random.seed(42)
    workload = {}
    task_ids = [f'task_{i}' for i in range(num_tasks)]
    for i, task_id in enumerate(task_ids):
        ops = np.random.uniform(1, 30) * 1e9
        output_data = np.random.uniform(0, 100) * 1e6 if i < num_tasks - 1 else 0
        deps = []
        if i > 0:
            num_deps = np.random.randint(1, min(i, max_deps) + 1)
            deps = list(np.random.choice(task_ids[:i], num_deps, replace=False))
        workload[task_id] = {'ops': ops, 'output_data_bytes': output_data, 'deps': deps}
    return workload

def execute_dag(workload, policy_fn, env, agent=None):
    """Executes a DAG workload based on a given policy, returning aggregate metrics."""
    task_locations = {}
    completed_tasks = set()
    total_time, total_data, total_cost = 0, 0, 0
    task_queue = collections.deque(sorted(list(workload.keys())))

    while completed_tasks != set(workload.keys()):
        ready_tasks = []
        remaining_tasks = []
        for task_id in task_queue:
            if all(dep in completed_tasks for dep in workload[task_id]['deps']):
                ready_tasks.append(task_id)
            else:
                remaining_tasks.append(task_id)
        
        if not ready_tasks:
            raise Exception("Stalled DAG execution, check for cycles or logic errors.")
        task_queue = collections.deque(remaining_tasks)

        for task_id in ready_tasks:
            task_info = workload[task_id]
            parent_locs = {dep: task_locations[dep] for dep in task_info['deps']}
            
            if agent:  # RL policy requires state
                state = agent.get_state(task_info, parent_locs)
                action = policy_fn(state)
            else:  # Heuristic policies operate on task info directly
                action = policy_fn(task_info)
            
            (time, data, cost), _ = env.step(action, task_info, parent_locs, workload)
            total_time += time
            total_data += data
            total_cost += cost
            task_locations[task_id] = action
            completed_tasks.add(task_id)
            
    return {
        "total_completion_time": total_time,
        "total_data_transferred": total_data,
        "simulated_cost": total_cost
    }

def run_experiment():
    """Main experiment function."""
    # 1. Generate complex DAG workload
    workload = generate_dag_workload(num_tasks=50)

    # 2. Initialize Environment and Agent
    env = HybridHPCEnv(workload)
    agent = QLearningAgent(actions=[0, 1]) # 0: Edge, 1: Cloud

    # 3. Train RL Agent by simulating DAG executions
    print("--- Training RL Agent on DAG Workload ---")
    for episode in range(200):
        task_locations = {}
        completed_tasks = set()
        task_queue = collections.deque(sorted(list(workload.keys())))
        while completed_tasks != set(workload.keys()):
            ready_tasks = []
            remaining_tasks = []
            for task_id in task_queue:
                if all(dep in completed_tasks for dep in workload[task_id]['deps']):
                    ready_tasks.append(task_id)
                else:
                    remaining_tasks.append(task_id)
            task_queue = collections.deque(remaining_tasks)
            for task_id in ready_tasks:
                task_info = workload[task_id]
                parent_locs = {dep: task_locations.get(dep) for dep in task_info['deps']}
                state = agent.get_state(task_info, parent_locs)
                action = agent.choose_action(state)
                _, reward = env.step(action, task_info, parent_locs, workload)
                agent.learn(state, action, reward)
                task_locations[task_id] = action
                completed_tasks.add(task_id)
        agent.decay_epsilon()
    print("Training complete.")
    agent.epsilon = 0 # Greedy mode for evaluation

    # 4. Define and evaluate all policies
    policies = {
        "Cloud-Only": lambda task_info: 1,
        "Edge-First (Threshold: 5 G-ops)": lambda task_info: 0 if task_info['ops'] < 5e9 else 1,
        "RL-based": lambda state: agent.choose_action(state)
    }

    print("\n--- Evaluating Policies on Workload ---")
    results = {}
    for name, policy_fn in policies.items():
        is_rl = name == "RL-based"
        results[name] = execute_dag(workload, policy_fn, env, agent=agent if is_rl else None)

    # 5. Print Results
    for name, res in results.items():
        print(f"\nPolicy: {name}")
        print(f"  Total Completion Time: {res['total_completion_time']:.2f} s")
        print(f"  Total Data Transferred: {res['total_data_transferred']:.2f} GB")
        print(f"  Simulated Cost: ${res['simulated_cost']:.2f}")

if __name__ == "__main__":
    run_experiment()