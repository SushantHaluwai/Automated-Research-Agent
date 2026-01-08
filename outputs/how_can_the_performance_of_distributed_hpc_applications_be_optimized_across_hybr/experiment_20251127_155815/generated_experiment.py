import numpy as np
import collections
import time

# --- Simulation Environment Configuration ---
# Inspired by prior work: Cloud (e.g., EC2) is powerful but far,
# Edge (e.g., Greengrass) is less powerful but close to data source.
EDGE_COMPUTE_POWER = 2e9    # 2 G-ops/sec
CLOUD_COMPUTE_POWER = 20e9  # 20 G-ops/sec (10x edge)

EDGE_CLOUD_LATENCY = 0.05   # 50ms latency
EDGE_CLOUD_BANDWIDTH = 1e8 # 100 Mbps bandwidth

# Cost model (arbitrary units for comparison)
CLOUD_COST_PER_SEC = 0.0001
DATA_COST_PER_GB = 0.02

class HybridHPCEnv:
    """Simulates the time and cost of executing a single task on a hybrid platform."""
    def __init__(self):
        pass

    def _calculate_transfer_time(self, data_size_bytes):
        if data_size_bytes == 0:
            return 0
        return EDGE_CLOUD_LATENCY + (data_size_bytes / EDGE_CLOUD_BANDWIDTH)

    def step(self, action, task):
        """Calculates outcome of placing a task.
        Action 0: Execute on Edge
        Action 1: Execute on Cloud
        Returns: (time_taken, data_transferred_gb, cost), reward
        """
        compute_ops, data_size_bytes = task

        if action == 0: # Execute on Edge
            # Assume data is already at the edge, so no transfer time.
            transfer_time = 0
            compute_time = compute_ops / EDGE_COMPUTE_POWER
            total_time = compute_time
            data_transferred_gb = 0
            cost = 0 # Assume edge compute is a sunk cost

        elif action == 1: # Execute on Cloud
            transfer_time = self._calculate_transfer_time(data_size_bytes)
            compute_time = compute_ops / CLOUD_COMPUTE_POWER
            total_time = transfer_time + compute_time
            data_transferred_gb = data_size_bytes / 1e9
            cost = (compute_time * CLOUD_COST_PER_SEC) + (data_transferred_gb * DATA_COST_PER_GB)
        else:
            raise ValueError("Invalid action")

        reward = -total_time # Agent's goal is to minimize time
        return (total_time, data_transferred_gb, cost), reward

class QLearningAgent:
    """A simple tabular Q-Learning agent."""
    def __init__(self, actions, learning_rate=0.1, discount_factor=0.9, exploration_rate=1.0, exploration_decay=0.995):
        self.q_table = collections.defaultdict(lambda: np.zeros(len(actions)))
        self.actions = actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_decay = exploration_decay
        self.min_epsilon = 0.01

    def get_state(self, task):
        """Discretize task properties to create a manageable state."""
        compute_ops, data_size_bytes = task
        # Bins: Low/Med/High compute; No/Low/High data
        compute_bin = 0 if compute_ops < 5e9 else 1 if compute_ops < 15e9 else 2
        data_bin = 0 if data_size_bytes == 0 else 1 if data_size_bytes < 5e7 else 2
        return (compute_bin, data_bin)

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        return np.argmax(self.q_table[state])

    def learn(self, state, action, reward):
        old_value = self.q_table[state][action]
        # Q-learning is off-policy, so no 'next_state' needed for this simple model
        # We are just updating based on immediate reward.
        new_value = old_value + self.lr * (reward - old_value)
        self.q_table[state][action] = new_value

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

def run_experiment():
    """Main experiment function."""
    # 1. Generate workload
    np.random.seed(42)
    # Each task is (compute_operations, input_data_bytes)
    workload = [(np.random.uniform(1, 30) * 1e9, np.random.uniform(0, 100) * 1e6) for _ in range(100)]
    train_workload = workload[:80]
    test_workload = workload[80:]

    # 2. Initialize Environment and Agent
    env = HybridHPCEnv()
    agent = QLearningAgent(actions=[0, 1]) # 0: Edge, 1: Cloud

    # 3. Train RL Agent
    print("--- Training RL Agent ---")
    for episode in range(200):
        for task in train_workload:
            state = agent.get_state(task)
            action = agent.choose_action(state)
            _, reward = env.step(action, task)
            agent.learn(state, action, reward)
        agent.decay_epsilon()
    print("Training complete.")
    agent.epsilon = 0 # Set to greedy for evaluation

    # 4. Evaluate all policies
    policies = {
        "Cloud-Only": lambda task: 1,
        "Edge-First (Threshold: 5 G-ops)": lambda task: 0 if task[0] < 5e9 else 1,
        "RL-based": lambda task: agent.choose_action(agent.get_state(task))
    }

    print("\n--- Evaluating Policies on Test Workload ---")
    results = {}
    for name, policy_fn in policies.items():
        total_time, total_data, total_cost = 0, 0, 0
        for task in test_workload:
            action = policy_fn(task)
            (time_taken, data_gb, cost), _ = env.step(action, task)
            total_time += time_taken
            total_data += data_gb
            total_cost += cost
        results[name] = {
            "total_completion_time": total_time,
            "total_data_transferred": total_data,
            "simulated_cost": total_cost
        }

    # 5. Print Results
    for name, res in results.items():
        print(f"\nPolicy: {name}")
        print(f"  Total Completion Time: {res['total_completion_time']:.2f} s")
        print(f"  Total Data Transferred: {res['total_data_transferred']:.2f} GB")
        print(f"  Simulated Cost: ${res['simulated_cost']:.2f}")

if __name__ == "__main__":
    run_experiment()
