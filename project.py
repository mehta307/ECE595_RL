"""
Reward Shaping and Exploration Trade-offs in Reinforcement Learning
-------------------------------------------------------------------
Implements Q-learning on FrozenLake with multiple exploration strategies
and optional potential-based reward shaping.
"""

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from collections import defaultdict


# -----------------------------
# Utility functions
# -----------------------------

def potential_function(state, n_states):
    """
    Potential Φ(s): higher when closer to the goal (bottom-right corner).

    We use a shifted Manhattan distance so Φ(s) is non-negative:
        Φ(s) = max_dist - dist(s, goal)

    This keeps the shaping term gamma*Φ(s') - Φ(s) well-behaved while
    remaining potential-based (policy-invariant).
    """
    size = int(np.sqrt(n_states))
    goal = n_states - 1
    y1, x1 = divmod(state, size)
    y2, x2 = divmod(goal, size)
    dist = abs(x1 - x2) + abs(y1 - y2)
    max_dist = 2 * (size - 1)  # maximum Manhattan distance on the grid
    return max_dist - dist


def epsilon_greedy(Q, state, n_actions, epsilon):
    """Epsilon-greedy exploration."""
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    return np.argmax(Q[state])


def softmax_action(Q, state, tau):
    """Softmax (Boltzmann) exploration."""
    preferences = Q[state] / max(tau, 1e-6)
    probs = np.exp(preferences - np.max(preferences))
    probs /= np.sum(probs)
    return np.random.choice(len(probs), p=probs)


def ucb_action(Q, state, n_actions, counts, c=1.0):
    """
    Upper Confidence Bound (UCB) exploration.

    - Forces each action in a state to be tried at least once.
    - Then uses standard UCB1-style bonus term.
    """
    # Try each action at least once
    untried = np.where(counts[state] == 0)[0]
    if len(untried) > 0:
        return np.random.choice(untried)

    total_counts = np.sum(counts[state])
    bonuses = c * np.sqrt(np.log(total_counts + 1.0) / counts[state])
    return np.argmax(Q[state] + bonuses)


# -----------------------------
# Q-learning implementation
# -----------------------------

def q_learning(
    env,
    episodes=2000,
    alpha=0.1,
    gamma=0.99,
    exploration="epsilon_greedy",
    epsilon=0.1,
    tau=0.5,
    c=1.0,
    reward_shaping=False
):
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions))
    counts = np.zeros((n_states, n_actions))
    rewards_per_episode = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            # Select action based on exploration strategy
            if exploration == "epsilon_greedy":
                action = epsilon_greedy(Q, state, n_actions, epsilon)
            elif exploration == "softmax":
                action = softmax_action(Q, state, tau)
            elif exploration == "ucb":
                action = ucb_action(Q, state, n_actions, counts, c)
            else:
                raise ValueError("Unknown exploration type")

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Reward shaping
            shaped_reward = reward
            if reward_shaping:
                shaped_reward += (
                    gamma * potential_function(next_state, n_states)
                    - potential_function(state, n_states)
                )

            # Q-update
            Q[state, action] += alpha * (
                shaped_reward + gamma * np.max(Q[next_state]) - Q[state, action]
            )
            counts[state, action] += 1
            total_reward += reward
            state = next_state

        rewards_per_episode.append(total_reward)

    return Q, np.array(rewards_per_episode)


# -----------------------------
# Experiment setup
# -----------------------------

env = gym.make("FrozenLake-v1", is_slippery=False, render_mode=None)

episodes = 1500
strategies = ["epsilon_greedy", "softmax", "ucb"]
results = defaultdict(dict)

for strat in strategies:
    if strat == "epsilon_greedy":
        params = {"epsilon": 0.1}
    elif strat == "softmax":
        params = {"tau": 0.5}
    else:  # "ucb"
        params = {"c": 1.0}

    # Run without shaping
    _, rewards_no_shape = q_learning(
        env,
        episodes,
        exploration=strat,
        reward_shaping=False,
        **params
    )

    # Run with shaping
    _, rewards_shape = q_learning(
        env,
        episodes,
        exploration=strat,
        reward_shaping=True,
        **params
    )

    results[strat]["no_shape"] = rewards_no_shape
    results[strat]["shape"] = rewards_shape


# -----------------------------
# Plotting results
# -----------------------------

plt.figure(figsize=(10, 6))

for strat in strategies:
    r_no = np.convolve(results[strat]["no_shape"], np.ones(50) / 50, mode="valid")
    r_sh = np.convolve(results[strat]["shape"], np.ones(50) / 50, mode="valid")

    plt.plot(r_no, label=f"{strat} | No Shaping")
    plt.plot(r_sh, linestyle="--", label=f"{strat} | With Shaping")

plt.xlabel("Episodes")
plt.ylabel("Average Reward (50-episode moving avg)")
plt.title("Reward Shaping and Exploration Trade-offs in Q-Learning")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
