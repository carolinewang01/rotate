import os
import numpy as np
from typing import Dict, Tuple

import jax
from envs import make_env
from agents.lbf import RandomAgent, SequentialFruitAgent
import time

def run_episode(env, agents, key) -> Tuple[Dict[str, float], int, list]:
    """Run a single episode with N heuristic agents.
    
    Returns:
        Tuple containing:
        - Total rewards for each agent
        - Number of steps taken
        - List of states
    """
    # Reset environment
    print("Resetting environment...")
    key, subkey = jax.random.split(key)
    obs, state = env.reset(subkey)
    print("Environment reset complete.")
    
    # Initialize episode tracking
    done = {agent_id: False for agent_id in env.agents}
    done['__all__'] = False
    total_rewards = {agent_id: 0.0 for agent_id in env.agents}
    num_steps = 0
    
    # Initialize agent states
    agent_states = {f"agent_{i}": agent.init_agent_state(i) for i, agent in enumerate(agents)}
    
    # Initialize state sequence
    state_seq = []    
    while not done['__all__']:
        num_agents = len(agents)
        rngs = jax.random.split(key, num_agents + 1)
        key = rngs[0]
        act_rngs = rngs[1:]

        print(f"Step {num_steps}")
        actions = {}
        for i, agent in enumerate(agents):
            agent_id = f"agent_{i}"
            action, agent_states[agent_id] = agent.get_action(obs[agent_id], state, agent_states[agent_id], act_rngs[i])
            actions[agent_id] = action
        
        # Step environment
        key, subkey = jax.random.split(key)
        obs, state, rewards, done, info = env.step(subkey, state, actions)
        
        # Add state to sequence and print debug info
        state_seq.append(state)
        
        # Update rewards
        for agent_id in env.agents:
            total_rewards[agent_id] += rewards[agent_id]
            
        num_steps += 1
                
        # Print progress every 10 steps
        if num_steps % 10 == 0:
            if len(agents) > 1:
                print(f"Agent 1 {agents[1].get_name()} state: {agent_states['agent_1']}")
            print("Actions:", actions)
    
    print(f"Episode finished. Total states collected: {len(state_seq)}")
    return total_rewards, num_steps, state_seq

def main(num_episodes, 
         num_agents=4,
         max_steps=100,
         visualize=False, 
         save_video=False):
    # Initialize environment
    print("Initializing environment...")
    env = make_env(env_name="lbf", env_kwargs={"time_limit": max_steps, "num_agents": num_agents})
    print("Environment initialized")
    
    # Initialize agents
    print("Initializing agents...")
    agents = [SequentialFruitAgent(grid_size=7, num_fruits=3, ordering_strategy='lexicographic') for _ in range(num_agents)]
    print("Agents initialized")
    
    for i, agent in enumerate(agents):
        print(f"Agent {i}: {agent.get_name()}")
    
    # Run multiple episodes
    key = jax.random.PRNGKey(0)
    
    # Initialize returns list
    returns = []
    
    state_seq_all = []
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        key, subkey = jax.random.split(key)
        total_rewards, num_steps, ep_states = run_episode(env, agents, subkey)
        state_seq_all.extend(ep_states)
        print(f"Total states in sequence after episode: {len(state_seq_all)}")
        
        # Calculate episode return
        episode_return = np.mean(list(total_rewards.values()))
        returns.append(episode_return)
        
        print(f"\nEpisode {episode + 1} finished:")
        print(f"Total steps: {num_steps}")
        print(f"Mean episode return: {episode_return:.2f}")
        print("Episode returns per agent:")
        for agent in env.agents:
            print(f" {agent}: {total_rewards[agent]:.2f}")
    
    # Print statistics
    mean_return = np.mean(returns)
    std_return = np.std(returns)
    print(f"\nStatistics across {num_episodes} episodes:")
    print(f"Mean return: {mean_return:.2f} ± {std_return:.2f}")

    # Visualize state sequences
    if visualize:
        print("Visualizing state sequences...")
        for state in state_seq_all:
            env.render(state)
            time.sleep(.1)
    if save_video:
        savedir = "results/lbf/videos"
        if not os.path.exists(savedir):
            os.makedirs(savedir, exist_ok=True)

        anim = env.animate(state_seq_all, interval=150)
        print(f"\nSaving mp4 with {len(state_seq_all)} frames...")
        savepath = os.path.join(savedir, f"{num_agents}_agents_vs_lbf.mp4")
        anim.save(savepath, writer="ffmpeg")
        print(f"MP4 saved successfully at {savepath}")

if __name__ == "__main__":
    DEBUG = False
    VISUALIZE = False
    SAVE_VIDEO = not VISUALIZE    
    NUM_EPISODES = 5
    NUM_AGENTS = 4

    with jax.disable_jit(DEBUG):
        main(num_episodes=NUM_EPISODES, 
             num_agents=NUM_AGENTS,
             max_steps=30,
             visualize=VISUALIZE, 
             save_video=SAVE_VIDEO) 