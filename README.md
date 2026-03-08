# Pacman Reinforcement Learning Project

![Python](https://img.shields.io/badge/Language-Python-blue?style=for-the-badge)
![AI](https://img.shields.io/badge/Field-Artificial%20Intelligence-green?style=for-the-badge)
![Reinforcement Learning](https://img.shields.io/badge/Topic-Reinforcement%20Learning-orange?style=for-the-badge)

<p align="center">
  <img src="images/value_iteration.png" width="700">
</p>

## Description

This project implements several **Reinforcement Learning algorithms** for training intelligent agents in the Pacman environment.  
The objective is to design agents that learn optimal behaviors through interaction with the environment, rather than relying on predefined models.  
The project is based on the **Pacman AI framework developed by UC Berkeley (CS188)** and explores important concepts from reinforcement learning, including **Markov Decision Processes, value iteration, Q-learning, and function approximation**.  
Agents learn policies that maximize long-term rewards while interacting with environments such as **Gridworld and Pacman**.


### *Value Iteration*

Value Iteration is a dynamic programming algorithm used to compute the optimal value function for a **Markov Decision Process (MDP)**.  
The algorithm repeatedly updates the value of each state using the Bellman optimality equation:
```
V_{k+1}(s) = max_a Σ_{s'} T(s, a, s')[ R(s, a, s') + γ V_k(s') ]
```
Where:

- `V_k(s)` is the value of state `s` at iteration `k`
- `T(s,a,s')` is the transition probability
- `R(s,a,s')` is the reward obtained after the transition
- `γ` is the discount factor

Value Iteration is used in the **Gridworld environment** to compute optimal policies.

<p align="center">
  <img src="images/value_iteration.png" width="700">
</p>


### *Policies*

A **policy** defines the strategy that an agent follows when choosing actions in different states.  
The optimal policy is derived from the learned value function by selecting the action that maximizes expected utility:

```
π*(s) = argmax_a Q(s,a)
```  
Policies determine how the agent behaves after learning the value function.

### *Q-Learning*

Q-Learning is a **model-free reinforcement learning algorithm** that allows an agent to learn optimal behavior by interacting directly with the environment.  
The Q-values are updated according to the rule:
```
Q(s,a) <- Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]
```
Where:

- `α` is the learning rate
- `γ` is the discount factor
- `r` is the reward received after taking action `a`

The algorithm gradually learns the optimal policy through repeated interactions. 

<p align="center">
  <img src="images/q_learning.png" width="700">
</p>

### *Epsilon-Greedy Strategy*

To balance **exploration and exploitation**, the agent uses the **epsilon-greedy strategy**.

- With probability `ε`, the agent selects a random action (exploration).
- With probability `1 - ε`, the agent selects the best known action (exploitation).

This approach allows the agent to explore the environment while still improving its learned policy.


### *Q-Learning in Pacman*

The Q-Learning algorithm is applied to the **Pacman environment**, where the agent learns to collect food while avoiding ghosts.  
During training episodes, the agent improves its policy by updating Q-values based on the rewards obtained from the environment.  
After sufficient training, the agent learns strategies that maximize the score in the game.

<p align="center">
  <img src="images/q_learning_pacman.png" width="500">
</p>


### *Approximate Q-Learning*

When the state space becomes too large, storing Q-values for every state-action pair becomes impractical.  
Approximate Q-Learning addresses this problem by using **feature-based function approximation**.  
Instead of storing Q-values explicitly, the algorithm estimates them using weighted features:

```
Q(s,a) = w1f1(s,a) + w2f2(s,a) + ... + wn*fn(s,a)
```
Where:

- `fi(s,a)` are feature functions
- `wi` are learned weights

This allows the agent to **generalize across similar states** and learn efficiently in large environments.

<p align="center">
  <img src="images/aprox_q_learning.png" width="500">
</p>


## Project Structure - some of the files
```
pacman-reinforcement-learning
│
├── reinforcement
│ ├── qlearningAgents.py           # Q-Learning implementation
│ ├── learningAgents.py            # Base learning agents
│ ├── featureExtractors.py         # Feature extraction for Approximate Q-Learning
│ ├── mdp.py                       # Markov Decision Process definitions
│ ├── gridworld.py                 # Gridworld environment
│ ├── pacman.py                    # Pacman game environment
│ ├── game.py                      # Game engine
│ │
│ ├── layouts                      # Grid and Pacman layouts
│ └── test_cases                   # Test cases
│
├── doc.pdf                        # Project documentation
├── images                         # Images for README
└── README.md
```

## Running the Project

All commands should be executed inside the **reinforcement** directory.

### Run Gridworld
```
python gridworld.py
```

### Run Value Iteration
```
python gridworld.py -a value -i 100
```

### Run Q-Learning in Gridworld
```
python gridworld.py -a q -k 100
```
Where:  
- `-k` represents the number of training episodes.

### Run Q-Learning in Pacman
```
python pacman.py -p PacmanQAgent -x 2000 -n 2010 -l smallGrid
```
Where:  
- `-x` specifies the number of training episodes
- `-n` specifies the total number of episodes.

### Run Approximate Q-Learning
```
python pacman.py -p ApproximateQAgent -x 2000 -n 2010 -l smallGrid
```

## Concepts Demonstrated

This project demonstrates several fundamental concepts in **Reinforcement Learning**:

- Markov Decision Processes (MDP)
- Value Iteration
- Q-Learning
- Exploration vs Exploitation
- Epsilon-Greedy strategy
- Approximate Q-Learning
- Feature-based function approximation

## Author

Francesca Lara Szarka  
Computer Science Student  
Technical University of Cluj-Napoca


