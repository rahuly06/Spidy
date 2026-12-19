# Spidy · Reinforcement learning in a grid world

An agent learns to reach a goal while avoiding hazardous cells in a custom Gymnasium environment. Two experiments represent action values differently.

| Experiment | How the agent learns | Where to start |
| --- | --- | --- |
| Tabular Q-learning | Updates a value for each state and action | [Interactive notebook](Q%20Learning/test.ipynb) |
| Deep Q-network | Uses a neural network and replay buffer | [Experiment driver](DQN/test.py) and [training code](DQN/train.py) |

## Missing rendering assets

Both environments load images during initialization, even with rendering disabled. The current checkout lacks `Gwen Stacy.png`, `Lizard.png` and `Mysterio.png`. Supply your own PNG files with those names in each experiment directory before running the steps below. Without them, initialization stops with a file error.

## Run the tabular experiment

From the repository root in an activated Python environment, run

```sh
python -m pip install -r requirements.txt
cd "Q Learning"
python -m jupyter lab
```

Open `test.ipynb` and run the cells in order. Keep the working directory alongside the environment module and its image assets. Inspect [the update rule](Q%20Learning/train_q_learning.py) and [the table visualization](Q%20Learning/visualize_q_table.py) to connect learned values to the agent’s choices.

## Evaluate the saved network

In [DQN/test.py](DQN/test.py), set `train_dqn = False` and `test_dqn = True` in the main block. From the repository root, enter `DQN` and run `python test.py`.

**Training is enabled by default.** The default configuration runs 10,000 episodes and writes `dqn_spidy.pth`. Copy the existing checkpoint before retraining if you want to compare policies.
