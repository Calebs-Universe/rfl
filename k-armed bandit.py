import math
import random
from random import normalvariate
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

# Hyper parameters
TIME_STEPS = 1000
RUNS = 2000


class ArmedBandit:
    """A base class for multi-armed bandit.

    Args:
        arms: int
    """
    def __init__(self, arms):
        self.arms = arms
        self._init_bandit()
        self.actions = []
        self.rewards = []
        self.run_history = []
        self.estimator = self._sample_mean
        self._init_bandit()

    def _init_bandit(self):
        self.Q = {i+1: normalvariate(0, 1) for i in range(self.arms)}
        self.optimal_action, self.optimal_reward = list(filter(lambda i: i[1] == max(self.Q.values()), self.Q.items()))[0]
        self.estimates = {}
        self.step_count = {i+1: 0 for i in range(self.arms)}
        self._init_estimates()

    def init_estimates(self):
        for a, r in self.Q.items():
            self.actions.append(a)
            self.rewards.append(r)

    def _sample_mean(self, action: int, reward: float):
        if not self.step_count[action]:
            self.estimates[action] = reward
            return
        self.estimates[action] = self.estimates[action] + \
                        (reward - self.estimates[action]) / self.step_count[action]

    def _ERWA(self, action:int, reward: float):
        assert hasattr(self, 'step_size')
        self.estimates[action] = self.estimates[action] + \
                        (reward - self.estimates[action]) * self.step_size

    def _get_reward(self, action: int):
        return normalvariate(self.Q[action], 1)

    def make_estimate(self, action: int):
        estimate = self._get_reward(action)
        self.estimator(action, estimate)
        self.step_count[action] += 1
        self.actions.append(action)
        self.rewards.append(estimate)

    def forward(self):
        pass

    def _init_estimates(self):
        self.estimates.update({i+1: 0 for i in range(self.arms)})

    def __repr__(self):
        return str(self.estimates)



class GreedyBandit(ArmedBandit):
    def __init__(self, arms):
        ArmedBandit.__init__(self, arms)

    def __str__(self):
        return 'Greedy Bandit'

    def __repr__(self):
        return f'GreedyBandit(arms={self.arms})'


class EpsilonGreedyBandit(ArmedBandit):
    """A subclass of ArmedBandit. Implementation of k-armed bandit with randomness parameter epsilon.
    """
    def __init__(self, arms, epsilon):
        ArmedBandit.__init__(self, arms)
        self.epsilon = epsilon

    def __str__(self):
        return 'Epsilon Greedy Bandit'

    def __repr__(self):
        return f'EpsilonGreedyBandit(arms={self.arms}, epsilon={self.epsilon})'


class RewardVisuals:
    """Visualize different parameters and outputs of k-armed bandits

    Args:
        *args:
            Classes should inherit from ArmedBandit base class
    """
    def __init__(self, *args:ArmedBandit, sample_size = 1000):
        self.bandits = list(args)
        self.sample_size = sample_size

    def _visualize_parameter(self, ax, bandit:ArmedBandit, title=None|str):
        """

        :param ax:
        :return:
        """
        sample_space = [[random.normalvariate(mu, sigma) for _ in range(self.sample_size)] for mu, sigma in bandit.Q.items()]
        ax.title(title)
        ax.plot(sample_space)

    def visualize_parameters(self):
        """
        Args:

        :return:
        """

        rows = math.floor(len(self.bandits))
        cols = rows+1

        ax, fig = plt.subplots(rows, cols)

        for i in range(rows):
            for j in range(cols):
                n = i*rows+cols
                self._visualize_parameter(ax[i][j], bandit=self.bandits[n], title=str(self.bandits[n]))