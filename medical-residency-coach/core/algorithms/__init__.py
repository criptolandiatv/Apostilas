"""
Algoritmos de ML e Recomendacao
===============================
O diferencial de IA do sistema.
"""

from .multi_armed_bandit import (
    MultiArmedBandit,
    EpsilonGreedyBandit,
    UCBBandit,
    ThompsonSamplingBandit,
    PredictiveDrilling,
)
from .approval_probability import ApprovalProbabilityCalculator
from .spaced_repetition import SpacedRepetitionScheduler

__all__ = [
    "MultiArmedBandit",
    "EpsilonGreedyBandit",
    "UCBBandit",
    "ThompsonSamplingBandit",
    "PredictiveDrilling",
    "ApprovalProbabilityCalculator",
    "SpacedRepetitionScheduler",
]
