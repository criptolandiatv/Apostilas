"""
LLM Integration - Inteligencia Artificial
=========================================
Integracao com modelos de linguagem para:
- Geracao de perspectivas de aprendizado (estilo NotebookLM)
- Compressao de questoes
- Geracao de explicacoes
- Identificacao de deficiencias
"""

from .learning_perspectives import LearningPerspectiveGenerator
from .question_compressor import QuestionCompressor
from .deficiency_analyzer import DeficiencyAnalyzer
from .study_coach import StudyCoach

__all__ = [
    "LearningPerspectiveGenerator",
    "QuestionCompressor",
    "DeficiencyAnalyzer",
    "StudyCoach",
]
