"""
Modelos de Dados - Schemas do Sistema
"""

from .question import Question, QuestionStatus, QuestionDifficulty
from .student import StudentProfile, StudySession, PerformanceMetrics
from .institution import Institution, ExamProfile, BancaDNA
from .study_block import StudyBlock, ClusterInfo
from .graph_node import GraphNode, GraphEdge, KnowledgeGraph

__all__ = [
    "Question",
    "QuestionStatus",
    "QuestionDifficulty",
    "StudentProfile",
    "StudySession",
    "PerformanceMetrics",
    "Institution",
    "ExamProfile",
    "BancaDNA",
    "StudyBlock",
    "ClusterInfo",
    "GraphNode",
    "GraphEdge",
    "KnowledgeGraph",
]
