"""
Modelo de Questao - Schema Principal do Dataset
================================================
Cada questao processada gera uma linha no dataset_row.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict
import hashlib
import json


class QuestionStatus(Enum):
    """Status da resposta do aluno"""
    ACERTOU = "acertou"
    ERROU = "errou"
    PULOU = "pulou"
    NAO_VISTA = "nao_vista"


class QuestionDifficulty(Enum):
    """Dificuldade estimada da questao"""
    FACIL = "facil"
    MEDIA = "media"
    DIFICIL = "dificil"
    MUITO_DIFICIL = "muito_dificil"


@dataclass
class Question:
    """
    Modelo principal de questao - o atomo do sistema.

    Cada questao e uma linha no dataset que alimenta:
    - TF-IDF (DNA da Banca)
    - Matriz de Co-ocorrencia
    - Clustering K-Means
    - Multi-Armed Bandit
    """

    # Identificacao
    id: str
    instituicao: str
    ano: int
    especialidade: str

    # Conteudo Comprimido (output do question_compressor)
    enunciado_original: str
    enunciado_comprimido: str  # Versao sem excesso de informacao

    # Tags e Conceitos (o ouro do sistema)
    tags: List[str] = field(default_factory=list)
    conceito_chave: str = ""
    subtemas: List[str] = field(default_factory=list)

    # Metadados da Banca
    peso_na_prova: float = 1.0  # Algumas questoes valem mais
    recorrencia_historica: int = 0  # Quantas vezes tema apareceu

    # Performance do Aluno
    status_aluno: QuestionStatus = QuestionStatus.NAO_VISTA
    tempo_resposta_segundos: Optional[int] = None
    tentativas: int = 0
    data_ultima_tentativa: Optional[datetime] = None

    # Estatisticas Globais
    taxa_acerto_global: float = 0.5  # Taxa de acerto de todos alunos
    dificuldade_estimada: QuestionDifficulty = QuestionDifficulty.MEDIA

    # Conexoes (para o grafo)
    questoes_relacionadas: List[str] = field(default_factory=list)

    # Embeddings (para ML)
    embedding_vector: Optional[List[float]] = None

    def __post_init__(self):
        """Gera ID unico se nao fornecido"""
        if not self.id:
            content = f"{self.instituicao}{self.ano}{self.enunciado_original[:100]}"
            self.id = hashlib.md5(content.encode()).hexdigest()[:12]

    @property
    def tags_string(self) -> str:
        """Retorna tags como string para TF-IDF"""
        return " ".join(self.tags)

    @property
    def foi_respondida(self) -> bool:
        """Verifica se questao ja foi respondida"""
        return self.status_aluno in [QuestionStatus.ACERTOU, QuestionStatus.ERROU]

    @property
    def acertou(self) -> bool:
        """Verifica se aluno acertou"""
        return self.status_aluno == QuestionStatus.ACERTOU

    @property
    def prioridade_revisao(self) -> float:
        """
        Calcula prioridade de revisao baseado em:
        - Errou? (+0.4)
        - Alta recorrencia? (+0.3)
        - Dificil? (+0.2)
        - Tempo desde ultima tentativa (+0.1)
        """
        score = 0.0

        if self.status_aluno == QuestionStatus.ERROU:
            score += 0.4

        if self.recorrencia_historica > 3:
            score += 0.3

        if self.dificuldade_estimada in [QuestionDifficulty.DIFICIL, QuestionDifficulty.MUITO_DIFICIL]:
            score += 0.2

        if self.data_ultima_tentativa:
            dias_desde = (datetime.now() - self.data_ultima_tentativa).days
            score += min(0.1, dias_desde * 0.01)

        return min(1.0, score)

    def to_dataset_row(self) -> Dict:
        """Converte para linha do dataset (CSV/Parquet)"""
        return {
            "id": self.id,
            "instituicao": self.instituicao,
            "ano": self.ano,
            "especialidade": self.especialidade,
            "tags": "|".join(self.tags),
            "conceito_chave": self.conceito_chave,
            "status_aluno": self.status_aluno.value,
            "tempo_resposta": self.tempo_resposta_segundos,
            "taxa_acerto_global": self.taxa_acerto_global,
            "dificuldade": self.dificuldade_estimada.value,
            "recorrencia": self.recorrencia_historica,
            "prioridade_revisao": self.prioridade_revisao,
        }

    def to_obsidian_frontmatter(self) -> str:
        """Gera frontmatter YAML para Obsidian"""
        taxa_erro = 1.0 - self.taxa_acerto_global if self.foi_respondida else 0.5

        return f"""---
tags: [{', '.join(self.tags)}]
instituicao: {self.instituicao}
ano: {self.ano}
especialidade: {self.especialidade}
peso_prova: {self.peso_na_prova}
taxa_erro: {taxa_erro:.0%}
conceito: {self.conceito_chave}
status: {self.status_aluno.value}
---"""

    def to_json(self) -> str:
        """Serializa para JSON"""
        data = self.to_dataset_row()
        data["enunciado_comprimido"] = self.enunciado_comprimido
        data["subtemas"] = self.subtemas
        return json.dumps(data, ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: Dict) -> "Question":
        """Cria instancia a partir de dicionario"""
        tags = data.get("tags", [])
        if isinstance(tags, str):
            tags = tags.split("|")

        return cls(
            id=data.get("id", ""),
            instituicao=data["instituicao"],
            ano=data["ano"],
            especialidade=data["especialidade"],
            enunciado_original=data.get("enunciado_original", ""),
            enunciado_comprimido=data.get("enunciado_comprimido", ""),
            tags=tags,
            conceito_chave=data.get("conceito_chave", ""),
            subtemas=data.get("subtemas", []),
            peso_na_prova=data.get("peso_na_prova", 1.0),
            recorrencia_historica=data.get("recorrencia", 0),
            status_aluno=QuestionStatus(data.get("status_aluno", "nao_vista")),
            tempo_resposta_segundos=data.get("tempo_resposta"),
            taxa_acerto_global=data.get("taxa_acerto_global", 0.5),
            dificuldade_estimada=QuestionDifficulty(data.get("dificuldade", "media")),
        )
