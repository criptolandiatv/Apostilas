"""
Modelo de Estudante - Perfil e Metricas de Performance
======================================================
Rastreia o progresso do aluno e alimenta o algoritmo de
Probabilidade de Aprovacao.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from enum import Enum
import json


class StudyPhase(Enum):
    """Fase de estudo do aluno"""
    INICIANTE = "iniciante"  # Primeiros 30 dias
    CONSTRUCAO = "construcao"  # Base sendo formada
    CONSOLIDACAO = "consolidacao"  # Revisao intensiva
    SPRINT_FINAL = "sprint_final"  # Ultimas semanas


@dataclass
class PerformanceMetrics:
    """
    Metricas de performance por area/tag
    Alimenta o calculo de Probabilidade de Aprovacao
    """

    tag: str
    total_questoes: int = 0
    acertos: int = 0
    erros: int = 0
    tempo_medio_segundos: float = 0.0
    ultima_pratica: Optional[datetime] = None

    # Tendencia (ultimas 10 questoes)
    tendencia_acertos: List[bool] = field(default_factory=list)

    # Peso na prova alvo
    peso_instituicao: float = 0.5  # TF-IDF score

    @property
    def taxa_acerto(self) -> float:
        """Taxa de acerto na area"""
        if self.total_questoes == 0:
            return 0.0
        return self.acertos / self.total_questoes

    @property
    def taxa_erro(self) -> float:
        """Taxa de erro na area"""
        return 1.0 - self.taxa_acerto

    @property
    def tendencia(self) -> str:
        """Analisa tendencia das ultimas respostas"""
        if len(self.tendencia_acertos) < 3:
            return "insuficiente"

        ultimos_3 = self.tendencia_acertos[-3:]
        if all(ultimos_3):
            return "melhorando"
        elif not any(ultimos_3):
            return "piorando"
        else:
            return "estavel"

    @property
    def score_dominio(self) -> float:
        """
        Score de dominio da area (0-1)
        Combina taxa de acerto com consistencia
        """
        if self.total_questoes < 5:
            return 0.0

        base_score = self.taxa_acerto

        # Bonus por tendencia positiva
        if self.tendencia == "melhorando":
            base_score *= 1.1
        elif self.tendencia == "piorando":
            base_score *= 0.9

        # Penalidade por inatividade
        if self.ultima_pratica:
            dias_inativos = (datetime.now() - self.ultima_pratica).days
            decay = max(0.7, 1.0 - (dias_inativos * 0.02))
            base_score *= decay

        return min(1.0, base_score)

    @property
    def contribuicao_aprovacao(self) -> float:
        """
        Contribuicao desta area para probabilidade de aprovacao
        = score_dominio * peso_na_prova
        """
        return self.score_dominio * self.peso_instituicao

    def registrar_resposta(self, acertou: bool, tempo_segundos: int):
        """Registra uma nova resposta"""
        self.total_questoes += 1
        if acertou:
            self.acertos += 1
        else:
            self.erros += 1

        # Atualiza tempo medio
        self.tempo_medio_segundos = (
            (self.tempo_medio_segundos * (self.total_questoes - 1) + tempo_segundos)
            / self.total_questoes
        )

        # Atualiza tendencia (mantem ultimas 10)
        self.tendencia_acertos.append(acertou)
        if len(self.tendencia_acertos) > 10:
            self.tendencia_acertos.pop(0)

        self.ultima_pratica = datetime.now()


@dataclass
class StudySession:
    """Uma sessao de estudo do aluno"""

    id: str
    data_inicio: datetime
    data_fim: Optional[datetime] = None
    questoes_respondidas: int = 0
    acertos: int = 0
    tempo_total_minutos: int = 0
    tags_praticadas: List[str] = field(default_factory=list)
    modo: str = "livre"  # livre, simulado, revisao, drilling

    @property
    def taxa_acerto_sessao(self) -> float:
        if self.questoes_respondidas == 0:
            return 0.0
        return self.acertos / self.questoes_respondidas

    @property
    def produtividade(self) -> float:
        """Questoes por minuto"""
        if self.tempo_total_minutos == 0:
            return 0.0
        return self.questoes_respondidas / self.tempo_total_minutos


@dataclass
class StudentProfile:
    """
    Perfil completo do estudante
    Centro de gravidade do sistema de recomendacao
    """

    # Identificacao
    id: str
    nome: str
    email: str

    # Preferencias de prova
    instituicoes_alvo: List[str] = field(default_factory=list)  # Ex: ["USP", "UNICAMP"]
    especialidade_desejada: str = ""
    data_prova: Optional[datetime] = None

    # Performance por area
    metricas_por_tag: Dict[str, PerformanceMetrics] = field(default_factory=dict)

    # Historico
    sessoes: List[StudySession] = field(default_factory=list)
    total_questoes_respondidas: int = 0
    total_horas_estudo: float = 0.0
    data_inicio_preparacao: Optional[datetime] = None

    # Estado atual
    fase_atual: StudyPhase = StudyPhase.INICIANTE
    streak_dias: int = 0  # Dias consecutivos de estudo

    # Configuracoes de aprendizado
    questoes_por_sessao_ideal: int = 50
    tempo_por_questao_ideal_segundos: int = 90

    def __post_init__(self):
        if self.data_inicio_preparacao is None:
            self.data_inicio_preparacao = datetime.now()

    @property
    def dias_ate_prova(self) -> Optional[int]:
        """Dias restantes ate a prova"""
        if not self.data_prova:
            return None
        delta = self.data_prova - datetime.now()
        return max(0, delta.days)

    @property
    def dias_preparacao(self) -> int:
        """Dias desde inicio da preparacao"""
        if not self.data_inicio_preparacao:
            return 0
        return (datetime.now() - self.data_inicio_preparacao).days

    @property
    def probabilidade_aprovacao(self) -> float:
        """
        ============================================
        CALCULO CENTRAL: PROBABILIDADE DE APROVACAO
        ============================================

        Formula:
        P(aprovacao) = sum(contribuicao_area * peso_area) / sum(peso_area)

        Ajustado por:
        - Fase de preparacao
        - Consistencia (streak)
        - Cobertura de temas

        Este e o numero que o aluno quer ver subir!
        """
        if not self.metricas_por_tag:
            return 0.0

        # Soma ponderada das contribuicoes
        soma_contribuicoes = 0.0
        soma_pesos = 0.0

        for tag, metricas in self.metricas_por_tag.items():
            if metricas.total_questoes >= 3:  # Minimo para contar
                soma_contribuicoes += metricas.contribuicao_aprovacao
                soma_pesos += metricas.peso_instituicao

        if soma_pesos == 0:
            return 0.0

        base_prob = soma_contribuicoes / soma_pesos

        # Ajuste por consistencia (bonus de ate 10%)
        consistency_bonus = min(0.10, self.streak_dias * 0.01)

        # Ajuste por cobertura de temas
        # (penalidade se estudou poucos temas)
        temas_estudados = len([m for m in self.metricas_por_tag.values() if m.total_questoes >= 5])
        cobertura = min(1.0, temas_estudados / 20)  # Assumindo ~20 temas importantes
        coverage_factor = 0.7 + (0.3 * cobertura)

        # Ajuste por fase (sprint final da mais peso a performance)
        phase_factor = {
            StudyPhase.INICIANTE: 0.85,
            StudyPhase.CONSTRUCAO: 0.90,
            StudyPhase.CONSOLIDACAO: 0.95,
            StudyPhase.SPRINT_FINAL: 1.0,
        }.get(self.fase_atual, 0.9)

        final_prob = base_prob * coverage_factor * phase_factor + consistency_bonus

        return min(0.99, max(0.01, final_prob))  # Clamp entre 1% e 99%

    @property
    def pontos_fracos(self) -> List[Tuple[str, float]]:
        """
        Retorna areas com maior taxa de erro, ordenadas
        Alimenta o Multi-Armed Bandit
        """
        fracos = []
        for tag, metricas in self.metricas_por_tag.items():
            if metricas.total_questoes >= 3:
                # Score de fraqueza = taxa_erro * peso_na_prova
                fraqueza = metricas.taxa_erro * metricas.peso_instituicao
                fracos.append((tag, fraqueza))

        return sorted(fracos, key=lambda x: x[1], reverse=True)

    @property
    def pontos_fortes(self) -> List[Tuple[str, float]]:
        """
        Retorna areas com maior dominio
        Para manter confianca do aluno
        """
        fortes = []
        for tag, metricas in self.metricas_por_tag.items():
            if metricas.total_questoes >= 5:
                fortes.append((tag, metricas.score_dominio))

        return sorted(fortes, key=lambda x: x[1], reverse=True)

    @property
    def temas_nao_vistos(self) -> List[str]:
        """
        Temas que o aluno ainda nao praticou
        Importante para exploracao (Epsilon-Greedy)
        """
        # Seria preenchido com temas do banco de questoes
        return []

    def registrar_resposta(self, tag: str, acertou: bool, tempo_segundos: int, peso_tag: float = 0.5):
        """Registra resposta e atualiza metricas"""
        if tag not in self.metricas_por_tag:
            self.metricas_por_tag[tag] = PerformanceMetrics(
                tag=tag,
                peso_instituicao=peso_tag
            )

        self.metricas_por_tag[tag].registrar_resposta(acertou, tempo_segundos)
        self.total_questoes_respondidas += 1

    def atualizar_fase(self):
        """Atualiza fase de estudo baseado no tempo restante"""
        dias = self.dias_ate_prova

        if dias is None or dias > 60:
            self.fase_atual = StudyPhase.INICIANTE
        elif dias > 30:
            self.fase_atual = StudyPhase.CONSTRUCAO
        elif dias > 14:
            self.fase_atual = StudyPhase.CONSOLIDACAO
        else:
            self.fase_atual = StudyPhase.SPRINT_FINAL

    def gerar_relatorio_diario(self) -> Dict:
        """Gera relatorio de progresso diario"""
        return {
            "data": datetime.now().isoformat(),
            "probabilidade_aprovacao": f"{self.probabilidade_aprovacao:.1%}",
            "dias_ate_prova": self.dias_ate_prova,
            "streak": self.streak_dias,
            "fase": self.fase_atual.value,
            "questoes_total": self.total_questoes_respondidas,
            "horas_estudo": round(self.total_horas_estudo, 1),
            "top_3_pontos_fracos": self.pontos_fracos[:3],
            "top_3_pontos_fortes": self.pontos_fortes[:3],
            "recomendacao_foco": self.pontos_fracos[0][0] if self.pontos_fracos else "Iniciar estudos",
        }

    def to_json(self) -> str:
        """Serializa perfil para JSON"""
        return json.dumps({
            "id": self.id,
            "nome": self.nome,
            "instituicoes_alvo": self.instituicoes_alvo,
            "especialidade": self.especialidade_desejada,
            "probabilidade_aprovacao": self.probabilidade_aprovacao,
            "fase": self.fase_atual.value,
            "total_questoes": self.total_questoes_respondidas,
            "horas_estudo": self.total_horas_estudo,
            "metricas": {
                tag: {
                    "taxa_acerto": m.taxa_acerto,
                    "total": m.total_questoes,
                    "tendencia": m.tendencia,
                }
                for tag, m in self.metricas_por_tag.items()
            }
        }, ensure_ascii=False, indent=2)
