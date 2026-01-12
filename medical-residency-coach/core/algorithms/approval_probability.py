"""
Calculadora de Probabilidade de Aprovacao
==========================================

A METRICA CENTRAL DO SISTEMA.

Este e o numero que o aluno quer ver subir!

Formula Geral:
P(aprovacao) = f(desempenho, cobertura, consistencia, tempo)

Onde:
- desempenho: taxa de acerto ponderada pelo peso TF-IDF
- cobertura: % de temas importantes estudados
- consistencia: regularidade de estudo (streak)
- tempo: ajuste por fase de preparacao

A calculadora usa:
1. Dados de TF-IDF (peso de cada tema)
2. Performance por tema
3. Historico de estudo
4. Dados comparativos (como outros alunos se sairam)
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import math


class RiskLevel(Enum):
    """Nivel de risco de reprovacao"""
    MUITO_BAIXO = "muito_baixo"
    BAIXO = "baixo"
    MODERADO = "moderado"
    ALTO = "alto"
    CRITICO = "critico"


@dataclass
class TopicPerformance:
    """Performance em um topico especifico"""

    tag: str
    peso_prova: float  # TF-IDF score (0-1)

    questoes_total: int = 0
    acertos: int = 0
    erros: int = 0

    ultima_pratica: Optional[datetime] = None
    tendencia: str = "estavel"  # melhorando, estavel, piorando

    # Historico de acertos (ultimas 10)
    historico: List[bool] = field(default_factory=list)

    @property
    def taxa_acerto(self) -> float:
        if self.questoes_total == 0:
            return 0.0
        return self.acertos / self.questoes_total

    @property
    def taxa_erro(self) -> float:
        return 1 - self.taxa_acerto

    @property
    def score_dominio(self) -> float:
        """Score de dominio (0-1) considerando tendencia"""
        if self.questoes_total < 3:
            return 0.0

        base = self.taxa_acerto

        # Ajuste por tendencia
        if self.tendencia == "melhorando":
            base *= 1.1
        elif self.tendencia == "piorando":
            base *= 0.85

        # Ajuste por tempo desde ultima pratica
        if self.ultima_pratica:
            dias = (datetime.now() - self.ultima_pratica).days
            decay = max(0.6, 1 - (dias * 0.02))
            base *= decay

        return min(1.0, base)

    @property
    def contribuicao_aprovacao(self) -> float:
        """Contribuicao deste topico para P(aprovacao)"""
        return self.score_dominio * self.peso_prova


@dataclass
class ApprovalMetrics:
    """Metricas detalhadas de probabilidade de aprovacao"""

    probabilidade: float  # 0.0 a 1.0
    confianca: float  # 0.0 a 1.0 (quao confiavel e a estimativa)

    # Componentes
    score_desempenho: float
    score_cobertura: float
    score_consistencia: float
    fator_fase: float

    # Analise de risco
    nivel_risco: RiskLevel
    gaps_criticos: List[str]
    pontos_fortes: List[str]

    # Projecao
    projecao_30_dias: float
    projecao_60_dias: float

    # Comparativo
    percentil_estimado: int  # Entre todos candidatos

    def to_dict(self) -> Dict:
        return {
            "probabilidade_aprovacao": f"{self.probabilidade:.1%}",
            "confianca": f"{self.confianca:.1%}",
            "componentes": {
                "desempenho": f"{self.score_desempenho:.2f}",
                "cobertura": f"{self.score_cobertura:.2f}",
                "consistencia": f"{self.score_consistencia:.2f}",
                "fator_fase": f"{self.fator_fase:.2f}",
            },
            "risco": self.nivel_risco.value,
            "gaps_criticos": self.gaps_criticos[:5],
            "pontos_fortes": self.pontos_fortes[:5],
            "projecao_30_dias": f"{self.projecao_30_dias:.1%}",
            "projecao_60_dias": f"{self.projecao_60_dias:.1%}",
            "percentil_estimado": self.percentil_estimado,
        }


class ApprovalProbabilityCalculator:
    """
    =========================================
    CALCULADORA DE PROBABILIDADE DE APROVACAO
    =========================================

    A metrica mais importante do sistema.
    O aluno vive para ver este numero subir.
    """

    def __init__(
        self,
        instituicao: str,
        pesos_tfidf: Dict[str, float],
        nota_corte_historica: float = 0.7,  # Nota de corte (0-1)
        concorrencia: float = 10.0,  # Candidatos por vaga
    ):
        self.instituicao = instituicao
        self.pesos_tfidf = pesos_tfidf
        self.nota_corte = nota_corte_historica
        self.concorrencia = concorrencia

        # Performance por topico
        self.topicos: Dict[str, TopicPerformance] = {}

        # Historico de estudo
        self.dias_estudo: List[datetime] = []
        self.streak_atual: int = 0
        self.total_questoes: int = 0
        self.horas_estudo: float = 0.0

        # Data da prova
        self.data_prova: Optional[datetime] = None
        self.data_inicio: datetime = datetime.now()

        # Temas considerados importantes (top 30 por peso)
        self.temas_importantes = sorted(
            pesos_tfidf.items(),
            key=lambda x: x[1],
            reverse=True
        )[:30]

    def registrar_topico(
        self,
        tag: str,
        questoes_total: int,
        acertos: int,
        ultima_pratica: Optional[datetime] = None
    ):
        """Registra ou atualiza performance em um topico"""
        peso = self.pesos_tfidf.get(tag, 0.3)

        self.topicos[tag] = TopicPerformance(
            tag=tag,
            peso_prova=peso,
            questoes_total=questoes_total,
            acertos=acertos,
            erros=questoes_total - acertos,
            ultima_pratica=ultima_pratica or datetime.now(),
        )

    def registrar_resposta(self, tag: str, acertou: bool):
        """Registra uma resposta individual"""
        if tag not in self.topicos:
            self.topicos[tag] = TopicPerformance(
                tag=tag,
                peso_prova=self.pesos_tfidf.get(tag, 0.3)
            )

        topico = self.topicos[tag]
        topico.questoes_total += 1
        if acertou:
            topico.acertos += 1
        else:
            topico.erros += 1

        topico.ultima_pratica = datetime.now()

        # Atualiza historico
        topico.historico.append(acertou)
        if len(topico.historico) > 10:
            topico.historico.pop(0)

        # Atualiza tendencia
        if len(topico.historico) >= 5:
            ultimos = topico.historico[-5:]
            primeiros = topico.historico[:5]
            if sum(ultimos) > sum(primeiros):
                topico.tendencia = "melhorando"
            elif sum(ultimos) < sum(primeiros):
                topico.tendencia = "piorando"
            else:
                topico.tendencia = "estavel"

        self.total_questoes += 1

    def registrar_sessao_estudo(self, duracao_minutos: int):
        """Registra uma sessao de estudo"""
        hoje = datetime.now().date()

        if not self.dias_estudo or self.dias_estudo[-1].date() != hoje:
            self.dias_estudo.append(datetime.now())

            # Atualiza streak
            if len(self.dias_estudo) >= 2:
                ontem = hoje - timedelta(days=1)
                if self.dias_estudo[-2].date() == ontem:
                    self.streak_atual += 1
                else:
                    self.streak_atual = 1
            else:
                self.streak_atual = 1

        self.horas_estudo += duracao_minutos / 60

    def set_data_prova(self, data: datetime):
        """Define data da prova alvo"""
        self.data_prova = data

    @property
    def dias_ate_prova(self) -> Optional[int]:
        """Dias restantes ate a prova"""
        if not self.data_prova:
            return None
        delta = self.data_prova - datetime.now()
        return max(0, delta.days)

    @property
    def fase_preparacao(self) -> str:
        """Fase atual de preparacao"""
        dias = self.dias_ate_prova

        if dias is None or dias > 90:
            return "inicial"
        elif dias > 60:
            return "construcao"
        elif dias > 30:
            return "consolidacao"
        elif dias > 14:
            return "intensivo"
        else:
            return "sprint_final"

    def _calcular_score_desempenho(self) -> float:
        """
        Calcula score de desempenho ponderado

        Score = sum(dominio_topico * peso_topico) / sum(peso_topico)
        """
        if not self.topicos:
            return 0.0

        soma_contribuicoes = 0.0
        soma_pesos = 0.0

        for tag, topico in self.topicos.items():
            if topico.questoes_total >= 3:  # Minimo para contar
                soma_contribuicoes += topico.contribuicao_aprovacao
                soma_pesos += topico.peso_prova

        if soma_pesos == 0:
            return 0.0

        return soma_contribuicoes / soma_pesos

    def _calcular_score_cobertura(self) -> float:
        """
        Calcula cobertura dos temas importantes

        Penaliza fortemente temas importantes nao estudados.
        """
        if not self.temas_importantes:
            return 0.5

        temas_estudados = 0
        peso_coberto = 0.0
        peso_total = 0.0

        for tag, peso in self.temas_importantes:
            peso_total += peso
            if tag in self.topicos and self.topicos[tag].questoes_total >= 3:
                temas_estudados += 1
                peso_coberto += peso

        # Cobertura por numero de temas
        cobertura_temas = temas_estudados / len(self.temas_importantes)

        # Cobertura por peso
        cobertura_peso = peso_coberto / peso_total if peso_total > 0 else 0

        # Media ponderada (peso e mais importante)
        return (cobertura_temas * 0.3) + (cobertura_peso * 0.7)

    def _calcular_score_consistencia(self) -> float:
        """
        Calcula score de consistencia de estudo

        Baseado em:
        - Streak de dias consecutivos
        - Total de dias estudados
        - Horas de estudo
        """
        # Componente streak (max 20% bonus)
        streak_score = min(1.0, self.streak_atual / 30)

        # Componente dias totais
        dias_preparacao = (datetime.now() - self.data_inicio).days + 1
        dias_estudados = len(self.dias_estudo)
        frequencia = min(1.0, dias_estudados / max(1, dias_preparacao))

        # Componente horas
        horas_ideais = dias_preparacao * 3  # 3h por dia ideal
        horas_score = min(1.0, self.horas_estudo / max(1, horas_ideais))

        return (streak_score * 0.3) + (frequencia * 0.4) + (horas_score * 0.3)

    def _calcular_fator_fase(self) -> float:
        """
        Fator de ajuste por fase de preparacao

        Sprint final: performance atual pesa mais
        Inicio: mais margem para melhoria
        """
        fases = {
            "inicial": 0.7,      # Muita margem para melhoria
            "construcao": 0.8,
            "consolidacao": 0.9,
            "intensivo": 0.95,
            "sprint_final": 1.0  # Performance atual = realidade
        }

        return fases.get(self.fase_preparacao, 0.85)

    def _identificar_gaps(self) -> List[str]:
        """Identifica gaps criticos de conhecimento"""
        gaps = []

        for tag, peso in self.temas_importantes[:20]:  # Top 20 mais importantes
            if tag not in self.topicos:
                gaps.append(f"{tag} (nao estudado, peso {peso:.2f})")
            elif self.topicos[tag].taxa_acerto < 0.5:
                taxa = self.topicos[tag].taxa_acerto
                gaps.append(f"{tag} (taxa {taxa:.0%}, peso {peso:.2f})")

        return sorted(gaps, key=lambda x: float(x.split("peso ")[-1].rstrip(")")), reverse=True)

    def _identificar_pontos_fortes(self) -> List[str]:
        """Identifica pontos fortes do aluno"""
        fortes = []

        for tag, topico in self.topicos.items():
            if topico.questoes_total >= 5 and topico.taxa_acerto >= 0.8:
                peso = topico.peso_prova
                fortes.append(f"{tag} ({topico.taxa_acerto:.0%}, peso {peso:.2f})")

        return sorted(fortes, key=lambda x: float(x.split("peso ")[-1].rstrip(")")), reverse=True)

    def _determinar_nivel_risco(self, probabilidade: float) -> RiskLevel:
        """Determina nivel de risco baseado na probabilidade"""
        if probabilidade >= 0.8:
            return RiskLevel.MUITO_BAIXO
        elif probabilidade >= 0.65:
            return RiskLevel.BAIXO
        elif probabilidade >= 0.5:
            return RiskLevel.MODERADO
        elif probabilidade >= 0.35:
            return RiskLevel.ALTO
        else:
            return RiskLevel.CRITICO

    def _projetar_melhoria(self, prob_atual: float, dias: int) -> float:
        """
        Projeta probabilidade futura baseado em tendencia

        Assume melhoria de 0.5-1% por dia de estudo consistente.
        """
        # Taxa de melhoria diaria (conservadora)
        taxa_melhoria = 0.005 + (self._calcular_score_consistencia() * 0.005)

        # Melhoria projetada
        melhoria = taxa_melhoria * dias

        # Retornos decrescentes (mais dificil melhorar quando ja esta alto)
        fator_retorno = 1 - (prob_atual * 0.3)

        return min(0.95, prob_atual + (melhoria * fator_retorno))

    def _calcular_confianca(self) -> float:
        """
        Calcula nivel de confianca na estimativa

        Baseado em:
        - Quantidade de dados
        - Cobertura de temas
        - Consistencia nos resultados
        """
        # Dados suficientes?
        dados_score = min(1.0, self.total_questoes / 200)

        # Cobertura
        cobertura = self._calcular_score_cobertura()

        # Variancia nos resultados (alta variancia = baixa confianca)
        # Simplificado: usa numero de topicos avaliados
        topicos_avaliados = len([t for t in self.topicos.values() if t.questoes_total >= 5])
        estabilidade = min(1.0, topicos_avaliados / 15)

        return (dados_score * 0.4) + (cobertura * 0.3) + (estabilidade * 0.3)

    def _estimar_percentil(self, probabilidade: float) -> int:
        """
        Estima em qual percentil o aluno esta

        Baseado em distribuicao normal de candidatos
        """
        # Assume distribuicao normal com media 0.5 e std 0.15
        z_score = (probabilidade - 0.5) / 0.15

        # Converte para percentil (aproximacao)
        # CDF da normal padrao
        percentil = int(100 * (1 + math.erf(z_score / math.sqrt(2))) / 2)

        return max(1, min(99, percentil))

    def calcular(self) -> ApprovalMetrics:
        """
        =====================================
        CALCULO PRINCIPAL DE P(APROVACAO)
        =====================================

        Formula:
        P = (desempenho * 0.5 + cobertura * 0.3 + consistencia * 0.1) * fator_fase + bonus_streak

        Ajustado para considerar nota de corte historica.
        """
        # Componentes
        score_desempenho = self._calcular_score_desempenho()
        score_cobertura = self._calcular_score_cobertura()
        score_consistencia = self._calcular_score_consistencia()
        fator_fase = self._calcular_fator_fase()

        # Calculo base
        prob_base = (
            (score_desempenho * 0.5) +
            (score_cobertura * 0.3) +
            (score_consistencia * 0.1)
        )

        # Ajuste por fase
        prob_ajustada = prob_base * fator_fase

        # Bonus por streak (max 5%)
        bonus_streak = min(0.05, self.streak_atual * 0.005)

        # Ajuste por nota de corte
        # Se nota de corte e 70%, precisamos estar acima disso
        fator_corte = 1.0
        if prob_ajustada < self.nota_corte:
            # Abaixo do corte: penaliza
            fator_corte = prob_ajustada / self.nota_corte
        else:
            # Acima do corte: bonus leve
            fator_corte = 1 + ((prob_ajustada - self.nota_corte) * 0.2)

        # Probabilidade final
        probabilidade = min(0.95, max(0.05, (prob_ajustada + bonus_streak) * fator_corte))

        # Confianca
        confianca = self._calcular_confianca()

        # Analises
        gaps = self._identificar_gaps()
        fortes = self._identificar_pontos_fortes()
        risco = self._determinar_nivel_risco(probabilidade)

        # Projecoes
        projecao_30 = self._projetar_melhoria(probabilidade, 30)
        projecao_60 = self._projetar_melhoria(probabilidade, 60)

        # Percentil
        percentil = self._estimar_percentil(probabilidade)

        return ApprovalMetrics(
            probabilidade=probabilidade,
            confianca=confianca,
            score_desempenho=score_desempenho,
            score_cobertura=score_cobertura,
            score_consistencia=score_consistencia,
            fator_fase=fator_fase,
            nivel_risco=risco,
            gaps_criticos=gaps,
            pontos_fortes=fortes,
            projecao_30_dias=projecao_30,
            projecao_60_dias=projecao_60,
            percentil_estimado=percentil,
        )

    def gerar_relatorio(self) -> str:
        """Gera relatorio detalhado de probabilidade"""
        metricas = self.calcular()

        linhas = [
            "=" * 50,
            "  PROBABILIDADE DE APROVACAO",
            "=" * 50,
            "",
            f"  {metricas.probabilidade:.1%}",
            f"  (Confianca: {metricas.confianca:.0%})",
            "",
            "-" * 50,
            "",
            f"Instituicao: {self.instituicao}",
            f"Fase: {self.fase_preparacao}",
            f"Dias ate prova: {self.dias_ate_prova or 'N/A'}",
            f"Nivel de risco: {metricas.nivel_risco.value.upper()}",
            "",
            "COMPONENTES:",
            f"  Desempenho:    {metricas.score_desempenho:.2f}",
            f"  Cobertura:     {metricas.score_cobertura:.2f}",
            f"  Consistencia:  {metricas.score_consistencia:.2f}",
            f"  Fator Fase:    {metricas.fator_fase:.2f}",
            "",
            "ESTATISTICAS:",
            f"  Total questoes: {self.total_questoes}",
            f"  Horas estudo: {self.horas_estudo:.1f}h",
            f"  Streak atual: {self.streak_atual} dias",
            f"  Percentil estimado: {metricas.percentil_estimado}%",
            "",
            "PROJECAO:",
            f"  Em 30 dias: {metricas.projecao_30_dias:.1%}",
            f"  Em 60 dias: {metricas.projecao_60_dias:.1%}",
            "",
        ]

        if metricas.gaps_criticos:
            linhas.append("GAPS CRITICOS (priorize!):")
            for gap in metricas.gaps_criticos[:5]:
                linhas.append(f"  - {gap}")
            linhas.append("")

        if metricas.pontos_fortes:
            linhas.append("PONTOS FORTES:")
            for forte in metricas.pontos_fortes[:5]:
                linhas.append(f"  + {forte}")
            linhas.append("")

        linhas.append("=" * 50)

        return "\n".join(linhas)
