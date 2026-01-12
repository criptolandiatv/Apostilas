"""
Spaced Repetition Scheduler
===========================

Sistema de repeticao espacada para otimizar retencao de conhecimento.

Baseado no algoritmo SM-2 (SuperMemo) adaptado para o contexto de
preparacao para residencia medica.

A ideia central: revisar no momento certo, antes de esquecer,
mas nao tao cedo que seja desperdicio de tempo.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import math


class ReviewQuality(Enum):
    """Qualidade da revisao (baseado no acerto)"""
    BLACKOUT = 0      # Nao lembrou nada
    INCORRECT = 1     # Errou, mas reconheceu a resposta
    DIFFICULT = 2     # Acertou com muita dificuldade
    CORRECT = 3       # Acertou com alguma dificuldade
    EASY = 4          # Acertou facilmente
    PERFECT = 5       # Acertou instantaneamente


@dataclass
class ReviewCard:
    """
    Um cartao de revisao (representa um tema/conceito)

    Baseado no modelo SM-2 com adaptacoes.
    """

    tag: str
    conceito: str = ""

    # Parametros SM-2
    ease_factor: float = 2.5  # Fator de facilidade (2.5 padrao)
    interval: int = 1         # Intervalo atual em dias
    repetitions: int = 0      # Numero de revisoes consecutivas corretas

    # Datas
    data_criacao: datetime = field(default_factory=datetime.now)
    proxima_revisao: datetime = field(default_factory=datetime.now)
    ultima_revisao: Optional[datetime] = None

    # Estatisticas
    total_revisoes: int = 0
    acertos: int = 0
    erros: int = 0

    # Peso na prova (para priorizar)
    peso_prova: float = 0.5

    @property
    def taxa_acerto(self) -> float:
        if self.total_revisoes == 0:
            return 0.0
        return self.acertos / self.total_revisoes

    @property
    def dias_ate_revisao(self) -> int:
        """Dias ate a proxima revisao"""
        delta = self.proxima_revisao - datetime.now()
        return max(0, delta.days)

    @property
    def esta_atrasado(self) -> bool:
        """Verifica se a revisao esta atrasada"""
        return datetime.now() > self.proxima_revisao

    @property
    def prioridade_revisao(self) -> float:
        """
        Calcula prioridade de revisao

        Fatores:
        - Atraso (quanto mais atrasado, maior prioridade)
        - Peso na prova
        - Dificuldade (ease_factor baixo = mais dificil)
        """
        # Fator de atraso
        dias_atraso = (datetime.now() - self.proxima_revisao).days
        fator_atraso = 1.0 + max(0, dias_atraso * 0.1)

        # Fator de dificuldade (inverso do ease_factor)
        fator_dificuldade = 3.0 / self.ease_factor

        # Combina
        return self.peso_prova * fator_atraso * fator_dificuldade


class SpacedRepetitionScheduler:
    """
    Scheduler de Repeticao Espacada

    Algoritmo SM-2 adaptado:
    1. Se errou (quality < 3): reinicia repeticoes, intervalo = 1 dia
    2. Se acertou:
       - rep 0: intervalo = 1 dia
       - rep 1: intervalo = 6 dias
       - rep 2+: intervalo = intervalo_anterior * ease_factor

    ease_factor ajustado apos cada revisao:
    EF' = EF + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    """

    def __init__(self):
        self.cards: Dict[str, ReviewCard] = {}
        self.historico: List[Tuple[str, datetime, ReviewQuality]] = []

    def adicionar_card(
        self,
        tag: str,
        conceito: str = "",
        peso_prova: float = 0.5
    ) -> ReviewCard:
        """Adiciona novo cartao de revisao"""
        card = ReviewCard(
            tag=tag,
            conceito=conceito,
            peso_prova=peso_prova,
        )
        self.cards[tag] = card
        return card

    def registrar_revisao(
        self,
        tag: str,
        quality: ReviewQuality,
        tempo_resposta_segundos: Optional[int] = None
    ):
        """
        Registra resultado de uma revisao e recalcula intervalo

        quality:
        0 - blackout (nao lembrou nada)
        1 - errou mas reconheceu
        2 - acertou com muita dificuldade
        3 - acertou com alguma dificuldade
        4 - acertou facilmente
        5 - acertou instantaneamente
        """
        if tag not in self.cards:
            self.adicionar_card(tag)

        card = self.cards[tag]
        q = quality.value

        # Atualiza estatisticas
        card.total_revisoes += 1
        card.ultima_revisao = datetime.now()

        if q >= 3:
            card.acertos += 1
        else:
            card.erros += 1

        # Algoritmo SM-2
        if q < 3:
            # Errou: reinicia
            card.repetitions = 0
            card.interval = 1
        else:
            # Acertou: avanca
            if card.repetitions == 0:
                card.interval = 1
            elif card.repetitions == 1:
                card.interval = 6
            else:
                card.interval = int(card.interval * card.ease_factor)

            card.repetitions += 1

        # Atualiza ease_factor
        card.ease_factor = max(
            1.3,  # Minimo
            card.ease_factor + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
        )

        # Ajuste por tempo de resposta
        if tempo_resposta_segundos:
            if tempo_resposta_segundos > 120:  # Muito lento
                card.ease_factor = max(1.3, card.ease_factor - 0.1)
            elif tempo_resposta_segundos < 30 and q >= 4:  # Rapido e correto
                card.ease_factor = min(3.0, card.ease_factor + 0.05)

        # Define proxima revisao
        card.proxima_revisao = datetime.now() + timedelta(days=card.interval)

        # Registra historico
        self.historico.append((tag, datetime.now(), quality))

    def get_cards_para_revisao(self, limit: int = 20) -> List[ReviewCard]:
        """
        Retorna cartoes que precisam de revisao

        Ordenados por prioridade
        """
        agora = datetime.now()

        # Filtra cartoes que precisam de revisao
        para_revisar = [
            card for card in self.cards.values()
            if card.proxima_revisao <= agora
        ]

        # Ordena por prioridade
        para_revisar.sort(key=lambda c: c.prioridade_revisao, reverse=True)

        return para_revisar[:limit]

    def get_cards_proximos(self, dias: int = 7) -> List[ReviewCard]:
        """Retorna cartoes com revisao nos proximos X dias"""
        limite = datetime.now() + timedelta(days=dias)

        proximos = [
            card for card in self.cards.values()
            if card.proxima_revisao <= limite
        ]

        return sorted(proximos, key=lambda c: c.proxima_revisao)

    def get_estatisticas(self) -> Dict:
        """Retorna estatisticas do sistema de revisao"""
        total_cards = len(self.cards)

        if total_cards == 0:
            return {"total_cards": 0}

        atrasados = len([c for c in self.cards.values() if c.esta_atrasado])
        hoje = len(self.get_cards_para_revisao())
        semana = len(self.get_cards_proximos(7))

        ease_medio = sum(c.ease_factor for c in self.cards.values()) / total_cards
        taxa_acerto_media = sum(c.taxa_acerto for c in self.cards.values()) / total_cards

        # Distribuicao por ease_factor (dificuldade)
        dificeis = len([c for c in self.cards.values() if c.ease_factor < 2.0])
        medios = len([c for c in self.cards.values() if 2.0 <= c.ease_factor <= 2.5])
        faceis = len([c for c in self.cards.values() if c.ease_factor > 2.5])

        return {
            "total_cards": total_cards,
            "atrasados": atrasados,
            "para_revisar_hoje": hoje,
            "para_revisar_semana": semana,
            "ease_factor_medio": round(ease_medio, 2),
            "taxa_acerto_media": f"{taxa_acerto_media:.1%}",
            "distribuicao_dificuldade": {
                "dificil": dificeis,
                "medio": medios,
                "facil": faceis,
            },
            "total_revisoes": len(self.historico),
        }

    def otimizar_para_prova(self, dias_ate_prova: int) -> List[ReviewCard]:
        """
        Otimiza revisoes para uma prova proxima

        Prioriza:
        1. Temas com alto peso na prova
        2. Temas dificeis (ease_factor baixo)
        3. Temas atrasados
        """
        # Ajusta intervalos se necessario
        for card in self.cards.values():
            if card.interval > dias_ate_prova:
                # Forca revisao antes da prova
                card.interval = max(1, dias_ate_prova // 2)
                card.proxima_revisao = datetime.now() + timedelta(days=card.interval)

        # Retorna ordenado por prioridade ajustada
        todos = list(self.cards.values())

        def prioridade_prova(card: ReviewCard) -> float:
            """Prioridade especial para modo prova"""
            base = card.peso_prova * 2  # Peso dobrado

            # Bonus para dificeis
            if card.ease_factor < 2.0:
                base *= 1.5

            # Bonus para atrasados
            if card.esta_atrasado:
                base *= 1.3

            return base

        return sorted(todos, key=prioridade_prova, reverse=True)

    def gerar_plano_revisao(self, dias: int = 7) -> Dict[str, List[str]]:
        """
        Gera plano de revisao para os proximos dias

        Retorna: {data: [tags]}
        """
        plano: Dict[str, List[str]] = {}

        for i in range(dias):
            data = datetime.now() + timedelta(days=i)
            data_str = data.strftime("%Y-%m-%d")

            cards_dia = [
                card.tag for card in self.cards.values()
                if card.proxima_revisao.date() == data.date()
            ]

            if cards_dia:
                plano[data_str] = cards_dia

        return plano

    def simular_retencao(self, tag: str, dias: int) -> float:
        """
        Simula curva de esquecimento para um cartao

        Retorna taxa de retencao estimada apos X dias

        Baseado na curva de esquecimento de Ebbinghaus:
        R = e^(-t/S)

        Onde S (stability) depende do ease_factor e repeticoes
        """
        if tag not in self.cards:
            return 0.5

        card = self.cards[tag]

        # Estabilidade baseada em repeticoes e ease
        stability = card.interval * (card.ease_factor / 2.5)

        # Retencao
        retencao = math.exp(-dias / max(1, stability))

        return max(0.1, min(0.99, retencao))

    def gerar_relatorio(self) -> str:
        """Gera relatorio do sistema de revisao"""
        stats = self.get_estatisticas()

        linhas = [
            "# Relatorio de Repeticao Espacada",
            "",
            f"Total de cartoes: {stats['total_cards']}",
            f"Atrasados: {stats['atrasados']}",
            f"Para revisar hoje: {stats['para_revisar_hoje']}",
            f"Para revisar esta semana: {stats['para_revisar_semana']}",
            "",
            f"Ease factor medio: {stats['ease_factor_medio']}",
            f"Taxa de acerto media: {stats['taxa_acerto_media']}",
            "",
            "## Distribuicao por Dificuldade",
        ]

        if "distribuicao_dificuldade" in stats:
            dist = stats["distribuicao_dificuldade"]
            linhas.extend([
                f"- Dificil (EF < 2.0): {dist['dificil']}",
                f"- Medio (2.0 <= EF <= 2.5): {dist['medio']}",
                f"- Facil (EF > 2.5): {dist['facil']}",
            ])

        # Top 10 para revisar
        para_revisar = self.get_cards_para_revisao(10)
        if para_revisar:
            linhas.extend([
                "",
                "## Top 10 Prioridade de Revisao",
            ])
            for card in para_revisar:
                dias_atraso = (datetime.now() - card.proxima_revisao).days
                linhas.append(f"- {card.tag}: {dias_atraso} dias atrasado (EF: {card.ease_factor:.2f})")

        return "\n".join(linhas)
