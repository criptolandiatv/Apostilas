"""
Study Coach - Assistente de Estudo com IA
=========================================

Um coach virtual que:
1. Analisa performance do aluno
2. Sugere proximos passos
3. Motiva e da feedback
4. Adapta estrategia baseado em progresso
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum


class CoachingStyle(Enum):
    """Estilo de coaching"""
    MOTIVACIONAL = "motivacional"    # Foco em encorajamento
    ANALITICO = "analitico"          # Foco em dados e metricas
    PRAGMATICO = "pragmatico"        # Foco em acao imediata
    DESAFIADOR = "desafiador"        # Push para sair da zona de conforto


@dataclass
class CoachingMessage:
    """Uma mensagem do coach"""

    tipo: str  # feedback, sugestao, motivacao, alerta
    mensagem: str
    prioridade: int  # 1-5, onde 5 e mais urgente
    acao_sugerida: Optional[str] = None
    data: datetime = None

    def __post_init__(self):
        if self.data is None:
            self.data = datetime.now()


class StudyCoach:
    """
    Coach de Estudo Virtual

    Fornece feedback personalizado e orientacao
    baseado no desempenho do aluno.
    """

    def __init__(self, style: CoachingStyle = CoachingStyle.PRAGMATICO):
        self.style = style
        self.mensagens_enviadas: List[CoachingMessage] = []

    def _mensagem_motivacional(self, contexto: str) -> str:
        """Gera mensagem motivacional baseada no contexto"""
        templates = {
            "inicio": [
                "Cada questao e um passo em direcao ao seu objetivo. Vamos la!",
                "O segredo do sucesso e a consistencia. Mais um dia de estudo!",
                "Voce esta construindo seu futuro, uma questao por vez.",
            ],
            "melhoria": [
                "Excelente progresso! Voce esta no caminho certo!",
                "Sua dedicacao esta dando resultados. Continue assim!",
                "Os numeros nao mentem - voce esta melhorando!",
            ],
            "dificuldade": [
                "Momentos dificeis sao oportunidades de crescimento.",
                "Errar faz parte do processo. O importante e aprender com cada erro.",
                "Os melhores medicos tambem erraram muito no caminho. Nao desista!",
            ],
            "streak": [
                "Voce esta em uma sequencia incrivel! Nao pare agora!",
                "Consistencia e a chave. Parabens pela dedicacao!",
                "Seu streak mostra seu comprometimento. Isso faz diferenca!",
            ],
        }

        import random
        return random.choice(templates.get(contexto, templates["inicio"]))

    def _analisar_tendencia(
        self,
        probabilidade_atual: float,
        probabilidade_anterior: float
    ) -> str:
        """Analisa tendencia de probabilidade"""
        diff = probabilidade_atual - probabilidade_anterior

        if diff > 0.05:
            return "subindo_forte"
        elif diff > 0.01:
            return "subindo"
        elif diff > -0.01:
            return "estavel"
        elif diff > -0.05:
            return "caindo"
        else:
            return "caindo_forte"

    def gerar_feedback_sessao(
        self,
        questoes_total: int,
        acertos: int,
        tempo_minutos: int,
        tags_praticadas: List[str]
    ) -> CoachingMessage:
        """Gera feedback apos uma sessao de estudo"""
        taxa_acerto = acertos / questoes_total if questoes_total > 0 else 0
        qpm = questoes_total / tempo_minutos if tempo_minutos > 0 else 0

        # Analisa performance
        if taxa_acerto >= 0.8:
            tipo = "feedback"
            if self.style == CoachingStyle.MOTIVACIONAL:
                msg = f"Sessao excelente! {taxa_acerto:.0%} de acerto em {questoes_total} questoes. Voce esta dominando!"
            else:
                msg = f"Taxa de acerto: {taxa_acerto:.0%}. Performance acima da media."
            acao = "Considere avancar para temas mais desafiadores."
            prioridade = 2

        elif taxa_acerto >= 0.6:
            tipo = "feedback"
            msg = f"Boa sessao! {taxa_acerto:.0%} de acerto. Ha espaco para melhoria."
            acao = "Revise os erros antes de continuar."
            prioridade = 3

        else:
            tipo = "alerta"
            msg = f"Sessao com {taxa_acerto:.0%} de acerto. Vamos identificar as dificuldades."
            acao = "Recomendo revisar a teoria dos temas praticados."
            prioridade = 4

        # Adiciona info sobre produtividade
        if qpm > 2:
            msg += " Ritmo muito rapido - certifique-se de ler com atencao."
        elif qpm < 0.5:
            msg += " Ritmo adequado para aprendizado profundo."

        message = CoachingMessage(
            tipo=tipo,
            mensagem=msg,
            prioridade=prioridade,
            acao_sugerida=acao,
        )

        self.mensagens_enviadas.append(message)
        return message

    def gerar_sugestao_proxima_sessao(
        self,
        gaps: List[str],
        pontos_fortes: List[str],
        dias_ate_prova: Optional[int],
        streak: int
    ) -> CoachingMessage:
        """Sugere foco para proxima sessao de estudo"""
        # Determina foco baseado no contexto
        if dias_ate_prova and dias_ate_prova < 14:
            # Sprint final - foco em high-yield
            foco = "revisao_rapida"
            msg = f"Sprint final! {dias_ate_prova} dias ate a prova."
            acao = f"Foque em revisar: {', '.join(gaps[:3]) if gaps else 'seus pontos fortes'}."
            prioridade = 5

        elif gaps:
            # Tem gaps - priorizar
            foco = "preencher_gaps"
            msg = f"Identifiquei {len(gaps)} areas que precisam de atencao."
            acao = f"Priorize estudar: {gaps[0]}."
            prioridade = 4

        elif streak > 7:
            # Streak longo - pode variar
            foco = "consolidar"
            msg = f"Streak de {streak} dias! Hora de consolidar conhecimento."
            acao = "Faca uma sessao de revisao geral hoje."
            prioridade = 2

        else:
            # Rotina normal
            foco = "manter_ritmo"
            msg = "Dia de estudo regular. Consistencia e a chave."
            acao = "Continue com sua rotina de questoes."
            prioridade = 2

        # Adiciona motivacao se estilo for motivacional
        if self.style == CoachingStyle.MOTIVACIONAL:
            msg = self._mensagem_motivacional("inicio") + " " + msg

        message = CoachingMessage(
            tipo="sugestao",
            mensagem=msg,
            prioridade=prioridade,
            acao_sugerida=acao,
        )

        self.mensagens_enviadas.append(message)
        return message

    def gerar_alerta_streak(self, streak: int, ultimo_estudo: datetime) -> Optional[CoachingMessage]:
        """Gera alerta se streak esta em risco"""
        dias_desde = (datetime.now() - ultimo_estudo).days

        if dias_desde == 0:
            return None  # Estudou hoje, ok

        if dias_desde == 1 and streak > 0:
            # Risco de perder streak
            return CoachingMessage(
                tipo="alerta",
                mensagem=f"Seu streak de {streak} dias esta em risco! Estude hoje para manter.",
                prioridade=5,
                acao_sugerida="Mesmo 10 questoes contam. Nao perca seu progresso!",
            )

        if dias_desde > 1:
            # Streak perdido
            return CoachingMessage(
                tipo="motivacao",
                mensagem=f"Voltou! Nao importa quanto tempo ficou fora, o importante e recomecar.",
                prioridade=3,
                acao_sugerida="Comece com uma sessao leve para retomar o ritmo.",
            )

        return None

    def gerar_celebracao_marco(
        self,
        tipo_marco: str,
        valor: int
    ) -> CoachingMessage:
        """Gera mensagem de celebracao por marco alcancado"""
        marcos = {
            "questoes": {
                100: "100 questoes! Voce esta construindo uma base solida.",
                500: "500 questoes! Voce e dedicado. Isso vai fazer diferenca.",
                1000: "1000 questoes! Voce esta no caminho da excelencia.",
                5000: "5000 questoes! Voce esta entre os mais dedicados.",
            },
            "streak": {
                7: "1 semana de streak! Consistencia e o segredo.",
                30: "1 mes de streak! Voce desenvolveu um habito poderoso.",
                60: "2 meses de streak! Seu comprometimento e inspirador.",
                90: "3 meses de streak! Voce e uma maquina de estudos!",
            },
            "taxa_acerto": {
                70: "70% de acerto! Voce esta acima da media.",
                80: "80% de acerto! Performance excelente.",
                90: "90% de acerto! Voce esta dominando o conteudo.",
            },
        }

        mensagens_tipo = marcos.get(tipo_marco, {})

        # Encontra o marco mais proximo
        for limite, msg in sorted(mensagens_tipo.items()):
            if valor >= limite:
                mensagem_final = msg

        return CoachingMessage(
            tipo="motivacao",
            mensagem=f"MARCO ALCANCADO! {mensagem_final}",
            prioridade=1,
        )

    def gerar_plano_semanal(
        self,
        horas_disponiveis: int,
        gaps: List[str],
        dias_ate_prova: Optional[int]
    ) -> List[CoachingMessage]:
        """Gera plano de estudo para a semana"""
        plano = []

        # Distribui horas
        horas_por_dia = horas_disponiveis / 7

        if dias_ate_prova and dias_ate_prova < 30:
            # Modo intensivo
            plano.append(CoachingMessage(
                tipo="sugestao",
                mensagem=f"MODO INTENSIVO: {dias_ate_prova} dias ate a prova.",
                prioridade=5,
                acao_sugerida=f"Dedique {horas_por_dia:.1f}h/dia focando em revisao.",
            ))

            # Distribui gaps nos dias
            for i, gap in enumerate(gaps[:5]):
                dia = ["Segunda", "Terca", "Quarta", "Quinta", "Sexta"][i % 5]
                plano.append(CoachingMessage(
                    tipo="sugestao",
                    mensagem=f"{dia}: Foco em {gap}",
                    prioridade=3,
                ))

        else:
            # Modo construcao
            plano.append(CoachingMessage(
                tipo="sugestao",
                mensagem="Semana de construcao de base.",
                prioridade=3,
                acao_sugerida=f"Meta: {horas_por_dia:.1f}h/dia de estudo ativo.",
            ))

        # Adiciona dias de revisao
        plano.append(CoachingMessage(
            tipo="sugestao",
            mensagem="Sabado: Revisao dos erros da semana",
            prioridade=2,
        ))

        plano.append(CoachingMessage(
            tipo="sugestao",
            mensagem="Domingo: Simulado ou descanso (escolha baseado em como se sente)",
            prioridade=2,
        ))

        return plano

    def get_mensagem_do_dia(
        self,
        probabilidade: float,
        streak: int,
        gaps: List[str]
    ) -> str:
        """Retorna mensagem motivacional do dia"""
        # Analisa estado geral
        if probabilidade > 0.7 and streak > 7:
            estado = "excelente"
        elif probabilidade > 0.5 or streak > 3:
            estado = "bom"
        else:
            estado = "construcao"

        mensagens = {
            "excelente": [
                "Voce esta no caminho certo! Mantenha a consistencia.",
                "Seus numeros estao otimos. Continue assim!",
                "Performance acima da media. Voce pode isso!",
            ],
            "bom": [
                "Cada dia de estudo te aproxima do objetivo.",
                "Progresso solido. Continue focado!",
                "Voce esta construindo algo grande. Nao pare!",
            ],
            "construcao": [
                "O comeco e sempre o mais dificil. Voce esta fazendo o certo.",
                "Roma nao foi construida em um dia. Continue persistindo!",
                "O importante e comecar. Voce ja esta na frente de muitos.",
            ],
        }

        import random
        base = random.choice(mensagens[estado])

        # Adiciona dica especifica se tiver gaps
        if gaps:
            base += f" Dica do dia: dedique tempo para {gaps[0]}."

        return base
