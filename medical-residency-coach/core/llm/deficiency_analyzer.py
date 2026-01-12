"""
Deficiency Analyzer - Analise de Deficiencias
=============================================

Analisa padroes de erro do aluno para identificar
deficiencias sistematicas de conhecimento.

O sistema identifica:
1. Gaps de conhecimento (temas nao estudados)
2. Conceitos mal compreendidos (erros recorrentes)
3. Padroes de confusao (A confundido com B)
4. Fraquezas em raciocinio (logica vs memoria)
"""

from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime
from collections import Counter, defaultdict


@dataclass
class ErrorPattern:
    """Padrao de erro identificado"""

    tipo: str  # gap, confusao, conceito_errado, raciocinio
    descricao: str
    frequencia: int
    tags_relacionadas: List[str]
    questoes_exemplo: List[str]
    gravidade: float  # 0-1
    sugestao_estudo: str


@dataclass
class DeficiencyReport:
    """Relatorio completo de deficiencias"""

    aluno_id: str
    data_analise: datetime
    total_questoes_analisadas: int
    taxa_erro_geral: float

    # Deficiencias por tipo
    gaps_conhecimento: List[ErrorPattern]
    confusoes_frequentes: List[ErrorPattern]
    conceitos_mal_compreendidos: List[ErrorPattern]
    fraquezas_raciocinio: List[ErrorPattern]

    # Ranking de urgencia
    prioridades: List[Tuple[str, float]]  # (tag, urgencia)

    # Plano de acao sugerido
    plano_acao: List[str]


@dataclass
class QuestionAttempt:
    """Uma tentativa de resposta do aluno"""

    questao_id: str
    tags: List[str]
    conceito_chave: str
    acertou: bool
    tempo_segundos: int
    resposta_escolhida: Optional[str] = None
    resposta_correta: Optional[str] = None


class DeficiencyAnalyzer:
    """
    Analisador de Deficiencias

    Identifica padroes de erro para direcionar estudo.
    """

    def __init__(self):
        self.tentativas: List[QuestionAttempt] = []
        self.erros_por_tag: Dict[str, int] = defaultdict(int)
        self.acertos_por_tag: Dict[str, int] = defaultdict(int)
        self.confusoes: Dict[Tuple[str, str], int] = defaultdict(int)  # (errada, correta) -> count

    def registrar_tentativa(self, tentativa: QuestionAttempt):
        """Registra uma tentativa de resposta"""
        self.tentativas.append(tentativa)

        for tag in tentativa.tags:
            if tentativa.acertou:
                self.acertos_por_tag[tag] += 1
            else:
                self.erros_por_tag[tag] += 1

        # Registra confusao se tiver as respostas
        if not tentativa.acertou and tentativa.resposta_escolhida and tentativa.resposta_correta:
            key = (tentativa.resposta_escolhida, tentativa.resposta_correta)
            self.confusoes[key] += 1

    def registrar_tentativas(self, tentativas: List[QuestionAttempt]):
        """Registra multiplas tentativas"""
        for t in tentativas:
            self.registrar_tentativa(t)

    def _identificar_gaps(self, pesos_prova: Dict[str, float]) -> List[ErrorPattern]:
        """
        Identifica gaps de conhecimento

        Gap = tema importante que o aluno nao estudou ou estudou pouco
        """
        gaps = []

        for tag, peso in sorted(pesos_prova.items(), key=lambda x: x[1], reverse=True)[:30]:
            total = self.erros_por_tag[tag] + self.acertos_por_tag[tag]

            if total < 3:  # Pouco estudado
                gaps.append(ErrorPattern(
                    tipo="gap",
                    descricao=f"Tema pouco estudado: {tag}",
                    frequencia=total,
                    tags_relacionadas=[tag],
                    questoes_exemplo=[],
                    gravidade=peso,  # Gravidade = peso na prova
                    sugestao_estudo=f"Estudar fundamentos de {tag} (peso na prova: {peso:.2f})",
                ))

        return sorted(gaps, key=lambda x: x.gravidade, reverse=True)[:10]

    def _identificar_confusoes(self) -> List[ErrorPattern]:
        """
        Identifica confusoes frequentes

        Confusao = aluno consistentemente troca A por B
        """
        confusoes = []

        for (errada, correta), count in sorted(self.confusoes.items(), key=lambda x: x[1], reverse=True):
            if count >= 2:  # Minimo 2 vezes para ser padrao
                confusoes.append(ErrorPattern(
                    tipo="confusao",
                    descricao=f"Confunde {correta} com {errada}",
                    frequencia=count,
                    tags_relacionadas=[errada, correta],
                    questoes_exemplo=[],
                    gravidade=min(1.0, count * 0.2),
                    sugestao_estudo=f"Fazer tabela comparativa: {correta} vs {errada}",
                ))

        return confusoes[:10]

    def _identificar_conceitos_errados(self) -> List[ErrorPattern]:
        """
        Identifica conceitos mal compreendidos

        Conceito errado = alta taxa de erro em tema especifico
        """
        conceitos = []

        for tag in self.erros_por_tag.keys():
            erros = self.erros_por_tag[tag]
            acertos = self.acertos_por_tag[tag]
            total = erros + acertos

            if total >= 5:  # Minimo de questoes
                taxa_erro = erros / total

                if taxa_erro > 0.5:  # Mais de 50% de erro
                    # Encontra questoes de exemplo
                    exemplos = [
                        t.questao_id for t in self.tentativas
                        if tag in t.tags and not t.acertou
                    ][:3]

                    conceitos.append(ErrorPattern(
                        tipo="conceito_errado",
                        descricao=f"Dificuldade em {tag} (taxa erro: {taxa_erro:.0%})",
                        frequencia=erros,
                        tags_relacionadas=[tag],
                        questoes_exemplo=exemplos,
                        gravidade=taxa_erro,
                        sugestao_estudo=f"Revisar teoria de {tag} e refazer questoes erradas",
                    ))

        return sorted(conceitos, key=lambda x: x.gravidade, reverse=True)[:10]

    def _identificar_fraquezas_raciocinio(self) -> List[ErrorPattern]:
        """
        Identifica fraquezas de raciocinio

        Analisa se o aluno erra mais questoes que requerem:
        - Calculo
        - Interpretacao de exame
        - Raciocinio clinico
        - Memoria pura
        """
        fraquezas = []

        # Agrupa por conceito-chave
        erros_conceito: Dict[str, int] = defaultdict(int)
        acertos_conceito: Dict[str, int] = defaultdict(int)

        for t in self.tentativas:
            if t.acertou:
                acertos_conceito[t.conceito_chave] += 1
            else:
                erros_conceito[t.conceito_chave] += 1

        # Identifica conceitos problematicos
        for conceito in erros_conceito.keys():
            erros = erros_conceito[conceito]
            acertos = acertos_conceito[conceito]
            total = erros + acertos

            if total >= 3 and erros / total > 0.6:
                fraquezas.append(ErrorPattern(
                    tipo="raciocinio",
                    descricao=f"Dificuldade em questoes de {conceito}",
                    frequencia=erros,
                    tags_relacionadas=[conceito],
                    questoes_exemplo=[],
                    gravidade=erros / total,
                    sugestao_estudo=f"Praticar mais questoes de {conceito} com foco no raciocinio",
                ))

        # Analisa tempo de resposta (muito rapido pode indicar chute)
        tempos_erros = [t.tempo_segundos for t in self.tentativas if not t.acertou and t.tempo_segundos > 0]
        tempos_acertos = [t.tempo_segundos for t in self.tentativas if t.acertou and t.tempo_segundos > 0]

        if tempos_erros and tempos_acertos:
            media_erros = sum(tempos_erros) / len(tempos_erros)
            media_acertos = sum(tempos_acertos) / len(tempos_acertos)

            if media_erros < media_acertos * 0.5:
                # Erra rapido demais = pode estar chutando
                fraquezas.append(ErrorPattern(
                    tipo="raciocinio",
                    descricao="Respostas erradas muito rapidas (possivel chute)",
                    frequencia=len([t for t in tempos_erros if t < media_acertos * 0.5]),
                    tags_relacionadas=[],
                    questoes_exemplo=[],
                    gravidade=0.6,
                    sugestao_estudo="Ler questoes com mais calma antes de responder",
                ))

        return fraquezas[:5]

    def _gerar_plano_acao(
        self,
        gaps: List[ErrorPattern],
        confusoes: List[ErrorPattern],
        conceitos: List[ErrorPattern],
        raciocinio: List[ErrorPattern]
    ) -> List[str]:
        """Gera plano de acao priorizado"""
        plano = []

        # Prioridade 1: Gaps em temas importantes
        if gaps:
            plano.append("PRIORIDADE 1 - PREENCHER GAPS:")
            for g in gaps[:3]:
                plano.append(f"  - {g.sugestao_estudo}")

        # Prioridade 2: Conceitos mal compreendidos
        if conceitos:
            plano.append("\nPRIORIDADE 2 - REVISAR CONCEITOS:")
            for c in conceitos[:3]:
                plano.append(f"  - {c.sugestao_estudo}")

        # Prioridade 3: Confusoes
        if confusoes:
            plano.append("\nPRIORIDADE 3 - RESOLVER CONFUSOES:")
            for cf in confusoes[:3]:
                plano.append(f"  - {cf.sugestao_estudo}")

        # Prioridade 4: Raciocinio
        if raciocinio:
            plano.append("\nPRIORIDADE 4 - TREINAR RACIOCINIO:")
            for r in raciocinio[:2]:
                plano.append(f"  - {r.sugestao_estudo}")

        return plano

    def analisar(
        self,
        aluno_id: str,
        pesos_prova: Dict[str, float]
    ) -> DeficiencyReport:
        """
        Executa analise completa de deficiencias

        Returns:
            DeficiencyReport com todas as deficiencias identificadas
        """
        # Identifica cada tipo de deficiencia
        gaps = self._identificar_gaps(pesos_prova)
        confusoes = self._identificar_confusoes()
        conceitos = self._identificar_conceitos_errados()
        raciocinio = self._identificar_fraquezas_raciocinio()

        # Calcula taxa de erro geral
        total = len(self.tentativas)
        erros_total = len([t for t in self.tentativas if not t.acertou])
        taxa_erro = erros_total / total if total > 0 else 0

        # Calcula prioridades por tag
        prioridades = []
        todas_tags = set()
        for p in gaps + confusoes + conceitos:
            todas_tags.update(p.tags_relacionadas)

        for tag in todas_tags:
            # Urgencia = gravidade media das deficiencias relacionadas
            patterns = [p for p in gaps + confusoes + conceitos if tag in p.tags_relacionadas]
            if patterns:
                urgencia = sum(p.gravidade for p in patterns) / len(patterns)
                peso = pesos_prova.get(tag, 0.3)
                prioridades.append((tag, urgencia * peso))

        prioridades.sort(key=lambda x: x[1], reverse=True)

        # Gera plano de acao
        plano = self._gerar_plano_acao(gaps, confusoes, conceitos, raciocinio)

        return DeficiencyReport(
            aluno_id=aluno_id,
            data_analise=datetime.now(),
            total_questoes_analisadas=total,
            taxa_erro_geral=taxa_erro,
            gaps_conhecimento=gaps,
            confusoes_frequentes=confusoes,
            conceitos_mal_compreendidos=conceitos,
            fraquezas_raciocinio=raciocinio,
            prioridades=prioridades[:20],
            plano_acao=plano,
        )

    def gerar_relatorio_texto(self, report: DeficiencyReport) -> str:
        """Gera relatorio de deficiencias em texto"""
        linhas = [
            "=" * 60,
            "  ANALISE DE DEFICIENCIAS",
            "=" * 60,
            "",
            f"Aluno: {report.aluno_id}",
            f"Data: {report.data_analise.strftime('%d/%m/%Y %H:%M')}",
            f"Questoes analisadas: {report.total_questoes_analisadas}",
            f"Taxa de erro geral: {report.taxa_erro_geral:.1%}",
            "",
            "-" * 60,
        ]

        if report.gaps_conhecimento:
            linhas.extend([
                "\n## GAPS DE CONHECIMENTO",
                "",
            ])
            for g in report.gaps_conhecimento[:5]:
                linhas.append(f"- {g.descricao} (gravidade: {g.gravidade:.1f})")

        if report.confusoes_frequentes:
            linhas.extend([
                "\n## CONFUSOES FREQUENTES",
                "",
            ])
            for c in report.confusoes_frequentes[:5]:
                linhas.append(f"- {c.descricao} ({c.frequencia}x)")

        if report.conceitos_mal_compreendidos:
            linhas.extend([
                "\n## CONCEITOS COM DIFICULDADE",
                "",
            ])
            for c in report.conceitos_mal_compreendidos[:5]:
                linhas.append(f"- {c.descricao}")

        if report.prioridades:
            linhas.extend([
                "\n## TOP 10 PRIORIDADES",
                "",
            ])
            for tag, urgencia in report.prioridades[:10]:
                linhas.append(f"  {urgencia:.2f} | {tag}")

        if report.plano_acao:
            linhas.extend([
                "\n## PLANO DE ACAO",
                "",
            ])
            linhas.extend(report.plano_acao)

        linhas.append("\n" + "=" * 60)

        return "\n".join(linhas)
