"""
Engine TF-IDF - Descobrindo o DNA da Banca
==========================================

TF-IDF (Term Frequency - Inverse Document Frequency) calcula a
importancia de cada tag/termo em relacao ao corpus total de provas.

Objetivo: Descobrir o que diferencia uma banca de outra.
- USP: HIV peso 0.8, Emergencia peso 0.7
- UNICAMP: Gestao em Saude peso 0.9, APS peso 0.85

Referencia Matematica:
- TF(t,d) = frequencia do termo t no documento d / total de termos em d
- IDF(t) = log(N / df(t)) onde N = total de documentos, df = docs contendo t
- TF-IDF(t,d) = TF * IDF
"""

from typing import List, Dict, Tuple, Optional
from collections import Counter
import math
from dataclasses import dataclass, field
import json

from ..models.question import Question
from ..models.institution import BancaDNA


@dataclass
class TFIDFResult:
    """Resultado do calculo TF-IDF para uma instituicao"""

    instituicao: str
    scores: Dict[str, float] = field(default_factory=dict)  # tag -> score
    document_frequencies: Dict[str, int] = field(default_factory=dict)
    total_documents: int = 0
    top_terms: List[Tuple[str, float]] = field(default_factory=list)


class TFIDFEngine:
    """
    Motor de TF-IDF para analise de bancas

    Fluxo:
    1. Coleta todas questoes de uma instituicao
    2. Trata cada questao como um "documento" (suas tags)
    3. Calcula TF-IDF para descobrir tags caracteristicas
    4. Gera BancaDNA com os pesos
    """

    def __init__(self):
        self.corpus: Dict[str, List[List[str]]] = {}  # instituicao -> lista de docs (tags)
        self.idf_cache: Dict[str, Dict[str, float]] = {}  # instituicao -> {tag: idf}
        self.results: Dict[str, TFIDFResult] = {}

    def adicionar_questao(self, questao: Question):
        """Adiciona questao ao corpus da instituicao"""
        inst = questao.instituicao

        if inst not in self.corpus:
            self.corpus[inst] = []

        # Cada questao e um "documento" = lista de tags
        if questao.tags:
            self.corpus[inst].append(questao.tags)

    def adicionar_questoes(self, questoes: List[Question]):
        """Adiciona multiplas questoes ao corpus"""
        for q in questoes:
            self.adicionar_questao(q)

    def _calcular_tf(self, documento: List[str]) -> Dict[str, float]:
        """
        Calcula Term Frequency para um documento

        TF(t,d) = count(t) / len(d)
        """
        if not documento:
            return {}

        counter = Counter(documento)
        total = len(documento)

        return {
            term: count / total
            for term, count in counter.items()
        }

    def _calcular_idf(self, instituicao: str) -> Dict[str, float]:
        """
        Calcula Inverse Document Frequency para toda a instituicao

        IDF(t) = log(N / (1 + df(t)))

        Onde:
        - N = total de documentos (questoes)
        - df(t) = numero de documentos contendo o termo t
        """
        if instituicao not in self.corpus:
            return {}

        docs = self.corpus[instituicao]
        N = len(docs)

        if N == 0:
            return {}

        # Conta em quantos docs cada termo aparece
        df = Counter()
        for doc in docs:
            # Usa set para contar cada termo apenas uma vez por doc
            unique_terms = set(doc)
            df.update(unique_terms)

        # Calcula IDF
        idf = {}
        for term, doc_freq in df.items():
            # Adiciona 1 para suavizacao (evita divisao por zero)
            idf[term] = math.log(N / (1 + doc_freq))

        self.idf_cache[instituicao] = idf
        return idf

    def _calcular_tfidf_documento(
        self,
        documento: List[str],
        idf: Dict[str, float]
    ) -> Dict[str, float]:
        """Calcula TF-IDF para um documento"""
        tf = self._calcular_tf(documento)

        return {
            term: tf_val * idf.get(term, 0)
            for term, tf_val in tf.items()
        }

    def processar_instituicao(self, instituicao: str) -> TFIDFResult:
        """
        Processa todas as questoes de uma instituicao
        e retorna os scores TF-IDF agregados
        """
        if instituicao not in self.corpus:
            return TFIDFResult(instituicao=instituicao)

        docs = self.corpus[instituicao]

        # Calcula IDF para a instituicao
        idf = self._calcular_idf(instituicao)

        # Calcula TF-IDF para cada documento e agrega
        scores_agregados: Dict[str, List[float]] = {}

        for doc in docs:
            tfidf_doc = self._calcular_tfidf_documento(doc, idf)

            for term, score in tfidf_doc.items():
                if term not in scores_agregados:
                    scores_agregados[term] = []
                scores_agregados[term].append(score)

        # Calcula media dos scores
        scores_medios = {
            term: sum(scores) / len(scores)
            for term, scores in scores_agregados.items()
        }

        # Normaliza para 0-1
        if scores_medios:
            max_score = max(scores_medios.values())
            if max_score > 0:
                scores_normalizados = {
                    term: score / max_score
                    for term, score in scores_medios.items()
                }
            else:
                scores_normalizados = scores_medios
        else:
            scores_normalizados = {}

        # Document frequencies
        df = Counter()
        for doc in docs:
            df.update(set(doc))

        # Top terms
        top = sorted(
            scores_normalizados.items(),
            key=lambda x: x[1],
            reverse=True
        )

        result = TFIDFResult(
            instituicao=instituicao,
            scores=scores_normalizados,
            document_frequencies=dict(df),
            total_documents=len(docs),
            top_terms=top[:50]
        )

        self.results[instituicao] = result
        return result

    def processar_todas_instituicoes(self) -> Dict[str, TFIDFResult]:
        """Processa todas as instituicoes no corpus"""
        for inst in self.corpus.keys():
            self.processar_instituicao(inst)
        return self.results

    def gerar_banca_dna(self, instituicao: str) -> BancaDNA:
        """
        Gera o DNA da Banca a partir dos resultados TF-IDF
        """
        if instituicao not in self.results:
            self.processar_instituicao(instituicao)

        result = self.results.get(instituicao)
        if not result:
            return BancaDNA(instituicao=instituicao)

        # Extrai anos das questoes (assumindo que temos acesso)
        anos = list(set(
            q.ano for docs in self.corpus.get(instituicao, [])
            for q in []  # Seria preenchido com questoes reais
        ))

        dna = BancaDNA(
            instituicao=instituicao,
            pesos_tags=result.scores,
            assinatura_banca=[term for term, _ in result.top_terms[:20]],
            total_questoes_analisadas=result.total_documents,
            anos_analisados=sorted(anos) if anos else [],
        )

        return dna

    def comparar_instituicoes(
        self,
        inst1: str,
        inst2: str
    ) -> Dict[str, Dict]:
        """
        Compara DNA de duas instituicoes

        Util para alunos que querem prestar multiplas provas
        """
        result1 = self.results.get(inst1) or self.processar_instituicao(inst1)
        result2 = self.results.get(inst2) or self.processar_instituicao(inst2)

        # Termos exclusivos de cada uma
        termos1 = set(result1.scores.keys())
        termos2 = set(result2.scores.keys())

        exclusivos1 = termos1 - termos2
        exclusivos2 = termos2 - termos1
        comuns = termos1 & termos2

        # Diferenca de peso para termos comuns
        diferencas = {}
        for termo in comuns:
            diff = result1.scores[termo] - result2.scores[termo]
            if abs(diff) > 0.2:  # Diferenca significativa
                diferencas[termo] = {
                    inst1: result1.scores[termo],
                    inst2: result2.scores[termo],
                    "diferenca": diff,
                }

        return {
            "exclusivos": {
                inst1: list(exclusivos1)[:10],
                inst2: list(exclusivos2)[:10],
            },
            "diferencas_significativas": diferencas,
            "total_termos": {
                inst1: len(termos1),
                inst2: len(termos2),
                "comuns": len(comuns),
            }
        }

    def get_peso_tag(self, instituicao: str, tag: str) -> float:
        """Retorna peso de uma tag para uma instituicao"""
        if instituicao not in self.results:
            return 0.0
        return self.results[instituicao].scores.get(tag, 0.0)

    def recomendar_estudo(
        self,
        instituicao: str,
        tags_dominadas: List[str],
        top_n: int = 10
    ) -> List[Tuple[str, float, str]]:
        """
        Recomenda temas para estudar baseado no DNA da banca

        Retorna: [(tag, peso, motivo), ...]
        """
        if instituicao not in self.results:
            self.processar_instituicao(instituicao)

        result = self.results.get(instituicao)
        if not result:
            return []

        recomendacoes = []

        for tag, peso in result.top_terms:
            if tag in tags_dominadas:
                continue

            # Determina motivo
            if peso > 0.7:
                motivo = "tema muito frequente"
            elif peso > 0.5:
                motivo = "tema relevante"
            else:
                motivo = "tema complementar"

            recomendacoes.append((tag, peso, motivo))

            if len(recomendacoes) >= top_n:
                break

        return recomendacoes

    def to_json(self, instituicao: str) -> str:
        """Exporta resultados para JSON"""
        if instituicao not in self.results:
            return "{}"

        result = self.results[instituicao]
        return json.dumps({
            "instituicao": result.instituicao,
            "total_documentos": result.total_documents,
            "top_50_termos": result.top_terms[:50],
            "todos_scores": result.scores,
        }, ensure_ascii=False, indent=2)

    def gerar_relatorio(self, instituicao: str) -> str:
        """Gera relatorio textual do DNA da banca"""
        if instituicao not in self.results:
            self.processar_instituicao(instituicao)

        result = self.results.get(instituicao)
        if not result:
            return f"Nenhum dado disponivel para {instituicao}"

        linhas = [
            f"# DNA da Banca: {instituicao}",
            f"\nTotal de questoes analisadas: {result.total_documents}",
            f"Total de temas unicos: {len(result.scores)}",
            "\n## Top 20 Temas Mais Caracteristicos\n",
            "| Rank | Tema | Peso TF-IDF |",
            "|------|------|-------------|",
        ]

        for i, (termo, peso) in enumerate(result.top_terms[:20], 1):
            barra = "" * int(peso * 10)
            linhas.append(f"| {i} | {termo} | {peso:.3f} {barra} |")

        linhas.extend([
            "\n## Interpretacao",
            "\nTemas com peso > 0.7 sao **altamente caracteristicos** desta banca.",
            "Temas com peso 0.4-0.7 sao **relevantes** e aparecem com frequencia.",
            "Temas com peso < 0.4 sao **complementares** ou menos frequentes.",
        ])

        return "\n".join(linhas)
