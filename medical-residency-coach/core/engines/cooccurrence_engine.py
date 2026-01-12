"""
Engine de Co-ocorrencia - Descobrindo Conexoes Ocultas
======================================================

A Matriz de Co-ocorrencia conta quantas vezes dois termos
aparecem juntos na mesma questao.

Insight: "Sempre que cai #Pancreatite, cai #Ranson ou #Atlanta?"

Isso permite:
1. Criar conexoes no grafo de conhecimento
2. Identificar "pacotes" de estudo
3. Prever temas que provavelmente virao juntos
"""

from typing import List, Dict, Tuple, Optional, Set
from collections import Counter, defaultdict
from itertools import combinations
from dataclasses import dataclass, field
import json

from ..models.question import Question
from ..models.graph_node import GraphEdge


@dataclass
class CooccurrenceMatrix:
    """Matriz de co-ocorrencia para uma instituicao"""

    instituicao: str

    # (tag1, tag2) -> contagem (sempre tag1 < tag2 alfabeticamente)
    matrix: Dict[Tuple[str, str], int] = field(default_factory=dict)

    # tag -> total de ocorrencias (para normalizacao)
    frequencias: Dict[str, int] = field(default_factory=dict)

    # Total de documentos analisados
    total_documentos: int = 0

    def get_cooccurrence(self, tag1: str, tag2: str) -> int:
        """Retorna co-ocorrencia entre duas tags"""
        key = tuple(sorted([tag1, tag2]))
        return self.matrix.get(key, 0)

    def get_cooccurrence_normalized(self, tag1: str, tag2: str) -> float:
        """
        Retorna co-ocorrencia normalizada (0-1)

        Normalizacao: cooc(a,b) / min(freq(a), freq(b))
        """
        cooc = self.get_cooccurrence(tag1, tag2)
        if cooc == 0:
            return 0.0

        freq1 = self.frequencias.get(tag1, 1)
        freq2 = self.frequencias.get(tag2, 1)

        return cooc / min(freq1, freq2)

    def get_pmi(self, tag1: str, tag2: str) -> float:
        """
        Calcula PMI (Pointwise Mutual Information)

        PMI(a,b) = log2(P(a,b) / (P(a) * P(b)))

        Valores altos indicam que os termos aparecem juntos
        mais do que o esperado pelo acaso.
        """
        import math

        cooc = self.get_cooccurrence(tag1, tag2)
        if cooc == 0:
            return 0.0

        freq1 = self.frequencias.get(tag1, 0)
        freq2 = self.frequencias.get(tag2, 0)

        if freq1 == 0 or freq2 == 0 or self.total_documentos == 0:
            return 0.0

        p_ab = cooc / self.total_documentos
        p_a = freq1 / self.total_documentos
        p_b = freq2 / self.total_documentos

        if p_a * p_b == 0:
            return 0.0

        return math.log2(p_ab / (p_a * p_b))


class CooccurrenceEngine:
    """
    Motor de analise de co-ocorrencia

    Fluxo:
    1. Recebe questoes com suas tags
    2. Conta pares de tags que aparecem juntas
    3. Gera matriz de co-ocorrencia
    4. Identifica conexoes fortes para o grafo
    """

    def __init__(self):
        self.corpus: Dict[str, List[Set[str]]] = {}  # instituicao -> lista de sets de tags
        self.matrices: Dict[str, CooccurrenceMatrix] = {}

    def adicionar_questao(self, questao: Question):
        """Adiciona questao ao corpus"""
        inst = questao.instituicao

        if inst not in self.corpus:
            self.corpus[inst] = []

        if questao.tags:
            # Converte para set para evitar duplicatas dentro da questao
            self.corpus[inst].append(set(questao.tags))

    def adicionar_questoes(self, questoes: List[Question]):
        """Adiciona multiplas questoes"""
        for q in questoes:
            self.adicionar_questao(q)

    def processar_instituicao(self, instituicao: str) -> CooccurrenceMatrix:
        """
        Processa todas as questoes de uma instituicao
        e gera a matriz de co-ocorrencia
        """
        if instituicao not in self.corpus:
            return CooccurrenceMatrix(instituicao=instituicao)

        docs = self.corpus[instituicao]

        matrix = CooccurrenceMatrix(
            instituicao=instituicao,
            total_documentos=len(docs)
        )

        # Conta frequencias individuais
        freq_counter = Counter()
        for doc in docs:
            freq_counter.update(doc)
        matrix.frequencias = dict(freq_counter)

        # Conta co-ocorrencias (pares)
        cooc_counter: Dict[Tuple[str, str], int] = defaultdict(int)

        for doc in docs:
            # Gera todos os pares possiveis dentro do documento
            tags_list = sorted(list(doc))
            for tag1, tag2 in combinations(tags_list, 2):
                # Sempre ordena alfabeticamente para consistencia
                key = (tag1, tag2) if tag1 < tag2 else (tag2, tag1)
                cooc_counter[key] += 1

        matrix.matrix = dict(cooc_counter)
        self.matrices[instituicao] = matrix

        return matrix

    def processar_todas_instituicoes(self) -> Dict[str, CooccurrenceMatrix]:
        """Processa todas as instituicoes"""
        for inst in self.corpus.keys():
            self.processar_instituicao(inst)
        return self.matrices

    def get_top_cooccurrences(
        self,
        instituicao: str,
        top_n: int = 20
    ) -> List[Tuple[str, str, int, float]]:
        """
        Retorna as co-ocorrencias mais frequentes

        Returns: [(tag1, tag2, contagem, score_normalizado), ...]
        """
        if instituicao not in self.matrices:
            self.processar_instituicao(instituicao)

        matrix = self.matrices.get(instituicao)
        if not matrix:
            return []

        # Ordena por contagem
        sorted_cooc = sorted(
            matrix.matrix.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]

        result = []
        for (tag1, tag2), count in sorted_cooc:
            norm = matrix.get_cooccurrence_normalized(tag1, tag2)
            result.append((tag1, tag2, count, norm))

        return result

    def get_relacionados(
        self,
        instituicao: str,
        tag: str,
        top_n: int = 10,
        min_cooc: int = 2
    ) -> List[Tuple[str, int, float]]:
        """
        Encontra tags mais relacionadas a uma tag especifica

        Returns: [(tag_relacionada, contagem, score), ...]
        """
        if instituicao not in self.matrices:
            self.processar_instituicao(instituicao)

        matrix = self.matrices.get(instituicao)
        if not matrix:
            return []

        relacionados = []

        for (t1, t2), count in matrix.matrix.items():
            if count < min_cooc:
                continue

            if t1 == tag:
                relacionados.append((t2, count))
            elif t2 == tag:
                relacionados.append((t1, count))

        # Ordena por contagem
        relacionados.sort(key=lambda x: x[1], reverse=True)

        # Adiciona score normalizado
        result = []
        for tag_rel, count in relacionados[:top_n]:
            norm = matrix.get_cooccurrence_normalized(tag, tag_rel)
            result.append((tag_rel, count, norm))

        return result

    def gerar_arestas_grafo(
        self,
        instituicao: str,
        min_cooc: int = 3,
        min_score: float = 0.2
    ) -> List[GraphEdge]:
        """
        Gera arestas para o grafo de conhecimento
        baseado nas co-ocorrencias significativas
        """
        if instituicao not in self.matrices:
            self.processar_instituicao(instituicao)

        matrix = self.matrices.get(instituicao)
        if not matrix:
            return []

        arestas = []

        for (tag1, tag2), count in matrix.matrix.items():
            if count < min_cooc:
                continue

            score = matrix.get_cooccurrence_normalized(tag1, tag2)
            if score < min_score:
                continue

            edge = GraphEdge(
                source=tag1,
                target=tag2,
                peso=score,
                coocorrencias=count,
                tipo="coocorrencia"
            )
            arestas.append(edge)

        return arestas

    def identificar_clusters_tematicos(
        self,
        instituicao: str,
        threshold: float = 0.5
    ) -> List[Set[str]]:
        """
        Identifica grupos de tags que sempre aparecem juntas

        Usa algoritmo de componentes conexos no grafo de co-ocorrencia
        """
        if instituicao not in self.matrices:
            self.processar_instituicao(instituicao)

        matrix = self.matrices.get(instituicao)
        if not matrix:
            return []

        # Constroi grafo de adjacencia
        adjacencias: Dict[str, Set[str]] = defaultdict(set)

        for (tag1, tag2), count in matrix.matrix.items():
            score = matrix.get_cooccurrence_normalized(tag1, tag2)
            if score >= threshold:
                adjacencias[tag1].add(tag2)
                adjacencias[tag2].add(tag1)

        # Encontra componentes conexos (BFS)
        visitados: Set[str] = set()
        clusters: List[Set[str]] = []

        for tag in adjacencias.keys():
            if tag in visitados:
                continue

            # BFS a partir desta tag
            cluster: Set[str] = set()
            fila = [tag]

            while fila:
                atual = fila.pop(0)
                if atual in visitados:
                    continue

                visitados.add(atual)
                cluster.add(atual)

                for vizinho in adjacencias[atual]:
                    if vizinho not in visitados:
                        fila.append(vizinho)

            if len(cluster) >= 2:  # Minimo 2 tags para ser cluster
                clusters.append(cluster)

        # Ordena por tamanho
        return sorted(clusters, key=len, reverse=True)

    def gerar_heatmap_data(
        self,
        instituicao: str,
        tags: Optional[List[str]] = None,
        top_n: int = 20
    ) -> Dict:
        """
        Gera dados para visualizacao de heatmap

        Se tags nao especificadas, usa as top_n mais frequentes
        """
        if instituicao not in self.matrices:
            self.processar_instituicao(instituicao)

        matrix = self.matrices.get(instituicao)
        if not matrix:
            return {}

        # Seleciona tags
        if tags is None:
            # Pega as mais frequentes
            sorted_freq = sorted(
                matrix.frequencias.items(),
                key=lambda x: x[1],
                reverse=True
            )
            tags = [t for t, _ in sorted_freq[:top_n]]

        # Gera matriz para heatmap
        heatmap_data = []
        for i, tag1 in enumerate(tags):
            row = []
            for j, tag2 in enumerate(tags):
                if i == j:
                    row.append(1.0)  # Diagonal = 1
                else:
                    score = matrix.get_cooccurrence_normalized(tag1, tag2)
                    row.append(score)
            heatmap_data.append(row)

        return {
            "labels": tags,
            "data": heatmap_data,
            "instituicao": instituicao,
        }

    def prever_temas_relacionados(
        self,
        instituicao: str,
        tema_principal: str
    ) -> Dict:
        """
        Dado um tema, prevee quais outros temas provavelmente
        aparecerao junto na prova

        Util para: "Se cair Pancreatite, estude tambem..."
        """
        relacionados = self.get_relacionados(instituicao, tema_principal, top_n=10)

        if not relacionados:
            return {
                "tema": tema_principal,
                "previsao": "dados insuficientes",
                "relacionados": []
            }

        # Classifica por probabilidade
        previsoes = []
        for tag, count, score in relacionados:
            if score > 0.7:
                prob = "muito provavel"
            elif score > 0.4:
                prob = "provavel"
            else:
                prob = "possivel"

            previsoes.append({
                "tema": tag,
                "vezes_junto": count,
                "score": score,
                "probabilidade": prob,
            })

        return {
            "tema": tema_principal,
            "instituicao": instituicao,
            "relacionados": previsoes,
            "dica": f"Quando estudar {tema_principal}, revise tambem: " +
                   ", ".join([p["tema"] for p in previsoes[:3]])
        }

    def to_json(self, instituicao: str) -> str:
        """Exporta matriz para JSON"""
        if instituicao not in self.matrices:
            return "{}"

        matrix = self.matrices[instituicao]

        # Converte tuplas para strings
        matrix_dict = {
            f"{t1}|{t2}": count
            for (t1, t2), count in matrix.matrix.items()
        }

        return json.dumps({
            "instituicao": instituicao,
            "total_documentos": matrix.total_documentos,
            "frequencias": matrix.frequencias,
            "coocorrencias": matrix_dict,
        }, ensure_ascii=False, indent=2)

    def gerar_relatorio(self, instituicao: str) -> str:
        """Gera relatorio textual de co-ocorrencias"""
        top_cooc = self.get_top_cooccurrences(instituicao, top_n=20)

        if not top_cooc:
            return f"Nenhum dado de co-ocorrencia para {instituicao}"

        linhas = [
            f"# Analise de Co-ocorrencia: {instituicao}",
            "\n## Top 20 Pares Mais Frequentes\n",
            "| Par de Temas | Vezes Juntos | Score |",
            "|--------------|--------------|-------|",
        ]

        for tag1, tag2, count, score in top_cooc:
            barra = "" * int(score * 10)
            linhas.append(f"| {tag1} + {tag2} | {count} | {score:.2f} {barra} |")

        # Adiciona clusters
        clusters = self.identificar_clusters_tematicos(instituicao)
        if clusters:
            linhas.append("\n## Clusters Tematicos Identificados\n")
            for i, cluster in enumerate(clusters[:5], 1):
                tags_str = ", ".join(sorted(cluster)[:5])
                if len(cluster) > 5:
                    tags_str += f" (+{len(cluster)-5} mais)"
                linhas.append(f"{i}. {tags_str}")

        return "\n".join(linhas)
