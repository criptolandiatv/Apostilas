"""
Modelo de Grafo de Conhecimento
===============================
Representa a estrutura de conhecimento como um grafo
onde nos sao temas e arestas sao conexoes.

Compativel com Obsidian Graph View.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
from enum import Enum
import json


class NodeColor(Enum):
    """Cores baseadas no dominio do aluno"""
    VERMELHO = "vermelho"  # Taxa erro > 60%
    LARANJA = "laranja"    # Taxa erro 40-60%
    AMARELO = "amarelo"    # Taxa erro 20-40%
    VERDE = "verde"        # Taxa erro < 20%
    CINZA = "cinza"        # Nao praticado


@dataclass
class GraphNode:
    """
    No do grafo de conhecimento

    Representa um tema/conceito.
    Visualizado como uma "bolinha" no Obsidian.
    """

    id: str  # Tag normalizada
    nome: str  # Nome de exibicao
    categoria: str  # Ex: Cardio, Gastro, Emergencia

    # Tamanho do no (baseado em frequencia na prova)
    peso_instituicao: float = 0.5  # TF-IDF score, 0-1
    frequencia_absoluta: int = 0  # Quantas vezes apareceu em provas

    # Cor do no (baseado em performance do aluno)
    taxa_erro_aluno: float = 0.5  # 0-1
    questoes_respondidas: int = 0

    # Conexoes
    conexoes: List[str] = field(default_factory=list)  # IDs dos nos conectados

    # Metadados para visualizacao
    x_position: Optional[float] = None
    y_position: Optional[float] = None

    # Conceitos relacionados (para LLM)
    conceitos_filho: List[str] = field(default_factory=list)
    conceitos_pai: List[str] = field(default_factory=list)

    @property
    def cor(self) -> NodeColor:
        """Determina cor baseado na taxa de erro"""
        if self.questoes_respondidas < 3:
            return NodeColor.CINZA

        if self.taxa_erro_aluno > 0.6:
            return NodeColor.VERMELHO
        elif self.taxa_erro_aluno > 0.4:
            return NodeColor.LARANJA
        elif self.taxa_erro_aluno > 0.2:
            return NodeColor.AMARELO
        else:
            return NodeColor.VERDE

    @property
    def tamanho(self) -> int:
        """
        Tamanho do no para visualizacao
        Baseado no peso na prova (1-5 escala)
        """
        if self.peso_instituicao > 0.8:
            return 5
        elif self.peso_instituicao > 0.6:
            return 4
        elif self.peso_instituicao > 0.4:
            return 3
        elif self.peso_instituicao > 0.2:
            return 2
        else:
            return 1

    @property
    def prioridade_estudo(self) -> float:
        """
        Prioridade de estudo deste tema

        Formula:
        prioridade = (taxa_erro * 0.5) + (peso_prova * 0.4) + (raridade * 0.1)

        onde raridade = bonus se o aluno nunca viu
        """
        raridade_bonus = 0.1 if self.questoes_respondidas < 3 else 0.0

        return (
            (self.taxa_erro_aluno * 0.5) +
            (self.peso_instituicao * 0.4) +
            raridade_bonus
        )

    def to_obsidian_node(self) -> str:
        """Gera conteudo de nota Obsidian para este no"""
        conexoes_md = "\n".join([f"- [[{c}]]" for c in self.conexoes])
        filhos_md = "\n".join([f"- [[{c}]]" for c in self.conceitos_filho])

        cor_emoji = {
            NodeColor.VERMELHO: "RED",
            NodeColor.LARANJA: "ORANGE",
            NodeColor.AMARELO: "YELLOW",
            NodeColor.VERDE: "GREEN",
            NodeColor.CINZA: "GRAY",
        }[self.cor]

        return f"""---
tags: [{self.categoria}]
peso_prova: {self.peso_instituicao:.2f}
frequencia: {self.frequencia_absoluta}
taxa_erro: {self.taxa_erro_aluno:.0%}
status: {cor_emoji}
tamanho: {self.tamanho}
---

# {self.nome}

## Status de Dominio
- Questoes praticadas: {self.questoes_respondidas}
- Taxa de erro: {self.taxa_erro_aluno:.0%}
- Prioridade: {self.prioridade_estudo:.2f}

## Conexoes Frequentes
{conexoes_md or '- Nenhuma conexao mapeada'}

## Subtemas
{filhos_md or '- Nenhum subtema'}

## Contexto na Prova
Peso TF-IDF: {self.peso_instituicao:.2f}
Apareceu {self.frequencia_absoluta} vezes em provas anteriores.
"""


@dataclass
class GraphEdge:
    """
    Aresta do grafo (conexao entre dois temas)

    Baseado em co-ocorrencia: quantas vezes dois temas
    aparecem juntos na mesma prova/questao.
    """

    source: str  # ID do no origem
    target: str  # ID do no destino

    # Forca da conexao
    peso: float = 0.5  # 0-1, normalizado
    coocorrencias: int = 0  # Contagem absoluta

    # Tipo de conexao
    tipo: str = "coocorrencia"  # coocorrencia, hierarquia, causalidade

    @property
    def key(self) -> Tuple[str, str]:
        """Chave unica para a aresta (ordenada)"""
        return tuple(sorted([self.source, self.target]))

    @property
    def espessura(self) -> int:
        """Espessura da linha para visualizacao (1-5)"""
        if self.peso > 0.8:
            return 5
        elif self.peso > 0.6:
            return 4
        elif self.peso > 0.4:
            return 3
        elif self.peso > 0.2:
            return 2
        else:
            return 1


@dataclass
class KnowledgeGraph:
    """
    Grafo de Conhecimento Completo

    Estrutura principal para:
    1. Visualizacao no Obsidian
    2. Navegacao de estudo
    3. Identificacao de gaps
    """

    instituicao: str
    nos: Dict[str, GraphNode] = field(default_factory=dict)
    arestas: Dict[Tuple[str, str], GraphEdge] = field(default_factory=dict)

    # Cache de metricas
    _componentes: Optional[List[Set[str]]] = field(default=None, repr=False)

    @property
    def total_nos(self) -> int:
        return len(self.nos)

    @property
    def total_arestas(self) -> int:
        return len(self.arestas)

    def adicionar_no(self, node: GraphNode):
        """Adiciona ou atualiza um no"""
        self.nos[node.id] = node
        self._componentes = None  # Invalida cache

    def adicionar_aresta(self, edge: GraphEdge):
        """Adiciona ou atualiza uma aresta"""
        self.arestas[edge.key] = edge
        self._componentes = None

        # Atualiza conexoes nos nos
        if edge.source in self.nos:
            if edge.target not in self.nos[edge.source].conexoes:
                self.nos[edge.source].conexoes.append(edge.target)
        if edge.target in self.nos:
            if edge.source not in self.nos[edge.target].conexoes:
                self.nos[edge.target].conexoes.append(edge.source)

    def get_vizinhos(self, node_id: str) -> List[GraphNode]:
        """Retorna nos vizinhos de um no"""
        if node_id not in self.nos:
            return []

        vizinhos = []
        for conexao_id in self.nos[node_id].conexoes:
            if conexao_id in self.nos:
                vizinhos.append(self.nos[conexao_id])

        return vizinhos

    def get_nos_vermelhos(self) -> List[GraphNode]:
        """Retorna nos com alta taxa de erro (prioridade)"""
        return [
            node for node in self.nos.values()
            if node.cor == NodeColor.VERMELHO
        ]

    def get_nos_grandes(self, threshold: float = 0.6) -> List[GraphNode]:
        """Retorna nos com alto peso na prova"""
        return [
            node for node in self.nos.values()
            if node.peso_instituicao >= threshold
        ]

    def get_nos_nao_vistos(self) -> List[GraphNode]:
        """Retorna nos que o aluno ainda nao praticou"""
        return [
            node for node in self.nos.values()
            if node.questoes_respondidas == 0
        ]

    def calcular_gaps(self) -> List[Dict]:
        """
        Identifica gaps de conhecimento

        Um gap e um no que:
        1. Tem alto peso na prova
        2. Tem alta taxa de erro OU nao foi visto
        """
        gaps = []

        for node in self.nos.values():
            score = 0.0

            # Alto peso na prova
            if node.peso_instituicao > 0.5:
                score += 0.4

            # Alta taxa de erro
            if node.taxa_erro_aluno > 0.5 and node.questoes_respondidas >= 3:
                score += 0.4

            # Nunca visto
            if node.questoes_respondidas == 0:
                score += 0.3

            if score > 0.5:
                gaps.append({
                    "tema": node.nome,
                    "id": node.id,
                    "score_gap": score,
                    "motivo": self._motivo_gap(node),
                    "conexoes": node.conexoes[:5],
                })

        return sorted(gaps, key=lambda x: x["score_gap"], reverse=True)

    def _motivo_gap(self, node: GraphNode) -> str:
        """Gera explicacao do gap"""
        motivos = []

        if node.peso_instituicao > 0.6:
            motivos.append(f"tema muito frequente (peso {node.peso_instituicao:.1f})")

        if node.questoes_respondidas == 0:
            motivos.append("ainda nao praticado")
        elif node.taxa_erro_aluno > 0.5:
            motivos.append(f"taxa de erro alta ({node.taxa_erro_aluno:.0%})")

        return "; ".join(motivos) if motivos else "gap identificado"

    def gerar_caminho_estudo(self, start_node: str, depth: int = 5) -> List[str]:
        """
        Gera caminho de estudo otimizado a partir de um no

        Usa BFS ponderado por prioridade
        """
        if start_node not in self.nos:
            return []

        visitados = set()
        caminho = [start_node]
        visitados.add(start_node)

        atual = start_node
        while len(caminho) < depth:
            vizinhos = self.get_vizinhos(atual)

            # Filtra nao visitados
            candidatos = [v for v in vizinhos if v.id not in visitados]

            if not candidatos:
                break

            # Escolhe vizinho com maior prioridade
            proximo = max(candidatos, key=lambda x: x.prioridade_estudo)
            caminho.append(proximo.id)
            visitados.add(proximo.id)
            atual = proximo.id

        return caminho

    def exportar_obsidian(self, output_dir: str) -> List[str]:
        """
        Exporta grafo como arquivos .md para Obsidian

        Retorna lista de arquivos criados
        """
        arquivos = []

        for node_id, node in self.nos.items():
            filename = f"{output_dir}/{node_id}.md"
            content = node.to_obsidian_node()
            arquivos.append((filename, content))

        return arquivos

    def to_json(self) -> str:
        """Serializa grafo para JSON (para visualizacoes web)"""
        return json.dumps({
            "nodes": [
                {
                    "id": node.id,
                    "label": node.nome,
                    "size": node.tamanho,
                    "color": node.cor.value,
                    "weight": node.peso_instituicao,
                    "error_rate": node.taxa_erro_aluno,
                }
                for node in self.nos.values()
            ],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "weight": edge.peso,
                }
                for edge in self.arestas.values()
            ]
        }, ensure_ascii=False, indent=2)

    def to_d3_format(self) -> Dict:
        """Formato para visualizacao D3.js"""
        return {
            "nodes": [
                {
                    "id": node.id,
                    "group": node.categoria,
                    "radius": node.tamanho * 5,
                    "color": {
                        NodeColor.VERMELHO: "#ef4444",
                        NodeColor.LARANJA: "#f97316",
                        NodeColor.AMARELO: "#eab308",
                        NodeColor.VERDE: "#22c55e",
                        NodeColor.CINZA: "#9ca3af",
                    }[node.cor],
                }
                for node in self.nos.values()
            ],
            "links": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "value": edge.peso * 10,
                }
                for edge in self.arestas.values()
            ]
        }
