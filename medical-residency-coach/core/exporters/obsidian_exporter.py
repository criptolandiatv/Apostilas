"""
Obsidian Exporter - Visualizacao em Grafo
=========================================

Exporta dados do sistema para formato compativel com Obsidian,
permitindo visualizacao do grafo de conhecimento.

Estrutura de Arquivo Obsidian:
```
---
tags: [Cardio, Emergencia]
peso_usp: 0.9
taxa_erro: 80%
---
# Infarto Agudo do Miocardio
[[ECG]] [[Troponina]] [[Morfina]]
```

O grafo permite:
1. Ver conexoes entre temas
2. Identificar gaps (nos vermelhos)
3. Visualizar peso de cada tema (tamanho do no)
"""

from typing import List, Dict, Optional, Set
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import json
import os

from ..models.question import Question
from ..models.graph_node import GraphNode, GraphEdge, KnowledgeGraph, NodeColor
from ..models.institution import BancaDNA
from ..models.study_block import StudyBlock


@dataclass
class ObsidianVaultConfig:
    """Configuracao do vault Obsidian"""

    vault_path: str
    folder_temas: str = "Temas"
    folder_questoes: str = "Questoes"
    folder_blocos: str = "Blocos de Estudo"
    folder_instituicoes: str = "Instituicoes"
    folder_dashboard: str = "Dashboard"

    @property
    def paths(self) -> Dict[str, Path]:
        base = Path(self.vault_path)
        return {
            "root": base,
            "temas": base / self.folder_temas,
            "questoes": base / self.folder_questoes,
            "blocos": base / self.folder_blocos,
            "instituicoes": base / self.folder_instituicoes,
            "dashboard": base / self.folder_dashboard,
        }


class ObsidianExporter:
    """
    Exportador para Obsidian

    Cria um vault com:
    - Notas para cada tema (com conexoes [[wikilinks]])
    - Dashboard com probabilidade de aprovacao
    - Grafo de conhecimento visualizavel
    """

    def __init__(self, config: ObsidianVaultConfig):
        self.config = config
        self.arquivos_criados: List[str] = []

    def _criar_pastas(self):
        """Cria estrutura de pastas do vault"""
        for path in self.config.paths.values():
            path.mkdir(parents=True, exist_ok=True)

    def _sanitize_filename(self, name: str) -> str:
        """Remove caracteres invalidos para nomes de arquivo"""
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            name = name.replace(char, '_')
        return name.strip()

    def _gerar_frontmatter(self, data: Dict) -> str:
        """Gera frontmatter YAML para nota Obsidian"""
        lines = ["---"]
        for key, value in data.items():
            if isinstance(value, list):
                value_str = f"[{', '.join(str(v) for v in value)}]"
            elif isinstance(value, float):
                value_str = f"{value:.2f}"
            else:
                value_str = str(value)
            lines.append(f"{key}: {value_str}")
        lines.append("---")
        return "\n".join(lines)

    def exportar_tema(
        self,
        node: GraphNode,
        questoes_relacionadas: Optional[List[Question]] = None
    ) -> str:
        """
        Exporta um tema como nota Obsidian

        Estrutura:
        - Frontmatter com metadados
        - Secao de conexoes
        - Estatisticas de performance
        - Questoes relacionadas (opcional)
        """
        filename = self._sanitize_filename(node.nome) + ".md"
        filepath = self.config.paths["temas"] / filename

        # Frontmatter
        frontmatter_data = {
            "tags": [node.categoria],
            "peso_prova": node.peso_instituicao,
            "taxa_erro": f"{node.taxa_erro_aluno:.0%}",
            "frequencia": node.frequencia_absoluta,
            "status": node.cor.value,
            "tamanho": node.tamanho,
            "alias": [node.id],
        }

        content = [
            self._gerar_frontmatter(frontmatter_data),
            "",
            f"# {node.nome}",
            "",
        ]

        # Status visual
        status_emoji = {
            NodeColor.VERMELHO: "PRECISA REVISAO",
            NodeColor.LARANJA: "ATENCAO",
            NodeColor.AMARELO: "EM PROGRESSO",
            NodeColor.VERDE: "DOMINADO",
            NodeColor.CINZA: "NAO ESTUDADO",
        }
        content.append(f"> **Status:** {status_emoji[node.cor]}")
        content.append("")

        # Estatisticas
        content.extend([
            "## Estatisticas",
            "",
            f"- **Peso na prova:** {node.peso_instituicao:.2f}",
            f"- **Frequencia absoluta:** {node.frequencia_absoluta} questoes",
            f"- **Taxa de erro:** {node.taxa_erro_aluno:.0%}",
            f"- **Questoes praticadas:** {node.questoes_respondidas}",
            "",
        ])

        # Conexoes
        if node.conexoes:
            content.extend([
                "## Temas Relacionados",
                "",
            ])
            for conexao in node.conexoes[:10]:
                content.append(f"- [[{conexao}]]")
            content.append("")

        # Subtemas
        if node.conceitos_filho:
            content.extend([
                "## Subtemas",
                "",
            ])
            for subtema in node.conceitos_filho:
                content.append(f"- [[{subtema}]]")
            content.append("")

        # Temas pai
        if node.conceitos_pai:
            content.extend([
                "## Faz Parte De",
                "",
            ])
            for pai in node.conceitos_pai:
                content.append(f"- [[{pai}]]")
            content.append("")

        # Questoes relacionadas
        if questoes_relacionadas:
            content.extend([
                "## Questoes",
                "",
            ])
            for q in questoes_relacionadas[:10]:
                status = "v" if q.acertou else "x" if q.foi_respondida else " "
                content.append(f"- [{status}] [[{q.id}]] ({q.instituicao} {q.ano})")
            content.append("")

        # Escreve arquivo
        full_content = "\n".join(content)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_content)

        self.arquivos_criados.append(str(filepath))
        return str(filepath)

    def exportar_grafo(self, grafo: KnowledgeGraph) -> List[str]:
        """
        Exporta grafo completo de conhecimento

        Cria uma nota para cada no do grafo.
        """
        self._criar_pastas()
        arquivos = []

        for node_id, node in grafo.nos.items():
            filepath = self.exportar_tema(node)
            arquivos.append(filepath)

        return arquivos

    def exportar_bloco_estudo(self, bloco: StudyBlock) -> str:
        """Exporta bloco de estudo como nota"""
        filename = self._sanitize_filename(bloco.nome) + ".md"
        filepath = self.config.paths["blocos"] / filename

        frontmatter_data = {
            "tags": ["bloco_estudo"] + bloco.tags_principais[:3],
            "tipo": bloco.tipo,
            "tempo_estimado": f"{bloco.tempo_estimado_minutos}min",
            "dificuldade": bloco.dificuldade_estimada,
            "prioridade": bloco.prioridade,
            "taxa_acerto": f"{bloco.taxa_acerto_atual:.0%}",
        }

        content = [
            self._gerar_frontmatter(frontmatter_data),
            "",
            f"# {bloco.nome}",
            "",
            bloco.descricao,
            "",
            "## Tags Principais",
            "",
        ]

        for tag in bloco.tags_principais:
            content.append(f"- [[{tag}]]")

        if bloco.tags_secundarias:
            content.extend([
                "",
                "## Tags Relacionadas",
                "",
            ])
            for tag in bloco.tags_secundarias:
                content.append(f"- [[{tag}]]")

        content.extend([
            "",
            "## Metricas",
            "",
            f"- Questoes: {len(bloco.questao_ids)}",
            f"- Vezes estudado: {bloco.vezes_estudado}",
            f"- Taxa de acerto: {bloco.taxa_acerto_atual:.0%}",
            f"- Ultima pratica: {bloco.ultima_pratica.strftime('%d/%m/%Y') if bloco.ultima_pratica else 'Nunca'}",
            "",
        ])

        if bloco.blocos_prerequisito:
            content.extend([
                "## Prerequisitos",
                "",
            ])
            for prereq in bloco.blocos_prerequisito:
                content.append(f"- [[{prereq}]]")

        if bloco.blocos_sequencia:
            content.extend([
                "",
                "## Estudar Depois",
                "",
            ])
            for seq in bloco.blocos_sequencia:
                content.append(f"- [[{seq}]]")

        full_content = "\n".join(content)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_content)

        self.arquivos_criados.append(str(filepath))
        return str(filepath)

    def exportar_dna_banca(self, dna: BancaDNA) -> str:
        """Exporta DNA da banca como nota"""
        filename = f"DNA_{self._sanitize_filename(dna.instituicao)}.md"
        filepath = self.config.paths["instituicoes"] / filename

        frontmatter_data = {
            "tags": ["instituicao", "dna_banca"],
            "instituicao": dna.instituicao,
            "questoes_analisadas": dna.total_questoes_analisadas,
            "anos": dna.anos_analisados,
        }

        content = [
            self._gerar_frontmatter(frontmatter_data),
            "",
            f"# DNA da Banca: {dna.instituicao}",
            "",
            f"Analise baseada em {dna.total_questoes_analisadas} questoes.",
            "",
            "## Top 20 Temas Mais Caracteristicos",
            "",
            "| Tema | Peso TF-IDF |",
            "|------|-------------|",
        ]

        for tag, peso in dna.top_temas[:20]:
            barra = "" * int(peso * 10)
            content.append(f"| [[{tag}]] | {peso:.2f} {barra} |")

        content.extend([
            "",
            "## Assinatura da Banca",
            "",
            f"Temas que definem esta banca: {', '.join([f'[[{t}]]' for t in dna.assinatura_banca[:10]])}",
            "",
            "## Conexoes Frequentes",
            "",
        ])

        # Top co-ocorrencias
        top_cooc = sorted(
            dna.coocorrencias.items(),
            key=lambda x: x[1],
            reverse=True
        )[:15]

        for (t1, t2), freq in top_cooc:
            content.append(f"- [[{t1}]] + [[{t2}]]: {freq} vezes")

        full_content = "\n".join(content)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_content)

        self.arquivos_criados.append(str(filepath))
        return str(filepath)

    def exportar_dashboard(
        self,
        probabilidade_aprovacao: float,
        gaps: List[str],
        pontos_fortes: List[str],
        estatisticas: Dict
    ) -> str:
        """
        Exporta dashboard principal do aluno

        O hub central com todas as metricas.
        """
        filename = "Dashboard.md"
        filepath = self.config.paths["dashboard"] / filename

        data_atual = datetime.now().strftime("%d/%m/%Y %H:%M")

        content = [
            "---",
            "tags: [dashboard]",
            f"atualizado: {data_atual}",
            "---",
            "",
            "# Dashboard de Estudos",
            "",
            f"*Atualizado em: {data_atual}*",
            "",
            "---",
            "",
            "## Probabilidade de Aprovacao",
            "",
            f"# {probabilidade_aprovacao:.1%}",
            "",
        ]

        # Barra visual
        blocos_cheios = int(probabilidade_aprovacao * 20)
        barra = "" * blocos_cheios + "" * (20 - blocos_cheios)
        content.append(f"`{barra}` {probabilidade_aprovacao:.1%}")
        content.append("")

        # Estatisticas
        content.extend([
            "## Estatisticas Gerais",
            "",
            "| Metrica | Valor |",
            "|---------|-------|",
        ])

        for key, value in estatisticas.items():
            content.append(f"| {key} | {value} |")

        content.append("")

        # Gaps criticos
        if gaps:
            content.extend([
                "## Gaps Criticos (Priorizar!)",
                "",
            ])
            for gap in gaps[:10]:
                content.append(f"- [[{gap}]]")
            content.append("")

        # Pontos fortes
        if pontos_fortes:
            content.extend([
                "## Pontos Fortes",
                "",
            ])
            for forte in pontos_fortes[:10]:
                content.append(f"- [[{forte}]]")
            content.append("")

        # Links rapidos
        content.extend([
            "## Links Rapidos",
            "",
            f"- [[{self.config.folder_temas}|Todos os Temas]]",
            f"- [[{self.config.folder_blocos}|Blocos de Estudo]]",
            f"- [[{self.config.folder_instituicoes}|DNA das Bancas]]",
            "",
        ])

        full_content = "\n".join(content)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_content)

        self.arquivos_criados.append(str(filepath))
        return str(filepath)

    def exportar_moc(self, categoria: str, temas: List[str]) -> str:
        """
        Exporta Map of Content (MOC) para uma categoria

        MOC e uma nota que agrupa temas relacionados.
        """
        filename = f"MOC_{self._sanitize_filename(categoria)}.md"
        filepath = self.config.paths["temas"] / filename

        content = [
            "---",
            f"tags: [moc, {categoria.lower()}]",
            "---",
            "",
            f"# {categoria}",
            "",
            f"Map of Content para {categoria}.",
            "",
            "## Temas",
            "",
        ]

        for tema in sorted(temas):
            content.append(f"- [[{tema}]]")

        full_content = "\n".join(content)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_content)

        self.arquivos_criados.append(str(filepath))
        return str(filepath)

    def exportar_tudo(
        self,
        grafo: KnowledgeGraph,
        blocos: List[StudyBlock],
        dna: BancaDNA,
        probabilidade: float,
        gaps: List[str],
        fortes: List[str],
        estatisticas: Dict
    ) -> Dict[str, List[str]]:
        """
        Exporta todos os dados para o vault Obsidian

        Retorna dicionario com arquivos criados por categoria.
        """
        self._criar_pastas()
        resultado = {
            "temas": [],
            "blocos": [],
            "instituicoes": [],
            "dashboard": [],
        }

        # Exporta temas
        for node_id, node in grafo.nos.items():
            filepath = self.exportar_tema(node)
            resultado["temas"].append(filepath)

        # Exporta blocos
        for bloco in blocos:
            filepath = self.exportar_bloco_estudo(bloco)
            resultado["blocos"].append(filepath)

        # Exporta DNA
        filepath = self.exportar_dna_banca(dna)
        resultado["instituicoes"].append(filepath)

        # Exporta dashboard
        filepath = self.exportar_dashboard(
            probabilidade, gaps, fortes, estatisticas
        )
        resultado["dashboard"].append(filepath)

        # Cria MOCs por categoria
        categorias: Dict[str, Set[str]] = {}
        for node in grafo.nos.values():
            if node.categoria not in categorias:
                categorias[node.categoria] = set()
            categorias[node.categoria].add(node.nome)

        for cat, temas in categorias.items():
            self.exportar_moc(cat, list(temas))

        return resultado

    def gerar_graph_json(self, grafo: KnowledgeGraph) -> str:
        """
        Gera JSON do grafo para visualizacoes customizadas

        Compativel com D3.js, vis.js, etc.
        """
        data = {
            "nodes": [],
            "edges": [],
        }

        for node in grafo.nos.values():
            data["nodes"].append({
                "id": node.id,
                "label": node.nome,
                "category": node.categoria,
                "size": node.tamanho * 10,
                "color": {
                    NodeColor.VERMELHO: "#ef4444",
                    NodeColor.LARANJA: "#f97316",
                    NodeColor.AMARELO: "#eab308",
                    NodeColor.VERDE: "#22c55e",
                    NodeColor.CINZA: "#9ca3af",
                }[node.cor],
                "weight": node.peso_instituicao,
                "error_rate": node.taxa_erro_aluno,
            })

        for edge in grafo.arestas.values():
            data["edges"].append({
                "source": edge.source,
                "target": edge.target,
                "weight": edge.peso,
            })

        return json.dumps(data, ensure_ascii=False, indent=2)
