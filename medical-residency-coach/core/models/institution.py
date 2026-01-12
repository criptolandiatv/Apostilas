"""
Modelo de Instituicao - DNA da Banca
====================================
Cada banca tem um "DNA" - padroes que se repetem.
Este modelo captura esses padroes usando TF-IDF e co-ocorrencia.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json


@dataclass
class BancaDNA:
    """
    O "DNA" de uma banca de prova.
    Gerado a partir de analise TF-IDF das questoes historicas.

    Exemplo:
    - USP: HIV (0.8), Emergencia (0.7), Trauma (0.75)
    - UNICAMP: Gestao em Saude (0.9), APS (0.85), Preventiva (0.7)
    """

    instituicao: str

    # TF-IDF scores por tag
    # tag -> score (0.0 a 1.0, onde 1.0 = muito caracteristico da banca)
    pesos_tags: Dict[str, float] = field(default_factory=dict)

    # Matriz de co-ocorrencia
    # (tag1, tag2) -> frequencia de aparecerem juntas
    coocorrencias: Dict[Tuple[str, str], int] = field(default_factory=dict)

    # Tags mais caracteristicas (Top 20)
    assinatura_banca: List[str] = field(default_factory=list)

    # Metadados
    total_questoes_analisadas: int = 0
    anos_analisados: List[int] = field(default_factory=list)
    ultima_atualizacao: Optional[datetime] = None

    @property
    def top_temas(self) -> List[Tuple[str, float]]:
        """Retorna temas ordenados por importancia"""
        return sorted(
            self.pesos_tags.items(),
            key=lambda x: x[1],
            reverse=True
        )

    def get_peso_tag(self, tag: str) -> float:
        """Retorna peso de uma tag (0.0 se nao existe)"""
        return self.pesos_tags.get(tag, 0.0)

    def get_coocorrencia(self, tag1: str, tag2: str) -> int:
        """Retorna frequencia de co-ocorrencia entre duas tags"""
        key = tuple(sorted([tag1, tag2]))
        return self.coocorrencias.get(key, 0)

    def tags_relacionadas(self, tag: str, top_n: int = 5) -> List[Tuple[str, int]]:
        """Encontra tags que mais aparecem junto com uma tag especifica"""
        relacionadas = []

        for (t1, t2), freq in self.coocorrencias.items():
            if t1 == tag:
                relacionadas.append((t2, freq))
            elif t2 == tag:
                relacionadas.append((t1, freq))

        return sorted(relacionadas, key=lambda x: x[1], reverse=True)[:top_n]

    def gerar_predicao_prova(self, ano: int) -> Dict[str, float]:
        """
        Gera predicao de temas provaveis para proxima prova
        Baseado em tendencias historicas e pesos TF-IDF
        """
        predicao = {}

        for tag, peso in self.top_temas[:30]:
            # Ajuste por tendencia de anos recentes
            tendencia_factor = 1.0
            if self.anos_analisados:
                anos_recentes = [a for a in self.anos_analisados if a >= ano - 3]
                if anos_recentes:
                    tendencia_factor = len(anos_recentes) / 3

            predicao[tag] = min(1.0, peso * tendencia_factor)

        return predicao

    def to_obsidian(self) -> str:
        """Exporta DNA como arquivo Obsidian"""
        content = f"""---
instituicao: {self.instituicao}
questoes_analisadas: {self.total_questoes_analisadas}
anos: {self.anos_analisados}
atualizado: {self.ultima_atualizacao.isoformat() if self.ultima_atualizacao else 'N/A'}
---

# DNA da Banca: {self.instituicao}

## Top 20 Temas Mais Caracteristicos

| Tema | Peso TF-IDF |
|------|-------------|
"""
        for tag, peso in self.top_temas[:20]:
            content += f"| #{tag} | {peso:.2f} |\n"

        content += "\n## Conexoes Frequentes\n\n"

        # Top co-ocorrencias
        top_cooc = sorted(
            self.coocorrencias.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]

        for (t1, t2), freq in top_cooc:
            content += f"- [[{t1}]] <-> [[{t2}]]: {freq} vezes\n"

        return content


@dataclass
class ExamProfile:
    """
    Perfil de uma prova especifica (ex: USP 2024)
    """

    instituicao: str
    ano: int
    especialidades: List[str] = field(default_factory=list)
    total_questoes: int = 0

    # Distribuicao de temas nesta prova especifica
    distribuicao_temas: Dict[str, int] = field(default_factory=dict)

    # Dificuldade media
    dificuldade_media: float = 0.5

    # Nota de corte historica (se disponivel)
    nota_corte: Optional[float] = None

    @property
    def temas_principais(self) -> List[Tuple[str, int]]:
        """Temas que mais cairam nesta prova"""
        return sorted(
            self.distribuicao_temas.items(),
            key=lambda x: x[1],
            reverse=True
        )

    def porcentagem_tema(self, tag: str) -> float:
        """Porcentagem da prova dedicada a um tema"""
        if self.total_questoes == 0:
            return 0.0
        return self.distribuicao_temas.get(tag, 0) / self.total_questoes


@dataclass
class Institution:
    """
    Modelo completo de uma instituicao
    Agrega DNA, provas historicas e estatisticas
    """

    nome: str
    sigla: str
    estado: str

    # DNA calculado
    dna: Optional[BancaDNA] = None

    # Provas historicas
    provas: Dict[int, ExamProfile] = field(default_factory=dict)  # ano -> prova

    # Estatisticas gerais
    concorrencia_media: float = 0.0
    vagas_por_ano: int = 0
    especialidades_oferecidas: List[str] = field(default_factory=list)

    @property
    def anos_disponiveis(self) -> List[int]:
        """Anos com provas cadastradas"""
        return sorted(self.provas.keys(), reverse=True)

    def adicionar_prova(self, prova: ExamProfile):
        """Adiciona prova ao historico"""
        self.provas[prova.ano] = prova

    def get_tendencia_tema(self, tag: str) -> List[Tuple[int, int]]:
        """
        Retorna evolucao de um tema ao longo dos anos
        [(ano, quantidade), ...]
        """
        tendencia = []
        for ano in sorted(self.provas.keys()):
            qtd = self.provas[ano].distribuicao_temas.get(tag, 0)
            tendencia.append((ano, qtd))
        return tendencia

    def to_json(self) -> str:
        """Serializa para JSON"""
        return json.dumps({
            "nome": self.nome,
            "sigla": self.sigla,
            "estado": self.estado,
            "anos_disponiveis": self.anos_disponiveis,
            "concorrencia": self.concorrencia_media,
            "vagas": self.vagas_por_ano,
            "especialidades": self.especialidades_oferecidas,
            "dna_top_10": self.dna.top_temas[:10] if self.dna else [],
        }, ensure_ascii=False, indent=2)
