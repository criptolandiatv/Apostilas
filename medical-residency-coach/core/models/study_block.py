"""
Modelo de Bloco de Estudo Inteligente
=====================================
Agrupa questoes que sao estatisticamente vizinhas,
mesmo que nao parecam relacionadas a primeira vista.

Exemplo: "Abdome Agudo Inflamatorio + Sepse" em vez de "Gastro"
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set
from datetime import datetime


@dataclass
class ClusterInfo:
    """
    Informacoes sobre um cluster K-Means
    Representa um grupo de questoes/temas estatisticamente similares
    """

    cluster_id: int
    nome_sugerido: str  # Gerado por LLM ou heuristica

    # Tags que pertencem a este cluster
    tags: List[str] = field(default_factory=list)

    # Centroide do cluster (vetor medio)
    centroid: Optional[List[float]] = None

    # Metricas do cluster
    inertia: float = 0.0  # Compactacao interna
    silhouette_score: float = 0.0  # Qualidade da separacao

    # Questoes neste cluster
    questao_ids: List[str] = field(default_factory=list)
    total_questoes: int = 0

    # Performance do aluno neste cluster
    taxa_acerto_aluno: float = 0.0
    questoes_respondidas: int = 0

    @property
    def tags_string(self) -> str:
        return " + ".join(self.tags[:5])

    @property
    def precisa_revisao(self) -> bool:
        """Cluster precisa de revisao se taxa de acerto < 60%"""
        return self.taxa_acerto_aluno < 0.6 and self.questoes_respondidas >= 5


@dataclass
class StudyBlock:
    """
    Bloco de Estudo Inteligente

    Em vez de estudar "Cardiologia", o aluno estuda um bloco como:
    "Sindrome Coronariana Aguda + Arritmias de Emergencia"

    Os blocos sao gerados por:
    1. Clustering K-Means
    2. Co-ocorrencia de temas
    3. Erros frequentes do aluno
    """

    id: str
    nome: str
    descricao: str

    # Origem do bloco
    tipo: str = "cluster"  # cluster, coocorrencia, erro_frequente, personalizado

    # Conteudo
    tags_principais: List[str] = field(default_factory=list)
    tags_secundarias: List[str] = field(default_factory=list)
    questao_ids: List[str] = field(default_factory=list)

    # Se baseado em cluster
    cluster_info: Optional[ClusterInfo] = None

    # Metricas de estudo
    tempo_estimado_minutos: int = 30
    dificuldade_estimada: float = 0.5  # 0-1
    prioridade: float = 0.5  # 0-1, calculada dinamicamente

    # Performance
    vezes_estudado: int = 0
    taxa_acerto_atual: float = 0.0
    ultima_pratica: Optional[datetime] = None

    # Conexoes com outros blocos
    blocos_prerequisito: List[str] = field(default_factory=list)
    blocos_sequencia: List[str] = field(default_factory=list)

    @property
    def todas_tags(self) -> Set[str]:
        """Retorna todas as tags do bloco"""
        return set(self.tags_principais + self.tags_secundarias)

    @property
    def esta_dominado(self) -> bool:
        """Bloco dominado se taxa de acerto >= 80%"""
        return self.taxa_acerto_atual >= 0.8 and self.vezes_estudado >= 2

    @property
    def precisa_revisao_urgente(self) -> bool:
        """Revisao urgente se taxa baixa e nao praticou recentemente"""
        if self.taxa_acerto_atual >= 0.7:
            return False

        if self.ultima_pratica is None:
            return True

        dias_desde = (datetime.now() - self.ultima_pratica).days
        return dias_desde > 7

    def calcular_prioridade(
        self,
        pesos_instituicao: Dict[str, float],
        erros_aluno: Dict[str, float]
    ) -> float:
        """
        Calcula prioridade dinamica do bloco

        Fatores:
        1. Peso na prova alvo (TF-IDF)
        2. Taxa de erro do aluno
        3. Tempo desde ultima pratica
        4. Se e prerequisito de outro bloco
        """
        # Peso medio das tags na prova
        peso_prova = sum(
            pesos_instituicao.get(tag, 0.1)
            for tag in self.tags_principais
        ) / max(1, len(self.tags_principais))

        # Erro medio nas tags
        erro_medio = sum(
            erros_aluno.get(tag, 0.5)
            for tag in self.tags_principais
        ) / max(1, len(self.tags_principais))

        # Decaimento por tempo
        tempo_factor = 1.0
        if self.ultima_pratica:
            dias = (datetime.now() - self.ultima_pratica).days
            tempo_factor = min(1.5, 1.0 + (dias * 0.05))

        # Bonus se e prerequisito
        prereq_bonus = 0.1 if self.blocos_sequencia else 0.0

        self.prioridade = (
            (peso_prova * 0.4) +
            (erro_medio * 0.4) +
            (tempo_factor * 0.1) +
            prereq_bonus
        )

        return min(1.0, self.prioridade)

    def to_obsidian(self) -> str:
        """Exporta bloco como nota Obsidian"""
        tags_md = ", ".join([f"#{t}" for t in self.tags_principais])

        return f"""---
tipo: bloco_estudo
tags: [{tags_md}]
tempo_estimado: {self.tempo_estimado_minutos}min
dificuldade: {self.dificuldade_estimada:.1f}
prioridade: {self.prioridade:.1f}
taxa_acerto: {self.taxa_acerto_atual:.0%}
---

# {self.nome}

{self.descricao}

## Tags Principais
{chr(10).join([f'- [[{t}]]' for t in self.tags_principais])}

## Tags Relacionadas
{chr(10).join([f'- [[{t}]]' for t in self.tags_secundarias])}

## Prerequisitos
{chr(10).join([f'- [[{b}]]' for b in self.blocos_prerequisito]) or '- Nenhum'}

## Sequencia Sugerida
{chr(10).join([f'- [[{b}]]' for b in self.blocos_sequencia]) or '- Nenhum'}

## Questoes ({len(self.questao_ids)})
Total de questoes neste bloco: {len(self.questao_ids)}
"""

    def registrar_pratica(self, acertos: int, total: int):
        """Registra uma sessao de pratica"""
        self.vezes_estudado += 1
        self.ultima_pratica = datetime.now()

        # Atualiza taxa de acerto (media movel)
        nova_taxa = acertos / max(1, total)
        if self.vezes_estudado == 1:
            self.taxa_acerto_atual = nova_taxa
        else:
            # Media ponderada dando mais peso a pratica recente
            self.taxa_acerto_atual = (self.taxa_acerto_atual * 0.6) + (nova_taxa * 0.4)
