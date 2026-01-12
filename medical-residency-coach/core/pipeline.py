"""
Data Analysis Pipeline - API Principal
======================================

O EPICENTRO do Medical Residency Coach.

Este modulo integra todos os componentes:
- TF-IDF Engine (DNA da Banca)
- Co-occurrence Engine (Conexoes)
- Clustering Engine (Blocos de Estudo)
- Multi-Armed Bandit (Predictive Drilling)
- Approval Probability Calculator
- Learning Perspective Generator
- Obsidian Exporter

Fluxo Principal:
1. Ingestao de questoes
2. Processamento estatistico
3. Geracao de insights
4. Recomendacao personalizada
5. Exportacao para visualizacao
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Models
from .models.question import Question, QuestionStatus
from .models.student import StudentProfile, PerformanceMetrics
from .models.institution import Institution, BancaDNA
from .models.study_block import StudyBlock
from .models.graph_node import KnowledgeGraph, GraphNode, GraphEdge

# Engines
from .engines.tfidf_engine import TFIDFEngine
from .engines.cooccurrence_engine import CooccurrenceEngine
from .engines.clustering_engine import ClusteringEngine

# Algorithms
from .algorithms.multi_armed_bandit import PredictiveDrilling, Arm
from .algorithms.approval_probability import ApprovalProbabilityCalculator
from .algorithms.spaced_repetition import SpacedRepetitionScheduler

# LLM
from .llm.learning_perspectives import LearningPerspectiveGenerator, TopicContext, PerspectiveType
from .llm.question_compressor import QuestionCompressor
from .llm.deficiency_analyzer import DeficiencyAnalyzer, QuestionAttempt
from .llm.study_coach import StudyCoach

# Exporters
from .exporters.obsidian_exporter import ObsidianExporter, ObsidianVaultConfig
from .exporters.data_exporter import DataExporter


@dataclass
class PipelineConfig:
    """Configuracao do Pipeline"""

    # Instituicao alvo
    instituicao_alvo: str = "USP"

    # Parametros de clustering
    n_clusters: int = 10

    # Parametros do MAB
    algoritmo_mab: str = "thompson"  # epsilon, ucb, thompson
    epsilon: float = 0.2

    # Caminhos de exportacao
    obsidian_vault_path: str = "./obsidian_vault"
    export_path: str = "./exports"

    # Configuracoes de calculo
    nota_corte: float = 0.7
    concorrencia: float = 10.0


@dataclass
class PipelineState:
    """Estado atual do Pipeline"""

    questoes_carregadas: int = 0
    aluno_ativo: Optional[str] = None
    sessao_drilling_ativa: bool = False
    ultima_atualizacao: datetime = field(default_factory=datetime.now)


class MedicalResidencyPipeline:
    """
    =========================================
    MEDICAL RESIDENCY COACH - PIPELINE CORE
    =========================================

    API principal que orquestra todos os componentes
    do sistema de inteligencia de prova.

    Usage:
        pipeline = MedicalResidencyPipeline(config)
        pipeline.carregar_questoes(questoes)
        pipeline.processar()

        # Para um aluno
        pipeline.registrar_aluno(aluno)
        prob = pipeline.calcular_probabilidade_aprovacao()
        proxima = pipeline.selecionar_proxima_questao()
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.state = PipelineState()

        # Inicializa engines
        self.tfidf_engine = TFIDFEngine()
        self.cooccurrence_engine = CooccurrenceEngine()
        self.clustering_engine = ClusteringEngine(n_clusters=self.config.n_clusters)

        # Inicializa calculadora de probabilidade
        self.probability_calculator: Optional[ApprovalProbabilityCalculator] = None

        # Inicializa drilling (sera configurado apos processar)
        self.drilling: Optional[PredictiveDrilling] = None

        # Inicializa outros componentes
        self.spaced_repetition = SpacedRepetitionScheduler()
        self.question_compressor = QuestionCompressor()
        self.deficiency_analyzer = DeficiencyAnalyzer()
        self.study_coach = StudyCoach()
        self.perspective_generator = LearningPerspectiveGenerator()

        # Exporters
        self.obsidian_exporter = ObsidianExporter(
            ObsidianVaultConfig(vault_path=self.config.obsidian_vault_path)
        )
        self.data_exporter = DataExporter(output_dir=self.config.export_path)

        # Storage
        self.questoes: Dict[str, Question] = {}
        self.alunos: Dict[str, StudentProfile] = {}
        self.grafo: Optional[KnowledgeGraph] = None
        self.blocos_estudo: List[StudyBlock] = []
        self.banca_dna: Optional[BancaDNA] = None

        # Cache de questoes por tag
        self._questoes_por_tag: Dict[str, List[str]] = {}

    # ==========================================
    # INGESTAO DE DADOS
    # ==========================================

    def carregar_questao(self, questao: Question):
        """Carrega uma questao no pipeline"""
        self.questoes[questao.id] = questao

        # Adiciona aos engines
        self.tfidf_engine.adicionar_questao(questao)
        self.cooccurrence_engine.adicionar_questao(questao)

        # Atualiza cache de questoes por tag
        for tag in questao.tags:
            if tag not in self._questoes_por_tag:
                self._questoes_por_tag[tag] = []
            self._questoes_por_tag[tag].append(questao.id)

        self.state.questoes_carregadas += 1

    def carregar_questoes(self, questoes: List[Question]):
        """Carrega multiplas questoes"""
        for q in questoes:
            self.carregar_questao(q)

    def comprimir_questoes(self) -> Dict:
        """Comprime todas as questoes carregadas"""
        comprimidas = []

        for q in self.questoes.values():
            resultado = self.question_compressor.comprimir(
                q.id,
                q.enunciado_original
            )
            q.enunciado_comprimido = resultado.comprimido

            # Atualiza tags se nao tiver
            if not q.tags:
                q.tags = resultado.tags_extraidas
                q.conceito_chave = resultado.conceito_chave

            comprimidas.append(resultado)

        return self.question_compressor.gerar_estatisticas(comprimidas)

    # ==========================================
    # PROCESSAMENTO
    # ==========================================

    def processar(self) -> Dict:
        """
        Executa processamento completo do pipeline

        1. TF-IDF para DNA da banca
        2. Co-ocorrencia para conexoes
        3. Clustering para blocos de estudo
        4. Constroi grafo de conhecimento
        """
        resultados = {
            "questoes_processadas": len(self.questoes),
            "timestamp": datetime.now().isoformat(),
        }

        # 1. Processa TF-IDF
        tfidf_result = self.tfidf_engine.processar_instituicao(self.config.instituicao_alvo)
        self.banca_dna = self.tfidf_engine.gerar_banca_dna(self.config.instituicao_alvo)
        resultados["tfidf"] = {
            "total_termos": len(tfidf_result.scores),
            "top_5": tfidf_result.top_terms[:5],
        }

        # 2. Processa Co-ocorrencia
        cooc_matrix = self.cooccurrence_engine.processar_instituicao(self.config.instituicao_alvo)
        self.banca_dna.coocorrencias = cooc_matrix.matrix
        resultados["coocorrencia"] = {
            "pares_identificados": len(cooc_matrix.matrix),
        }

        # 3. Processa Clustering
        questoes_list = list(self.questoes.values())
        self.clustering_engine.fit(questoes_list)
        self.blocos_estudo = self.clustering_engine.gerar_blocos_estudo(
            pesos_instituicao=tfidf_result.scores
        )
        resultados["clustering"] = {
            "clusters": self.clustering_engine.n_clusters,
            "silhouette": self.clustering_engine.silhouette_score(),
            "blocos_gerados": len(self.blocos_estudo),
        }

        # 4. Constroi grafo de conhecimento
        self.grafo = self._construir_grafo()
        resultados["grafo"] = {
            "nos": self.grafo.total_nos,
            "arestas": self.grafo.total_arestas,
        }

        # 5. Inicializa calculadora de probabilidade
        self.probability_calculator = ApprovalProbabilityCalculator(
            instituicao=self.config.instituicao_alvo,
            pesos_tfidf=tfidf_result.scores,
            nota_corte_historica=self.config.nota_corte,
            concorrencia=self.config.concorrencia,
        )

        # 6. Inicializa Predictive Drilling
        self.drilling = PredictiveDrilling(
            instituicao=self.config.instituicao_alvo,
            pesos_tfidf=tfidf_result.scores,
            performance_aluno={},  # Sera atualizado por aluno
            questoes_por_tag=self._questoes_por_tag,
            algoritmo=self.config.algoritmo_mab,
        )

        self.state.ultima_atualizacao = datetime.now()
        return resultados

    def _construir_grafo(self) -> KnowledgeGraph:
        """Constroi grafo de conhecimento a partir dos dados processados"""
        grafo = KnowledgeGraph(instituicao=self.config.instituicao_alvo)

        if not self.banca_dna:
            return grafo

        # Cria nos para cada tag
        for tag, peso in self.banca_dna.pesos_tags.items():
            # Calcula frequencia
            freq = len(self._questoes_por_tag.get(tag, []))

            node = GraphNode(
                id=tag,
                nome=tag,
                categoria=self._inferir_categoria(tag),
                peso_instituicao=peso,
                frequencia_absoluta=freq,
            )
            grafo.adicionar_no(node)

        # Cria arestas a partir de co-ocorrencia
        arestas = self.cooccurrence_engine.gerar_arestas_grafo(
            self.config.instituicao_alvo,
            min_cooc=2,
            min_score=0.2
        )

        for edge in arestas:
            grafo.adicionar_aresta(edge)

        return grafo

    def _inferir_categoria(self, tag: str) -> str:
        """Infere categoria de uma tag baseado em heuristicas"""
        categorias = {
            "Cardio": ["IAM", "IC", "Arritmia", "ECG", "HAS", "Troponina"],
            "Pneumo": ["Pneumonia", "DPOC", "Asma", "TB", "Dispneia"],
            "Gastro": ["Pancreatite", "Cirrose", "Hepatite", "Ictericia"],
            "Neuro": ["AVC", "Meningite", "Convulsao", "Cefaleia"],
            "Infecto": ["HIV", "Sepse", "ATB", "Febre"],
            "Emergencia": ["Trauma", "PCR", "Choque", "IOT"],
            "Cirurgia": ["Apendicite", "Colecistite", "Abdome Agudo"],
            "GO": ["Gestacao", "Parto", "PreEclampsia"],
        }

        for categoria, termos in categorias.items():
            if any(termo.lower() in tag.lower() for termo in termos):
                return categoria

        return "Clinica Geral"

    # ==========================================
    # GESTAO DE ALUNOS
    # ==========================================

    def registrar_aluno(self, perfil: StudentProfile):
        """Registra um aluno no sistema"""
        self.alunos[perfil.id] = perfil
        self.state.aluno_ativo = perfil.id

    def get_aluno_ativo(self) -> Optional[StudentProfile]:
        """Retorna aluno ativo"""
        if self.state.aluno_ativo:
            return self.alunos.get(self.state.aluno_ativo)
        return None

    # ==========================================
    # CALCULO DE PROBABILIDADE
    # ==========================================

    def calcular_probabilidade_aprovacao(
        self,
        aluno_id: Optional[str] = None
    ) -> Dict:
        """
        Calcula probabilidade de aprovacao para um aluno

        Este e O NUMERO que o aluno quer ver subir!
        """
        if not self.probability_calculator:
            raise ValueError("Pipeline nao processado. Chame processar() primeiro.")

        aluno = self.alunos.get(aluno_id or self.state.aluno_ativo)
        if not aluno:
            raise ValueError("Nenhum aluno registrado.")

        # Sincroniza dados do aluno com a calculadora
        for tag, metricas in aluno.metricas_por_tag.items():
            self.probability_calculator.registrar_topico(
                tag=tag,
                questoes_total=metricas.total_questoes,
                acertos=metricas.acertos,
                ultima_pratica=metricas.ultima_pratica,
            )

        # Sincroniza estatisticas de estudo
        self.probability_calculator.horas_estudo = aluno.total_horas_estudo
        self.probability_calculator.streak_atual = aluno.streak_dias

        if aluno.data_prova:
            self.probability_calculator.set_data_prova(aluno.data_prova)

        # Calcula
        metricas = self.probability_calculator.calcular()

        return metricas.to_dict()

    # ==========================================
    # PREDICTIVE DRILLING
    # ==========================================

    def iniciar_sessao_drilling(
        self,
        aluno_id: Optional[str] = None,
        modo: str = "balanceado"
    ) -> Dict:
        """Inicia sessao de Predictive Drilling"""
        if not self.drilling:
            raise ValueError("Pipeline nao processado.")

        aluno = self.alunos.get(aluno_id or self.state.aluno_ativo)
        if not aluno:
            raise ValueError("Nenhum aluno registrado.")

        # Atualiza performance do aluno no drilling
        for tag, metricas in aluno.metricas_por_tag.items():
            if tag in self.drilling.bandit.arms:
                self.drilling.bandit.arms[tag].taxa_erro_aluno = metricas.taxa_erro

        sessao = self.drilling.iniciar_sessao(aluno.id, modo)
        self.state.sessao_drilling_ativa = True

        return {
            "sessao_id": sessao.id,
            "modo": modo,
            "mensagem": "Sessao iniciada. Use selecionar_proxima_questao() para obter questoes.",
        }

    def selecionar_proxima_questao(self) -> Tuple[Question, str]:
        """
        Seleciona proxima questao usando Predictive Drilling

        Returns:
            (Question, tag)
        """
        if not self.drilling or not self.state.sessao_drilling_ativa:
            raise ValueError("Nenhuma sessao de drilling ativa.")

        questao_id, tag = self.drilling.selecionar_proxima_questao()
        questao = self.questoes.get(questao_id)

        if not questao:
            raise ValueError(f"Questao {questao_id} nao encontrada.")

        return questao, tag

    def registrar_resposta(
        self,
        questao_id: str,
        acertou: bool,
        tempo_segundos: int = 60
    ):
        """Registra resposta do aluno"""
        questao = self.questoes.get(questao_id)
        if not questao:
            raise ValueError(f"Questao {questao_id} nao encontrada.")

        # Atualiza questao
        questao.status_aluno = QuestionStatus.ACERTOU if acertou else QuestionStatus.ERROU
        questao.tempo_resposta_segundos = tempo_segundos
        questao.tentativas += 1
        questao.data_ultima_tentativa = datetime.now()

        # Atualiza drilling
        if self.drilling and self.state.sessao_drilling_ativa:
            tag = questao.tags[0] if questao.tags else "geral"
            self.drilling.registrar_resposta(questao_id, tag, acertou, tempo_segundos)

        # Atualiza aluno
        aluno = self.get_aluno_ativo()
        if aluno:
            for tag in questao.tags:
                peso = self.banca_dna.pesos_tags.get(tag, 0.5) if self.banca_dna else 0.5
                aluno.registrar_resposta(tag, acertou, tempo_segundos, peso)

        # Atualiza deficiency analyzer
        tentativa = QuestionAttempt(
            questao_id=questao_id,
            tags=questao.tags,
            conceito_chave=questao.conceito_chave,
            acertou=acertou,
            tempo_segundos=tempo_segundos,
        )
        self.deficiency_analyzer.registrar_tentativa(tentativa)

        # Atualiza spaced repetition
        for tag in questao.tags:
            from .algorithms.spaced_repetition import ReviewQuality
            quality = ReviewQuality.CORRECT if acertou else ReviewQuality.INCORRECT
            self.spaced_repetition.registrar_revisao(tag, quality, tempo_segundos)

    def finalizar_sessao_drilling(self) -> Dict:
        """Finaliza sessao de drilling e retorna relatorio"""
        if not self.drilling:
            return {}

        relatorio = self.drilling.finalizar_sessao()
        self.state.sessao_drilling_ativa = False

        # Adiciona feedback do coach
        coach_msg = self.study_coach.gerar_feedback_sessao(
            questoes_total=relatorio.get("total_questoes", 0),
            acertos=relatorio.get("acertos", 0),
            tempo_minutos=relatorio.get("duracao_minutos", 0),
            tags_praticadas=relatorio.get("tags_praticadas", []),
        )

        relatorio["coach_feedback"] = {
            "mensagem": coach_msg.mensagem,
            "acao": coach_msg.acao_sugerida,
        }

        return relatorio

    # ==========================================
    # ANALISE E INSIGHTS
    # ==========================================

    def analisar_deficiencias(self, aluno_id: Optional[str] = None) -> Dict:
        """Analisa deficiencias do aluno"""
        aluno = self.alunos.get(aluno_id or self.state.aluno_ativo)
        if not aluno:
            raise ValueError("Nenhum aluno registrado.")

        pesos = self.banca_dna.pesos_tags if self.banca_dna else {}
        report = self.deficiency_analyzer.analisar(aluno.id, pesos)

        return {
            "taxa_erro_geral": f"{report.taxa_erro_geral:.1%}",
            "gaps": [g.descricao for g in report.gaps_conhecimento[:5]],
            "confusoes": [c.descricao for c in report.confusoes_frequentes[:5]],
            "prioridades": report.prioridades[:10],
            "plano_acao": report.plano_acao,
        }

    def gerar_perspectivas_aprendizado(
        self,
        tag: str,
        tipos: Optional[List[PerspectiveType]] = None
    ) -> List[Dict]:
        """Gera perspectivas de aprendizado para um tema"""
        if not self.grafo or tag not in self.grafo.nos:
            return []

        node = self.grafo.nos[tag]

        context = TopicContext(
            nome=tag,
            tags=[tag],
            conceito_chave=tag,
            peso_prova=node.peso_instituicao,
            taxa_erro_aluno=node.taxa_erro_aluno,
            temas_relacionados=node.conexoes[:5],
        )

        if tipos:
            perspectivas = [
                self.perspective_generator.gerar_perspectiva(context, t)
                for t in tipos
            ]
        else:
            perspectivas = self.perspective_generator.gerar_perspectivas_prioritarias(
                context, node.taxa_erro_aluno
            )

        return [
            {
                "tipo": p.tipo.value,
                "titulo": p.titulo,
                "conteudo": p.conteudo,
                "tempo_leitura": p.tempo_leitura_minutos,
            }
            for p in perspectivas
        ]

    # ==========================================
    # EXPORTACAO
    # ==========================================

    def exportar_para_obsidian(self) -> Dict:
        """Exporta tudo para Obsidian"""
        if not self.grafo or not self.banca_dna:
            raise ValueError("Pipeline nao processado.")

        aluno = self.get_aluno_ativo()
        prob = 0.0
        gaps = []
        fortes = []

        if aluno:
            metricas = self.calcular_probabilidade_aprovacao()
            prob = float(metricas["probabilidade_aprovacao"].replace("%", "")) / 100
            gaps = metricas.get("gaps_criticos", [])
            fortes = metricas.get("pontos_fortes", [])

        resultado = self.obsidian_exporter.exportar_tudo(
            grafo=self.grafo,
            blocos=self.blocos_estudo,
            dna=self.banca_dna,
            probabilidade=prob,
            gaps=gaps,
            fortes=fortes,
            estatisticas={
                "Questoes": self.state.questoes_carregadas,
                "Temas": self.grafo.total_nos,
                "Blocos": len(self.blocos_estudo),
            }
        )

        return {
            "arquivos_criados": sum(len(v) for v in resultado.values()),
            "detalhes": resultado,
        }

    def exportar_dados(self, formato: str = "json") -> str:
        """Exporta dados do pipeline"""
        questoes = list(self.questoes.values())

        if formato == "csv":
            return self.data_exporter.exportar_questoes_csv(questoes)
        else:
            return self.data_exporter.exportar_questoes_json(questoes)

    # ==========================================
    # RELATORIOS
    # ==========================================

    def gerar_relatorio_completo(self) -> str:
        """Gera relatorio completo do sistema"""
        linhas = [
            "=" * 70,
            "  MEDICAL RESIDENCY COACH - RELATORIO COMPLETO",
            "=" * 70,
            "",
            f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}",
            f"Instituicao alvo: {self.config.instituicao_alvo}",
            "",
            "-" * 70,
            "",
        ]

        # Estado do pipeline
        linhas.extend([
            "## ESTADO DO PIPELINE",
            "",
            f"Questoes carregadas: {self.state.questoes_carregadas}",
            f"Aluno ativo: {self.state.aluno_ativo or 'Nenhum'}",
            f"Sessao drilling: {'Ativa' if self.state.sessao_drilling_ativa else 'Inativa'}",
            "",
        ])

        # DNA da Banca
        if self.banca_dna:
            linhas.extend([
                "## DNA DA BANCA",
                "",
                f"Total de temas: {len(self.banca_dna.pesos_tags)}",
                "Top 10 temas:",
            ])
            for tag, peso in self.banca_dna.top_temas[:10]:
                linhas.append(f"  - {tag}: {peso:.2f}")
            linhas.append("")

        # Grafo
        if self.grafo:
            linhas.extend([
                "## GRAFO DE CONHECIMENTO",
                "",
                f"Nos: {self.grafo.total_nos}",
                f"Arestas: {self.grafo.total_arestas}",
                "",
            ])

        # Blocos de estudo
        linhas.extend([
            "## BLOCOS DE ESTUDO",
            "",
            f"Total de blocos: {len(self.blocos_estudo)}",
        ])
        for bloco in self.blocos_estudo[:5]:
            linhas.append(f"  - {bloco.nome} ({len(bloco.questao_ids)} questoes)")
        linhas.append("")

        # Probabilidade do aluno
        aluno = self.get_aluno_ativo()
        if aluno and self.probability_calculator:
            try:
                metricas = self.calcular_probabilidade_aprovacao()
                linhas.extend([
                    "## PROBABILIDADE DE APROVACAO",
                    "",
                    f"  {metricas['probabilidade_aprovacao']}",
                    "",
                ])
            except:
                pass

        linhas.append("=" * 70)

        return "\n".join(linhas)


# ==========================================
# FUNCOES DE CONVENIENCIA
# ==========================================

def criar_pipeline_padrao(instituicao: str = "USP") -> MedicalResidencyPipeline:
    """Cria pipeline com configuracao padrao"""
    config = PipelineConfig(instituicao_alvo=instituicao)
    return MedicalResidencyPipeline(config)


def criar_questao_exemplo(
    id: str,
    instituicao: str,
    ano: int,
    tags: List[str],
    enunciado: str = "Questao exemplo"
) -> Question:
    """Cria questao de exemplo para testes"""
    return Question(
        id=id,
        instituicao=instituicao,
        ano=ano,
        especialidade="Clinica Medica",
        enunciado_original=enunciado,
        enunciado_comprimido=enunciado,
        tags=tags,
        conceito_chave=tags[0] if tags else "Geral",
    )
