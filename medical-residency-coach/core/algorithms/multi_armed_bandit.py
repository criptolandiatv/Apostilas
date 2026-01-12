"""
Multi-Armed Bandit - Predictive Drilling
========================================

O DIFERENCIAL IA do sistema.

Em vez de sortear questoes aleatoriamente, o sistema usa
algoritmos de Multi-Armed Bandit (MAB) para:

1. EXPLORAR: Priorizar nos "Vermelhos" (erros frequentes)
2. EXPLOITAR: Priorizar nos "Grandes" (alta incidencia na prova)
3. EXPLORAR: Descobrir nos "Desconhecidos" (temas nunca vistos)

Algoritmos implementados:
- Epsilon-Greedy: Explora com probabilidade epsilon
- UCB (Upper Confidence Bound): Balanceia exploracao/explotacao
- Thompson Sampling: Abordagem Bayesiana

O Predictive Drilling combina MAB com os dados de:
- TF-IDF (DNA da Banca)
- Performance do aluno
- Grafo de conhecimento
"""

from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from abc import ABC, abstractmethod
import random
import math


@dataclass
class Arm:
    """
    Um "braco" do bandit - representa um tema/tag

    Cada braco tem:
    - Recompensa esperada (taxa de aprendizado)
    - Incerteza (quantas vezes foi puxado)
    - Peso na prova (TF-IDF)
    """

    tag: str  # Identificador do tema

    # Estatisticas de recompensa
    pulls: int = 0  # Quantas vezes foi selecionado
    rewards: float = 0.0  # Soma das recompensas
    successes: int = 0  # Acertos
    failures: int = 0  # Erros

    # Peso externo (TF-IDF da banca)
    peso_prova: float = 0.5

    # Taxa de erro atual do aluno
    taxa_erro_aluno: float = 0.5

    # Metadados
    ultima_selecao: Optional[datetime] = None
    questoes_disponiveis: int = 0

    @property
    def mean_reward(self) -> float:
        """Recompensa media (taxa de melhoria)"""
        if self.pulls == 0:
            return 0.0
        return self.rewards / self.pulls

    @property
    def taxa_acerto(self) -> float:
        """Taxa de acerto atual"""
        total = self.successes + self.failures
        if total == 0:
            return 0.5  # Prior neutro
        return self.successes / total

    @property
    def prioridade_base(self) -> float:
        """
        Prioridade base do braco

        Combina:
        - Peso na prova (quero estudar o que cai)
        - Taxa de erro (quero melhorar onde erro)
        """
        return (self.peso_prova * 0.5) + (self.taxa_erro_aluno * 0.5)

    def update(self, reward: float, acertou: bool):
        """Atualiza estatisticas apos uma selecao"""
        self.pulls += 1
        self.rewards += reward
        self.ultima_selecao = datetime.now()

        if acertou:
            self.successes += 1
        else:
            self.failures += 1

        # Atualiza taxa de erro
        self.taxa_erro_aluno = 1 - self.taxa_acerto


class MultiArmedBandit(ABC):
    """Classe base abstrata para algoritmos MAB"""

    def __init__(self, arms: List[Arm]):
        self.arms = {arm.tag: arm for arm in arms}
        self.total_pulls = 0
        self.history: List[Tuple[str, float, bool]] = []  # (tag, reward, acertou)

    @abstractmethod
    def select_arm(self) -> str:
        """Seleciona o proximo braco (tema) para estudar"""
        pass

    def update(self, tag: str, reward: float, acertou: bool):
        """Atualiza estatisticas apos feedback"""
        if tag in self.arms:
            self.arms[tag].update(reward, acertou)
            self.total_pulls += 1
            self.history.append((tag, reward, acertou))

    def get_arm(self, tag: str) -> Optional[Arm]:
        """Retorna um braco especifico"""
        return self.arms.get(tag)

    def add_arm(self, arm: Arm):
        """Adiciona novo braco"""
        self.arms[arm.tag] = arm

    @property
    def arm_count(self) -> int:
        return len(self.arms)


class EpsilonGreedyBandit(MultiArmedBandit):
    """
    Epsilon-Greedy: A estrategia mais simples

    Com probabilidade (1-epsilon): escolhe o melhor braco conhecido
    Com probabilidade epsilon: escolhe aleatoriamente (exploracao)

    epsilon tipicamente comeca em 0.3 e decai para 0.1
    """

    def __init__(
        self,
        arms: List[Arm],
        epsilon: float = 0.2,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05
    ):
        super().__init__(arms)
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

    def select_arm(self) -> str:
        """
        Seleciona braco usando Epsilon-Greedy

        Modificado para considerar:
        1. Prioridade base (peso_prova + taxa_erro)
        2. Questoes disponiveis
        """
        if not self.arms:
            raise ValueError("Nenhum braco disponivel")

        # Filtra bracos com questoes disponiveis
        available = [
            arm for arm in self.arms.values()
            if arm.questoes_disponiveis > 0
        ]

        if not available:
            available = list(self.arms.values())

        # Exploracao: escolhe aleatorio
        if random.random() < self.epsilon:
            selected = random.choice(available)
        else:
            # Explotacao: escolhe o melhor
            # Score = prioridade_base + bonus por incerteza
            def score(arm: Arm) -> float:
                uncertainty_bonus = 0.1 if arm.pulls < 5 else 0.0
                return arm.prioridade_base + uncertainty_bonus

            selected = max(available, key=score)

        # Decai epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return selected.tag


class UCBBandit(MultiArmedBandit):
    """
    UCB (Upper Confidence Bound)

    Balanceia exploracao e explotacao de forma mais sofisticada.
    Escolhe o braco com maior "limite superior de confianca".

    UCB = media + c * sqrt(ln(N) / n)

    Onde:
    - media = recompensa media do braco
    - c = parametro de exploracao
    - N = total de pulls
    - n = pulls deste braco
    """

    def __init__(self, arms: List[Arm], c: float = 2.0):
        super().__init__(arms)
        self.c = c  # Parametro de exploracao

    def _ucb_score(self, arm: Arm) -> float:
        """Calcula UCB score para um braco"""
        if arm.pulls == 0:
            return float('inf')  # Nunca selecionado = prioridade maxima

        # Componente de explotacao: recompensa media ajustada por prioridade
        exploitation = arm.mean_reward * (1 + arm.prioridade_base)

        # Componente de exploracao: incerteza
        exploration = self.c * math.sqrt(
            math.log(self.total_pulls + 1) / arm.pulls
        )

        return exploitation + exploration

    def select_arm(self) -> str:
        """Seleciona braco com maior UCB score"""
        if not self.arms:
            raise ValueError("Nenhum braco disponivel")

        # Filtra bracos com questoes
        available = [
            arm for arm in self.arms.values()
            if arm.questoes_disponiveis > 0 or arm.pulls == 0
        ]

        if not available:
            available = list(self.arms.values())

        selected = max(available, key=self._ucb_score)
        return selected.tag


class ThompsonSamplingBandit(MultiArmedBandit):
    """
    Thompson Sampling: Abordagem Bayesiana

    Modela a incerteza sobre a taxa de sucesso de cada braco
    usando distribuicao Beta(alpha, beta).

    A cada selecao:
    1. Amostra de cada distribuicao Beta
    2. Escolhe o braco com maior amostra

    Naturalmente balanceia exploracao/explotacao.
    """

    def __init__(self, arms: List[Arm], prior_alpha: float = 1.0, prior_beta: float = 1.0):
        super().__init__(arms)
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

    def _sample_beta(self, arm: Arm) -> float:
        """
        Amostra da distribuicao Beta posterior

        Beta(alpha + sucessos, beta + falhas)
        """
        alpha = self.prior_alpha + arm.successes
        beta = self.prior_beta + arm.failures

        # Amostra da Beta (usando aproximacao se nao tiver scipy)
        sample = self._beta_sample(alpha, beta)

        # Ajusta pela prioridade base
        return sample * (1 + arm.prioridade_base * 0.5)

    def _beta_sample(self, alpha: float, beta: float) -> float:
        """
        Amostra de distribuicao Beta

        Implementacao sem scipy usando transformacao de variaveis Gamma
        """
        # Gamma(alpha, 1) e Gamma(beta, 1)
        x = self._gamma_sample(alpha)
        y = self._gamma_sample(beta)

        if x + y == 0:
            return 0.5

        return x / (x + y)

    def _gamma_sample(self, shape: float) -> float:
        """
        Amostra de distribuicao Gamma(shape, 1)

        Usando algoritmo de Marsaglia e Tsang para shape >= 1
        """
        if shape < 1:
            return self._gamma_sample(shape + 1) * (random.random() ** (1 / shape))

        d = shape - 1/3
        c = 1 / math.sqrt(9 * d)

        while True:
            x = random.gauss(0, 1)
            v = (1 + c * x) ** 3

            if v > 0:
                u = random.random()
                if u < 1 - 0.0331 * (x ** 2) ** 2:
                    return d * v
                if math.log(u) < 0.5 * x ** 2 + d * (1 - v + math.log(v)):
                    return d * v

    def select_arm(self) -> str:
        """Seleciona braco usando Thompson Sampling"""
        if not self.arms:
            raise ValueError("Nenhum braco disponivel")

        # Filtra bracos disponiveis
        available = [
            arm for arm in self.arms.values()
            if arm.questoes_disponiveis > 0 or arm.pulls < 3
        ]

        if not available:
            available = list(self.arms.values())

        # Amostra e seleciona
        samples = [(arm, self._sample_beta(arm)) for arm in available]
        selected = max(samples, key=lambda x: x[1])[0]

        return selected.tag


@dataclass
class DrillingSession:
    """Uma sessao de Predictive Drilling"""

    id: str
    aluno_id: str
    instituicao_alvo: str
    inicio: datetime = field(default_factory=datetime.now)

    questoes_servidas: List[str] = field(default_factory=list)
    tags_servidas: List[str] = field(default_factory=list)

    acertos: int = 0
    erros: int = 0

    # Modo de drilling
    modo: str = "balanceado"  # balanceado, agressivo, revisao

    @property
    def total_questoes(self) -> int:
        return len(self.questoes_servidas)

    @property
    def taxa_acerto(self) -> float:
        total = self.acertos + self.erros
        if total == 0:
            return 0.0
        return self.acertos / total


class PredictiveDrilling:
    """
    ================================================
    PREDICTIVE DRILLING - O DIFERENCIAL DO SISTEMA
    ================================================

    Combina:
    1. Multi-Armed Bandit (selecao inteligente de temas)
    2. TF-IDF (pesos da banca)
    3. Performance do aluno
    4. Grafo de conhecimento (conexoes entre temas)

    Modos de operacao:
    - BALANCEADO: 50% explotacao, 50% exploracao
    - AGRESSIVO: Foca em pontos fracos (80% explotacao)
    - REVISAO: Mantem temas ja dominados (70% revisao)
    """

    def __init__(
        self,
        instituicao: str,
        pesos_tfidf: Dict[str, float],
        performance_aluno: Dict[str, float],  # tag -> taxa_erro
        questoes_por_tag: Dict[str, List[str]],  # tag -> [question_ids]
        algoritmo: str = "thompson"  # epsilon, ucb, thompson
    ):
        self.instituicao = instituicao
        self.pesos_tfidf = pesos_tfidf
        self.performance_aluno = performance_aluno
        self.questoes_por_tag = questoes_por_tag

        # Cria bracos do bandit
        arms = self._criar_bracos()

        # Inicializa algoritmo
        if algoritmo == "epsilon":
            self.bandit = EpsilonGreedyBandit(arms, epsilon=0.2)
        elif algoritmo == "ucb":
            self.bandit = UCBBandit(arms, c=2.0)
        else:
            self.bandit = ThompsonSamplingBandit(arms)

        self.sessao_atual: Optional[DrillingSession] = None
        self.historico_sessoes: List[DrillingSession] = []

        # Cache de questoes ja servidas na sessao
        self._questoes_servidas_sessao: set = set()

    def _criar_bracos(self) -> List[Arm]:
        """Cria bracos do bandit a partir dos dados"""
        arms = []

        for tag, questoes in self.questoes_por_tag.items():
            arm = Arm(
                tag=tag,
                peso_prova=self.pesos_tfidf.get(tag, 0.3),
                taxa_erro_aluno=self.performance_aluno.get(tag, 0.5),
                questoes_disponiveis=len(questoes),
            )
            arms.append(arm)

        return arms

    def iniciar_sessao(
        self,
        aluno_id: str,
        modo: str = "balanceado"
    ) -> DrillingSession:
        """Inicia nova sessao de drilling"""
        self.sessao_atual = DrillingSession(
            id=f"drill_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            aluno_id=aluno_id,
            instituicao_alvo=self.instituicao,
            modo=modo,
        )
        self._questoes_servidas_sessao = set()

        return self.sessao_atual

    def selecionar_proxima_questao(self) -> Tuple[str, str]:
        """
        Seleciona proxima questao para o aluno

        Returns: (question_id, tag)
        """
        if not self.sessao_atual:
            raise ValueError("Nenhuma sessao ativa. Chame iniciar_sessao() primeiro.")

        # Seleciona tema usando MAB
        tag = self.bandit.select_arm()

        # Seleciona questao do tema
        questoes_disponiveis = [
            q for q in self.questoes_por_tag.get(tag, [])
            if q not in self._questoes_servidas_sessao
        ]

        if not questoes_disponiveis:
            # Tenta outro tema
            for backup_tag in self.questoes_por_tag.keys():
                if backup_tag == tag:
                    continue
                questoes_backup = [
                    q for q in self.questoes_por_tag.get(backup_tag, [])
                    if q not in self._questoes_servidas_sessao
                ]
                if questoes_backup:
                    tag = backup_tag
                    questoes_disponiveis = questoes_backup
                    break

        if not questoes_disponiveis:
            raise ValueError("Nenhuma questao disponivel")

        # Seleciona questao (pode usar heuristica adicional)
        questao_id = random.choice(questoes_disponiveis)

        # Registra
        self._questoes_servidas_sessao.add(questao_id)
        self.sessao_atual.questoes_servidas.append(questao_id)
        self.sessao_atual.tags_servidas.append(tag)

        return questao_id, tag

    def registrar_resposta(
        self,
        questao_id: str,
        tag: str,
        acertou: bool,
        tempo_segundos: int = 60
    ):
        """Registra resposta do aluno e atualiza MAB"""
        if not self.sessao_atual:
            return

        # Calcula recompensa
        # Recompensa = melhoria no conhecimento
        # Errar e depois acertar = alta recompensa
        # Acertar sempre = baixa recompensa (ja domina)

        arm = self.bandit.get_arm(tag)
        if arm:
            taxa_anterior = arm.taxa_acerto
            expected_correct = taxa_anterior

            if acertou:
                # Recompensa maior se era dificil (taxa baixa) e acertou
                reward = 1.0 - expected_correct
                self.sessao_atual.acertos += 1
            else:
                # Recompensa por identificar gap
                reward = 0.3  # Errar tambem e aprendizado
                self.sessao_atual.erros += 1

            # Bonus por tempo rapido
            if tempo_segundos < 45:
                reward *= 1.1
            elif tempo_segundos > 120:
                reward *= 0.9

            # Atualiza bandit
            self.bandit.update(tag, reward, acertou)

            # Atualiza questoes disponiveis
            if tag in self.questoes_por_tag:
                arm.questoes_disponiveis = len([
                    q for q in self.questoes_por_tag[tag]
                    if q not in self._questoes_servidas_sessao
                ])

    def finalizar_sessao(self) -> Dict:
        """Finaliza sessao e retorna relatorio"""
        if not self.sessao_atual:
            return {}

        sessao = self.sessao_atual
        self.historico_sessoes.append(sessao)

        relatorio = {
            "sessao_id": sessao.id,
            "duracao_minutos": (datetime.now() - sessao.inicio).seconds // 60,
            "total_questoes": sessao.total_questoes,
            "acertos": sessao.acertos,
            "erros": sessao.erros,
            "taxa_acerto": f"{sessao.taxa_acerto:.1%}",
            "tags_praticadas": list(set(sessao.tags_servidas)),
            "tags_mais_frequentes": self._contar_tags(sessao.tags_servidas)[:5],
            "recomendacao_proxima": self._gerar_recomendacao(),
        }

        self.sessao_atual = None
        return relatorio

    def _contar_tags(self, tags: List[str]) -> List[Tuple[str, int]]:
        """Conta frequencia de tags"""
        from collections import Counter
        return Counter(tags).most_common()

    def _gerar_recomendacao(self) -> str:
        """Gera recomendacao para proxima sessao"""
        # Encontra temas com maior taxa de erro
        piores = sorted(
            self.bandit.arms.values(),
            key=lambda a: a.taxa_erro_aluno,
            reverse=True
        )[:3]

        if not piores:
            return "Continue praticando!"

        temas = ", ".join([a.tag for a in piores])
        return f"Foque em: {temas}"

    def get_estatisticas_bracos(self) -> List[Dict]:
        """Retorna estatisticas de todos os bracos"""
        stats = []

        for tag, arm in sorted(
            self.bandit.arms.items(),
            key=lambda x: x[1].prioridade_base,
            reverse=True
        ):
            stats.append({
                "tag": tag,
                "pulls": arm.pulls,
                "taxa_acerto": f"{arm.taxa_acerto:.1%}",
                "taxa_erro_aluno": f"{arm.taxa_erro_aluno:.1%}",
                "peso_prova": f"{arm.peso_prova:.2f}",
                "prioridade": f"{arm.prioridade_base:.2f}",
                "questoes_disponiveis": arm.questoes_disponiveis,
            })

        return stats

    def ajustar_modo(self, modo: str):
        """
        Ajusta modo de drilling

        - balanceado: epsilon = 0.2
        - agressivo: epsilon = 0.1 (mais explotacao)
        - revisao: epsilon = 0.4 (mais exploracao de dominados)
        """
        if isinstance(self.bandit, EpsilonGreedyBandit):
            if modo == "agressivo":
                self.bandit.epsilon = 0.1
            elif modo == "revisao":
                self.bandit.epsilon = 0.4
            else:
                self.bandit.epsilon = 0.2

    def gerar_relatorio_completo(self) -> str:
        """Gera relatorio textual do sistema de drilling"""
        linhas = [
            "# Relatorio Predictive Drilling",
            f"\nInstituicao: {self.instituicao}",
            f"Algoritmo: {type(self.bandit).__name__}",
            f"Total de temas: {self.bandit.arm_count}",
            f"Total de selecoes: {self.bandit.total_pulls}",
            f"Sessoes realizadas: {len(self.historico_sessoes)}",
            "\n## Estatisticas por Tema\n",
            "| Tema | Pulls | Taxa Acerto | Peso Prova | Prioridade |",
            "|------|-------|-------------|------------|------------|",
        ]

        for stat in self.get_estatisticas_bracos()[:20]:
            linhas.append(
                f"| {stat['tag']} | {stat['pulls']} | {stat['taxa_acerto']} | "
                f"{stat['peso_prova']} | {stat['prioridade']} |"
            )

        return "\n".join(linhas)
