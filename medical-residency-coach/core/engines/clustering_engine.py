"""
Engine de Clustering K-Means - Blocos de Estudo Inteligentes
============================================================

O clustering agrupa questoes que sao estatisticamente vizinhas,
mesmo que nao parecam relacionadas a primeira vista.

Em vez de estudar "Gastro", o aluno estuda o Cluster 3:
"Abdome Agudo Inflamatorio + Sepse + Antibioticoterapia"

Isso permite:
1. Criar blocos de estudo mais eficientes
2. Identificar conexoes nao obvias entre temas
3. Otimizar o tempo de estudo
"""

from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import defaultdict
import random
import math

from ..models.question import Question
from ..models.study_block import ClusterInfo, StudyBlock


@dataclass
class VectorizedQuestion:
    """Questao representada como vetor para clustering"""

    question_id: str
    tags: List[str]
    vector: List[float] = field(default_factory=list)
    cluster_id: int = -1


class ClusteringEngine:
    """
    Motor de Clustering K-Means

    Implementacao pura Python (sem dependencias externas)
    para prototipo de 90 dias.

    Fluxo:
    1. Vetoriza questoes usando bag-of-words das tags
    2. Aplica K-Means para agrupar questoes similares
    3. Gera blocos de estudo a partir dos clusters
    """

    def __init__(self, n_clusters: int = 10, max_iterations: int = 100, random_seed: int = 42):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.random_seed = random_seed

        self.vocabulary: List[str] = []  # Lista de todas as tags unicas
        self.vocab_index: Dict[str, int] = {}  # tag -> indice

        self.questions: List[VectorizedQuestion] = []
        self.centroids: List[List[float]] = []
        self.clusters: Dict[int, List[VectorizedQuestion]] = {}

        self.inertia: float = 0.0  # Soma das distancias ao centroide
        self.is_fitted: bool = False

    def _build_vocabulary(self, questoes: List[Question]) -> None:
        """Constroi vocabulario de todas as tags"""
        all_tags: Set[str] = set()

        for q in questoes:
            all_tags.update(q.tags)

        self.vocabulary = sorted(list(all_tags))
        self.vocab_index = {tag: i for i, tag in enumerate(self.vocabulary)}

    def _vectorize_question(self, questao: Question) -> VectorizedQuestion:
        """
        Converte questao para vetor (bag-of-words)

        Cada posicao do vetor representa uma tag.
        Valor 1 se a tag esta presente, 0 se ausente.
        """
        vector = [0.0] * len(self.vocabulary)

        for tag in questao.tags:
            if tag in self.vocab_index:
                vector[self.vocab_index[tag]] = 1.0

        return VectorizedQuestion(
            question_id=questao.id,
            tags=questao.tags,
            vector=vector
        )

    def _euclidean_distance(self, v1: List[float], v2: List[float]) -> float:
        """Calcula distancia euclidiana entre dois vetores"""
        if len(v1) != len(v2):
            return float('inf')

        return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """
        Calcula similaridade de cosseno entre dois vetores

        Mais apropriada para vetores esparsos (bag-of-words)
        """
        if len(v1) != len(v2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a ** 2 for a in v1))
        norm2 = math.sqrt(sum(b ** 2 for b in v2))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _cosine_distance(self, v1: List[float], v2: List[float]) -> float:
        """Distancia de cosseno (1 - similaridade)"""
        return 1 - self._cosine_similarity(v1, v2)

    def _find_nearest_centroid(self, vector: List[float]) -> Tuple[int, float]:
        """Encontra centroide mais proximo de um vetor"""
        min_distance = float('inf')
        nearest_cluster = 0

        for i, centroid in enumerate(self.centroids):
            distance = self._cosine_distance(vector, centroid)
            if distance < min_distance:
                min_distance = distance
                nearest_cluster = i

        return nearest_cluster, min_distance

    def _calculate_centroid(self, vectors: List[List[float]]) -> List[float]:
        """Calcula centroide (media) de um conjunto de vetores"""
        if not vectors:
            return [0.0] * len(self.vocabulary)

        n_vectors = len(vectors)
        n_dims = len(vectors[0])

        centroid = [0.0] * n_dims

        for vector in vectors:
            for i, val in enumerate(vector):
                centroid[i] += val

        return [c / n_vectors for c in centroid]

    def _initialize_centroids_kmeans_plusplus(self) -> None:
        """
        Inicializa centroides usando K-Means++

        Melhor que inicializacao aleatoria pura.
        """
        random.seed(self.random_seed)

        if not self.questions:
            return

        # Primeiro centroide: aleatorio
        first_idx = random.randint(0, len(self.questions) - 1)
        self.centroids = [self.questions[first_idx].vector.copy()]

        # Demais centroides: proporcional a distancia ao mais proximo
        for _ in range(1, self.n_clusters):
            distances = []

            for q in self.questions:
                min_dist = min(
                    self._cosine_distance(q.vector, c)
                    for c in self.centroids
                )
                distances.append(min_dist ** 2)  # Quadrado da distancia

            # Soma total para normalizacao
            total_dist = sum(distances)
            if total_dist == 0:
                # Todos os pontos ja sao centroides, escolhe aleatorio
                idx = random.randint(0, len(self.questions) - 1)
            else:
                # Escolhe proporcional a distancia
                threshold = random.random() * total_dist
                cumulative = 0
                idx = 0
                for i, d in enumerate(distances):
                    cumulative += d
                    if cumulative >= threshold:
                        idx = i
                        break

            self.centroids.append(self.questions[idx].vector.copy())

    def fit(self, questoes: List[Question]) -> "ClusteringEngine":
        """
        Executa o algoritmo K-Means

        Args:
            questoes: Lista de questoes para clusterizar

        Returns:
            self (para encadeamento)
        """
        if not questoes:
            return self

        # 1. Constroi vocabulario
        self._build_vocabulary(questoes)

        # 2. Vetoriza questoes
        self.questions = [self._vectorize_question(q) for q in questoes]

        # Ajusta n_clusters se temos poucas questoes
        self.n_clusters = min(self.n_clusters, len(self.questions))

        if self.n_clusters == 0:
            return self

        # 3. Inicializa centroides (K-Means++)
        self._initialize_centroids_kmeans_plusplus()

        # 4. Iteracoes do K-Means
        for iteration in range(self.max_iterations):
            # Assign: atribui cada questao ao centroide mais proximo
            old_assignments = [q.cluster_id for q in self.questions]

            for q in self.questions:
                cluster_id, _ = self._find_nearest_centroid(q.vector)
                q.cluster_id = cluster_id

            # Verifica convergencia
            new_assignments = [q.cluster_id for q in self.questions]
            if old_assignments == new_assignments:
                break

            # Update: recalcula centroides
            self.clusters = defaultdict(list)
            for q in self.questions:
                self.clusters[q.cluster_id].append(q)

            for cluster_id in range(self.n_clusters):
                if cluster_id in self.clusters:
                    vectors = [q.vector for q in self.clusters[cluster_id]]
                    self.centroids[cluster_id] = self._calculate_centroid(vectors)

        # 5. Calcula inertia final
        self.inertia = 0.0
        for q in self.questions:
            _, dist = self._find_nearest_centroid(q.vector)
            self.inertia += dist ** 2

        # Atualiza clusters finais
        self.clusters = defaultdict(list)
        for q in self.questions:
            self.clusters[q.cluster_id].append(q)

        self.is_fitted = True
        return self

    def get_cluster_tags(self, cluster_id: int) -> List[Tuple[str, int]]:
        """
        Retorna tags mais frequentes em um cluster

        Returns: [(tag, frequencia), ...] ordenado por frequencia
        """
        if cluster_id not in self.clusters:
            return []

        tag_counts: Dict[str, int] = defaultdict(int)

        for q in self.clusters[cluster_id]:
            for tag in q.tags:
                tag_counts[tag] += 1

        return sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)

    def get_cluster_info(self, cluster_id: int) -> ClusterInfo:
        """Gera informacoes detalhadas sobre um cluster"""
        if cluster_id not in self.clusters:
            return ClusterInfo(cluster_id=cluster_id, nome_sugerido="Cluster Vazio")

        questoes = self.clusters[cluster_id]
        top_tags = self.get_cluster_tags(cluster_id)

        # Gera nome sugerido baseado nas top 3 tags
        if top_tags:
            nome = " + ".join([tag for tag, _ in top_tags[:3]])
        else:
            nome = f"Cluster {cluster_id}"

        return ClusterInfo(
            cluster_id=cluster_id,
            nome_sugerido=nome,
            tags=[tag for tag, _ in top_tags[:10]],
            centroid=self.centroids[cluster_id] if cluster_id < len(self.centroids) else None,
            questao_ids=[q.question_id for q in questoes],
            total_questoes=len(questoes),
        )

    def get_all_clusters_info(self) -> List[ClusterInfo]:
        """Retorna informacoes de todos os clusters"""
        return [
            self.get_cluster_info(i)
            for i in range(self.n_clusters)
            if i in self.clusters and self.clusters[i]
        ]

    def gerar_blocos_estudo(
        self,
        pesos_instituicao: Optional[Dict[str, float]] = None
    ) -> List[StudyBlock]:
        """
        Gera blocos de estudo a partir dos clusters

        Cada cluster vira um bloco de estudo otimizado.
        """
        blocos = []
        pesos = pesos_instituicao or {}

        for cluster_info in self.get_all_clusters_info():
            if cluster_info.total_questoes < 3:  # Minimo de questoes
                continue

            # Calcula dificuldade estimada baseado no peso das tags
            peso_medio = sum(
                pesos.get(tag, 0.5)
                for tag in cluster_info.tags[:5]
            ) / max(1, min(5, len(cluster_info.tags)))

            # Tempo estimado: 2 min por questao
            tempo_estimado = cluster_info.total_questoes * 2

            bloco = StudyBlock(
                id=f"bloco_{cluster_info.cluster_id}",
                nome=cluster_info.nome_sugerido,
                descricao=f"Bloco de estudo gerado por clustering. Agrupa {cluster_info.total_questoes} questoes com temas relacionados.",
                tipo="cluster",
                tags_principais=cluster_info.tags[:5],
                tags_secundarias=cluster_info.tags[5:10],
                questao_ids=cluster_info.questao_ids,
                cluster_info=cluster_info,
                tempo_estimado_minutos=min(60, tempo_estimado),
                dificuldade_estimada=peso_medio,
            )

            blocos.append(bloco)

        # Ordena por quantidade de questoes (maior primeiro)
        return sorted(blocos, key=lambda b: len(b.questao_ids), reverse=True)

    def predict(self, questao: Question) -> int:
        """
        Prediz o cluster de uma nova questao

        Retorna: cluster_id
        """
        if not self.is_fitted:
            raise ValueError("Engine nao foi treinado. Chame fit() primeiro.")

        vec_q = self._vectorize_question(questao)
        cluster_id, _ = self._find_nearest_centroid(vec_q.vector)
        return cluster_id

    def find_similar_questions(
        self,
        questao: Question,
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Encontra questoes mais similares a uma questao dada

        Retorna: [(question_id, similaridade), ...]
        """
        if not self.is_fitted:
            raise ValueError("Engine nao foi treinado. Chame fit() primeiro.")

        vec_q = self._vectorize_question(questao)

        similares = []
        for q in self.questions:
            if q.question_id == questao.id:
                continue
            sim = self._cosine_similarity(vec_q.vector, q.vector)
            similares.append((q.question_id, sim))

        return sorted(similares, key=lambda x: x[1], reverse=True)[:top_n]

    def elbow_analysis(
        self,
        questoes: List[Question],
        k_range: range = range(2, 15)
    ) -> Dict[int, float]:
        """
        Analise do cotovelo para determinar numero otimo de clusters

        Retorna: {k: inertia} para cada k testado
        """
        results = {}

        for k in k_range:
            engine = ClusteringEngine(n_clusters=k, random_seed=self.random_seed)
            engine.fit(questoes)
            results[k] = engine.inertia

        return results

    def silhouette_score(self) -> float:
        """
        Calcula silhouette score medio (qualidade do clustering)

        Score entre -1 e 1:
        - Proximo de 1: clusters bem definidos
        - Proximo de 0: clusters sobrepostos
        - Negativo: questoes no cluster errado
        """
        if not self.is_fitted or len(self.questions) < 2:
            return 0.0

        scores = []

        for q in self.questions:
            # a = distancia media para questoes do mesmo cluster
            same_cluster = [
                other for other in self.clusters.get(q.cluster_id, [])
                if other.question_id != q.question_id
            ]

            if not same_cluster:
                scores.append(0.0)
                continue

            a = sum(
                self._cosine_distance(q.vector, other.vector)
                for other in same_cluster
            ) / len(same_cluster)

            # b = menor distancia media para outro cluster
            b = float('inf')
            for cluster_id, cluster_questions in self.clusters.items():
                if cluster_id == q.cluster_id:
                    continue
                if not cluster_questions:
                    continue

                avg_dist = sum(
                    self._cosine_distance(q.vector, other.vector)
                    for other in cluster_questions
                ) / len(cluster_questions)

                b = min(b, avg_dist)

            if b == float('inf'):
                b = a

            # Silhouette para esta questao
            if max(a, b) == 0:
                s = 0.0
            else:
                s = (b - a) / max(a, b)

            scores.append(s)

        return sum(scores) / len(scores) if scores else 0.0

    def gerar_relatorio(self) -> str:
        """Gera relatorio textual do clustering"""
        if not self.is_fitted:
            return "Engine nao treinado."

        linhas = [
            "# Relatorio de Clustering K-Means",
            f"\nNumero de clusters: {self.n_clusters}",
            f"Total de questoes: {len(self.questions)}",
            f"Vocabulario (tags unicas): {len(self.vocabulary)}",
            f"Inertia: {self.inertia:.2f}",
            f"Silhouette Score: {self.silhouette_score():.3f}",
            "\n## Clusters Identificados\n",
        ]

        for cluster_info in self.get_all_clusters_info():
            tags_str = ", ".join(cluster_info.tags[:5])
            linhas.append(f"### Cluster {cluster_info.cluster_id}: {cluster_info.nome_sugerido}")
            linhas.append(f"- Questoes: {cluster_info.total_questoes}")
            linhas.append(f"- Tags principais: {tags_str}")
            linhas.append("")

        return "\n".join(linhas)
