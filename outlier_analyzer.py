#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Outlier Analyzer - Análise Estatística de Documentos
=====================================================
Identificação de documentos atípicos usando 3 métodos estatísticos:
- Z-Score
- IQR (Interquartile Range)
- Modified Z-Score (robusto)

Funcionalidades:
- Análise de múltiplas métricas
- Identificação de documentos fora do padrão
- Preparação de datasets para IA
- Relatórios detalhados

Autor: Medical Exam Pipeline
Versão: 1.0.0
"""

import os
import json
import math
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, asdict
from collections import Counter

# Numerical Analysis
try:
    import numpy as np
except ImportError:
    np = None

try:
    from scipy import stats
except ImportError:
    stats = None

try:
    import pandas as pd
except ImportError:
    pd = None

# Progress & CLI
try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

try:
    from colorama import Fore, Style, init
    init(autoreset=True)
except ImportError:
    class Fore:
        GREEN = RED = YELLOW = CYAN = MAGENTA = BLUE = WHITE = ""
    class Style:
        RESET_ALL = BRIGHT = ""


@dataclass
class OutlierResult:
    """Resultado de análise de outlier para um documento"""
    filename: str
    metric: str
    value: float
    z_score: float
    is_outlier_zscore: bool
    is_outlier_iqr: bool
    is_outlier_modified_z: bool
    outlier_methods: List[str]
    severity: str  # 'low', 'medium', 'high'


@dataclass
class MetricStats:
    """Estatísticas de uma métrica"""
    name: str
    mean: float
    median: float
    std: float
    min: float
    max: float
    q1: float
    q3: float
    iqr: float
    mad: float  # Median Absolute Deviation


class OutlierAnalyzer:
    """
    Analisador de outliers com 3 métodos estatísticos.

    Métodos:
    - Z-Score: Baseado em desvio padrão (sensível a outliers extremos)
    - IQR: Baseado em quartis (robusto)
    - Modified Z-Score: Baseado em MAD (muito robusto)

    Exemplo de uso:
        analyzer = OutlierAnalyzer(output_dir="processed_docs/analysis")
        results = analyzer.analyze_documents(documents_data)
    """

    def __init__(
        self,
        output_dir: str = "processed_docs/analysis",
        zscore_threshold: float = 2.5,
        iqr_multiplier: float = 1.5,
        modified_z_threshold: float = 3.5,
        verbose: bool = True
    ):
        """
        Inicializa o analisador de outliers.

        Args:
            output_dir: Diretório para salvar resultados
            zscore_threshold: Limite para Z-Score (default: 2.5)
            iqr_multiplier: Multiplicador IQR (default: 1.5)
            modified_z_threshold: Limite para Modified Z-Score (default: 3.5)
            verbose: Exibir mensagens de progresso
        """
        self.output_dir = Path(output_dir)
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier = iqr_multiplier
        self.modified_z_threshold = modified_z_threshold
        self.verbose = verbose

        self.output_dir.mkdir(parents=True, exist_ok=True)

        if self.verbose:
            print(f"{Fore.CYAN}=== Outlier Analyzer Inicializado ==={Style.RESET_ALL}")
            print(f"  Z-Score threshold: {zscore_threshold}")
            print(f"  IQR multiplier: {iqr_multiplier}")
            print(f"  Modified Z threshold: {modified_z_threshold}")
            print()

    def _calculate_stats(self, values: List[float], name: str) -> MetricStats:
        """Calcula estatísticas básicas para uma métrica"""
        if not values:
            return None

        sorted_values = sorted(values)
        n = len(sorted_values)

        # Cálculos básicos
        mean = sum(values) / n
        median = sorted_values[n // 2] if n % 2 else (sorted_values[n//2 - 1] + sorted_values[n//2]) / 2

        variance = sum((x - mean) ** 2 for x in values) / n
        std = math.sqrt(variance)

        # Quartis
        q1_idx = n // 4
        q3_idx = (3 * n) // 4
        q1 = sorted_values[q1_idx]
        q3 = sorted_values[q3_idx]
        iqr = q3 - q1

        # MAD (Median Absolute Deviation)
        abs_deviations = sorted([abs(x - median) for x in values])
        mad = abs_deviations[len(abs_deviations) // 2]

        return MetricStats(
            name=name,
            mean=mean,
            median=median,
            std=std,
            min=min(values),
            max=max(values),
            q1=q1,
            q3=q3,
            iqr=iqr,
            mad=mad
        )

    def _is_outlier_zscore(self, value: float, mean: float, std: float) -> Tuple[bool, float]:
        """Verifica outlier pelo método Z-Score"""
        if std == 0:
            return False, 0.0

        z_score = (value - mean) / std
        is_outlier = abs(z_score) > self.zscore_threshold

        return is_outlier, z_score

    def _is_outlier_iqr(self, value: float, q1: float, q3: float, iqr: float) -> bool:
        """Verifica outlier pelo método IQR"""
        lower_bound = q1 - (self.iqr_multiplier * iqr)
        upper_bound = q3 + (self.iqr_multiplier * iqr)

        return value < lower_bound or value > upper_bound

    def _is_outlier_modified_z(self, value: float, median: float, mad: float) -> bool:
        """Verifica outlier pelo método Modified Z-Score (usando MAD)"""
        if mad == 0:
            return False

        # Fator de consistência para distribuição normal
        k = 1.4826
        modified_z = (value - median) / (k * mad)

        return abs(modified_z) > self.modified_z_threshold

    def _determine_severity(self, outlier_methods: List[str]) -> str:
        """Determina severidade baseada em quantos métodos detectaram outlier"""
        count = len(outlier_methods)
        if count == 3:
            return "high"
        elif count == 2:
            return "medium"
        elif count == 1:
            return "low"
        return "none"

    def analyze_documents(
        self,
        documents: List[Dict[str, Any]],
        metrics: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Analisa documentos em busca de outliers.

        Args:
            documents: Lista de dicionários com dados dos documentos
                Esperado: filename, total_words, total_pages, total_chars, etc.
            metrics: Métricas para analisar (default: ['total_words', 'total_pages'])

        Returns:
            Dicionário com resultados da análise
        """
        if not documents:
            print(f"{Fore.YELLOW}Nenhum documento para analisar{Style.RESET_ALL}")
            return {}

        # Métricas padrão
        if metrics is None:
            metrics = ["total_words", "total_pages", "total_chars"]

        # Filtrar métricas disponíveis
        available_metrics = []
        for m in metrics:
            if all(m in doc for doc in documents):
                available_metrics.append(m)
            elif self.verbose:
                print(f"{Fore.YELLOW}Métrica '{m}' não encontrada em todos os documentos{Style.RESET_ALL}")

        if not available_metrics:
            print(f"{Fore.RED}Nenhuma métrica válida para análise{Style.RESET_ALL}")
            return {}

        if self.verbose:
            print(f"{Fore.CYAN}Analisando {len(documents)} documentos...{Style.RESET_ALL}")
            print(f"Métricas: {available_metrics}\n")

        # Calcular estatísticas para cada métrica
        all_stats = {}
        for metric in available_metrics:
            values = [float(doc[metric]) for doc in documents]
            all_stats[metric] = self._calculate_stats(values, metric)

        # Analisar cada documento
        all_results = []
        outliers_found = {m: [] for m in available_metrics}

        for doc in tqdm(documents, desc="Analisando outliers", disable=not self.verbose):
            filename = doc.get("filename", "unknown")

            for metric in available_metrics:
                value = float(doc[metric])
                stats_obj = all_stats[metric]

                # Aplicar os 3 métodos
                is_zscore, z_score = self._is_outlier_zscore(
                    value, stats_obj.mean, stats_obj.std
                )
                is_iqr = self._is_outlier_iqr(
                    value, stats_obj.q1, stats_obj.q3, stats_obj.iqr
                )
                is_modified_z = self._is_outlier_modified_z(
                    value, stats_obj.median, stats_obj.mad
                )

                # Determinar métodos que detectaram
                methods = []
                if is_zscore:
                    methods.append("Z-Score")
                if is_iqr:
                    methods.append("IQR")
                if is_modified_z:
                    methods.append("Modified Z-Score")

                severity = self._determine_severity(methods)

                result = OutlierResult(
                    filename=filename,
                    metric=metric,
                    value=value,
                    z_score=z_score,
                    is_outlier_zscore=is_zscore,
                    is_outlier_iqr=is_iqr,
                    is_outlier_modified_z=is_modified_z,
                    outlier_methods=methods,
                    severity=severity
                )

                all_results.append(result)

                if methods:
                    outliers_found[metric].append(result)

        # Compilar resultados
        analysis_results = {
            "timestamp": datetime.now().isoformat(),
            "total_documents": len(documents),
            "metrics_analyzed": available_metrics,
            "statistics": {m: asdict(s) for m, s in all_stats.items()},
            "thresholds": {
                "zscore": self.zscore_threshold,
                "iqr_multiplier": self.iqr_multiplier,
                "modified_z": self.modified_z_threshold
            },
            "outliers_by_metric": {
                m: [asdict(r) for r in results]
                for m, results in outliers_found.items()
            },
            "summary": {
                "total_outliers_found": sum(len(v) for v in outliers_found.values()),
                "outliers_per_metric": {m: len(v) for m, v in outliers_found.items()},
                "documents_with_outliers": len(set(
                    r.filename for results in outliers_found.values() for r in results
                ))
            }
        }

        # Salvar resultados
        self._save_results(analysis_results, outliers_found)

        return analysis_results

    def _save_results(
        self,
        analysis_results: Dict[str, Any],
        outliers_found: Dict[str, List[OutlierResult]]
    ):
        """Salva resultados da análise"""
        # Salvar JSON completo
        json_file = self.output_dir / "outlier_analysis.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(analysis_results, f, ensure_ascii=False, indent=2)

        # Gerar relatório de texto
        report_file = self.output_dir / "outlier_report.txt"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("RELATÓRIO DE ANÁLISE DE OUTLIERS\n")
            f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")

            f.write("CONFIGURAÇÃO\n")
            f.write("-" * 40 + "\n")
            f.write(f"Z-Score threshold: {self.zscore_threshold}\n")
            f.write(f"IQR multiplier: {self.iqr_multiplier}\n")
            f.write(f"Modified Z-Score threshold: {self.modified_z_threshold}\n\n")

            f.write("RESUMO\n")
            f.write("-" * 40 + "\n")
            summary = analysis_results["summary"]
            f.write(f"Total de documentos: {analysis_results['total_documents']}\n")
            f.write(f"Documentos com outliers: {summary['documents_with_outliers']}\n")
            f.write(f"Total de outliers encontrados: {summary['total_outliers_found']}\n\n")

            f.write("ESTATÍSTICAS POR MÉTRICA\n")
            f.write("-" * 40 + "\n")
            for metric, stats_dict in analysis_results["statistics"].items():
                f.write(f"\n{metric.upper()}\n")
                f.write(f"  Média: {stats_dict['mean']:.2f}\n")
                f.write(f"  Mediana: {stats_dict['median']:.2f}\n")
                f.write(f"  Desvio Padrão: {stats_dict['std']:.2f}\n")
                f.write(f"  Mín/Máx: {stats_dict['min']:.0f} / {stats_dict['max']:.0f}\n")
                f.write(f"  Q1/Q3: {stats_dict['q1']:.0f} / {stats_dict['q3']:.0f}\n")
                f.write(f"  IQR: {stats_dict['iqr']:.2f}\n")
                f.write(f"  Outliers encontrados: {summary['outliers_per_metric'].get(metric, 0)}\n")

            f.write("\n\nOUTLIERS IDENTIFICADOS\n")
            f.write("-" * 40 + "\n")

            for metric, results in outliers_found.items():
                if not results:
                    continue

                f.write(f"\n{metric.upper()}\n")

                # Ordenar por severidade
                sorted_results = sorted(
                    results,
                    key=lambda x: (
                        {"high": 0, "medium": 1, "low": 2}.get(x.severity, 3),
                        -abs(x.z_score)
                    )
                )

                for r in sorted_results:
                    severity_symbol = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(r.severity, "⚪")
                    f.write(f"\n  {severity_symbol} {r.filename}\n")
                    f.write(f"     Valor: {r.value:.0f}\n")
                    f.write(f"     Z-Score: {r.z_score:.2f}\n")
                    f.write(f"     Métodos: {', '.join(r.outlier_methods)}\n")
                    f.write(f"     Severidade: {r.severity}\n")

        if self.verbose:
            print(f"\n{Fore.GREEN}Relatório salvo em: {report_file}{Style.RESET_ALL}")
            print(f"{Fore.GREEN}Dados JSON em: {json_file}{Style.RESET_ALL}")

    def prepare_ai_dataset(
        self,
        documents: List[Dict[str, Any]],
        analysis_results: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Prepara dataset otimizado para treinamento/análise de IA.

        Args:
            documents: Lista de documentos processados
            analysis_results: Resultados da análise de outliers (opcional)

        Returns:
            Dataset estruturado para IA
        """
        if self.verbose:
            print(f"{Fore.CYAN}Preparando dataset para IA...{Style.RESET_ALL}")

        # Identificar documentos outliers
        outlier_files = set()
        if analysis_results:
            for metric_outliers in analysis_results.get("outliers_by_metric", {}).values():
                for outlier in metric_outliers:
                    outlier_files.add(outlier["filename"])

        # Estruturar dataset
        dataset = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_documents": len(documents),
                "outliers_excluded": len(outlier_files),
                "documents_included": len(documents) - len(outlier_files),
                "version": "1.0"
            },
            "documents": [],
            "outliers": [],
            "statistics": analysis_results.get("statistics", {}) if analysis_results else {}
        }

        for doc in documents:
            filename = doc.get("filename", "unknown")

            # Estrutura para IA
            doc_entry = {
                "id": doc.get("md5_hash", filename),
                "filename": filename,
                "text": doc.get("full_text", ""),
                "metrics": {
                    "pages": doc.get("total_pages", 0),
                    "words": doc.get("total_words", 0),
                    "chars": doc.get("total_chars", 0)
                },
                "is_outlier": filename in outlier_files
            }

            if filename in outlier_files:
                dataset["outliers"].append(doc_entry)
            else:
                dataset["documents"].append(doc_entry)

        # Salvar dataset
        dataset_file = self.output_dir / "ai_training_dataset.json"
        with open(dataset_file, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        # Gerar prompts prontos para IA
        prompts = self._generate_ai_prompts(dataset)

        prompts_file = self.output_dir / "ai_prompts_ready.json"
        with open(prompts_file, "w", encoding="utf-8") as f:
            json.dump(prompts, f, ensure_ascii=False, indent=2)

        if self.verbose:
            print(f"{Fore.GREEN}Dataset salvo em: {dataset_file}{Style.RESET_ALL}")
            print(f"{Fore.GREEN}Prompts IA em: {prompts_file}{Style.RESET_ALL}")

        return dataset

    def _generate_ai_prompts(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """Gera prompts prontos para uso com IA"""
        prompts = {
            "analysis_prompt": """Analise os seguintes documentos de provas médicas e identifique:
1. Tópicos mais cobrados
2. Padrões de questões
3. Nível de dificuldade estimado
4. Recomendações de estudo

Documentos para análise:
{documents}""",

            "summary_prompt": """Resuma os principais pontos dos seguintes documentos de residência médica:

{documents}

Forneça:
- Principais temas abordados
- Conceitos mais frequentes
- Áreas que merecem mais atenção""",

            "comparison_prompt": """Compare os seguintes documentos e identifique:
- Similaridades temáticas
- Diferenças de abordagem
- Evolução de temas ao longo do tempo

Documentos:
{documents}""",

            "metadata": {
                "total_documents": dataset["metadata"]["documents_included"],
                "generated_at": datetime.now().isoformat()
            }
        }

        return prompts


def main():
    """Função principal para execução via linha de comando"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Analisador de Outliers para documentos processados",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python outlier_analyzer.py processed_docs/metadata/
  python outlier_analyzer.py data/ --zscore 3.0
  python outlier_analyzer.py data/ --prepare-ai
        """
    )

    parser.add_argument(
        "input",
        help="Diretório com arquivos JSON de metadados"
    )
    parser.add_argument(
        "-o", "--output",
        default="processed_docs/analysis",
        help="Diretório de saída (default: processed_docs/analysis)"
    )
    parser.add_argument(
        "--zscore",
        type=float,
        default=2.5,
        help="Threshold Z-Score (default: 2.5)"
    )
    parser.add_argument(
        "--iqr",
        type=float,
        default=1.5,
        help="Multiplicador IQR (default: 1.5)"
    )
    parser.add_argument(
        "--prepare-ai",
        action="store_true",
        help="Preparar dataset para IA"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Modo silencioso"
    )

    args = parser.parse_args()

    # Carregar documentos dos metadados
    input_path = Path(args.input)
    documents = []

    if input_path.is_dir():
        for json_file in input_path.glob("*.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    doc = json.load(f)
                    documents.append(doc)
            except Exception as e:
                if not args.quiet:
                    print(f"Erro ao carregar {json_file}: {e}")

    if not documents:
        print(f"{Fore.RED}Nenhum documento encontrado em: {args.input}{Style.RESET_ALL}")
        return

    # Analisar
    analyzer = OutlierAnalyzer(
        output_dir=args.output,
        zscore_threshold=args.zscore,
        iqr_multiplier=args.iqr,
        verbose=not args.quiet
    )

    results = analyzer.analyze_documents(documents)

    if args.prepare_ai:
        analyzer.prepare_ai_dataset(documents, results)


if __name__ == "__main__":
    main()
