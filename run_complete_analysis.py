#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run Complete Analysis - Pipeline Completo Automático
=====================================================
Script principal que executa todo o pipeline de análise:
1. Processamento de PDFs (extração + OCR)
2. Análise de outliers
3. Análise médica especializada
4. Preparação de datasets para IA
5. Geração de relatórios consolidados

COMECE POR AQUI!

Autor: Medical Exam Pipeline
Versão: 1.0.0
"""

import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

# Verificar dependências básicas
try:
    from colorama import Fore, Style, init
    init(autoreset=True)
except ImportError:
    class Fore:
        GREEN = RED = YELLOW = CYAN = MAGENTA = BLUE = WHITE = ""
    class Style:
        RESET_ALL = BRIGHT = ""

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x


def print_banner():
    """Exibe banner do pipeline"""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   {Fore.WHITE}██████╗ ██████╗ ███████╗    ██████╗ ██╗██████╗ ███████╗{Fore.CYAN}       ║
║   {Fore.WHITE}██╔══██╗██╔══██╗██╔════╝    ██╔══██╗██║██╔══██╗██╔════╝{Fore.CYAN}       ║
║   {Fore.WHITE}██████╔╝██║  ██║█████╗█████╗██████╔╝██║██████╔╝█████╗{Fore.CYAN}         ║
║   {Fore.WHITE}██╔═══╝ ██║  ██║██╔══╝╚════╝██╔═══╝ ██║██╔═══╝ ██╔══╝{Fore.CYAN}         ║
║   {Fore.WHITE}██║     ██████╔╝██║         ██║     ██║██║     ███████╗{Fore.CYAN}       ║
║   {Fore.WHITE}╚═╝     ╚═════╝ ╚═╝         ╚═╝     ╚═╝╚═╝     ╚══════╝{Fore.CYAN}       ║
║                                                                  ║
║   {Fore.GREEN}Medical Exam Analysis Pipeline v1.0{Fore.CYAN}                          ║
║   {Fore.WHITE}Processamento → Análise → IA{Fore.CYAN}                                 ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
{Style.RESET_ALL}"""
    print(banner)


def check_dependencies() -> Dict[str, bool]:
    """Verifica dependências do sistema"""
    deps = {
        "PyPDF2": False,
        "pdfplumber": False,
        "pytesseract": False,
        "pdf2image": False,
        "PIL": False,
        "numpy": False,
        "pandas": False,
        "scipy": False,
        "nltk": False,
        "tqdm": False,
        "colorama": True  # Já verificado acima
    }

    try:
        import PyPDF2
        deps["PyPDF2"] = True
    except ImportError:
        pass

    try:
        import pdfplumber
        deps["pdfplumber"] = True
    except ImportError:
        pass

    try:
        import pytesseract
        deps["pytesseract"] = True
    except ImportError:
        pass

    try:
        from pdf2image import convert_from_path
        deps["pdf2image"] = True
    except ImportError:
        pass

    try:
        from PIL import Image
        deps["PIL"] = True
    except ImportError:
        pass

    try:
        import numpy
        deps["numpy"] = True
    except ImportError:
        pass

    try:
        import pandas
        deps["pandas"] = True
    except ImportError:
        pass

    try:
        import scipy
        deps["scipy"] = True
    except ImportError:
        pass

    try:
        import nltk
        deps["nltk"] = True
    except ImportError:
        pass

    try:
        from tqdm import tqdm
        deps["tqdm"] = True
    except ImportError:
        pass

    return deps


def check_system_tools() -> Dict[str, bool]:
    """Verifica ferramentas do sistema"""
    tools = {"tesseract": False, "poppler": False}

    # Verificar Tesseract
    tesseract_check = os.system("tesseract --version > /dev/null 2>&1")
    tools["tesseract"] = tesseract_check == 0

    # Verificar Poppler (pdftotext ou pdftoppm)
    poppler_check = os.system("pdftoppm -v > /dev/null 2>&1")
    tools["poppler"] = poppler_check == 0

    return tools


def print_status(deps: Dict[str, bool], tools: Dict[str, bool]):
    """Exibe status das dependências"""
    print(f"\n{Fore.CYAN}Verificando dependências...{Style.RESET_ALL}\n")

    print(f"{Fore.WHITE}Bibliotecas Python:{Style.RESET_ALL}")
    for name, installed in deps.items():
        status = f"{Fore.GREEN}✓{Style.RESET_ALL}" if installed else f"{Fore.RED}✗{Style.RESET_ALL}"
        print(f"  {status} {name}")

    print(f"\n{Fore.WHITE}Ferramentas do Sistema:{Style.RESET_ALL}")
    for name, installed in tools.items():
        status = f"{Fore.GREEN}✓{Style.RESET_ALL}" if installed else f"{Fore.YELLOW}○{Style.RESET_ALL}"
        extra = "" if installed else " (opcional para OCR)"
        print(f"  {status} {name}{extra}")

    # Verificar se pode continuar
    essential = ["PyPDF2", "pdfplumber"]
    missing_essential = [d for d in essential if not deps.get(d, False)]

    if missing_essential:
        print(f"\n{Fore.RED}Dependências essenciais faltando: {', '.join(missing_essential)}{Style.RESET_ALL}")
        print(f"Execute: pip install -r requirements.txt")
        return False

    return True


class CompletePipeline:
    """
    Pipeline completo de análise de documentos.

    Executa todas as etapas:
    1. Processamento de PDFs
    2. Análise de outliers
    3. Análise médica
    4. Preparação para IA
    5. Relatórios consolidados
    """

    def __init__(
        self,
        input_dir: str = "pdfs",
        output_dir: str = "processed_docs",
        enable_ocr: bool = True,
        enable_medical: bool = True,
        verbose: bool = True
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.enable_ocr = enable_ocr
        self.enable_medical = enable_medical
        self.verbose = verbose

        self.start_time = None
        self.results = {}

    def run(self) -> Dict[str, Any]:
        """Executa o pipeline completo"""
        self.start_time = datetime.now()

        print(f"\n{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  INICIANDO PIPELINE DE ANÁLISE{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}\n")

        # Verificar diretório de entrada
        if not self._check_input():
            return None

        # Etapa 1: Processamento de PDFs
        processed_docs = self._step1_process_pdfs()
        if not processed_docs:
            return None

        # Etapa 2: Análise de outliers
        outlier_results = self._step2_analyze_outliers(processed_docs)

        # Etapa 3: Análise médica (se habilitada)
        medical_results = None
        if self.enable_medical:
            medical_results = self._step3_medical_analysis()

        # Etapa 4: Preparar dataset para IA
        ai_dataset = self._step4_prepare_ai_dataset(processed_docs, outlier_results)

        # Etapa 5: Gerar relatório final
        self._step5_generate_final_report(
            processed_docs, outlier_results, medical_results, ai_dataset
        )

        # Resumo final
        self._print_summary()

        return self.results

    def _check_input(self) -> bool:
        """Verifica diretório de entrada"""
        if not self.input_dir.exists():
            print(f"{Fore.YELLOW}Criando diretório de entrada: {self.input_dir}{Style.RESET_ALL}")
            self.input_dir.mkdir(parents=True)
            print(f"\n{Fore.CYAN}Adicione seus PDFs ao diretório '{self.input_dir}' e execute novamente.{Style.RESET_ALL}")
            return False

        pdf_files = list(self.input_dir.glob("*.pdf"))
        if not pdf_files:
            print(f"{Fore.YELLOW}Nenhum PDF encontrado em: {self.input_dir}{Style.RESET_ALL}")
            print(f"\nCopie suas provas/documentos para o diretório e execute novamente.")
            return False

        print(f"{Fore.GREEN}Encontrados {len(pdf_files)} PDFs para processar{Style.RESET_ALL}")
        self.results["total_pdfs"] = len(pdf_files)

        return True

    def _step1_process_pdfs(self) -> List[Dict[str, Any]]:
        """Etapa 1: Processamento de PDFs"""
        print(f"\n{Fore.CYAN}[1/5] Processando PDFs...{Style.RESET_ALL}")
        print("-" * 40)

        try:
            from pdf_processor import PDFProcessor

            processor = PDFProcessor(
                output_dir=str(self.output_dir),
                enable_ocr=self.enable_ocr,
                verbose=self.verbose
            )

            results = processor.process_directory(str(self.input_dir))

            processed_docs = []
            for r in results:
                processed_docs.append({
                    "filename": r.filename,
                    "filepath": r.filepath,
                    "full_text": r.full_text,
                    "total_words": r.total_words,
                    "total_pages": r.total_pages,
                    "total_chars": r.total_chars,
                    "md5_hash": r.md5_hash,
                    "extraction_summary": r.extraction_summary,
                    "processing_time": r.processing_time
                })

            self.results["processed_docs"] = len(processed_docs)
            self.results["total_pages"] = sum(d["total_pages"] for d in processed_docs)
            self.results["total_words"] = sum(d["total_words"] for d in processed_docs)

            print(f"\n{Fore.GREEN}✓ {len(processed_docs)} documentos processados{Style.RESET_ALL}")
            return processed_docs

        except ImportError:
            print(f"{Fore.RED}Erro: pdf_processor.py não encontrado{Style.RESET_ALL}")
            return None
        except Exception as e:
            print(f"{Fore.RED}Erro no processamento: {e}{Style.RESET_ALL}")
            return None

    def _step2_analyze_outliers(self, documents: List[Dict]) -> Optional[Dict]:
        """Etapa 2: Análise de outliers"""
        print(f"\n{Fore.CYAN}[2/5] Analisando outliers...{Style.RESET_ALL}")
        print("-" * 40)

        try:
            from outlier_analyzer import OutlierAnalyzer

            analyzer = OutlierAnalyzer(
                output_dir=str(self.output_dir / "analysis"),
                verbose=self.verbose
            )

            results = analyzer.analyze_documents(documents)

            if results:
                summary = results.get("summary", {})
                self.results["outliers_found"] = summary.get("total_outliers_found", 0)
                self.results["docs_with_outliers"] = summary.get("documents_with_outliers", 0)

                print(f"\n{Fore.GREEN}✓ Análise de outliers concluída{Style.RESET_ALL}")
                print(f"  Outliers encontrados: {self.results['outliers_found']}")

            return results

        except ImportError:
            print(f"{Fore.YELLOW}Aviso: outlier_analyzer.py não encontrado. Pulando etapa.{Style.RESET_ALL}")
            return None
        except Exception as e:
            print(f"{Fore.YELLOW}Aviso na análise de outliers: {e}{Style.RESET_ALL}")
            return None

    def _step3_medical_analysis(self) -> Optional[Dict]:
        """Etapa 3: Análise médica especializada"""
        print(f"\n{Fore.CYAN}[3/5] Análise médica especializada...{Style.RESET_ALL}")
        print("-" * 40)

        try:
            from medical_exam_analyzer import MedicalExamAnalyzer

            analyzer = MedicalExamAnalyzer(
                input_dir=str(self.input_dir),
                output_dir=str(self.output_dir),
                enable_ocr=self.enable_ocr,
                verbose=False  # Já processamos os PDFs
            )

            # Usar textos já extraídos
            text_dir = self.output_dir / "extracted_text"
            if text_dir.exists():
                # Carregar textos processados
                documents = []
                for txt_file in text_dir.glob("*.txt"):
                    with open(txt_file, "r", encoding="utf-8") as f:
                        content = f.read()
                    documents.append({
                        "filename": txt_file.stem + ".pdf",
                        "full_text": content,
                        "total_words": len(content.split()),
                        "total_pages": content.count("--- Página ---") + 1
                    })

                if documents:
                    # Analisar documentos
                    analyses = []
                    for doc in documents:
                        analysis = analyzer.analyze_document(doc)
                        analyses.append(analysis)

                    # Compilar relatório
                    report = analyzer._compile_report(analyses, documents)
                    analyzer._save_report(report, analyses)

                    self.results["institutions_found"] = len(report.institutions)
                    self.results["topics_found"] = len(report.topics)
                    self.results["difficulty"] = report.overall_difficulty

                    print(f"\n{Fore.GREEN}✓ Análise médica concluída{Style.RESET_ALL}")
                    print(f"  Instituições: {len(report.institutions)}")
                    print(f"  Tópicos: {len(report.topics)}")
                    print(f"  Dificuldade: {report.overall_difficulty}")

                    return {
                        "institutions": report.institutions,
                        "topics": report.topics,
                        "recommendations": report.study_recommendations,
                        "high_yield": report.high_yield_topics
                    }

            print(f"{Fore.YELLOW}Nenhum texto extraído encontrado para análise médica{Style.RESET_ALL}")
            return None

        except ImportError:
            print(f"{Fore.YELLOW}Aviso: medical_exam_analyzer.py não encontrado. Pulando etapa.{Style.RESET_ALL}")
            return None
        except Exception as e:
            print(f"{Fore.YELLOW}Aviso na análise médica: {e}{Style.RESET_ALL}")
            return None

    def _step4_prepare_ai_dataset(
        self,
        documents: List[Dict],
        outlier_results: Optional[Dict]
    ) -> Optional[Dict]:
        """Etapa 4: Preparar dataset para IA"""
        print(f"\n{Fore.CYAN}[4/5] Preparando dataset para IA...{Style.RESET_ALL}")
        print("-" * 40)

        try:
            from outlier_analyzer import OutlierAnalyzer

            analyzer = OutlierAnalyzer(
                output_dir=str(self.output_dir / "analysis"),
                verbose=False
            )

            dataset = analyzer.prepare_ai_dataset(documents, outlier_results)

            if dataset:
                self.results["ai_documents"] = len(dataset.get("documents", []))
                self.results["ai_outliers"] = len(dataset.get("outliers", []))

                print(f"\n{Fore.GREEN}✓ Dataset para IA preparado{Style.RESET_ALL}")
                print(f"  Documentos incluídos: {self.results['ai_documents']}")
                print(f"  Outliers separados: {self.results['ai_outliers']}")

            return dataset

        except ImportError:
            print(f"{Fore.YELLOW}Preparando dataset básico...{Style.RESET_ALL}")

            # Dataset básico sem outlier analyzer
            dataset = {
                "metadata": {
                    "created_at": datetime.now().isoformat(),
                    "total_documents": len(documents)
                },
                "documents": [
                    {
                        "filename": d["filename"],
                        "text": d.get("full_text", ""),
                        "words": d.get("total_words", 0),
                        "pages": d.get("total_pages", 0)
                    }
                    for d in documents
                ]
            }

            # Salvar
            dataset_file = self.output_dir / "analysis" / "ai_training_dataset.json"
            dataset_file.parent.mkdir(parents=True, exist_ok=True)
            with open(dataset_file, "w", encoding="utf-8") as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)

            print(f"{Fore.GREEN}✓ Dataset básico criado{Style.RESET_ALL}")
            return dataset

        except Exception as e:
            print(f"{Fore.YELLOW}Aviso na preparação do dataset: {e}{Style.RESET_ALL}")
            return None

    def _step5_generate_final_report(
        self,
        documents: List[Dict],
        outlier_results: Optional[Dict],
        medical_results: Optional[Dict],
        ai_dataset: Optional[Dict]
    ):
        """Etapa 5: Gerar relatório final consolidado"""
        print(f"\n{Fore.CYAN}[5/5] Gerando relatório final...{Style.RESET_ALL}")
        print("-" * 40)

        report_file = self.output_dir / "RELATORIO_FINAL.txt"
        elapsed = (datetime.now() - self.start_time).total_seconds()

        with open(report_file, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("           RELATÓRIO FINAL - PIPELINE DE ANÁLISE\n")
            f.write("=" * 70 + "\n")
            f.write(f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
            f.write(f"Tempo de processamento: {elapsed:.1f} segundos\n\n")

            # Resumo de processamento
            f.write("PROCESSAMENTO DE DOCUMENTOS\n")
            f.write("-" * 50 + "\n")
            f.write(f"  PDFs encontrados: {self.results.get('total_pdfs', 0)}\n")
            f.write(f"  Documentos processados: {self.results.get('processed_docs', 0)}\n")
            f.write(f"  Total de páginas: {self.results.get('total_pages', 0)}\n")
            f.write(f"  Total de palavras: {self.results.get('total_words', 0):,}\n\n")

            # Análise de outliers
            if outlier_results:
                f.write("ANÁLISE DE OUTLIERS\n")
                f.write("-" * 50 + "\n")
                f.write(f"  Outliers encontrados: {self.results.get('outliers_found', 0)}\n")
                f.write(f"  Documentos com outliers: {self.results.get('docs_with_outliers', 0)}\n\n")

            # Análise médica
            if medical_results:
                f.write("ANÁLISE MÉDICA\n")
                f.write("-" * 50 + "\n")
                f.write(f"  Instituições identificadas: {self.results.get('institutions_found', 0)}\n")
                f.write(f"  Tópicos encontrados: {self.results.get('topics_found', 0)}\n")
                f.write(f"  Nível de dificuldade: {self.results.get('difficulty', 'N/A')}\n\n")

                if medical_results.get("high_yield"):
                    f.write("  Tópicos prioritários:\n")
                    for topic in medical_results["high_yield"][:5]:
                        f.write(f"    ★ {topic.replace('_', ' ').title()}\n")
                    f.write("\n")

                if medical_results.get("recommendations"):
                    f.write("  Recomendações:\n")
                    for i, rec in enumerate(medical_results["recommendations"][:5], 1):
                        f.write(f"    {i}. {rec}\n")
                    f.write("\n")

            # Dataset para IA
            if ai_dataset:
                f.write("DATASET PARA IA\n")
                f.write("-" * 50 + "\n")
                f.write(f"  Documentos incluídos: {self.results.get('ai_documents', 0)}\n")
                f.write(f"  Outliers separados: {self.results.get('ai_outliers', 0)}\n\n")

            # Arquivos gerados
            f.write("ARQUIVOS GERADOS\n")
            f.write("-" * 50 + "\n")
            f.write(f"  📁 {self.output_dir}/\n")
            f.write(f"     ├── 📄 RELATORIO_FINAL.txt (este arquivo)\n")
            f.write(f"     ├── 📂 extracted_text/ (textos extraídos)\n")
            f.write(f"     ├── 📂 metadata/ (metadados JSON)\n")
            f.write(f"     ├── 📂 ocr_images/ (imagens OCR)\n")
            f.write(f"     └── 📂 analysis/\n")
            f.write(f"         ├── 🩺 medical_exam_report.txt\n")
            f.write(f"         ├── 📊 outlier_report.txt\n")
            f.write(f"         ├── 🤖 ai_training_dataset.json\n")
            f.write(f"         └── 💡 ai_prompts_ready.json\n\n")

            f.write("=" * 70 + "\n")
            f.write("Pipeline concluído com sucesso!\n")
            f.write("=" * 70 + "\n")

        print(f"\n{Fore.GREEN}✓ Relatório final gerado: {report_file}{Style.RESET_ALL}")

    def _print_summary(self):
        """Exibe resumo final"""
        elapsed = (datetime.now() - self.start_time).total_seconds()

        print(f"\n{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.GREEN}  PIPELINE CONCLUÍDO COM SUCESSO!{Style.RESET_ALL}")
        print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}")

        print(f"\n{Fore.WHITE}Resumo:{Style.RESET_ALL}")
        print(f"  📄 Documentos: {self.results.get('processed_docs', 0)}")
        print(f"  📃 Páginas: {self.results.get('total_pages', 0)}")
        print(f"  📝 Palavras: {self.results.get('total_words', 0):,}")
        print(f"  ⏱️  Tempo: {elapsed:.1f}s")

        print(f"\n{Fore.WHITE}Resultados em:{Style.RESET_ALL} {self.output_dir}/")
        print(f"\n{Fore.CYAN}Próximos passos:{Style.RESET_ALL}")
        print(f"  1. Veja o RELATORIO_FINAL.txt para resumo")
        print(f"  2. Confira analysis/medical_exam_report.txt para recomendações")
        print(f"  3. Use analysis/ai_training_dataset.json com sua IA favorita")


def main():
    """Função principal"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Pipeline Completo de Análise de Documentos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python run_complete_analysis.py
  python run_complete_analysis.py --input provas/ --output resultados/
  python run_complete_analysis.py --no-ocr --no-medical
        """
    )

    parser.add_argument(
        "-i", "--input",
        default="pdfs",
        help="Diretório com PDFs (default: pdfs)"
    )
    parser.add_argument(
        "-o", "--output",
        default="processed_docs",
        help="Diretório de saída (default: processed_docs)"
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Desabilitar OCR"
    )
    parser.add_argument(
        "--no-medical",
        action="store_true",
        help="Desabilitar análise médica"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Modo silencioso"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Apenas verificar dependências"
    )

    args = parser.parse_args()

    # Banner
    if not args.quiet:
        print_banner()

    # Verificar dependências
    deps = check_dependencies()
    tools = check_system_tools()

    if args.check:
        print_status(deps, tools)
        return

    if not print_status(deps, tools):
        sys.exit(1)

    # Executar pipeline
    pipeline = CompletePipeline(
        input_dir=args.input,
        output_dir=args.output,
        enable_ocr=not args.no_ocr,
        enable_medical=not args.no_medical,
        verbose=not args.quiet
    )

    results = pipeline.run()

    if results is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
