#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDF Processor - Extração de Texto + OCR Automático
===================================================
Módulo para processamento de documentos PDF com extração de texto
e OCR automático para imagens/scans.

Funcionalidades:
- Extração de texto nativo de PDFs
- OCR automático para páginas sem texto
- Processamento em lote
- Geração de metadados e estatísticas

Autor: Medical Exam Pipeline
Versão: 1.0.0
"""

import os
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

# PDF Processing
try:
    import PyPDF2
    from PyPDF2 import PdfReader
except ImportError:
    PyPDF2 = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None

# OCR
try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None
    Image = None

# Progress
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
class PageResult:
    """Resultado do processamento de uma página"""
    page_number: int
    text: str
    word_count: int
    char_count: int
    extraction_method: str  # 'native', 'ocr', 'mixed'
    has_images: bool
    confidence: float  # 0.0 a 1.0


@dataclass
class DocumentResult:
    """Resultado do processamento de um documento"""
    filename: str
    filepath: str
    total_pages: int
    total_words: int
    total_chars: int
    full_text: str
    pages: List[PageResult]
    metadata: Dict[str, Any]
    processing_time: float
    md5_hash: str
    extraction_summary: Dict[str, int]


class PDFProcessor:
    """
    Processador de PDFs com extração de texto e OCR automático.

    Exemplo de uso:
        processor = PDFProcessor(output_dir="processed_docs")
        result = processor.process_pdf("prova.pdf")
        print(f"Extraídas {result.total_words} palavras")
    """

    def __init__(
        self,
        output_dir: str = "processed_docs",
        ocr_lang: str = "por",
        enable_ocr: bool = True,
        min_text_threshold: int = 50,
        dpi: int = 300,
        verbose: bool = True
    ):
        """
        Inicializa o processador de PDFs.

        Args:
            output_dir: Diretório para salvar resultados
            ocr_lang: Idioma para OCR (por=português, eng=inglês)
            enable_ocr: Habilitar OCR automático
            min_text_threshold: Mínimo de caracteres para considerar página com texto
            dpi: DPI para conversão de imagens (OCR)
            verbose: Exibir mensagens de progresso
        """
        self.output_dir = Path(output_dir)
        self.ocr_lang = ocr_lang
        self.enable_ocr = enable_ocr
        self.min_text_threshold = min_text_threshold
        self.dpi = dpi
        self.verbose = verbose

        # Criar estrutura de diretórios
        self._setup_directories()

        # Verificar dependências
        self._check_dependencies()

    def _setup_directories(self):
        """Cria estrutura de diretórios para output"""
        dirs = [
            self.output_dir,
            self.output_dir / "extracted_text",
            self.output_dir / "metadata",
            self.output_dir / "ocr_images",
            self.output_dir / "analysis"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _check_dependencies(self):
        """Verifica se as dependências estão instaladas"""
        self.has_pypdf2 = PyPDF2 is not None
        self.has_pdfplumber = pdfplumber is not None
        self.has_ocr = pytesseract is not None and Image is not None
        self.has_pdf2image = convert_from_path is not None

        if self.verbose:
            print(f"{Fore.CYAN}=== PDF Processor Inicializado ==={Style.RESET_ALL}")
            print(f"  PyPDF2: {'✓' if self.has_pypdf2 else '✗'}")
            print(f"  pdfplumber: {'✓' if self.has_pdfplumber else '✗'}")
            print(f"  OCR (pytesseract): {'✓' if self.has_ocr else '✗'}")
            print(f"  pdf2image: {'✓' if self.has_pdf2image else '✗'}")
            print()

    def _get_file_hash(self, filepath: str) -> str:
        """Calcula MD5 hash do arquivo"""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _extract_text_pypdf2(self, filepath: str) -> List[Tuple[int, str]]:
        """Extrai texto usando PyPDF2"""
        results = []
        try:
            reader = PdfReader(filepath)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                results.append((i + 1, text.strip()))
        except Exception as e:
            if self.verbose:
                print(f"{Fore.YELLOW}  Aviso PyPDF2: {e}{Style.RESET_ALL}")
        return results

    def _extract_text_pdfplumber(self, filepath: str) -> List[Tuple[int, str]]:
        """Extrai texto usando pdfplumber (melhor para tabelas)"""
        results = []
        try:
            with pdfplumber.open(filepath) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text() or ""
                    results.append((i + 1, text.strip()))
        except Exception as e:
            if self.verbose:
                print(f"{Fore.YELLOW}  Aviso pdfplumber: {e}{Style.RESET_ALL}")
        return results

    def _extract_text_ocr(self, filepath: str, pages_to_ocr: List[int]) -> Dict[int, str]:
        """Executa OCR nas páginas especificadas"""
        results = {}

        if not self.has_ocr or not self.has_pdf2image:
            return results

        try:
            # Converter páginas específicas para imagens
            images = convert_from_path(
                filepath,
                dpi=self.dpi,
                first_page=min(pages_to_ocr) if pages_to_ocr else 1,
                last_page=max(pages_to_ocr) if pages_to_ocr else 1
            )

            page_offset = min(pages_to_ocr) - 1 if pages_to_ocr else 0

            for i, img in enumerate(images):
                page_num = page_offset + i + 1
                if page_num in pages_to_ocr:
                    # Salvar imagem temporária para debug (opcional)
                    img_path = self.output_dir / "ocr_images" / f"page_{page_num}.png"
                    img.save(str(img_path), "PNG")

                    # Executar OCR
                    text = pytesseract.image_to_string(img, lang=self.ocr_lang)
                    results[page_num] = text.strip()

        except Exception as e:
            if self.verbose:
                print(f"{Fore.YELLOW}  Aviso OCR: {e}{Style.RESET_ALL}")

        return results

    def _extract_metadata(self, filepath: str) -> Dict[str, Any]:
        """Extrai metadados do PDF"""
        metadata = {
            "file_size_bytes": os.path.getsize(filepath),
            "file_size_mb": round(os.path.getsize(filepath) / (1024 * 1024), 2),
            "created_at": datetime.now().isoformat(),
        }

        try:
            if self.has_pypdf2:
                reader = PdfReader(filepath)
                if reader.metadata:
                    for key in ['/Title', '/Author', '/Subject', '/Creator', '/Producer']:
                        value = reader.metadata.get(key)
                        if value:
                            metadata[key.replace('/', '').lower()] = str(value)
        except Exception:
            pass

        return metadata

    def process_pdf(self, filepath: str) -> Optional[DocumentResult]:
        """
        Processa um PDF completo.

        Args:
            filepath: Caminho para o arquivo PDF

        Returns:
            DocumentResult com todos os dados extraídos
        """
        filepath = Path(filepath)

        if not filepath.exists():
            print(f"{Fore.RED}Erro: Arquivo não encontrado: {filepath}{Style.RESET_ALL}")
            return None

        if self.verbose:
            print(f"{Fore.GREEN}Processando: {filepath.name}{Style.RESET_ALL}")

        start_time = datetime.now()

        # Extrair texto nativo (tentar ambos os métodos)
        native_text = {}

        if self.has_pdfplumber:
            for page_num, text in self._extract_text_pdfplumber(str(filepath)):
                native_text[page_num] = text
        elif self.has_pypdf2:
            for page_num, text in self._extract_text_pypdf2(str(filepath)):
                native_text[page_num] = text

        # Identificar páginas que precisam de OCR
        pages_needing_ocr = []
        if self.enable_ocr:
            for page_num, text in native_text.items():
                if len(text) < self.min_text_threshold:
                    pages_needing_ocr.append(page_num)

        # Executar OCR se necessário
        ocr_text = {}
        if pages_needing_ocr and self.enable_ocr:
            if self.verbose:
                print(f"  {Fore.YELLOW}OCR necessário para {len(pages_needing_ocr)} página(s){Style.RESET_ALL}")
            ocr_text = self._extract_text_ocr(str(filepath), pages_needing_ocr)

        # Combinar resultados
        pages = []
        full_text_parts = []
        extraction_summary = {"native": 0, "ocr": 0, "mixed": 0, "empty": 0}

        total_pages = len(native_text) or 1

        for page_num in range(1, total_pages + 1):
            native = native_text.get(page_num, "")
            ocr = ocr_text.get(page_num, "")

            # Decidir qual texto usar
            if len(native) >= self.min_text_threshold:
                final_text = native
                method = "native"
            elif ocr:
                final_text = ocr
                method = "ocr"
            elif native:
                final_text = native
                method = "native"
            else:
                final_text = ""
                method = "empty"

            extraction_summary[method] = extraction_summary.get(method, 0) + 1

            # Calcular estatísticas
            words = final_text.split()

            page_result = PageResult(
                page_number=page_num,
                text=final_text,
                word_count=len(words),
                char_count=len(final_text),
                extraction_method=method,
                has_images=page_num in pages_needing_ocr,
                confidence=1.0 if method == "native" else 0.8 if method == "ocr" else 0.0
            )
            pages.append(page_result)
            full_text_parts.append(final_text)

        # Juntar texto completo
        full_text = "\n\n--- Página ---\n\n".join(full_text_parts)

        # Calcular totais
        total_words = sum(p.word_count for p in pages)
        total_chars = sum(p.char_count for p in pages)

        # Metadados
        metadata = self._extract_metadata(str(filepath))

        processing_time = (datetime.now() - start_time).total_seconds()

        # Criar resultado
        result = DocumentResult(
            filename=filepath.name,
            filepath=str(filepath.absolute()),
            total_pages=total_pages,
            total_words=total_words,
            total_chars=total_chars,
            full_text=full_text,
            pages=[asdict(p) for p in pages],
            metadata=metadata,
            processing_time=processing_time,
            md5_hash=self._get_file_hash(str(filepath)),
            extraction_summary=extraction_summary
        )

        # Salvar resultados
        self._save_results(result)

        if self.verbose:
            print(f"  {Fore.GREEN}✓ {total_pages} páginas, {total_words} palavras, {processing_time:.2f}s{Style.RESET_ALL}")

        return result

    def _save_results(self, result: DocumentResult):
        """Salva resultados em arquivos"""
        base_name = Path(result.filename).stem

        # Salvar texto extraído
        text_file = self.output_dir / "extracted_text" / f"{base_name}.txt"
        with open(text_file, "w", encoding="utf-8") as f:
            f.write(f"# {result.filename}\n")
            f.write(f"# Páginas: {result.total_pages} | Palavras: {result.total_words}\n")
            f.write(f"# Processado em: {datetime.now().isoformat()}\n")
            f.write("=" * 60 + "\n\n")
            f.write(result.full_text)

        # Salvar metadados JSON
        meta_file = self.output_dir / "metadata" / f"{base_name}.json"
        meta_data = {
            "filename": result.filename,
            "filepath": result.filepath,
            "total_pages": result.total_pages,
            "total_words": result.total_words,
            "total_chars": result.total_chars,
            "processing_time": result.processing_time,
            "md5_hash": result.md5_hash,
            "extraction_summary": result.extraction_summary,
            "metadata": result.metadata,
            "pages_summary": [
                {
                    "page": p["page_number"],
                    "words": p["word_count"],
                    "method": p["extraction_method"]
                }
                for p in result.pages
            ]
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, ensure_ascii=False, indent=2)

    def process_directory(self, input_dir: str, pattern: str = "*.pdf") -> List[DocumentResult]:
        """
        Processa todos os PDFs em um diretório.

        Args:
            input_dir: Diretório com PDFs
            pattern: Padrão de arquivos (default: *.pdf)

        Returns:
            Lista de DocumentResult
        """
        input_path = Path(input_dir)

        if not input_path.exists():
            print(f"{Fore.RED}Erro: Diretório não encontrado: {input_dir}{Style.RESET_ALL}")
            return []

        pdf_files = list(input_path.glob(pattern))

        if not pdf_files:
            print(f"{Fore.YELLOW}Nenhum PDF encontrado em: {input_dir}{Style.RESET_ALL}")
            return []

        print(f"{Fore.CYAN}Encontrados {len(pdf_files)} arquivos PDF{Style.RESET_ALL}\n")

        results = []
        for pdf_file in tqdm(pdf_files, desc="Processando PDFs"):
            result = self.process_pdf(str(pdf_file))
            if result:
                results.append(result)

        # Gerar relatório consolidado
        self._generate_batch_report(results)

        return results

    def _generate_batch_report(self, results: List[DocumentResult]):
        """Gera relatório consolidado do processamento em lote"""
        if not results:
            return

        report_file = self.output_dir / "RELATORIO_PROCESSAMENTO.txt"

        total_pages = sum(r.total_pages for r in results)
        total_words = sum(r.total_words for r in results)
        total_time = sum(r.processing_time for r in results)

        with open(report_file, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("RELATÓRIO DE PROCESSAMENTO DE PDFs\n")
            f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")

            f.write("RESUMO GERAL\n")
            f.write("-" * 40 + "\n")
            f.write(f"Documentos processados: {len(results)}\n")
            f.write(f"Total de páginas: {total_pages}\n")
            f.write(f"Total de palavras: {total_words:,}\n")
            f.write(f"Tempo total: {total_time:.2f} segundos\n\n")

            f.write("DETALHES POR DOCUMENTO\n")
            f.write("-" * 40 + "\n")

            for r in sorted(results, key=lambda x: x.filename):
                f.write(f"\n{r.filename}\n")
                f.write(f"  Páginas: {r.total_pages}\n")
                f.write(f"  Palavras: {r.total_words:,}\n")
                f.write(f"  Extração: {r.extraction_summary}\n")
                f.write(f"  Tempo: {r.processing_time:.2f}s\n")

        print(f"\n{Fore.GREEN}Relatório salvo em: {report_file}{Style.RESET_ALL}")


def main():
    """Função principal para execução via linha de comando"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Processador de PDFs com extração de texto e OCR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python pdf_processor.py prova.pdf
  python pdf_processor.py pdfs/ --output results/
  python pdf_processor.py pdfs/ --no-ocr
        """
    )

    parser.add_argument(
        "input",
        help="Arquivo PDF ou diretório com PDFs"
    )
    parser.add_argument(
        "-o", "--output",
        default="processed_docs",
        help="Diretório de saída (default: processed_docs)"
    )
    parser.add_argument(
        "--lang",
        default="por",
        help="Idioma para OCR (default: por)"
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Desabilitar OCR automático"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI para OCR (default: 300)"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Modo silencioso"
    )

    args = parser.parse_args()

    processor = PDFProcessor(
        output_dir=args.output,
        ocr_lang=args.lang,
        enable_ocr=not args.no_ocr,
        dpi=args.dpi,
        verbose=not args.quiet
    )

    input_path = Path(args.input)

    if input_path.is_file():
        processor.process_pdf(str(input_path))
    elif input_path.is_dir():
        processor.process_directory(str(input_path))
    else:
        print(f"{Fore.RED}Erro: Caminho inválido: {args.input}{Style.RESET_ALL}")
        sys.exit(1)


if __name__ == "__main__":
    main()
