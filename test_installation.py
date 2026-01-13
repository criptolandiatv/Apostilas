#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Installation - Verificação de Instalação
==============================================
Verifica se todas as dependências estão corretamente instaladas
para executar o pipeline de análise de provas médicas.

Execute: python test_installation.py

Autor: Medical Exam Pipeline
Versão: 1.0.0
"""

import os
import sys
import subprocess
from pathlib import Path


class Colors:
    """Cores para terminal"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def print_header():
    """Exibe cabeçalho"""
    print(f"""
{Colors.CYAN}╔══════════════════════════════════════════════════════════════╗
║       TEST INSTALLATION - Medical Exam Pipeline              ║
╚══════════════════════════════════════════════════════════════╝{Colors.RESET}
""")


def check_python_version():
    """Verifica versão do Python"""
    print(f"{Colors.WHITE}Verificando Python...{Colors.RESET}")

    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    if version.major >= 3 and version.minor >= 8:
        print(f"  {Colors.GREEN}✓{Colors.RESET} Python {version_str}")
        return True
    else:
        print(f"  {Colors.RED}✗{Colors.RESET} Python {version_str} (requer 3.8+)")
        return False


def check_python_packages():
    """Verifica pacotes Python"""
    print(f"\n{Colors.WHITE}Verificando pacotes Python...{Colors.RESET}")

    packages = {
        # Essenciais
        "PyPDF2": {"required": True, "import": "PyPDF2"},
        "pdfplumber": {"required": True, "import": "pdfplumber"},

        # OCR
        "pytesseract": {"required": False, "import": "pytesseract"},
        "pdf2image": {"required": False, "import": "pdf2image"},
        "Pillow": {"required": False, "import": "PIL"},

        # Data Analysis
        "pandas": {"required": False, "import": "pandas"},
        "numpy": {"required": False, "import": "numpy"},
        "scipy": {"required": False, "import": "scipy"},

        # NLP
        "nltk": {"required": False, "import": "nltk"},
        "unidecode": {"required": False, "import": "unidecode"},

        # CLI
        "tqdm": {"required": False, "import": "tqdm"},
        "colorama": {"required": False, "import": "colorama"},
    }

    results = {"installed": [], "missing_required": [], "missing_optional": []}

    for name, info in packages.items():
        try:
            __import__(info["import"])
            print(f"  {Colors.GREEN}✓{Colors.RESET} {name}")
            results["installed"].append(name)
        except ImportError:
            if info["required"]:
                print(f"  {Colors.RED}✗{Colors.RESET} {name} (REQUERIDO)")
                results["missing_required"].append(name)
            else:
                print(f"  {Colors.YELLOW}○{Colors.RESET} {name} (opcional)")
                results["missing_optional"].append(name)

    return results


def check_system_tools():
    """Verifica ferramentas do sistema"""
    print(f"\n{Colors.WHITE}Verificando ferramentas do sistema...{Colors.RESET}")

    tools = {
        "tesseract": {
            "cmd": "tesseract --version",
            "name": "Tesseract OCR",
            "install": "sudo apt-get install tesseract-ocr tesseract-ocr-por"
        },
        "poppler": {
            "cmd": "pdftoppm -v",
            "name": "Poppler Utils",
            "install": "sudo apt-get install poppler-utils"
        }
    }

    results = {"installed": [], "missing": []}

    for key, info in tools.items():
        try:
            result = subprocess.run(
                info["cmd"].split(),
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0 or "version" in result.stderr.lower():
                print(f"  {Colors.GREEN}✓{Colors.RESET} {info['name']}")
                results["installed"].append(key)
            else:
                raise Exception("Not found")
        except Exception:
            print(f"  {Colors.YELLOW}○{Colors.RESET} {info['name']} (opcional para OCR)")
            results["missing"].append((key, info))

    return results


def check_tesseract_languages():
    """Verifica idiomas do Tesseract"""
    print(f"\n{Colors.WHITE}Verificando idiomas do Tesseract...{Colors.RESET}")

    try:
        result = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            langs = result.stdout.strip().split('\n')[1:]  # Skip header
            has_por = "por" in langs

            if has_por:
                print(f"  {Colors.GREEN}✓{Colors.RESET} Português (por) disponível")
                return True
            else:
                print(f"  {Colors.YELLOW}○{Colors.RESET} Português não instalado")
                print(f"    Instale com: sudo apt-get install tesseract-ocr-por")
                return False
        else:
            print(f"  {Colors.YELLOW}○{Colors.RESET} Tesseract não disponível")
            return False

    except Exception:
        print(f"  {Colors.YELLOW}○{Colors.RESET} Tesseract não instalado")
        return False


def check_local_modules():
    """Verifica módulos locais do projeto"""
    print(f"\n{Colors.WHITE}Verificando módulos do projeto...{Colors.RESET}")

    modules = [
        ("pdf_processor.py", "PDFProcessor"),
        ("outlier_analyzer.py", "OutlierAnalyzer"),
        ("medical_exam_analyzer.py", "MedicalExamAnalyzer"),
        ("run_complete_analysis.py", "CompletePipeline"),
    ]

    results = {"found": [], "missing": []}
    script_dir = Path(__file__).parent

    for filename, _ in modules:
        filepath = script_dir / filename
        if filepath.exists():
            print(f"  {Colors.GREEN}✓{Colors.RESET} {filename}")
            results["found"].append(filename)
        else:
            print(f"  {Colors.RED}✗{Colors.RESET} {filename}")
            results["missing"].append(filename)

    return results


def check_directories():
    """Verifica estrutura de diretórios"""
    print(f"\n{Colors.WHITE}Verificando diretórios...{Colors.RESET}")

    script_dir = Path(__file__).parent

    dirs = {
        "pdfs": "Entrada - coloque seus PDFs aqui",
        "processed_docs": "Saída - resultados do processamento",
    }

    for dirname, description in dirs.items():
        dirpath = script_dir / dirname
        if dirpath.exists():
            pdf_count = len(list(dirpath.glob("*.pdf"))) if dirname == "pdfs" else 0
            extra = f" ({pdf_count} PDFs)" if pdf_count else ""
            print(f"  {Colors.GREEN}✓{Colors.RESET} {dirname}/{extra}")
        else:
            print(f"  {Colors.YELLOW}○{Colors.RESET} {dirname}/ (será criado automaticamente)")


def run_quick_test():
    """Executa teste rápido de importação"""
    print(f"\n{Colors.WHITE}Executando teste de importação...{Colors.RESET}")

    try:
        # Adicionar diretório atual ao path
        script_dir = Path(__file__).parent
        sys.path.insert(0, str(script_dir))

        errors = []

        try:
            from pdf_processor import PDFProcessor
            print(f"  {Colors.GREEN}✓{Colors.RESET} pdf_processor importado")
        except Exception as e:
            print(f"  {Colors.RED}✗{Colors.RESET} pdf_processor: {e}")
            errors.append(str(e))

        try:
            from outlier_analyzer import OutlierAnalyzer
            print(f"  {Colors.GREEN}✓{Colors.RESET} outlier_analyzer importado")
        except Exception as e:
            print(f"  {Colors.RED}✗{Colors.RESET} outlier_analyzer: {e}")
            errors.append(str(e))

        try:
            from medical_exam_analyzer import MedicalExamAnalyzer
            print(f"  {Colors.GREEN}✓{Colors.RESET} medical_exam_analyzer importado")
        except Exception as e:
            print(f"  {Colors.RED}✗{Colors.RESET} medical_exam_analyzer: {e}")
            errors.append(str(e))

        return len(errors) == 0

    except Exception as e:
        print(f"  {Colors.RED}✗{Colors.RESET} Erro geral: {e}")
        return False


def print_summary(py_packages, sys_tools, local_modules):
    """Exibe resumo final"""
    print(f"\n{Colors.CYAN}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}RESUMO DA VERIFICAÇÃO{Colors.RESET}")
    print(f"{Colors.CYAN}{'='*60}{Colors.RESET}")

    # Status geral
    has_required = len(py_packages["missing_required"]) == 0
    has_modules = len(local_modules["missing"]) == 0

    if has_required and has_modules:
        print(f"\n{Colors.GREEN}✓ Sistema pronto para uso!{Colors.RESET}")
        ready = True
    else:
        print(f"\n{Colors.RED}✗ Algumas dependências estão faltando{Colors.RESET}")
        ready = False

    # Dependências faltando
    if py_packages["missing_required"]:
        print(f"\n{Colors.RED}Pacotes Python REQUERIDOS faltando:{Colors.RESET}")
        for pkg in py_packages["missing_required"]:
            print(f"  - {pkg}")
        print(f"\n  Instale com: pip install {' '.join(py_packages['missing_required'])}")

    if py_packages["missing_optional"]:
        print(f"\n{Colors.YELLOW}Pacotes opcionais (recomendados):{Colors.RESET}")
        for pkg in py_packages["missing_optional"]:
            print(f"  - {pkg}")
        print(f"\n  Instale com: pip install -r requirements.txt")

    if sys_tools["missing"]:
        print(f"\n{Colors.YELLOW}Ferramentas do sistema (para OCR):{Colors.RESET}")
        for key, info in sys_tools["missing"]:
            print(f"  - {info['name']}")
            print(f"    {info['install']}")

    # Próximos passos
    print(f"\n{Colors.CYAN}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}PRÓXIMOS PASSOS{Colors.RESET}")
    print(f"{Colors.CYAN}{'='*60}{Colors.RESET}")

    if ready:
        print(f"""
1. Adicione seus PDFs ao diretório 'pdfs/':
   {Colors.WHITE}mkdir -p pdfs && cp ~/Downloads/*.pdf pdfs/{Colors.RESET}

2. Execute o pipeline completo:
   {Colors.WHITE}python run_complete_analysis.py{Colors.RESET}

3. Ou para análise específica de provas médicas:
   {Colors.WHITE}python medical_exam_analyzer.py{Colors.RESET}

4. Resultados estarão em 'processed_docs/'
""")
    else:
        print(f"""
1. Instale as dependências Python:
   {Colors.WHITE}pip install -r requirements.txt{Colors.RESET}

2. Para OCR (opcional), instale:
   {Colors.WHITE}sudo apt-get install tesseract-ocr tesseract-ocr-por poppler-utils{Colors.RESET}

3. Execute este script novamente para verificar:
   {Colors.WHITE}python test_installation.py{Colors.RESET}
""")

    return ready


def main():
    """Função principal"""
    print_header()

    # Verificações
    check_python_version()
    py_packages = check_python_packages()
    sys_tools = check_system_tools()
    check_tesseract_languages()
    local_modules = check_local_modules()
    check_directories()
    run_quick_test()

    # Resumo
    ready = print_summary(py_packages, sys_tools, local_modules)

    # Exit code
    sys.exit(0 if ready else 1)


if __name__ == "__main__":
    main()
