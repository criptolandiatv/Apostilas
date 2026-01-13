#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Medical Exam Analyzer - Análise Especializada para Provas de Residência
========================================================================
Análise inteligente de provas de residência médica com:
- Identificação de instituições (USP, UNIFESP, UNICAMP, etc.)
- Extração de tópicos mais cobrados
- Classificação por especialidade
- Análise de nível de dificuldade
- Recomendações de estudo personalizadas

Autor: Medical Exam Pipeline
Versão: 1.0.0
"""

import os
import re
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, Set
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict

# Local imports
try:
    from pdf_processor import PDFProcessor, DocumentResult
except ImportError:
    PDFProcessor = None
    DocumentResult = None

try:
    from outlier_analyzer import OutlierAnalyzer
except ImportError:
    OutlierAnalyzer = None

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

try:
    from unidecode import unidecode
except ImportError:
    unidecode = lambda x: x


# =============================================================================
# CONFIGURAÇÃO DE INSTITUIÇÕES E TÓPICOS MÉDICOS
# =============================================================================

MEDICAL_INSTITUTIONS = {
    "USP": {
        "patterns": [r"\bUSP\b", r"Universidade de São Paulo", r"FMUSP", r"HC-FMUSP"],
        "full_name": "Universidade de São Paulo",
        "state": "SP"
    },
    "UNIFESP": {
        "patterns": [r"\bUNIFESP\b", r"Universidade Federal de São Paulo", r"EPM", r"Escola Paulista"],
        "full_name": "Universidade Federal de São Paulo",
        "state": "SP"
    },
    "UNICAMP": {
        "patterns": [r"\bUNICAMP\b", r"Universidade Estadual de Campinas"],
        "full_name": "Universidade Estadual de Campinas",
        "state": "SP"
    },
    "UNESP": {
        "patterns": [r"\bUNESP\b", r"Universidade Estadual Paulista"],
        "full_name": "Universidade Estadual Paulista",
        "state": "SP"
    },
    "SANTA_CASA_SP": {
        "patterns": [r"Santa Casa.*São Paulo", r"FCMSCSP", r"Santa Casa SP"],
        "full_name": "Santa Casa de São Paulo",
        "state": "SP"
    },
    "UFRJ": {
        "patterns": [r"\bUFRJ\b", r"Universidade Federal do Rio de Janeiro"],
        "full_name": "Universidade Federal do Rio de Janeiro",
        "state": "RJ"
    },
    "UERJ": {
        "patterns": [r"\bUERJ\b", r"Universidade do Estado do Rio de Janeiro"],
        "full_name": "Universidade do Estado do Rio de Janeiro",
        "state": "RJ"
    },
    "UFMG": {
        "patterns": [r"\bUFMG\b", r"Universidade Federal de Minas Gerais"],
        "full_name": "Universidade Federal de Minas Gerais",
        "state": "MG"
    },
    "UFPR": {
        "patterns": [r"\bUFPR\b", r"Universidade Federal do Paraná"],
        "full_name": "Universidade Federal do Paraná",
        "state": "PR"
    },
    "UFRGS": {
        "patterns": [r"\bUFRGS\b", r"Universidade Federal do Rio Grande do Sul"],
        "full_name": "Universidade Federal do Rio Grande do Sul",
        "state": "RS"
    },
    "SUS_SP": {
        "patterns": [r"SUS.*São Paulo", r"SUS-SP", r"Secretaria.*Saúde.*SP"],
        "full_name": "Sistema Único de Saúde - São Paulo",
        "state": "SP"
    },
    "ENARE": {
        "patterns": [r"\bENARE\b", r"Exame Nacional de Residência"],
        "full_name": "Exame Nacional de Residência",
        "state": "Nacional"
    }
}

MEDICAL_TOPICS = {
    "clínica_médica": {
        "keywords": [
            "diabetes", "hipertensão", "insuficiência cardíaca", "DPOC", "asma",
            "pneumonia", "tuberculose", "HIV", "AIDS", "hepatite", "cirrose",
            "insuficiência renal", "diálise", "anemia", "leucemia", "linfoma",
            "infarto", "AVC", "acidente vascular", "arritmia", "fibrilação",
            "hipotireoidismo", "hipertireoidismo", "diabetes mellitus", "DM2",
            "sepse", "choque", "cetoacidose", "hipoglicemia", "eletrolíticos"
        ],
        "weight": 1.0
    },
    "cirurgia_geral": {
        "keywords": [
            "apendicite", "colecistite", "hérnia", "obstrução intestinal",
            "abdome agudo", "laparotomia", "laparoscopia", "trauma", "politrauma",
            "hemostasia", "sutura", "drenagem", "abscesso", "peritonite",
            "hemorragia digestiva", "úlcera", "câncer gástrico", "colorretal"
        ],
        "weight": 1.0
    },
    "pediatria": {
        "keywords": [
            "recém-nascido", "RN", "neonatal", "prematuro", "aleitamento",
            "vacinação", "calendário vacinal", "crescimento", "desenvolvimento",
            "bronquiolite", "otite", "amigdalite", "diarreia aguda", "desidratação",
            "febre", "convulsão febril", "meningite", "encefalite", "icterícia"
        ],
        "weight": 1.0
    },
    "ginecologia_obstetrícia": {
        "keywords": [
            "gravidez", "gestação", "pré-natal", "parto", "cesárea", "cesariana",
            "trabalho de parto", "puerpério", "amamentação", "mastite",
            "pré-eclâmpsia", "eclâmpsia", "HELLP", "diabetes gestacional",
            "placenta prévia", "descolamento", "hemorragia pós-parto",
            "mioma", "endometriose", "SOP", "ovário policístico", "climatério",
            "menopausa", "HPV", "colposcopia", "Papanicolau", "câncer de colo"
        ],
        "weight": 1.0
    },
    "medicina_preventiva": {
        "keywords": [
            "epidemiologia", "vigilância", "notificação", "surto", "epidemia",
            "pandemia", "vacinação", "imunização", "rastreamento", "screening",
            "prevenção", "promoção da saúde", "SUS", "atenção primária",
            "estratégia saúde família", "ESF", "UBS", "NASF", "CAPS"
        ],
        "weight": 0.8
    },
    "psiquiatria": {
        "keywords": [
            "depressão", "ansiedade", "transtorno bipolar", "esquizofrenia",
            "psicose", "delírio", "alucinação", "suicídio", "automutilação",
            "dependência", "abstinência", "alcoolismo", "drogas", "TDAH",
            "autismo", "TEA", "demência", "Alzheimer", "ISRS", "antidepressivo"
        ],
        "weight": 0.8
    },
    "emergência": {
        "keywords": [
            "PCR", "parada cardiorrespiratória", "RCP", "ressuscitação",
            "choque", "anafilaxia", "intoxicação", "envenenamento",
            "queimadura", "afogamento", "trauma", "ATLS", "Glasgow",
            "via aérea", "intubação", "ventilação", "desfibrilação"
        ],
        "weight": 1.2
    },
    "infectologia": {
        "keywords": [
            "infecção", "antibiótico", "antiviral", "antifúngico", "sepse",
            "bacteremia", "fungemia", "HIV", "AIDS", "tuberculose", "TB",
            "hepatite", "dengue", "zika", "chikungunya", "malária",
            "COVID", "coronavírus", "SARS", "influenza", "meningite"
        ],
        "weight": 1.0
    },
    "cardiologia": {
        "keywords": [
            "infarto", "IAM", "síndrome coronariana", "angina", "insuficiência cardíaca",
            "IC", "arritmia", "fibrilação atrial", "flutter", "bradicardia",
            "taquicardia", "marcapasso", "valvopatia", "endocardite", "pericardite",
            "hipertensão", "HAS", "ECG", "eletrocardiograma", "ecocardiograma"
        ],
        "weight": 1.0
    },
    "ortopedia": {
        "keywords": [
            "fratura", "luxação", "entorse", "artrose", "artrite", "osteoporose",
            "lombalgia", "hérnia de disco", "escoliose", "cifose", "osteomielite",
            "prótese", "artroplastia", "imobilização", "gesso", "tração"
        ],
        "weight": 0.8
    },
    "neurologia": {
        "keywords": [
            "AVC", "acidente vascular", "isquêmico", "hemorrágico", "epilepsia",
            "convulsão", "cefaleia", "enxaqueca", "meningite", "encefalite",
            "Parkinson", "esclerose múltipla", "ELA", "Guillain-Barré",
            "neuropatia", "miastenia", "demência", "Alzheimer"
        ],
        "weight": 0.9
    },
    "dermatologia": {
        "keywords": [
            "pele", "dermatite", "eczema", "psoríase", "acne", "urticária",
            "melanoma", "carcinoma", "nevos", "hanseníase", "micose",
            "candidíase", "herpes", "escabiose", "pediculose"
        ],
        "weight": 0.6
    }
}

DIFFICULTY_INDICATORS = {
    "easy": {
        "patterns": [
            r"exceto", r"não é", r"incorreta", r"errada",
            r"qual das alternativas", r"assinale a correta"
        ],
        "score": 1
    },
    "medium": {
        "patterns": [
            r"caso clínico", r"paciente.*anos", r"quadro clínico",
            r"exame físico", r"hipótese diagnóstica", r"conduta"
        ],
        "score": 2
    },
    "hard": {
        "patterns": [
            r"exceto.*exceto", r"incorreta.*exceto", r"não é.*exceto",
            r"melhor conduta", r"primeira conduta", r"mais provável",
            r"diagnóstico diferencial", r"complicação"
        ],
        "score": 3
    }
}


@dataclass
class InstitutionAnalysis:
    """Análise por instituição"""
    code: str
    full_name: str
    state: str
    document_count: int
    total_questions: int
    main_topics: List[Tuple[str, int]]
    difficulty_distribution: Dict[str, int]
    years_found: List[int]


@dataclass
class TopicAnalysis:
    """Análise de um tópico"""
    topic: str
    occurrences: int
    keywords_found: Dict[str, int]
    institutions: List[str]
    estimated_weight: float


@dataclass
class MedicalExamReport:
    """Relatório completo de análise"""
    timestamp: str
    total_documents: int
    total_pages: int
    total_words: int
    institutions: Dict[str, InstitutionAnalysis]
    topics: Dict[str, TopicAnalysis]
    overall_difficulty: str
    study_recommendations: List[str]
    high_yield_topics: List[str]


class MedicalExamAnalyzer:
    """
    Analisador especializado para provas de residência médica.

    Funcionalidades:
    - Identificação automática de instituições
    - Extração de tópicos mais cobrados
    - Análise de dificuldade
    - Recomendações de estudo

    Exemplo de uso:
        analyzer = MedicalExamAnalyzer()
        analyzer.analyze_directory("pdfs/")
    """

    def __init__(
        self,
        input_dir: str = "pdfs",
        output_dir: str = "processed_docs",
        enable_ocr: bool = True,
        verbose: bool = True
    ):
        """
        Inicializa o analisador de provas médicas.

        Args:
            input_dir: Diretório com PDFs de provas
            output_dir: Diretório para salvar resultados
            enable_ocr: Habilitar OCR para scans
            verbose: Exibir mensagens de progresso
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.enable_ocr = enable_ocr
        self.verbose = verbose

        # Criar diretórios
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "analysis").mkdir(exist_ok=True)

        # Inicializar processador de PDF
        if PDFProcessor:
            self.pdf_processor = PDFProcessor(
                output_dir=str(self.output_dir),
                enable_ocr=enable_ocr,
                verbose=verbose
            )
        else:
            self.pdf_processor = None
            print(f"{Fore.YELLOW}Aviso: PDFProcessor não disponível{Style.RESET_ALL}")

        # Dados acumulados
        self.documents = []
        self.all_text = ""

        if self.verbose:
            print(f"{Fore.CYAN}=== Medical Exam Analyzer ==={Style.RESET_ALL}")
            print(f"  Input: {self.input_dir}")
            print(f"  Output: {self.output_dir}")
            print()

    def _normalize_text(self, text: str) -> str:
        """Normaliza texto para análise"""
        # Converter para minúsculas e remover acentos para matching
        text_lower = text.lower()
        return text_lower

    def _detect_institution(self, text: str, filename: str) -> List[str]:
        """Detecta instituições no texto ou nome do arquivo"""
        detected = []
        combined = f"{filename} {text}"

        for code, info in MEDICAL_INSTITUTIONS.items():
            for pattern in info["patterns"]:
                if re.search(pattern, combined, re.IGNORECASE):
                    if code not in detected:
                        detected.append(code)
                    break

        return detected

    def _extract_year(self, text: str, filename: str) -> Optional[int]:
        """Extrai ano da prova"""
        combined = f"{filename} {text[:2000]}"  # Primeiro trecho

        # Padrões de ano
        patterns = [
            r"20[0-2][0-9]",
            r"19[89][0-9]"
        ]

        years = []
        for pattern in patterns:
            matches = re.findall(pattern, combined)
            years.extend([int(y) for y in matches])

        if years:
            # Retorna o ano mais comum ou mais recente
            year_counts = Counter(years)
            return year_counts.most_common(1)[0][0]

        return None

    def _analyze_topics(self, text: str) -> Dict[str, Dict[str, Any]]:
        """Analisa tópicos médicos no texto"""
        results = {}
        text_lower = self._normalize_text(text)

        for topic, info in MEDICAL_TOPICS.items():
            keywords_found = {}

            for keyword in info["keywords"]:
                keyword_lower = keyword.lower()
                # Contar ocorrências
                count = len(re.findall(
                    r'\b' + re.escape(keyword_lower) + r'\b',
                    text_lower
                ))
                if count > 0:
                    keywords_found[keyword] = count

            if keywords_found:
                total = sum(keywords_found.values())
                results[topic] = {
                    "total_occurrences": total,
                    "weighted_score": total * info["weight"],
                    "keywords_found": keywords_found,
                    "unique_keywords": len(keywords_found)
                }

        return results

    def _estimate_difficulty(self, text: str) -> Dict[str, Any]:
        """Estima nível de dificuldade"""
        scores = {"easy": 0, "medium": 0, "hard": 0}

        for level, info in DIFFICULTY_INDICATORS.items():
            for pattern in info["patterns"]:
                matches = len(re.findall(pattern, text, re.IGNORECASE))
                scores[level] += matches * info["score"]

        total = sum(scores.values())
        if total == 0:
            return {"level": "medium", "confidence": 0.5, "scores": scores}

        # Determinar nível predominante
        max_level = max(scores, key=scores.get)

        return {
            "level": max_level,
            "confidence": scores[max_level] / total,
            "scores": scores
        }

    def _estimate_question_count(self, text: str) -> int:
        """Estima número de questões no documento"""
        patterns = [
            r'questão\s*\d+',
            r'\d+\s*[\.\)]\s*[A-E]\)',
            r'^[A-E]\)',
            r'alternativa\s+[A-E]',
            r'\(\s*[A-E]\s*\)'
        ]

        total = 0
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
            total += len(matches)

        # Estimativa conservadora
        return max(1, total // 5)

    def analyze_document(self, doc_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analisa um documento processado"""
        text = doc_data.get("full_text", "")
        filename = doc_data.get("filename", "unknown")

        analysis = {
            "filename": filename,
            "institutions": self._detect_institution(text, filename),
            "year": self._extract_year(text, filename),
            "topics": self._analyze_topics(text),
            "difficulty": self._estimate_difficulty(text),
            "estimated_questions": self._estimate_question_count(text),
            "word_count": doc_data.get("total_words", len(text.split())),
            "page_count": doc_data.get("total_pages", 1)
        }

        return analysis

    def analyze_directory(self, input_dir: Optional[str] = None) -> MedicalExamReport:
        """
        Processa e analisa todos os PDFs do diretório.

        Args:
            input_dir: Diretório com PDFs (opcional, usa default)

        Returns:
            MedicalExamReport com análise completa
        """
        if input_dir:
            self.input_dir = Path(input_dir)

        if not self.input_dir.exists():
            print(f"{Fore.RED}Diretório não encontrado: {self.input_dir}{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}Crie o diretório e adicione seus PDFs:{Style.RESET_ALL}")
            print(f"  mkdir {self.input_dir}")
            return None

        pdf_files = list(self.input_dir.glob("*.pdf"))

        if not pdf_files:
            print(f"{Fore.YELLOW}Nenhum PDF encontrado em: {self.input_dir}{Style.RESET_ALL}")
            print(f"Adicione suas provas de residência ao diretório.")
            return None

        print(f"{Fore.CYAN}Encontrados {len(pdf_files)} PDFs para análise{Style.RESET_ALL}\n")

        # Processar PDFs
        processed_docs = []

        if self.pdf_processor:
            results = self.pdf_processor.process_directory(str(self.input_dir))
            for r in results:
                processed_docs.append({
                    "filename": r.filename,
                    "full_text": r.full_text,
                    "total_words": r.total_words,
                    "total_pages": r.total_pages,
                    "total_chars": r.total_chars,
                    "md5_hash": r.md5_hash
                })
        else:
            print(f"{Fore.RED}PDFProcessor não disponível{Style.RESET_ALL}")
            return None

        if not processed_docs:
            print(f"{Fore.RED}Nenhum documento processado com sucesso{Style.RESET_ALL}")
            return None

        # Analisar documentos
        print(f"\n{Fore.CYAN}Analisando conteúdo médico...{Style.RESET_ALL}")

        document_analyses = []
        for doc in tqdm(processed_docs, desc="Analisando provas"):
            analysis = self.analyze_document(doc)
            document_analyses.append(analysis)

        # Compilar relatório
        report = self._compile_report(document_analyses, processed_docs)

        # Salvar resultados
        self._save_report(report, document_analyses)

        return report

    def _compile_report(
        self,
        analyses: List[Dict[str, Any]],
        documents: List[Dict[str, Any]]
    ) -> MedicalExamReport:
        """Compila relatório final"""
        # Estatísticas gerais
        total_pages = sum(d.get("total_pages", 0) for d in documents)
        total_words = sum(d.get("total_words", 0) for d in documents)

        # Análise por instituição
        institution_data = defaultdict(lambda: {
            "docs": [], "topics": Counter(), "difficulties": [], "years": []
        })

        for analysis in analyses:
            for inst in analysis["institutions"]:
                institution_data[inst]["docs"].append(analysis["filename"])
                institution_data[inst]["difficulties"].append(analysis["difficulty"]["level"])
                if analysis["year"]:
                    institution_data[inst]["years"].append(analysis["year"])

                for topic, topic_data in analysis["topics"].items():
                    institution_data[inst]["topics"][topic] += topic_data["total_occurrences"]

        institutions = {}
        for code, data in institution_data.items():
            info = MEDICAL_INSTITUTIONS.get(code, {"full_name": code, "state": "?"})
            diff_counts = Counter(data["difficulties"])

            institutions[code] = InstitutionAnalysis(
                code=code,
                full_name=info["full_name"],
                state=info["state"],
                document_count=len(data["docs"]),
                total_questions=sum(
                    a["estimated_questions"]
                    for a in analyses
                    if code in a["institutions"]
                ),
                main_topics=data["topics"].most_common(5),
                difficulty_distribution=dict(diff_counts),
                years_found=sorted(set(data["years"]))
            )

        # Análise de tópicos global
        global_topics = defaultdict(lambda: {
            "occurrences": 0, "keywords": Counter(), "institutions": set()
        })

        for analysis in analyses:
            for topic, topic_data in analysis["topics"].items():
                global_topics[topic]["occurrences"] += topic_data["total_occurrences"]
                for kw, count in topic_data["keywords_found"].items():
                    global_topics[topic]["keywords"][kw] += count
                for inst in analysis["institutions"]:
                    global_topics[topic]["institutions"].add(inst)

        topics = {}
        for topic, data in global_topics.items():
            weight = MEDICAL_TOPICS.get(topic, {}).get("weight", 1.0)
            topics[topic] = TopicAnalysis(
                topic=topic,
                occurrences=data["occurrences"],
                keywords_found=dict(data["keywords"].most_common(10)),
                institutions=list(data["institutions"]),
                estimated_weight=data["occurrences"] * weight
            )

        # Dificuldade geral
        all_difficulties = [a["difficulty"]["level"] for a in analyses]
        difficulty_counts = Counter(all_difficulties)
        overall_difficulty = difficulty_counts.most_common(1)[0][0] if difficulty_counts else "medium"

        # Tópicos high-yield
        sorted_topics = sorted(
            topics.values(),
            key=lambda x: x.estimated_weight,
            reverse=True
        )
        high_yield = [t.topic for t in sorted_topics[:5]]

        # Recomendações de estudo
        recommendations = self._generate_recommendations(
            topics, institutions, overall_difficulty, high_yield
        )

        return MedicalExamReport(
            timestamp=datetime.now().isoformat(),
            total_documents=len(documents),
            total_pages=total_pages,
            total_words=total_words,
            institutions={k: asdict(v) for k, v in institutions.items()},
            topics={k: asdict(v) for k, v in topics.items()},
            overall_difficulty=overall_difficulty,
            study_recommendations=recommendations,
            high_yield_topics=high_yield
        )

    def _generate_recommendations(
        self,
        topics: Dict[str, TopicAnalysis],
        institutions: Dict[str, InstitutionAnalysis],
        difficulty: str,
        high_yield: List[str]
    ) -> List[str]:
        """Gera recomendações de estudo personalizadas"""
        recommendations = []

        # Recomendação baseada em tópicos
        if high_yield:
            topic_names = [t.replace("_", " ").title() for t in high_yield[:3]]
            recommendations.append(
                f"Priorize os tópicos mais cobrados: {', '.join(topic_names)}"
            )

        # Recomendação por instituição
        if institutions:
            main_inst = max(
                institutions.values(),
                key=lambda x: x.document_count
            )
            if main_inst.main_topics:
                inst_topics = [t[0].replace("_", " ").title() for t in main_inst.main_topics[:3]]
                recommendations.append(
                    f"Para {main_inst.full_name}, foque em: {', '.join(inst_topics)}"
                )

        # Recomendação por dificuldade
        if difficulty == "hard":
            recommendations.append(
                "As provas têm alto nível de complexidade. Pratique casos clínicos e diagnósticos diferenciais."
            )
        elif difficulty == "easy":
            recommendations.append(
                "As provas têm formato mais direto. Revise conceitos fundamentais e protocolos."
            )
        else:
            recommendations.append(
                "Combine estudo teórico com resolução de casos clínicos."
            )

        # Recomendações fixas
        recommendations.extend([
            "Revise as últimas diretrizes das sociedades médicas brasileiras.",
            "Pratique com simulados cronometrados para melhorar gestão de tempo.",
            "Mantenha um caderno de erros para revisar antes da prova."
        ])

        return recommendations

    def _save_report(
        self,
        report: MedicalExamReport,
        analyses: List[Dict[str, Any]]
    ):
        """Salva relatório em múltiplos formatos"""
        analysis_dir = self.output_dir / "analysis"

        # Salvar JSON completo
        json_file = analysis_dir / "medical_exam_analysis.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, ensure_ascii=False, indent=2)

        # Salvar análises individuais
        individual_file = analysis_dir / "document_analyses.json"
        with open(individual_file, "w", encoding="utf-8") as f:
            json.dump(analyses, f, ensure_ascii=False, indent=2)

        # Gerar relatório de texto
        report_file = analysis_dir / "medical_exam_report.txt"
        self._write_text_report(report, analyses, report_file)

        if self.verbose:
            print(f"\n{Fore.GREEN}=== Relatórios Gerados ==={Style.RESET_ALL}")
            print(f"  📋 {report_file}")
            print(f"  📊 {json_file}")
            print(f"  📁 {individual_file}")

    def _write_text_report(
        self,
        report: MedicalExamReport,
        analyses: List[Dict[str, Any]],
        filepath: Path
    ):
        """Gera relatório em texto formatado"""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("    RELATÓRIO DE ANÁLISE DE PROVAS DE RESIDÊNCIA MÉDICA\n")
            f.write("=" * 70 + "\n")
            f.write(f"Data da análise: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n\n")

            # Resumo Geral
            f.write("RESUMO GERAL\n")
            f.write("-" * 50 + "\n")
            f.write(f"  Documentos analisados: {report.total_documents}\n")
            f.write(f"  Total de páginas: {report.total_pages}\n")
            f.write(f"  Total de palavras: {report.total_words:,}\n")
            f.write(f"  Nível de dificuldade geral: {report.overall_difficulty.upper()}\n\n")

            # Instituições
            f.write("INSTITUIÇÕES IDENTIFICADAS\n")
            f.write("-" * 50 + "\n")

            if report.institutions:
                for code, inst in report.institutions.items():
                    f.write(f"\n  {inst['full_name']} ({inst['state']})\n")
                    f.write(f"    Documentos: {inst['document_count']}\n")
                    f.write(f"    Questões estimadas: {inst['total_questions']}\n")
                    if inst['years_found']:
                        f.write(f"    Anos: {', '.join(map(str, inst['years_found']))}\n")
                    if inst['main_topics']:
                        topics = [f"{t[0].replace('_', ' ')}" for t in inst['main_topics'][:3]]
                        f.write(f"    Principais tópicos: {', '.join(topics)}\n")
            else:
                f.write("  Nenhuma instituição identificada automaticamente.\n")

            # Tópicos mais cobrados
            f.write("\n\nTÓPICOS MAIS COBRADOS (HIGH-YIELD)\n")
            f.write("-" * 50 + "\n")

            sorted_topics = sorted(
                report.topics.items(),
                key=lambda x: x[1]['estimated_weight'],
                reverse=True
            )

            for i, (topic, data) in enumerate(sorted_topics[:10], 1):
                topic_name = topic.replace("_", " ").title()
                f.write(f"\n  {i}. {topic_name}\n")
                f.write(f"     Ocorrências: {data['occurrences']}\n")
                if data['keywords_found']:
                    top_kw = list(data['keywords_found'].keys())[:5]
                    f.write(f"     Palavras-chave: {', '.join(top_kw)}\n")

            # Recomendações
            f.write("\n\nRECOMENDAÇÕES DE ESTUDO\n")
            f.write("-" * 50 + "\n")
            for i, rec in enumerate(report.study_recommendations, 1):
                f.write(f"\n  {i}. {rec}\n")

            # High-yield
            f.write("\n\nTÓPICOS PRIORITÁRIOS\n")
            f.write("-" * 50 + "\n")
            f.write("  Baseado na frequência nas provas analisadas:\n\n")
            for i, topic in enumerate(report.high_yield_topics, 1):
                f.write(f"  ★ {topic.replace('_', ' ').title()}\n")

            f.write("\n" + "=" * 70 + "\n")
            f.write("Relatório gerado automaticamente pelo Medical Exam Analyzer\n")
            f.write("=" * 70 + "\n")


def main():
    """Função principal"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Analisador de Provas de Residência Médica",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python medical_exam_analyzer.py
  python medical_exam_analyzer.py --input provas/
  python medical_exam_analyzer.py --no-ocr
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
        "-q", "--quiet",
        action="store_true",
        help="Modo silencioso"
    )

    args = parser.parse_args()

    # Criar diretório de entrada se não existir
    input_path = Path(args.input)
    if not input_path.exists():
        input_path.mkdir(parents=True)
        print(f"{Fore.YELLOW}Diretório criado: {input_path}{Style.RESET_ALL}")
        print(f"Adicione suas provas de residência médica e execute novamente.")
        return

    analyzer = MedicalExamAnalyzer(
        input_dir=args.input,
        output_dir=args.output,
        enable_ocr=not args.no_ocr,
        verbose=not args.quiet
    )

    report = analyzer.analyze_directory()

    if report and not args.quiet:
        print(f"\n{Fore.GREEN}=== Análise Concluída ==={Style.RESET_ALL}")
        print(f"  Documentos: {report.total_documents}")
        print(f"  Dificuldade: {report.overall_difficulty}")
        print(f"  High-yield: {', '.join(report.high_yield_topics[:3])}")


if __name__ == "__main__":
    main()
