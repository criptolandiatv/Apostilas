# Medical Exam Analysis Pipeline

Pipeline completo para processamento e análise de provas de residência médica.

## Funcionalidades

- Extração de texto de PDFs (nativo + OCR automático)
- Identificação de instituições (USP, UNIFESP, UNICAMP, etc.)
- Análise de tópicos mais cobrados
- Classificação por nível de dificuldade
- Detecção de outliers com 3 métodos estatísticos
- Preparação de datasets para treinamento de IA
- Recomendações personalizadas de estudo

---

## Início Rápido

```bash
# 1. Instalar dependências
pip install -r requirements.txt
sudo apt-get install tesseract-ocr tesseract-ocr-por poppler-utils

# 2. Verificar instalação
python test_installation.py

# 3. Adicionar PDFs
mkdir pdfs && cp ~/Downloads/*.pdf pdfs/

# 4. Executar
python run_complete_analysis.py
```

Veja `QUICKSTART.md` para instruções detalhadas.

---

## Scripts Principais

| Script | Descrição |
|--------|-----------|
| `run_complete_analysis.py` | Pipeline completo automático |
| `medical_exam_analyzer.py` | Análise específica para provas médicas |
| `pdf_processor.py` | Extração de texto + OCR |
| `outlier_analyzer.py` | Análise estatística de outliers |
| `test_installation.py` | Verificação de instalação |

---

## Estrutura de Saída

```
processed_docs/
├── RELATORIO_FINAL.txt           # Resumo executivo
├── extracted_text/                # Textos extraídos (.txt)
├── metadata/                      # Metadados (.json)
├── ocr_images/                    # Imagens processadas por OCR
└── analysis/
    ├── medical_exam_report.txt   # Análise médica detalhada
    ├── outlier_report.txt        # Documentos atípicos
    ├── ai_training_dataset.json  # Dataset para IA
    └── ai_prompts_ready.json     # Prompts prontos para usar
```

---

## Detalhes dos Scripts

### run_complete_analysis.py

Pipeline completo que executa todas as etapas:

```bash
python run_complete_analysis.py
python run_complete_analysis.py --input provas/ --output resultados/
python run_complete_analysis.py --no-ocr  # Sem OCR
python run_complete_analysis.py --check   # Apenas verificar dependências
```

### medical_exam_analyzer.py

Análise especializada para provas de residência:

- Detecta instituições automaticamente
- Identifica tópicos mais cobrados por especialidade
- Estima nível de dificuldade
- Gera recomendações de estudo

```bash
python medical_exam_analyzer.py
python medical_exam_analyzer.py --input provas/
```

### pdf_processor.py

Extração de texto com suporte a OCR:

```bash
python pdf_processor.py documento.pdf
python pdf_processor.py pdfs/ --output textos/
python pdf_processor.py pdfs/ --no-ocr --lang por
```

### outlier_analyzer.py

Identificação de documentos atípicos usando:
- Z-Score (sensível)
- IQR - Interquartile Range (robusto)
- Modified Z-Score com MAD (muito robusto)

```bash
python outlier_analyzer.py processed_docs/metadata/
python outlier_analyzer.py data/ --zscore 3.0
python outlier_analyzer.py data/ --prepare-ai
```

---

## Requisitos

### Python (>= 3.8)

```bash
pip install -r requirements.txt
```

Principais dependências:
- PyPDF2, pdfplumber (extração de PDF)
- pytesseract, pdf2image, Pillow (OCR)
- pandas, numpy, scipy (análise de dados)
- nltk, unidecode (processamento de texto)
- tqdm, colorama (interface)

### Sistema (para OCR)

**Linux/Ubuntu:**
```bash
sudo apt-get install tesseract-ocr tesseract-ocr-por poppler-utils
```

**macOS:**
```bash
brew install tesseract tesseract-lang poppler
```

**Windows:**
- [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- [Poppler](https://github.com/oschwartz10612/poppler-windows/releases)

---

## Casos de Uso

### 1. Análise de Provas de Residência

```bash
# Organizar provas por instituição
mkdir -p pdfs/{usp,unifesp,unicamp}
cp provas_usp*.pdf pdfs/usp/
cp provas_unifesp*.pdf pdfs/unifesp/

# Executar análise
python medical_exam_analyzer.py --input pdfs/
```

### 2. Preparar Dataset para ChatGPT/Claude

```bash
# Processar documentos
python run_complete_analysis.py

# Usar o dataset gerado
cat processed_docs/analysis/ai_training_dataset.json
```

### 3. Identificar Documentos Problemáticos

```bash
# Analisar outliers
python outlier_analyzer.py processed_docs/metadata/

# Ver relatório
cat processed_docs/analysis/outlier_report.txt
```

---

## Instituições Suportadas

O analisador médico reconhece automaticamente:

- USP (Universidade de São Paulo)
- UNIFESP (Universidade Federal de São Paulo)
- UNICAMP (Universidade Estadual de Campinas)
- UNESP (Universidade Estadual Paulista)
- Santa Casa SP
- UFRJ, UERJ (Rio de Janeiro)
- UFMG (Minas Gerais)
- UFPR (Paraná)
- UFRGS (Rio Grande do Sul)
- ENARE (Nacional)
- SUS-SP

---

## Tópicos Médicos Analisados

- Clínica Médica
- Cirurgia Geral
- Pediatria
- Ginecologia e Obstetrícia
- Medicina Preventiva / Saúde Coletiva
- Psiquiatria
- Emergência / Urgência
- Infectologia
- Cardiologia
- Ortopedia
- Neurologia
- Dermatologia

---

## Troubleshooting

### OCR não funciona

```bash
# Verificar Tesseract
tesseract --version
tesseract --list-langs

# Instalar idioma português
sudo apt-get install tesseract-ocr-por
```

### Erro de memória com PDFs grandes

```bash
# Usar DPI menor
python pdf_processor.py documento.pdf --dpi 150
```

### Importação falha

```bash
# Reinstalar dependências
pip install -r requirements.txt --force-reinstall

# Verificar instalação
python test_installation.py
```

---

## Contribuindo

1. Fork o repositório
2. Crie uma branch (`git checkout -b feature/nova-funcionalidade`)
3. Commit suas mudanças (`git commit -am 'Adiciona nova funcionalidade'`)
4. Push para a branch (`git push origin feature/nova-funcionalidade`)
5. Abra um Pull Request

---

## Licença

Este projeto é distribuído sob a licença MIT.

---

## Links Relacionados

- [Asimov Academy](https://asimov.academy/)
- [Cursos](https://hub.asimov.academy/cursos)
- [Projetos](https://hub.asimov.academy/projetos/)
- [Materiais](https://hub.asimov.academy/materiais/)

### Redes Sociais
- [Instagram](https://www.instagram.com/asimov.academy/)
- [YouTube](https://www.youtube.com/c/AsimovAcademy)
- [TikTok](https://www.tiktok.com/@asimov.academy)
- [LinkedIn](https://br.linkedin.com/school/asimov-academy/)
