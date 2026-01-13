# QUICKSTART - Início Rápido

## 3 Passos para Analisar suas Provas de Residência

### Passo 1: Instalar (2 minutos)

```bash
# Bibliotecas Python
pip install -r requirements.txt

# Tesseract + Poppler (Linux/Ubuntu)
sudo apt-get install tesseract-ocr tesseract-ocr-por poppler-utils

# Verificar instalação
python test_installation.py
```

**macOS:**
```bash
brew install tesseract tesseract-lang poppler
```

**Windows:**
- Baixe Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
- Baixe Poppler: https://github.com/oschwartz10612/poppler-windows/releases

---

### Passo 2: Organizar PDFs

```bash
# Criar diretório
mkdir pdfs

# Copiar suas provas de residência
cp ~/Downloads/prova*.pdf pdfs/
cp ~/Downloads/USP*.pdf pdfs/
cp ~/Downloads/UNIFESP*.pdf pdfs/
```

**Dica:** Quanto mais provas, melhor a análise de tópicos!

---

### Passo 3: Executar

**Opção A - Pipeline Completo (Recomendado):**
```bash
python run_complete_analysis.py
```

**Opção B - Análise Médica Específica:**
```bash
python medical_exam_analyzer.py
```

**Opção C - Apenas Extrair Texto:**
```bash
python pdf_processor.py pdfs/
```

---

## Resultados

Após a execução, você encontrará em `processed_docs/`:

```
processed_docs/
├── RELATORIO_FINAL.txt           # Resumo executivo
├── extracted_text/                # Textos extraídos
├── metadata/                      # Metadados (JSON)
├── ocr_images/                    # Imagens OCR
└── analysis/
    ├── medical_exam_report.txt   # Análise médica
    ├── outlier_report.txt        # Outliers identificados
    ├── ai_training_dataset.json  # Dataset para IA
    └── ai_prompts_ready.json     # Prompts prontos
```

---

## Próximos Passos

1. **Revise o `medical_exam_report.txt`** para ver:
   - Tópicos mais cobrados
   - Recomendações de estudo
   - Instituições identificadas

2. **Use `ai_training_dataset.json`** com:
   - ChatGPT/Claude para gerar questões
   - Treinamento de modelos personalizados
   - Análises avançadas

3. **Verifique `outlier_report.txt`** para:
   - Documentos fora do padrão
   - Possíveis problemas de extração

---

## Problemas Comuns

### OCR não funciona
```bash
# Verifique se Tesseract está instalado
tesseract --version

# Instale o idioma português
sudo apt-get install tesseract-ocr-por
```

### Erro de importação
```bash
# Reinstale as dependências
pip install -r requirements.txt --force-reinstall
```

### PDFs não processados
- Verifique se os arquivos têm extensão `.pdf`
- Tente com `--no-ocr` se o OCR estiver causando problemas

---

## Dúvidas?

Consulte o `README.md` para documentação completa ou abra uma issue no repositório.
