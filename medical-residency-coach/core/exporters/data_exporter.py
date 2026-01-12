"""
Data Exporter - Exportacao de Dados
===================================

Exporta dados do sistema para diversos formatos:
- CSV (para analise em Excel/Sheets)
- JSON (para APIs)
- Parquet (para analise em Python/Pandas)
"""

from typing import List, Dict, Optional, Any
from pathlib import Path
from datetime import datetime
import json
import csv

from ..models.question import Question
from ..models.student import StudentProfile


class DataExporter:
    """
    Exportador generico de dados

    Suporta multiplos formatos de saida.
    """

    def __init__(self, output_dir: str = "./exports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _gerar_timestamp(self) -> str:
        """Gera timestamp para nome de arquivo"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def exportar_questoes_csv(
        self,
        questoes: List[Question],
        filename: Optional[str] = None
    ) -> str:
        """Exporta questoes para CSV"""
        if filename is None:
            filename = f"questoes_{self._gerar_timestamp()}.csv"

        filepath = self.output_dir / filename

        if not questoes:
            return str(filepath)

        # Converte para lista de dicts
        rows = [q.to_dataset_row() for q in questoes]

        # Escreve CSV
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        return str(filepath)

    def exportar_questoes_json(
        self,
        questoes: List[Question],
        filename: Optional[str] = None
    ) -> str:
        """Exporta questoes para JSON"""
        if filename is None:
            filename = f"questoes_{self._gerar_timestamp()}.json"

        filepath = self.output_dir / filename

        data = [q.to_dataset_row() for q in questoes]

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return str(filepath)

    def exportar_perfil_aluno(
        self,
        perfil: StudentProfile,
        filename: Optional[str] = None
    ) -> str:
        """Exporta perfil do aluno para JSON"""
        if filename is None:
            filename = f"perfil_{perfil.id}_{self._gerar_timestamp()}.json"

        filepath = self.output_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(perfil.to_json())

        return str(filepath)

    def exportar_metricas_performance(
        self,
        metricas: Dict[str, Any],
        filename: Optional[str] = None
    ) -> str:
        """Exporta metricas de performance"""
        if filename is None:
            filename = f"metricas_{self._gerar_timestamp()}.json"

        filepath = self.output_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(metricas, f, ensure_ascii=False, indent=2)

        return str(filepath)

    def exportar_relatorio_markdown(
        self,
        titulo: str,
        conteudo: str,
        filename: Optional[str] = None
    ) -> str:
        """Exporta relatorio em Markdown"""
        if filename is None:
            slug = titulo.lower().replace(" ", "_")[:30]
            filename = f"relatorio_{slug}_{self._gerar_timestamp()}.md"

        filepath = self.output_dir / filename

        full_content = f"""# {titulo}

*Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M')}*

---

{conteudo}
"""

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_content)

        return str(filepath)

    def exportar_dataset_treino(
        self,
        questoes: List[Question],
        formato: str = "jsonl"
    ) -> str:
        """
        Exporta dataset para treino de modelos

        Formato JSONL e comum para fine-tuning de LLMs.
        """
        filename = f"dataset_treino_{self._gerar_timestamp()}.{formato}"
        filepath = self.output_dir / filename

        if formato == "jsonl":
            with open(filepath, "w", encoding="utf-8") as f:
                for q in questoes:
                    # Formato para treino de LLM
                    row = {
                        "prompt": q.enunciado_comprimido or q.enunciado_original,
                        "tags": q.tags,
                        "conceito": q.conceito_chave,
                        "instituicao": q.instituicao,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            # CSV
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["texto", "tags", "conceito", "instituicao"])
                for q in questoes:
                    writer.writerow([
                        q.enunciado_comprimido or q.enunciado_original,
                        "|".join(q.tags),
                        q.conceito_chave,
                        q.instituicao,
                    ])

        return str(filepath)
