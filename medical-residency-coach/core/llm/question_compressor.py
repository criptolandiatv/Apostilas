"""
Question Compressor - Compressao de Questoes
============================================

Remove excesso de informacao das questoes, permitindo
que o aluno pratique mais em menos tempo.

Antes:
"Paciente de 45 anos, sexo masculino, natural de Sao Paulo,
procedente de Campinas, casado, catolico, engenheiro civil
aposentado, procura pronto-socorro com queixa de..."

Depois:
"Homem, 45 anos, procura PS com queixa de..."

O objetivo e extrair APENAS a informacao clinicamente relevante.
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import re


@dataclass
class CompressedQuestion:
    """Questao comprimida com metadados"""

    id: str
    original: str
    comprimido: str
    tags_extraidas: List[str]
    conceito_chave: str
    taxa_compressao: float  # 0-1, quanto menor melhor
    informacao_removida: List[str]


class QuestionCompressor:
    """
    Compressor de Questoes

    Remove informacao irrelevante mantendo o essencial
    para treino mais eficiente.
    """

    def __init__(self):
        # Padroes de informacao irrelevante
        self.padroes_irrelevantes = [
            # Dados sociodemograficos excessivos
            r"natural de \w+",
            r"procedente de \w+",
            r"casad[oa]",
            r"solteir[oa]",
            r"divorciad[oa]",
            r"viuv[oa]",
            r"catolic[oa]",
            r"evangelic[oa]",
            r"espirita",
            r"aposentad[oa]",
            r"professor[a]?",
            r"engenheiro[a]?",
            r"advogad[oa]",
            r"comerciante",
            r"do lar",
            r"autonomo",

            # Redundancias
            r"comparece ao",
            r"da entrada no",
            r"da entrada em",
            r"procura atendimento em",

            # Informacao de contexto desnecessaria
            r"trazido por familiares",
            r"acompanhad[oa] (pelo|pela|por)",
            r"refere que",
            r"relata que",
            r"informa que",
            r"conta que",
            r"menciona que",

            # Informacao temporal vaga
            r"ha alguns dias",
            r"ha algum tempo",
            r"recentemente",
        ]

        # Substituicoes para padronizar
        self.substituicoes = {
            r"paciente do sexo masculino": "homem",
            r"paciente do sexo feminino": "mulher",
            r"sexo masculino": "homem",
            r"sexo feminino": "mulher",
            r"pronto-socorro": "PS",
            r"pronto socorro": "PS",
            r"unidade basica de saude": "UBS",
            r"ambulatorio": "ambulatorio",
            r"anos de idade": "anos",
            r"queixa principal": "QP",
            r"historia da doenca atual": "HDA",
            r"historia patologica pregressa": "HPP",
            r"historia familiar": "HF",
            r"antecedentes pessoais": "AP",
            r"antecedentes familiares": "AF",
            r"exame fisico": "EF",
            r"pressao arterial": "PA",
            r"frequencia cardiaca": "FC",
            r"frequencia respiratoria": "FR",
            r"temperatura axilar": "Tax",
            r"saturacao de oxigenio": "SatO2",
        }

        # Tags medicas conhecidas (para extracao)
        self.tags_conhecidas = {
            # Sintomas
            "dor toracica": ["Cardio", "Emergencia", "DorToracica"],
            "dispneia": ["Pneumo", "Cardio", "Dispneia"],
            "dor abdominal": ["Gastro", "Emergencia", "DorAbdominal"],
            "febre": ["Infecto", "Febre"],
            "cefaleia": ["Neuro", "Cefaleia"],
            "convulsao": ["Neuro", "Emergencia", "Convulsao"],
            "sincope": ["Cardio", "Neuro", "Sincope"],
            "diarreia": ["Gastro", "Infecto", "Diarreia"],
            "vomito": ["Gastro", "Vomito"],
            "ictericia": ["Gastro", "Hepato", "Ictericia"],
            "edema": ["Cardio", "Nefro", "Edema"],
            "hematuria": ["Nefro", "Uro", "Hematuria"],
            "oliguria": ["Nefro", "Emergencia", "Oliguria"],
            "confusao mental": ["Neuro", "Emergencia", "Delirium"],

            # Diagnosticos
            "infarto": ["Cardio", "Emergencia", "IAM"],
            "avc": ["Neuro", "Emergencia", "AVC"],
            "pneumonia": ["Pneumo", "Infecto", "Pneumonia"],
            "diabetes": ["Endocrino", "DM"],
            "hipertensao": ["Cardio", "HAS"],
            "insuficiencia cardiaca": ["Cardio", "IC"],
            "insuficiencia renal": ["Nefro", "IRC"],
            "cirrose": ["Gastro", "Hepato", "Cirrose"],
            "pancreatite": ["Gastro", "Pancreatite"],
            "apendicite": ["Cirurgia", "Emergencia", "Apendicite"],
            "colecistite": ["Cirurgia", "Gastro", "Colecistite"],
            "sepse": ["Infecto", "Emergencia", "Sepse"],
            "meningite": ["Infecto", "Neuro", "Meningite"],
            "hiv": ["Infecto", "HIV"],
            "tuberculose": ["Infecto", "Pneumo", "TB"],
            "cancer": ["Onco"],
            "leucemia": ["Hemato", "Onco", "Leucemia"],
            "linfoma": ["Hemato", "Onco", "Linfoma"],
            "anemia": ["Hemato", "Anemia"],
            "gestante": ["GO", "Gestacao"],
            "gravida": ["GO", "Gestacao"],
            "parto": ["GO", "Parto"],
            "pre-eclampsia": ["GO", "Emergencia", "PreEclampsia"],

            # Exames
            "eletrocardiograma": ["Cardio", "ECG"],
            "ecg": ["Cardio", "ECG"],
            "raio-x": ["Imagem", "RX"],
            "tomografia": ["Imagem", "TC"],
            "ressonancia": ["Imagem", "RM"],
            "ultrassom": ["Imagem", "USG"],
            "hemograma": ["Lab", "Hemograma"],
            "troponina": ["Cardio", "Lab", "Troponina"],
            "creatinina": ["Nefro", "Lab"],
            "tgo": ["Hepato", "Lab"],
            "tgp": ["Hepato", "Lab"],
            "bilirrubina": ["Hepato", "Lab"],
            "liquor": ["Neuro", "Lab", "Liquor"],

            # Tratamentos
            "antibiotico": ["Infecto", "ATB"],
            "anticoagulante": ["Hemato", "Cardio", "Anticoagulacao"],
            "insulina": ["Endocrino", "DM", "Insulina"],
            "corticoide": ["Reumato", "Corticoide"],
            "quimioterapia": ["Onco", "QT"],
            "radioterapia": ["Onco", "RT"],
            "cirurgia": ["Cirurgia"],
            "laparotomia": ["Cirurgia", "Emergencia"],
            "intubacao": ["Emergencia", "IOT"],
            "ventilacao mecanica": ["Emergencia", "VM"],
        }

    def _remover_padroes_irrelevantes(self, texto: str) -> Tuple[str, List[str]]:
        """Remove padroes irrelevantes e retorna texto limpo + removidos"""
        removidos = []
        resultado = texto

        for padrao in self.padroes_irrelevantes:
            matches = re.findall(padrao, resultado, re.IGNORECASE)
            removidos.extend(matches)
            resultado = re.sub(padrao, "", resultado, flags=re.IGNORECASE)

        return resultado, removidos

    def _aplicar_substituicoes(self, texto: str) -> str:
        """Aplica substituicoes para padronizar termos"""
        resultado = texto

        for padrao, substituto in self.substituicoes.items():
            resultado = re.sub(padrao, substituto, resultado, flags=re.IGNORECASE)

        return resultado

    def _limpar_espacos(self, texto: str) -> str:
        """Remove espacos extras e normaliza pontuacao"""
        # Remove espacos multiplos
        texto = re.sub(r'\s+', ' ', texto)

        # Remove espacos antes de pontuacao
        texto = re.sub(r'\s+([,\.;:!?])', r'\1', texto)

        # Remove espacos no inicio e fim
        texto = texto.strip()

        # Remove virgulas duplicadas
        texto = re.sub(r',\s*,', ',', texto)

        return texto

    def _extrair_tags(self, texto: str) -> List[str]:
        """Extrai tags medicas do texto"""
        texto_lower = texto.lower()
        tags = set()

        for termo, tag_list in self.tags_conhecidas.items():
            if termo in texto_lower:
                tags.update(tag_list)

        return sorted(list(tags))

    def _identificar_conceito_chave(self, texto: str, tags: List[str]) -> str:
        """Identifica o conceito-chave principal da questao"""
        texto_lower = texto.lower()

        # Prioriza por frequencia em provas
        prioridade = [
            "IAM", "AVC", "Sepse", "Pneumonia", "Meningite",
            "Apendicite", "Pancreatite", "IC", "IRC",
            "DM", "HAS", "HIV", "TB", "Gestacao"
        ]

        for conceito in prioridade:
            if conceito in tags:
                return conceito

        # Retorna primeira tag se existir
        return tags[0] if tags else "Clinica Geral"

    def comprimir(
        self,
        questao_id: str,
        texto_original: str
    ) -> CompressedQuestion:
        """
        Comprime uma questao removendo informacao irrelevante

        Returns:
            CompressedQuestion com texto comprimido e metadados
        """
        # Remove padroes irrelevantes
        texto, removidos = self._remover_padroes_irrelevantes(texto_original)

        # Aplica substituicoes
        texto = self._aplicar_substituicoes(texto)

        # Limpa espacos
        texto = self._limpar_espacos(texto)

        # Extrai tags
        tags = self._extrair_tags(texto_original)

        # Identifica conceito-chave
        conceito = self._identificar_conceito_chave(texto_original, tags)

        # Calcula taxa de compressao
        len_original = len(texto_original)
        len_comprimido = len(texto)
        taxa_compressao = len_comprimido / len_original if len_original > 0 else 1.0

        return CompressedQuestion(
            id=questao_id,
            original=texto_original,
            comprimido=texto,
            tags_extraidas=tags,
            conceito_chave=conceito,
            taxa_compressao=taxa_compressao,
            informacao_removida=removidos,
        )

    def comprimir_lote(
        self,
        questoes: List[Tuple[str, str]]  # [(id, texto), ...]
    ) -> List[CompressedQuestion]:
        """Comprime multiplas questoes"""
        return [self.comprimir(q_id, texto) for q_id, texto in questoes]

    def gerar_estatisticas(
        self,
        questoes_comprimidas: List[CompressedQuestion]
    ) -> Dict:
        """Gera estatisticas sobre a compressao"""
        if not questoes_comprimidas:
            return {}

        taxas = [q.taxa_compressao for q in questoes_comprimidas]
        tags_todas = []
        for q in questoes_comprimidas:
            tags_todas.extend(q.tags_extraidas)

        # Conta tags mais frequentes
        from collections import Counter
        tag_counter = Counter(tags_todas)

        return {
            "total_questoes": len(questoes_comprimidas),
            "taxa_compressao_media": sum(taxas) / len(taxas),
            "taxa_compressao_minima": min(taxas),
            "taxa_compressao_maxima": max(taxas),
            "economia_media": f"{(1 - sum(taxas) / len(taxas)):.0%}",
            "tags_mais_frequentes": tag_counter.most_common(10),
            "total_tags_unicas": len(set(tags_todas)),
        }
