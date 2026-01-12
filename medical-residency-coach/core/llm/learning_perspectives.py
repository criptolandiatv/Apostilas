"""
Learning Perspective Generator - Estilo NotebookLM
==================================================

Gera multiplas perspectivas de aprendizado para um tema,
similar ao NotebookLM da Google.

Perspectivas disponiveis:
1. Resumo Executivo - Overview rapido
2. Deep Dive - Exploracao profunda
3. Casos Clinicos - Aplicacao pratica
4. Comparativo - Diferenciais diagnosticos
5. Mnemonicos - Tecnicas de memorizacao
6. High-Yield - O que mais cai em prova
7. Conexoes - Como se relaciona com outros temas
8. Perguntas Frequentes - FAQ do tema
"""

from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod


class PerspectiveType(Enum):
    """Tipos de perspectiva de aprendizado"""
    RESUMO_EXECUTIVO = "resumo_executivo"
    DEEP_DIVE = "deep_dive"
    CASOS_CLINICOS = "casos_clinicos"
    COMPARATIVO = "comparativo"
    MNEMONICOS = "mnemonicos"
    HIGH_YIELD = "high_yield"
    CONEXOES = "conexoes"
    FAQ = "faq"
    PODCAST_SCRIPT = "podcast_script"  # Estilo NotebookLM


@dataclass
class LearningPerspective:
    """Uma perspectiva de aprendizado gerada"""

    tipo: PerspectiveType
    titulo: str
    conteudo: str
    tags_relacionadas: List[str] = field(default_factory=list)
    tempo_leitura_minutos: int = 5
    nivel_dificuldade: str = "medio"  # facil, medio, avancado


@dataclass
class TopicContext:
    """Contexto de um topico para geracao de perspectivas"""

    nome: str
    tags: List[str]
    conceito_chave: str
    peso_prova: float
    taxa_erro_aluno: float
    temas_relacionados: List[str]
    questoes_exemplo: List[str] = field(default_factory=list)


class LLMProvider(ABC):
    """Interface abstrata para provedores de LLM"""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Gera texto usando o LLM"""
        pass


class MockLLMProvider(LLMProvider):
    """
    Provider mock para desenvolvimento/testes

    Em producao, substituir por OpenAI, Anthropic, etc.
    """

    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Retorna resposta mock baseada no prompt"""
        # Extrai o tipo de perspectiva do prompt
        if "resumo executivo" in prompt.lower():
            return self._mock_resumo()
        elif "deep dive" in prompt.lower():
            return self._mock_deep_dive()
        elif "caso clinico" in prompt.lower():
            return self._mock_caso_clinico()
        elif "high-yield" in prompt.lower():
            return self._mock_high_yield()
        elif "podcast" in prompt.lower():
            return self._mock_podcast()
        else:
            return self._mock_generico()

    def _mock_resumo(self) -> str:
        return """## Resumo Executivo

**Definicao:** [Topico] e uma condicao caracterizada por...

**Epidemiologia:** Prevalencia de X% na populacao geral.

**Quadro Clinico Principal:**
- Sintoma 1
- Sintoma 2
- Sintoma 3

**Diagnostico:** Gold standard e...

**Tratamento de Primeira Linha:** [Medicamento/Procedimento]

**Prognostico:** [Descricao breve]

> Lembrar: Este e um tema que aparece frequentemente em provas.
"""

    def _mock_deep_dive(self) -> str:
        return """## Deep Dive

### Fisiopatologia Detalhada

O mecanismo fisiopatologico envolve...

### Classificacao

1. **Tipo 1:** Caracteristicas...
2. **Tipo 2:** Caracteristicas...
3. **Tipo 3:** Caracteristicas...

### Criterios Diagnosticos

| Criterio | Maior | Menor |
|----------|-------|-------|
| A | X | |
| B | | X |
| C | X | |

### Diagnosticos Diferenciais

- Diferencial 1: distingue-se por...
- Diferencial 2: distingue-se por...

### Tratamento por Estagio

**Leve:** Medidas conservadoras
**Moderado:** Farmacoterapia
**Grave:** Intervencao

### Complicacoes

Lista de complicacoes mais comuns e como preveni-las.
"""

    def _mock_caso_clinico(self) -> str:
        return """## Caso Clinico

### Apresentacao

Paciente de 45 anos, sexo masculino, procura PA com queixa de...

**Historia:** Inicio ha 2 dias, progressao...

**Exame Fisico:**
- PA: 130/80 mmHg
- FC: 88 bpm
- Achado relevante: ...

### Pergunta

Qual o diagnostico mais provavel e a conduta inicial?

### Discussao

**Diagnostico:** Baseado nos achados de...

**Conduta:**
1. Primeiro passo
2. Segundo passo
3. Terceiro passo

**Armadilhas Comuns:**
- Erro frequente 1
- Erro frequente 2
"""

    def _mock_high_yield(self) -> str:
        return """## High-Yield para Prova

### TOP 5 Pontos Mais Cobrados

1. **Ponto 1** - Aparece em 80% das provas
2. **Ponto 2** - Classico de prova
3. **Ponto 3** - Sempre cai
4. **Ponto 4** - Cobrado indiretamente
5. **Ponto 5** - Diagnostico diferencial frequente

### Pegadinhas Classicas

- A banca gosta de confundir X com Y
- Atencao para o detalhe Z
- Nao confundir A com B

### Valores de Referencia para Decorar

| Parametro | Valor |
|-----------|-------|
| Parametro 1 | > X |
| Parametro 2 | < Y |
| Parametro 3 | Z-W |

### Tratamento Esquematizado

```
Leve -> Medida A
Moderado -> Medida A + B
Grave -> Medida A + B + C
```
"""

    def _mock_podcast(self) -> str:
        return """## Script de Podcast (Estilo NotebookLM)

**[INTRO - 30s]**

Host 1: "Fala, pessoal! Hoje vamos falar sobre [Topico], um assunto que CAI MUITO em prova!"

Host 2: "Isso mesmo! E o mais legal e que quando voce entende a logica, fica facil."

**[CONCEITO PRINCIPAL - 2min]**

Host 1: "Entao, pra comecar, vamos pensar assim: imagina que..."

Host 2: "Exato! E sabe o que e interessante? Muita gente confunde com..."

**[CASO PRATICO - 2min]**

Host 1: "Vou dar um exemplo: chega um paciente na emergencia com..."

Host 2: "Opa, e ai? Qual seria sua primeira hipotese?"

Host 1: "Pois e, a maioria pensa em X, mas o pulo do gato e..."

**[PEGADINHAS DE PROVA - 1min]**

Host 2: "Agora, atencao! A banca ADORA fazer essa pergunta..."

Host 1: "Verdade! A dica e: sempre que ver Y, pensa em Z."

**[RESUMO FINAL - 30s]**

Host 2: "Pra finalizar, os 3 pontos que voce NAO pode esquecer:"

Host 1: "1) ... 2) ... 3) ..."

Host 2: "E isso ai! Bons estudos e ate a proxima!"
"""

    def _mock_generico(self) -> str:
        return """## Conteudo Gerado

Este e um conteudo gerado automaticamente sobre o topico solicitado.

### Pontos Principais

- Ponto 1
- Ponto 2
- Ponto 3

### Detalhes

Mais informacoes sobre o tema...
"""


class LearningPerspectiveGenerator:
    """
    Gerador de Perspectivas de Aprendizado

    Inspirado no NotebookLM, gera multiplas formas de
    aprender o mesmo conteudo.
    """

    def __init__(self, llm_provider: Optional[LLMProvider] = None):
        self.llm = llm_provider or MockLLMProvider()

        # Templates de prompt por tipo de perspectiva
        self.prompt_templates = {
            PerspectiveType.RESUMO_EXECUTIVO: self._template_resumo,
            PerspectiveType.DEEP_DIVE: self._template_deep_dive,
            PerspectiveType.CASOS_CLINICOS: self._template_caso_clinico,
            PerspectiveType.COMPARATIVO: self._template_comparativo,
            PerspectiveType.MNEMONICOS: self._template_mnemonicos,
            PerspectiveType.HIGH_YIELD: self._template_high_yield,
            PerspectiveType.CONEXOES: self._template_conexoes,
            PerspectiveType.FAQ: self._template_faq,
            PerspectiveType.PODCAST_SCRIPT: self._template_podcast,
        }

    def _template_resumo(self, context: TopicContext) -> str:
        return f"""Gere um RESUMO EXECUTIVO sobre {context.nome} para um estudante de medicina preparando para residencia.

Conceito-chave: {context.conceito_chave}
Temas relacionados: {', '.join(context.temas_relacionados)}

O resumo deve conter:
1. Definicao em 1-2 frases
2. Epidemiologia (se aplicavel)
3. Quadro clinico principal (3-5 pontos)
4. Diagnostico gold-standard
5. Tratamento de primeira linha
6. Prognostico

Formato: Markdown com headers e bullet points.
Tom: Direto e objetivo, como um resumo de revisao rapida.
"""

    def _template_deep_dive(self, context: TopicContext) -> str:
        return f"""Gere um DEEP DIVE detalhado sobre {context.nome} para um estudante de medicina.

Conceito-chave: {context.conceito_chave}
Taxa de erro do aluno: {context.taxa_erro_aluno:.0%}

Inclua:
1. Fisiopatologia detalhada
2. Classificacoes
3. Criterios diagnosticos (tabelas)
4. Diagnosticos diferenciais
5. Tratamento por estagio
6. Complicacoes

Se a taxa de erro e alta, de mais enfase nos pontos que causam confusao.

Formato: Markdown academico com tabelas.
Tom: Didatico e completo.
"""

    def _template_caso_clinico(self, context: TopicContext) -> str:
        return f"""Crie um CASO CLINICO sobre {context.nome} no estilo de questao de prova de residencia.

Peso na prova: {context.peso_prova:.2f}
Conceito testado: {context.conceito_chave}

O caso deve:
1. Apresentar historia clinica realista
2. Incluir exame fisico relevante
3. Ter uma pergunta de multipla escolha
4. Explicar o raciocinio da resposta correta
5. Explicar por que as outras opcoes estao erradas
6. Listar "armadilhas" comuns

Formato: Caso clinico estruturado com discussao.
"""

    def _template_comparativo(self, context: TopicContext) -> str:
        return f"""Crie uma tabela COMPARATIVA entre {context.nome} e seus principais diferenciais.

Temas relacionados para comparar: {', '.join(context.temas_relacionados[:5])}

A tabela deve incluir:
- Epidemiologia
- Quadro clinico
- Exames diagnosticos
- Tratamento
- Prognostico

Formato: Tabela Markdown clara e facil de memorizar.
Adicione uma secao "DICAS PARA NAO CONFUNDIR" no final.
"""

    def _template_mnemonicos(self, context: TopicContext) -> str:
        return f"""Crie MNEMONICOS e tecnicas de memorizacao para {context.nome}.

Conceito-chave: {context.conceito_chave}

Gere:
1. Acronimos (pelo menos 2)
2. Associacoes visuais
3. Frases para memorizar
4. Analogias do dia-a-dia
5. "Musica" ou rima (se possivel)

Os mnemonicos devem ser:
- Faceis de lembrar
- Relacionados ao conteudo real
- Uteis para prova

Formato: Lista com explicacao de cada tecnica.
"""

    def _template_high_yield(self, context: TopicContext) -> str:
        return f"""Gere conteudo HIGH-YIELD sobre {context.nome} focado em PROVA DE RESIDENCIA.

Peso na prova: {context.peso_prova:.2f}
Taxa de erro do aluno: {context.taxa_erro_aluno:.0%}

Inclua:
1. TOP 5 pontos mais cobrados
2. Pegadinhas classicas da banca
3. Valores de referencia para decorar
4. Fluxograma de tratamento simplificado
5. "Red flags" que a banca adora cobrar

Formato: Listas e tabelas para revisao rapida.
Tom: Pragmatico, focado no que CAI EM PROVA.
"""

    def _template_conexoes(self, context: TopicContext) -> str:
        return f"""Mapeie as CONEXOES de {context.nome} com outros temas.

Temas relacionados: {', '.join(context.temas_relacionados)}

Descreva:
1. Como {context.nome} se conecta com cada tema relacionado
2. Quando um leva ao outro (causalidade)
3. Quando aparecem juntos na mesma questao
4. Sequencia logica de estudo

Formato: Diagrama textual de conexoes + explicacoes.
"""

    def _template_faq(self, context: TopicContext) -> str:
        return f"""Crie um FAQ (Perguntas Frequentes) sobre {context.nome}.

Conceito-chave: {context.conceito_chave}
Taxa de erro: {context.taxa_erro_aluno:.0%}

Gere 10 perguntas no estilo:
- "Qual a diferenca entre X e Y?"
- "Quando usar A vs B?"
- "Por que acontece Z?"
- "Como lembrar de W?"

Foque nas duvidas que um estudante teria ao estudar este tema.
Respostas devem ser diretas e objetivas.
"""

    def _template_podcast(self, context: TopicContext) -> str:
        return f"""Crie um SCRIPT DE PODCAST no estilo NotebookLM sobre {context.nome}.

Peso na prova: {context.peso_prova:.2f}
Conceito-chave: {context.conceito_chave}

O podcast deve:
1. Ter 2 hosts conversando de forma descontraida
2. Durar aproximadamente 5 minutos de leitura
3. Explicar o tema de forma simples e memoravel
4. Incluir analogias e exemplos do dia-a-dia
5. Terminar com os pontos principais para lembrar

Estrutura:
- [INTRO - 30s]
- [CONCEITO PRINCIPAL - 2min]
- [CASO PRATICO - 2min]
- [PEGADINHAS DE PROVA - 1min]
- [RESUMO FINAL - 30s]

Tom: Conversacional, como dois amigos estudando juntos.
"""

    def gerar_perspectiva(
        self,
        context: TopicContext,
        tipo: PerspectiveType
    ) -> LearningPerspective:
        """
        Gera uma perspectiva de aprendizado especifica
        """
        # Obtem template
        template_fn = self.prompt_templates.get(tipo)
        if not template_fn:
            raise ValueError(f"Tipo de perspectiva nao suportado: {tipo}")

        prompt = template_fn(context)

        # Gera conteudo via LLM
        conteudo = self.llm.generate(prompt)

        # Calcula tempo de leitura (aproximado)
        palavras = len(conteudo.split())
        tempo_leitura = max(1, palavras // 200)  # ~200 palavras/minuto

        # Determina nivel de dificuldade
        nivel = "medio"
        if tipo == PerspectiveType.DEEP_DIVE:
            nivel = "avancado"
        elif tipo in [PerspectiveType.RESUMO_EXECUTIVO, PerspectiveType.MNEMONICOS]:
            nivel = "facil"

        return LearningPerspective(
            tipo=tipo,
            titulo=f"{tipo.value.replace('_', ' ').title()}: {context.nome}",
            conteudo=conteudo,
            tags_relacionadas=context.tags,
            tempo_leitura_minutos=tempo_leitura,
            nivel_dificuldade=nivel,
        )

    def gerar_todas_perspectivas(
        self,
        context: TopicContext
    ) -> List[LearningPerspective]:
        """
        Gera todas as perspectivas disponiveis para um topico
        """
        perspectivas = []

        for tipo in PerspectiveType:
            try:
                perspectiva = self.gerar_perspectiva(context, tipo)
                perspectivas.append(perspectiva)
            except Exception as e:
                # Log erro mas continua com outras perspectivas
                print(f"Erro gerando {tipo.value}: {e}")

        return perspectivas

    def gerar_perspectivas_prioritarias(
        self,
        context: TopicContext,
        taxa_erro_aluno: float
    ) -> List[LearningPerspective]:
        """
        Gera perspectivas baseado na necessidade do aluno

        Se taxa de erro alta: High-Yield + Casos + Mnemonicos
        Se taxa de erro baixa: Deep Dive + Conexoes
        """
        if taxa_erro_aluno > 0.5:
            # Aluno esta com dificuldade: material mais direto
            tipos = [
                PerspectiveType.HIGH_YIELD,
                PerspectiveType.CASOS_CLINICOS,
                PerspectiveType.MNEMONICOS,
                PerspectiveType.FAQ,
            ]
        else:
            # Aluno ja domina basico: aprofundar
            tipos = [
                PerspectiveType.DEEP_DIVE,
                PerspectiveType.CONEXOES,
                PerspectiveType.COMPARATIVO,
            ]

        return [self.gerar_perspectiva(context, tipo) for tipo in tipos]

    def exportar_para_markdown(
        self,
        perspectivas: List[LearningPerspective],
        titulo: str
    ) -> str:
        """
        Exporta lista de perspectivas como documento Markdown unico
        """
        sections = [
            f"# {titulo}",
            "",
            "*Multiplas perspectivas de aprendizado geradas por IA*",
            "",
            "---",
            "",
        ]

        for p in perspectivas:
            sections.extend([
                f"## {p.titulo}",
                "",
                f"*Tempo de leitura: ~{p.tempo_leitura_minutos} min | Nivel: {p.nivel_dificuldade}*",
                "",
                p.conteudo,
                "",
                "---",
                "",
            ])

        return "\n".join(sections)
