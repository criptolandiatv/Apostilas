"""
Medical Residency Coach - Exemplo de Uso
=========================================

Este script demonstra como usar o pipeline completo
para analise de questoes e recomendacao personalizada.
"""

from datetime import datetime, timedelta
from core.pipeline import (
    MedicalResidencyPipeline,
    PipelineConfig,
    criar_pipeline_padrao,
    criar_questao_exemplo,
)
from core.models.student import StudentProfile


def main():
    print("=" * 60)
    print("  MEDICAL RESIDENCY COACH - DEMONSTRACAO")
    print("=" * 60)
    print()

    # ==========================================
    # 1. CRIAR PIPELINE
    # ==========================================
    print("[1/7] Criando pipeline...")

    config = PipelineConfig(
        instituicao_alvo="USP",
        n_clusters=5,
        algoritmo_mab="thompson",
        obsidian_vault_path="./obsidian_demo",
        export_path="./exports_demo",
    )

    pipeline = MedicalResidencyPipeline(config)
    print("    Pipeline criado com sucesso!")

    # ==========================================
    # 2. CARREGAR QUESTOES DE EXEMPLO
    # ==========================================
    print("\n[2/7] Carregando questoes de exemplo...")

    # Simulando questoes de provas anteriores
    questoes_exemplo = [
        # Cardiologia
        criar_questao_exemplo("Q001", "USP", 2023, ["IAM", "Cardio", "Emergencia"],
            "Paciente 55 anos, dor toracica, supradesnivelamento ST em V1-V4..."),
        criar_questao_exemplo("Q002", "USP", 2023, ["IAM", "ECG", "Cardio"],
            "Sobre o eletrocardiograma no infarto agudo..."),
        criar_questao_exemplo("Q003", "USP", 2022, ["IC", "Cardio"],
            "Paciente com dispneia aos esforcos, edema MMII..."),
        criar_questao_exemplo("Q004", "USP", 2022, ["HAS", "Cardio"],
            "Homem 60 anos, PA 180x110, qual a conduta..."),
        criar_questao_exemplo("Q005", "USP", 2021, ["Arritmia", "Cardio", "ECG"],
            "Paciente com palpitacoes, ECG mostra..."),

        # Pneumologia
        criar_questao_exemplo("Q006", "USP", 2023, ["Pneumonia", "Pneumo", "Infecto"],
            "Paciente com febre, tosse produtiva, RX com consolidacao..."),
        criar_questao_exemplo("Q007", "USP", 2022, ["TB", "Pneumo", "Infecto"],
            "Paciente com tosse ha 3 semanas, sudorese noturna..."),
        criar_questao_exemplo("Q008", "USP", 2022, ["DPOC", "Pneumo"],
            "Tabagista 40 anos-maco, espirometria mostra..."),

        # Gastroenterologia
        criar_questao_exemplo("Q009", "USP", 2023, ["Pancreatite", "Gastro", "Emergencia"],
            "Paciente com dor abdominal em faixa, amilase elevada..."),
        criar_questao_exemplo("Q010", "USP", 2022, ["Cirrose", "Gastro", "Hepato"],
            "Paciente com ascite, ictericia, varizes esofagicas..."),

        # Infectologia
        criar_questao_exemplo("Q011", "USP", 2023, ["HIV", "Infecto"],
            "Paciente com CD4 150, qual profilaxia indicada..."),
        criar_questao_exemplo("Q012", "USP", 2023, ["Sepse", "Infecto", "Emergencia"],
            "Paciente com qSOFA positivo, qual a conduta inicial..."),

        # Neurologia
        criar_questao_exemplo("Q013", "USP", 2022, ["AVC", "Neuro", "Emergencia"],
            "Paciente com hemiparesia direita, afasia, ha 2 horas..."),
        criar_questao_exemplo("Q014", "USP", 2021, ["Meningite", "Neuro", "Infecto"],
            "Paciente com rigidez de nuca, febre, liquor turvo..."),

        # Mais questoes para ter volume
        criar_questao_exemplo("Q015", "USP", 2021, ["IAM", "Cardio"],
            "Sobre o uso de antiplaquetarios no IAM..."),
        criar_questao_exemplo("Q016", "USP", 2021, ["Pneumonia", "Pneumo"],
            "Criterios de CURB-65 para pneumonia..."),
        criar_questao_exemplo("Q017", "USP", 2020, ["Pancreatite", "Gastro"],
            "Criterios de Ranson na pancreatite aguda..."),
        criar_questao_exemplo("Q018", "USP", 2020, ["Sepse", "Infecto"],
            "Pacote da primeira hora no choque septico..."),
        criar_questao_exemplo("Q019", "USP", 2020, ["AVC", "Neuro"],
            "Janela terapeutica para trombolise no AVC isquemico..."),
        criar_questao_exemplo("Q020", "USP", 2020, ["HIV", "Infecto"],
            "Esquema antirretroviral de primeira linha..."),
    ]

    pipeline.carregar_questoes(questoes_exemplo)
    print(f"    {len(questoes_exemplo)} questoes carregadas!")

    # ==========================================
    # 3. PROCESSAR PIPELINE
    # ==========================================
    print("\n[3/7] Processando pipeline (TF-IDF, Clustering, Grafo)...")

    resultados = pipeline.processar()

    print(f"    TF-IDF: {resultados['tfidf']['total_termos']} termos identificados")
    print(f"    Top 5 temas: {[t[0] for t in resultados['tfidf']['top_5']]}")
    print(f"    Clustering: {resultados['clustering']['blocos_gerados']} blocos de estudo")
    print(f"    Grafo: {resultados['grafo']['nos']} nos, {resultados['grafo']['arestas']} arestas")

    # ==========================================
    # 4. REGISTRAR ALUNO
    # ==========================================
    print("\n[4/7] Registrando aluno...")

    aluno = StudentProfile(
        id="aluno_001",
        nome="Joao Silva",
        email="joao@example.com",
        instituicoes_alvo=["USP", "UNICAMP"],
        especialidade_desejada="Cardiologia",
        data_prova=datetime.now() + timedelta(days=90),
    )

    pipeline.registrar_aluno(aluno)
    print(f"    Aluno {aluno.nome} registrado!")
    print(f"    Prova em {aluno.dias_ate_prova} dias")

    # ==========================================
    # 5. SIMULAR SESSAO DE ESTUDO
    # ==========================================
    print("\n[5/7] Simulando sessao de Predictive Drilling...")

    # Inicia sessao
    sessao = pipeline.iniciar_sessao_drilling(modo="balanceado")
    print(f"    Sessao {sessao['sessao_id']} iniciada!")

    # Simula 10 questoes
    import random
    for i in range(10):
        try:
            questao, tag = pipeline.selecionar_proxima_questao()
            acertou = random.random() > 0.4  # 60% de acerto
            tempo = random.randint(30, 120)

            pipeline.registrar_resposta(questao.id, acertou, tempo)
            status = "ACERTOU" if acertou else "ERROU"
            print(f"    Q{i+1}: {tag} - {status}")
        except Exception as e:
            print(f"    Erro na questao {i+1}: {e}")
            break

    # Finaliza sessao
    relatorio = pipeline.finalizar_sessao_drilling()
    print(f"\n    Sessao finalizada!")
    print(f"    Taxa de acerto: {relatorio.get('taxa_acerto', 'N/A')}")
    print(f"    Coach: {relatorio.get('coach_feedback', {}).get('mensagem', '')}")

    # ==========================================
    # 6. CALCULAR PROBABILIDADE
    # ==========================================
    print("\n[6/7] Calculando probabilidade de aprovacao...")

    prob = pipeline.calcular_probabilidade_aprovacao()

    print(f"\n    ============================================")
    print(f"    PROBABILIDADE DE APROVACAO: {prob['probabilidade_aprovacao']}")
    print(f"    ============================================")
    print(f"    Confianca: {prob['confianca']}")
    print(f"    Risco: {prob['risco']}")
    print(f"    Percentil: {prob['percentil_estimado']}%")

    if prob.get('gaps_criticos'):
        print(f"\n    Gaps criticos: {prob['gaps_criticos'][:3]}")

    # ==========================================
    # 7. GERAR RELATORIO
    # ==========================================
    print("\n[7/7] Gerando relatorio completo...")

    relatorio = pipeline.gerar_relatorio_completo()
    print("\n" + relatorio)

    # ==========================================
    # DEMONSTRACAO DE PERSPECTIVAS LLM
    # ==========================================
    print("\n" + "=" * 60)
    print("  BONUS: Gerando perspectivas de aprendizado para 'IAM'")
    print("=" * 60)

    perspectivas = pipeline.gerar_perspectivas_aprendizado("IAM")
    for p in perspectivas[:2]:
        print(f"\n--- {p['titulo']} ({p['tempo_leitura']} min) ---")
        print(p['conteudo'][:500] + "...")

    print("\n" + "=" * 60)
    print("  DEMONSTRACAO CONCLUIDA!")
    print("=" * 60)


if __name__ == "__main__":
    main()
