# Modelo Preditivo de Doenças Cardíacas

Este projeto implementa, de ponta a ponta, um pipeline simples e reproduzível de **Machine Learning** para prever o risco de doença cardíaca (`HeartDisease`) a partir de dados clínicos e demográficos de pacientes, seguindo o fluxo completo de um projeto de Ciência de Dados: análise exploratória, limpeza, pré-processamento, comparação de algoritmos, ajuste de hiperparâmetros, avaliação e exportação do modelo treinado.

---

## Canvas de Projeto de Ciência de Dados

| Item do Canvas | Definição do Projeto |
|---|---|
| **Caracterização do Problema** | **Classificação Binária Supervisionada.** Prever a variável alvo `HeartDisease` (`0` = ausência de doença cardíaca, `1` = presença de doença cardíaca) a partir de 11 atributos clínicos do paciente. |
| **Fontes de Dados** | Dataset público [Heart Failure Prediction (Kaggle / fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction), compilado a partir de 5 bases da UCI Machine Learning Repository (Cleveland, Hungarian, Switzerland, Long Beach VA e Statlog), com **918 registros** e **12 colunas** (`heart.csv`). |
| **Solução Proposta** | Construção de um `Pipeline` único no `scikit-learn` (imputação de valores ausentes disfarçados, padronização numérica e codificação *One-Hot* para variáveis categóricas), comparando 6 algoritmos vistos em aula com validação cruzada estratificada (5 folds), ajuste simples via `GridSearchCV` e exportação em `.pkl`. |
| **Indicadores Qualitativos** | Veja os pilares qualitativos detalhados logo abaixo. |

**Indicadores Qualitativos (pilares do projeto):**
- **Apoio à triagem clínica:** auxiliar profissionais na identificação rápida de pacientes com maior risco cardíaco.
- **Redução de falsos negativos:** em saúde, deixar passar um paciente doente é mais crítico do que gerar um alarme falso para exame complementar; por isso priorizamos **Recall** e **F1-score**, além da acurácia.
- **Interpretabilidade:** identificar quais variáveis clínicas mais influenciam as previsões do modelo.
- **Uso ético:** o modelo atua apenas como ferramenta de apoio à decisão e **não substitui avaliação médica**.

---

## Dicionário de Dados (`heart.csv`)

| Coluna | Tipo | Descrição |
|---|---|---|
| `Age` | Numérica | Idade do paciente (em anos). |
| `Sex` | Categórica | Sexo biológico (`M` = masculino, `F` = feminino). |
| `ChestPainType` | Categórica | Tipo de dor torácica (`TA` = angina típica, `ATA` = angina atípica, `NAP` = dor não anginosa, `ASY` = assintomático). |
| `RestingBP` | Numérica | Pressão arterial em repouso (mmHg). |
| `Cholesterol` | Numérica | Colesterol sérico (mg/dl). |
| `FastingBS` | Binária | Glicemia em jejum > 120 mg/dl (`1` = sim, `0` = não). |
| `RestingECG` | Categórica | Resultado do eletrocardiograma em repouso (`Normal`, `ST`, `LVH`). |
| `MaxHR` | Numérica | Frequência cardíaca máxima atingida (bpm). |
| `ExerciseAngina` | Categórica | Angina induzida por exercício (`Y` = sim, `N` = não). |
| `Oldpeak` | Numérica | Depressão do segmento ST induzida por exercício em relação ao repouso. |
| `ST_Slope` | Categórica | Inclinação do segmento ST no pico do exercício (`Up`, `Flat`, `Down`). |
| `HeartDisease` | Alvo (`0`/`1`) | Diagnóstico de doença cardíaca (`0` = sem doença, `1` = com doença). |

---

## Estrutura do Repositório

- `heart.csv` — base de dados clínica com 918 pacientes e 12 colunas.
- `modelo_doenca_cardiaca.ipynb` — notebook completo (EDA, pré-processamento, treino, comparação, avaliação e exportação).
- `modelo_doenca_cardiaca.pkl` — `Pipeline` final treinado (`preprocess` + `model`) salvo com `joblib`.
- `app.py` — aplicativo **Streamlit** que consome o modelo (apresentação do projeto, simulador, EDA e desempenho).
- `utils.py` — funções de apoio do app (carga do modelo, montagem do paciente, faixas de risco, métricas).
- `.streamlit/config.toml` — tema visual do app.
- `requirements.txt` — lista de bibliotecas Python necessárias.
- `README.md` — documentação do projeto, Canvas e instruções de uso.

---

## Como Funciona o Pipeline

```mermaid
flowchart LR
    A["Dados (heart.csv)"] --> B["EDA"]
    B --> C["Limpeza (0 para NaN)"]
    C --> D["Split Treino e Teste (80/20)"]
    D --> E["ColumnTransformer"]
    E --> F["Comparação de 6 Modelos (5-fold CV)"]
    F --> G["GridSearchCV nos Top 2"]
    G --> H["Avaliação no Teste"]
    H --> I["Exportação (.pkl)"]
```

**Etapas do notebook (`modelo_doenca_cardiaca.ipynb`):**
1. **Importação das Bibliotecas e Configurações:** importa `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` e `joblib`, definindo `RANDOM_STATE = 42`.
2. **Carregamento dos Dados:** lê `heart.csv` (com instrução comentada para upload direto no Google Colab) e exibe formato, tipos e estatísticas descritivas.
3. **Análise Exploratória de Dados (EDA):** verifica nulos, duplicados, distribuição da variável alvo (`HeartDisease`), zeros suspeitos, histogramas numéricos, gráficos categóricos e matriz de correlação.
4. **Limpeza dos Dados:** converte valores `0` em `Cholesterol` (172 casos) e `RestingBP` (1 caso) para `NaN`, pois são medições fisiologicamente impossíveis.
5. **Separação `X`/`y` e Divisão Treino/Teste:** divide os dados em 80% treino (734 amostras) e 20% teste (184 amostras) de forma estratificada (`stratify=y`).
6. **Pré-processamento com `ColumnTransformer`:** imputa a mediana e aplica `StandardScaler` nas numéricas; aplica `OneHotEncoder(handle_unknown='ignore')` nas categóricas; mantém `FastingBS` com `passthrough`.
7. **Comparação de Modelos:** avalia Regressão Logística, KNN, SVM, Árvore de Decisão, Random Forest e MLP com validação cruzada estratificada (5 folds) em Acurácia, Recall e F1-score.
8. **Ajuste Simples de Hiperparâmetros:** seleciona automaticamente os 2 melhores modelos e executa `GridSearchCV` otimizando `f1`.
9. **Avaliação Final no Conjunto de Teste:** calcula Acurácia, Precisão, Recall, F1-score, ROC-AUC, Matriz de Confusão e Curva ROC nos 20% inéditos.
10. **Importância das Variáveis:** calcula a *Permutation Importance* sobre as colunas originais no conjunto de teste.
11. **Exportação e Teste Prático:** salva `modelo_doenca_cardiaca.pkl`, recarrega o arquivo e testa a previsão em um paciente exemplo.
12. **Conclusão e Próximos Passos:** resume o fluxo implementado e a integração com o app Streamlit.

**Por que o pré-processamento fica dentro do `Pipeline`?**
- **Evita vazamento de dados (*data leakage*):** a mediana de `Cholesterol` e `RestingBP`, bem como a média e o desvio padrão do `StandardScaler`, são calculados **apenas nos dados de treino** (e dentro de cada fold da validação cruzada), nunca olhando para o conjunto de teste.
- **Um único arquivo `.pkl`:** ao salvar o `Pipeline` completo (`preprocess` + `model`), qualquer aplicação futura (como o Streamlit) envia os dados brutos do formulário em um `DataFrame` e o próprio arquivo cuida de imputar, escalar e codificar antes de prever.

---

## Resultados Obtidos

- **Top 2 na validação cruzada (5-fold no treino):**
  - **SVM:** F1-score médio = `0.8754`
  - **Random Forest:** F1-score médio = `0.8741`
- **Modelo final escolhido após `GridSearchCV`:** **SVM** (`C=1.0`, `gamma='auto'`, `kernel='rbf'`).
- **Desempenho no conjunto de teste (184 amostras):**
  - **Acurácia:** `0.8587` (`85.87%`)
  - **Precisão:** `0.8800`
  - **Recall:** `0.8627`
  - **F1-score:** `0.8713`
  - **ROC-AUC:** `0.9387`
- **Variáveis mais importantes (*Permutation Importance*):** `ST_Slope`, `ChestPainType`, `Sex`, `Oldpeak` e `ExerciseAngina`.

---

## Como Executar

### No Google Colab
1. Acesse o [Google Colab](https://colab.research.google.com/) e vá em **Arquivo > Fazer upload de notebook** para enviar `modelo_doenca_cardiaca.ipynb`.
2. Na barra lateral esquerda, clique no ícone de **pasta (Arquivos)** e faça o upload de `heart.csv` (ou descomente as linhas de `files.upload()` na seção 2 do notebook).
3. Clique em **Ambiente de execução > Executar tudo**.

### Localmente
1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Abra e execute o arquivo `modelo_doenca_cardiaca.ipynb` no Jupyter ou no VS Code/IDE de sua preferência com `heart.csv` na mesma pasta.

---

## Como Usar o Modelo Salvo (`.pkl`)

```python
import joblib
import pandas as pd

modelo = joblib.load('modelo_doenca_cardiaca.pkl')

paciente = pd.DataFrame([{
    'Age': 54,
    'Sex': 'M',
    'ChestPainType': 'ASY',
    'RestingBP': 150,
    'Cholesterol': 230,
    'FastingBS': 0,
    'RestingECG': 'Normal',
    'MaxHR': 130,
    'ExerciseAngina': 'Y',
    'Oldpeak': 1.8,
    'ST_Slope': 'Flat',
}])

classe = modelo.predict(paciente)[0]
probabilidade = modelo.predict_proba(paciente)[0, 1]

print(f'Classe prevista: {classe} | Probabilidade de doença cardíaca: {probabilidade * 100:.1f}%')
```

---

## Aplicativo Streamlit

O `app.py` carrega o `Pipeline` salvo em `.pkl` e possui 4 abas:

| Aba | Conteúdo |
|---|---|
| **Sobre o projeto** | Canvas de Ciência de Dados, fluxograma do pipeline e dicionário de dados. |
| **Simulador** | Formulário com os 11 atributos clínicos; mostra a probabilidade de doença cardíaca, a faixa de risco (baixa / intermediária / alta) e avisos quando o valor está fora do intervalo da base. Há opção para colesterol não medido (tratado como `NaN` e imputado pelo próprio pipeline) e dois perfis de exemplo. |
| **Os dados** | Análise exploratória interativa (numéricas e categóricas por diagnóstico) e o tratamento dos zeros suspeitos. |
| **Desempenho do modelo** | Métricas recalculadas ao vivo no conjunto de teste (mesma divisão do notebook, `random_state=42`), matriz de confusão, curva ROC, importância das variáveis e limitações. |

**Executar localmente:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Publicar no Streamlit Community Cloud:** suba esta pasta para um repositório no GitHub, acesse [share.streamlit.io](https://share.streamlit.io), escolha o repositório e defina `app.py` como arquivo principal. O `requirements.txt` fixa o `scikit-learn==1.5.2`, necessário para abrir o `.pkl`.

---

## Observações

- **Compatibilidade do `.pkl`:** o arquivo `modelo_doenca_cardiaca.pkl` foi gerado com `scikit-learn==1.5.2` (fixado no `requirements.txt`). Ao consumir o modelo em outro ambiente (como o Streamlit), mantenha a mesma versão da biblioteca.
- **Aviso clínico:** este projeto tem finalidade acadêmica e de apoio à triagem; **não substitui diagnóstico ou acompanhamento médico**.
- **Próximos passos:** montar os **slides** do seminário com base no Canvas acima e, como evolução, avaliar balanceamento por sexo, calibração das probabilidades e validação externa.
