"""
App Streamlit — Predição de Doença Cardíaca
Consome o Pipeline treinado (modelo_doenca_cardiaca.pkl) e apresenta o projeto
seguindo o Canvas de Projeto de Ciência de Dados.

Execução:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

import utils

st.set_page_config(
    page_title="Risco de Doença Cardíaca",
    page_icon="❤️",
    layout="wide",
)
sns.set_theme(style="whitegrid", palette="Set2")


# ----------------------------------------------------------------------------
# Carregamento (com cache)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Carregando modelo...")
def get_modelo():
    return utils.carregar_modelo()


@st.cache_data(show_spinner=False)
def get_dados():
    return utils.carregar_dados()


@st.cache_data(show_spinner="Avaliando modelo no conjunto de teste...")
def get_avaliacao():
    return utils.avaliar_no_teste(get_modelo(), get_dados())


try:
    modelo = get_modelo()
    df = get_dados()
except Exception as e:  # versão incompatível do scikit-learn, arquivo ausente etc.
    st.error(
        "Não foi possível carregar o modelo ou os dados. Verifique se "
        "`modelo_doenca_cardiaca.pkl` e `heart.csv` estão na mesma pasta do `app.py` "
        "e se o `scikit-learn` instalado é a versão do `requirements.txt` (1.5.2), "
        "a mesma usada para gerar o `.pkl`."
    )
    st.exception(e)
    st.stop()


# ----------------------------------------------------------------------------
# Cabeçalho
# ----------------------------------------------------------------------------
st.title("❤️ Predição de Risco de Doença Cardíaca")
st.caption(
    "Projeto de Ciência de Dados · Classificação binária supervisionada · "
    "Pipeline scikit-learn (SVM)"
)
st.warning(
    "**Uso acadêmico.** Esta ferramenta é uma demonstração de Machine Learning para apoio "
    "à triagem e **não substitui avaliação, diagnóstico ou acompanhamento médico.**"
)

aba_sobre, aba_sim, aba_dados, aba_modelo = st.tabs(
    ["📘 Sobre o projeto", "🩺 Simulador", "📊 Os dados", "📈 Desempenho do modelo"]
)

# ----------------------------------------------------------------------------
# ABA 1 — Sobre o projeto (Canvas)
# ----------------------------------------------------------------------------
with aba_sobre:
    st.header("Canvas do Projeto de Ciência de Dados")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Caracterização do problema")
        st.markdown(
            "**Classificação binária supervisionada.** A partir de 11 atributos clínicos "
            "de um paciente, o modelo prevê a variável `HeartDisease`:\n\n"
            "- `0` → ausência de doença cardíaca\n"
            "- `1` → presença de doença cardíaca"
        )
        st.subheader("2. Fontes de dados")
        st.markdown(
            "Dataset público **Heart Failure Prediction** "
            "([Kaggle / fedesoriano](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)), "
            "reunindo 5 bases do UCI Machine Learning Repository (Cleveland, Hungarian, "
            "Switzerland, Long Beach VA e Statlog): **918 pacientes** e **12 colunas**."
        )
    with c2:
        st.subheader("3. Solução proposta")
        st.markdown(
            "Um `Pipeline` único do scikit-learn que recebe os dados brutos e executa:\n\n"
            "1. Imputação da mediana em colesterol e pressão (valores `0` são medições ausentes);\n"
            "2. Padronização (`StandardScaler`) das variáveis numéricas;\n"
            "3. Codificação *One-Hot* das categóricas;\n"
            "4. Classificador final.\n\n"
            "Foram comparados **6 algoritmos** (Regressão Logística, KNN, SVM, Árvore de Decisão, "
            "Random Forest e MLP) com validação cruzada estratificada de 5 folds; os 2 melhores "
            "passaram por `GridSearchCV` e o vencedor foi o **SVM** "
            "(`C=1.0`, `kernel='rbf'`, `gamma='auto'`)."
        )
        st.subheader("4. Indicadores qualitativos")
        st.markdown(
            "- **Apoio à triagem clínica:** identificar rapidamente perfis de maior risco.\n"
            "- **Menos falsos negativos:** deixar passar um paciente doente é pior que um alarme "
            "falso, por isso olhamos **Recall** e **F1**, não só acurácia.\n"
            "- **Interpretabilidade:** saber quais variáveis mais pesam na decisão.\n"
            "- **Uso ético:** apoio à decisão, nunca substituto do médico."
        )

    st.divider()
    st.subheader("Fluxo do pipeline de Machine Learning")
    st.graphviz_chart(
        """
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fillcolor="#F6F2F3", fontname="Helvetica"];
            A [label="Dados\\nheart.csv"];
            B [label="EDA"];
            C [label="Limpeza\\n(0 → NaN)"];
            D [label="Split\\n80/20"];
            E [label="Pré-processamento\\n(ColumnTransformer)"];
            F [label="6 modelos\\n5-fold CV"];
            G [label="GridSearchCV\\n(Top 2)"];
            H [label="Avaliação\\nno teste"];
            I [label="Exportar .pkl", fillcolor="#FBD5D9"];
            J [label="App Streamlit", fillcolor="#FBD5D9"];
            A -> B -> C -> D -> E -> F -> G -> H -> I -> J;
        }
        """
    )

    st.subheader("Dicionário de dados")
    st.dataframe(
        pd.DataFrame(
            [
                ("Age", "Numérica", "Idade (anos)"),
                ("Sex", "Categórica", "Sexo biológico: M ou F"),
                ("ChestPainType", "Categórica", "Dor torácica: TA (angina típica), ATA (atípica), NAP (não anginosa), ASY (assintomático)"),
                ("RestingBP", "Numérica", "Pressão arterial em repouso (mmHg)"),
                ("Cholesterol", "Numérica", "Colesterol sérico (mg/dl)"),
                ("FastingBS", "Binária", "Glicemia em jejum > 120 mg/dl (1 = sim)"),
                ("RestingECG", "Categórica", "ECG em repouso: Normal, ST ou LVH"),
                ("MaxHR", "Numérica", "Frequência cardíaca máxima atingida (bpm)"),
                ("ExerciseAngina", "Categórica", "Angina induzida por exercício: Y ou N"),
                ("Oldpeak", "Numérica", "Depressão do segmento ST induzida por exercício"),
                ("ST_Slope", "Categórica", "Inclinação do segmento ST no pico do exercício: Up, Flat, Down"),
                ("HeartDisease", "Alvo", "0 = sem doença, 1 = com doença"),
            ],
            columns=["Coluna", "Tipo", "Descrição"],
        ),
        hide_index=True,
        use_container_width=True,
    )

# ----------------------------------------------------------------------------
# ABA 2 — Simulador
# ----------------------------------------------------------------------------
PRESETS = {
    "Perfil de menor risco": dict(
        age=40, sex="M", cp="ATA", bp=130, chol=240, chol_nm=False, fbs=False,
        ecg="Normal", hr=175, ang="N", old=0.0, slope="Up",
    ),
    "Perfil de maior risco": dict(
        age=58, sex="M", cp="ASY", bp=150, chol=230, chol_nm=False, fbs=True,
        ecg="ST", hr=110, ang="Y", old=2.5, slope="Flat",
    ),
}
DEFAULTS = dict(
    age=54, sex="M", cp="ASY", bp=130, chol=220, chol_nm=False, fbs=False,
    ecg="Normal", hr=140, ang="N", old=1.0, slope="Flat",
)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def aplicar_preset(nome):
    for k, v in PRESETS[nome].items():
        st.session_state[k] = v


with aba_sim:
    st.header("Simulador de risco")
    st.write(
        "Preencha os dados do paciente. O app envia os valores **brutos** ao `Pipeline` "
        "salvo (que imputa, padroniza e codifica sozinho) e mostra a probabilidade estimada."
    )

    pb1, pb2, _ = st.columns([1, 1, 3])
    pb1.button("Carregar perfil de menor risco", on_click=aplicar_preset,
               args=("Perfil de menor risco",), use_container_width=True)
    pb2.button("Carregar perfil de maior risco", on_click=aplicar_preset,
               args=("Perfil de maior risco",), use_container_width=True)

    col_form, col_res = st.columns([3, 2], gap="large")

    with col_form:
        st.subheader("Dados do paciente")
        a, b = st.columns(2)
        with a:
            age = st.number_input("Idade (anos)", 18, 100, key="age")
            sex = st.selectbox(
                "Sexo biológico", ["M", "F"], key="sex",
                format_func=lambda x: {"M": "Masculino", "F": "Feminino"}[x],
            )
            cp = st.selectbox(
                "Tipo de dor torácica", ["ASY", "ATA", "NAP", "TA"], key="cp",
                format_func=lambda x: {
                    "ASY": "ASY — Assintomático",
                    "ATA": "ATA — Angina atípica",
                    "NAP": "NAP — Dor não anginosa",
                    "TA": "TA — Angina típica",
                }[x],
            )
            bp = st.number_input("Pressão arterial em repouso (mmHg)", 60, 250, key="bp")
            chol_nm = st.checkbox("Colesterol não medido / desconhecido", key="chol_nm")
            chol = st.number_input("Colesterol sérico (mg/dl)", 50, 650, key="chol",
                                   disabled=chol_nm)
        with b:
            fbs = st.checkbox("Glicemia em jejum > 120 mg/dl", key="fbs")
            ecg = st.selectbox(
                "ECG em repouso", ["Normal", "ST", "LVH"], key="ecg",
                format_func=lambda x: {
                    "Normal": "Normal",
                    "ST": "ST — Anormalidade onda ST-T",
                    "LVH": "LVH — Hipertrofia ventricular esquerda",
                }[x],
            )
            hr = st.number_input("Frequência cardíaca máxima (bpm)", 60, 220, key="hr")
            ang = st.selectbox(
                "Angina induzida por exercício", ["N", "Y"], key="ang",
                format_func=lambda x: {"N": "Não", "Y": "Sim"}[x],
            )
            old = st.number_input("Oldpeak (depressão do ST)", -3.0, 7.0, step=0.1,
                                  format="%.1f", key="old")
            slope = st.selectbox(
                "Inclinação do segmento ST", ["Up", "Flat", "Down"], key="slope",
                format_func=lambda x: {
                    "Up": "Up — Ascendente",
                    "Flat": "Flat — Plana",
                    "Down": "Down — Descendente",
                }[x],
            )

    paciente = utils.montar_paciente(
        age, sex, cp, bp, None if chol_nm else chol, fbs, ecg, hr, ang, old, slope
    )
    prob = float(modelo.predict_proba(paciente)[0, 1])
    classe = int(modelo.predict(paciente)[0])
    faixa, cor, msg = utils.faixa_risco(prob)

    with col_res:
        st.subheader("Resultado")
        st.markdown(
            f"""
            <div style="border:2px solid {cor}; border-radius:12px; padding:18px; text-align:center;">
              <div style="font-size:0.95rem; color:#666;">Probabilidade estimada de doença cardíaca</div>
              <div style="font-size:3rem; font-weight:700; color:{cor};">{prob*100:.1f}%</div>
              <div style="font-size:1.2rem; font-weight:600; color:{cor};">Risco {faixa}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0))
        st.write(msg)
        st.caption(
            f"Classe prevista pelo modelo: **{classe}** "
            f"({'com doença' if classe == 1 else 'sem doença'}). "
            "Perto de 50%, a classe e a probabilidade podem divergir levemente "
            "(o SVM decide pela margem; a probabilidade é calibrada à parte)."
        )
        if chol_nm:
            st.info("Colesterol não informado: o pipeline usará a mediana do treino, "
                    "como fez com os registros zerados da base.")
        for aviso in utils.avisos_de_faixa(paciente, df):
            st.warning(aviso)

        with st.expander("Ver os dados enviados ao modelo"):
            st.dataframe(paciente, hide_index=True)

# ----------------------------------------------------------------------------
# ABA 3 — Dados
# ----------------------------------------------------------------------------
with aba_dados:
    st.header("Análise exploratória dos dados")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pacientes", len(df))
    m2.metric("Atributos de entrada", 11)
    m3.metric("Com doença cardíaca", f"{df['HeartDisease'].mean()*100:.1f}%")
    m4.metric("Zeros suspeitos", f"{(df['Cholesterol'] == 0).sum() + (df['RestingBP'] == 0).sum()}",
              help="172 em Cholesterol e 1 em RestingBP: medições impossíveis, tratadas como ausentes.")

    st.markdown(
        "**Achado importante:** 172 pacientes têm `Cholesterol = 0` e 1 tem `RestingBP = 0`. "
        "São valores fisiologicamente impossíveis (medição ausente), então foram convertidos em "
        "`NaN` e imputados com a mediana **dentro do Pipeline**, usando apenas o treino, "
        "para evitar vazamento de dados (*data leakage*)."
    )

    alvo = {0: "Sem doença", 1: "Com doença"}
    df_plot = df.assign(Diagnóstico=df["HeartDisease"].map(alvo))

    st.subheader("Variáveis numéricas por diagnóstico")
    num_sel = st.selectbox("Variável", ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"],
                           format_func=lambda c: utils.NOMES_AMIGAVEIS[c])
    dados_num = df_plot[df_plot[num_sel] != 0] if num_sel in ("Cholesterol", "RestingBP") else df_plot
    fig, ax = plt.subplots(figsize=(8, 3.6))
    sns.histplot(data=dados_num, x=num_sel, hue="Diagnóstico", kde=True, element="step", ax=ax)
    ax.set_xlabel(utils.NOMES_AMIGAVEIS[num_sel])
    ax.set_ylabel("Pacientes")
    st.pyplot(fig)
    plt.close(fig)
    if num_sel in ("Cholesterol", "RestingBP"):
        st.caption("Registros com valor 0 (ausente) foram omitidos deste gráfico.")

    st.subheader("Variáveis categóricas por diagnóstico")
    cat_sel = st.selectbox(
        "Variável categórica",
        ["ST_Slope", "ChestPainType", "ExerciseAngina", "Sex", "RestingECG", "FastingBS"],
        format_func=lambda c: utils.NOMES_AMIGAVEIS[c],
    )
    fig, ax = plt.subplots(figsize=(8, 3.6))
    sns.countplot(data=df_plot, x=cat_sel, hue="Diagnóstico", ax=ax)
    ax.set_xlabel(utils.NOMES_AMIGAVEIS[cat_sel])
    ax.set_ylabel("Pacientes")
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Ver amostra da base (heart.csv)"):
        st.dataframe(df.head(50), use_container_width=True)

# ----------------------------------------------------------------------------
# ABA 4 — Desempenho
# ----------------------------------------------------------------------------
with aba_modelo:
    st.header("Desempenho do modelo")
    st.write(
        "Modelo final: **SVM (kernel RBF)** dentro do Pipeline. As métricas abaixo são "
        "recalculadas ao vivo no **conjunto de teste (20%, 184 pacientes)**, que não "
        "participou do treino nem da validação cruzada."
    )
    metricas, y_test, y_pred, y_proba = get_avaliacao()

    cols = st.columns(5)
    for col, (nome, valor) in zip(cols, metricas.items()):
        col.metric(nome, f"{valor:.3f}")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Matriz de confusão")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["Sem doença", "Com doença"], cmap="Blues", ax=ax
        )
        ax.grid(False)
        st.pyplot(fig)
        plt.close(fig)
    with g2:
        st.subheader("Curva ROC")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        RocCurveDisplay.from_predictions(y_test, y_proba, name="SVM", ax=ax)
        ax.plot([0, 1], [0, 1], "k--", label="Aleatório")
        ax.legend(loc="lower right")
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "**Como ler os erros.** Falso positivo: o modelo aponta risco em quem está saudável "
        "(gera um exame de confirmação). Falso negativo: o modelo não aponta risco em quem está "
        "doente, o erro mais grave em triagem. Por isso o **Recall** da classe 1 é "
        "um indicador central do projeto."
    )

    st.subheader("Quais variáveis mais importam?")
    imp = (
        pd.Series(utils.IMPORTANCIA_NOTEBOOK)
        .rename(index=utils.NOMES_AMIGAVEIS)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(imp.index, imp.values, color=sns.color_palette("viridis", len(imp)))
    ax.set_xlabel("Queda média no F1-score ao embaralhar a variável")
    ax.axvline(0, color="gray", lw=0.8)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "*Permutation Importance* calculada no notebook (15 repetições, conjunto de teste). "
        "`ST_Slope` é de longe a mais influente, seguida de tipo de dor torácica, sexo, "
        "Oldpeak e angina no exercício. Valores próximos de zero ou negativos indicam variáveis "
        "que pouco ajudam o modelo."
    )

    st.subheader("Seleção do modelo")
    st.markdown(
        "Na validação cruzada (5 folds, F1 no treino) os dois melhores foram **SVM (0,8754)** e "
        "**Random Forest (0,8741)**: diferença muito pequena. Após o `GridSearchCV`, o SVM "
        "ficou com o melhor F1 e foi exportado."
    )

    st.subheader("Limitações")
    st.markdown(
        "- Base pequena (918 pacientes), combinando fontes com perfis e critérios distintos.\n"
        "- Faltam muitos colesterois (172 registros): foram imputados pela mediana.\n"
        "- Não foi feita validação externa nem análise de viés por sexo ou idade; "
        "a base tem maioria de pacientes homens.\n"
        "- Resultados em dados de outros hospitais ou populações podem ser piores."
    )
