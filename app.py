from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# CONFIGURAÇÃO DA PÁGINA

st.set_page_config(
    page_title="Predição de Doença Cardíaca",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_doenca_cardiaca.pkl"
DATA_PATH = BASE_DIR / "heart.csv"

# DICIONÁRIOS DE TRADUÇÃO

SEX_LABELS = {
    "M": "Masculino (M)",
    "F": "Feminino (F)",
}

CHEST_PAIN_LABELS = {
    "ASY": "ASY — Assintomático",
    "ATA": "ATA — Angina Atípica",
    "NAP": "NAP — Dor Não Anginosa",
    "TA": "TA — Angina Típica",
}

RESTING_ECG_LABELS = {
    "Normal": "Normal",
    "ST": "ST — Anormalidade de onda ST-T",
    "LVH": "LVH — Hipertrofia Ventricular Esquerda",
}

EXERCISE_ANGINA_LABELS = {
    "N": "Não (N)",
    "Y": "Sim (Y)",
}

ST_SLOPE_LABELS = {
    "Up": "Up — Ascendente",
    "Flat": "Flat — Plana",
    "Down": "Down — Descendente",
}

# Perfis prontos
PRESETS = {
    "Exemplo do Notebook (Alto Risco)": {
        "Age": 54, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 150,
        "Cholesterol": 230, "FastingBS": 0, "RestingECG": "Normal",
        "MaxHR": 130, "ExerciseAngina": "Y", "Oldpeak": 1.8, "ST_Slope": "Flat",
    },
    "Perfil de Baixo Risco": {
        "Age": 38, "Sex": "F", "ChestPainType": "ATA", "RestingBP": 118,
        "Cholesterol": 195, "FastingBS": 0, "RestingECG": "Normal",
        "MaxHR": 175, "ExerciseAngina": "N", "Oldpeak": 0.0, "ST_Slope": "Up",
    },
    "Perfil com Exames Ausentes (Testa Imputação)": {
        "Age": 61, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 0,
        "Cholesterol": 0, "FastingBS": 1, "RestingECG": "ST",
        "MaxHR": 115, "ExerciseAngina": "Y", "Oldpeak": 2.2, "ST_Slope": "Down",
    },
}


# CARREGAMENTO COM CACHE

@st.cache_resource
def carregar_modelo(caminho: Path):
    return joblib.load(caminho)


@st.cache_data
def carregar_dados(caminho: Path) -> pd.DataFrame:
    return pd.read_csv(caminho)


def preparar_entrada(dados: dict) -> pd.DataFrame:
    """Replica a regra de limpeza do notebook: 0 em RestingBP e Cholesterol vira NaN."""
    df = pd.DataFrame([dados])
    for col in ["RestingBP", "Cholesterol"]:
        df[col] = df[col].replace(0, np.nan)
    return df


def obter_nome_estimador(pipeline) -> str:
    if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
        return type(pipeline.named_steps["model"]).__name__
    return type(pipeline).__name__


def classificar_faixa_risco(prob: float, limiar: float) -> tuple[str, str]:
    if prob >= max(limiar, 0.70):
        return "Alto Risco", "error"
    if prob >= limiar:
        return "Risco Elevado (acima do limiar)", "warning"
    if prob >= limiar * 0.7:
        return "Risco Moderado (atenção)", "warning"
    return "Baixo Risco", "success"

# INICIALIZAÇÃO

try:
    modelo = carregar_modelo(MODEL_PATH)
except Exception as e:
    st.error(f"Não foi possível carregar o modelo em `{MODEL_PATH.name}`: {e}")
    st.stop()

df_heart = carregar_dados(DATA_PATH) if DATA_PATH.exists() else None
nome_estimador = obter_nome_estimador(modelo)

if "form_values" not in st.session_state:
    st.session_state.form_values = PRESETS["Exemplo do Notebook (Alto Risco)"].copy()

# BARRA LATERAL

with st.sidebar:
    st.header("⚙️ Controles da Demonstração")

    preset_escolhido = st.selectbox(
        "Carregar perfil pronto:",
        options=list(PRESETS.keys()),
    )
    if st.button("Aplicar perfil ao formulário", use_container_width=True):
        st.session_state.form_values = PRESETS[preset_escolhido].copy()
        st.rerun()

    st.divider()

    limiar = st.slider(
        "Limiar de decisão (Threshold)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help=(
            "Na triagem clínica, reduzir o limiar (ex: 0.40) aumenta o Recall "
            "(menos falsos negativos), ao custo de mais falsos positivos."
        ),
    )

    st.divider()
    st.subheader("📦 Artefato em Produção")
    st.markdown(
        f"""
        - **Arquivo:** `{MODEL_PATH.name}`
        - **Algoritmo vencedor:** `{nome_estimador}`
        - **Pré-processamento:** Embutido no `Pipeline`
        """
    )

# CABEÇALHO PRINCIPAL

st.title("🫀 Predição de Risco de Doença Cardíaca")
st.caption(
    "Aplicação interativa consumindo o pipeline completo de Machine Learning "
    "para apoio à triagem clínica."
)

aba_simulador, aba_dados, aba_canvas = st.tabs([
    "🔎 Simulador de Predição",
    "📊 Visão dos Dados (heart.csv)",
    "📋 Canvas do Projeto",
])

# ABA 1: SIMULADOR DE PREDIÇÃO

with aba_simulador:
    st.subheader("Parâmetros Clínicos do Paciente")
    st.info(
        "Dica: caso **Pressão Arterial** ou **Colesterol** não tenham sido medidos, "
        "informe `0` — o sistema converterá para ausente (`NaN`) e o `Pipeline` "
        "aplicará automaticamente a imputação pela mediana aprendida no treino."
    )

    vals = st.session_state.form_values

    with st.form("form_predicao"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Idade (anos)",
                min_value=18,
                max_value=110,
                value=int(vals["Age"]),
                step=1,
            )
            sex = st.selectbox(
                "Sexo",
                options=list(SEX_LABELS.keys()),
                index=list(SEX_LABELS.keys()).index(vals["Sex"]),
                format_func=lambda k: SEX_LABELS[k],
            )
            chest_pain = st.selectbox(
                "Tipo de Dor no Peito (ChestPainType)",
                options=list(CHEST_PAIN_LABELS.keys()),
                index=list(CHEST_PAIN_LABELS.keys()).index(vals["ChestPainType"]),
                format_func=lambda k: CHEST_PAIN_LABELS[k],
            )
            resting_bp = st.number_input(
                "Pressão Arterial em Repouso — mm Hg (0 = não informado)",
                min_value=0,
                max_value=250,
                value=int(vals["RestingBP"]),
                step=1,
            )

        with col2:
            cholesterol = st.number_input(
                "Colesterol Sérico — mg/dL (0 = não informado)",
                min_value=0,
                max_value=650,
                value=int(vals["Cholesterol"]),
                step=1,
            )
            fasting_bs = st.selectbox(
                "Glicemia em Jejum > 120 mg/dL (FastingBS)",
                options=[0, 1],
                index=[0, 1].index(int(vals["FastingBS"])),
                format_func=lambda x: "Sim (1)" if x == 1 else "Não (0)",
            )
            resting_ecg = st.selectbox(
                "Eletrocardiograma em Repouso (RestingECG)",
                options=list(RESTING_ECG_LABELS.keys()),
                index=list(RESTING_ECG_LABELS.keys()).index(vals["RestingECG"]),
                format_func=lambda k: RESTING_ECG_LABELS[k],
            )
            max_hr = st.slider(
                "Frequência Cardíaca Máxima Atingida (MaxHR)",
                min_value=60,
                max_value=220,
                value=int(vals["MaxHR"]),
            )

        with col3:
            exercise_angina = st.selectbox(
                "Angina Induzida por Exercício (ExerciseAngina)",
                options=list(EXERCISE_ANGINA_LABELS.keys()),
                index=list(EXERCISE_ANGINA_LABELS.keys()).index(vals["ExerciseAngina"]),
                format_func=lambda k: EXERCISE_ANGINA_LABELS[k],
            )
            oldpeak = st.number_input(
                "Depressão do Segmento ST (Oldpeak)",
                min_value=-3.0,
                max_value=7.0,
                value=float(vals["Oldpeak"]),
                step=0.1,
                format="%.1f",
            )
            st_slope = st.selectbox(
                "Inclinação do Segmento ST no Pico (ST_Slope)",
                options=list(ST_SLOPE_LABELS.keys()),
                index=list(ST_SLOPE_LABELS.keys()).index(vals["ST_Slope"]),
                format_func=lambda k: ST_SLOPE_LABELS[k],
            )

        submit = st.form_submit_button(
            "Executar Predição",
            type="primary",
            use_container_width=True,
        )

    if submit:
        dados_raw = {
            "Age": age,
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope,
        }
        st.session_state.form_values = dados_raw.copy()

        entrada_df = preparar_entrada(dados_raw)
        prob_doenca = float(modelo.predict_proba(entrada_df)[0, 1])
        pred_classe = int(prob_doenca >= limiar)

        faixa_texto, tipo_alerta = classificar_faixa_risco(prob_doenca, limiar)

        st.divider()
        st.subheader("Resultado da Inferência")

        res_col1, res_col2, res_col3 = st.columns([2, 1, 1])

        with res_col1:
            if pred_classe == 1:
                st.error(
                    f"⚠️ **Classificação: Com risco de doença cardíaca (Classe 1)**\n\n"
                    f"Faixa estimada: **{faixa_texto}** (limiar adotado: {limiar:.0%})."
                )
            else:
                st.success(
                    f"✅ **Classificação: Sem indício de doença cardíaca (Classe 0)**\n\n"
                    f"Faixa estimada: **{faixa_texto}** (limiar adotado: {limiar:.0%})."
                )

        with res_col2:
            st.metric("Probabilidade de Risco", f"{prob_doenca * 100:.1f}%")
            st.progress(min(max(prob_doenca, 0.0), 1.0))

        with res_col3:
            st.metric("Probabilidade Sem Doença", f"{(1 - prob_doenca) * 100:.1f}%")

        if entrada_df[["RestingBP", "Cholesterol"]].isna().any().any():
            st.info(
                "ℹ️ Um ou mais valores zerados em `RestingBP`/`Cholesterol` foram convertidos "
                "para `NaN` e imputados pela mediana dentro do `Pipeline`."
            )

        with st.expander("🔍 Ver DataFrame exato enviado ao Pipeline"):
            st.dataframe(entrada_df, use_container_width=True, hide_index=True)

        st.caption(
            "⚠️ **Aviso ético e clínico:** este modelo é um projeto acadêmico de apoio à "
            "triagem e **não substitui** diagnóstico ou conduta médica profissional."
        )

# ABA 2: VISÃO DOS DADOS

with aba_dados:
    st.subheader("Exploração Rápida da Base de Dados (`heart.csv`)")

    if df_heart is None:
        st.warning("Arquivo `heart.csv` não encontrado no diretório do projeto.")
    else:
        total_registros = len(df_heart)
        perc_positivos = df_heart["HeartDisease"].mean() * 100
        zerados_col = int((df_heart["Cholesterol"] == 0).sum())
        zerados_bp = int((df_heart["RestingBP"] == 0).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total de Pacientes", total_registros)
        m2.metric("Casos Positivos (Classe 1)", f"{perc_positivos:.1f}%")
        m3.metric("Colesterol == 0 (Imputados)", zerados_col)
        m4.metric("Pressão == 0 (Imputados)", zerados_bp)

        st.divider()
        g1, g2 = st.columns(2)

        with g1:
            st.markdown("**Distribuição da Variável Alvo (`HeartDisease`)**")
            dist_alvo = (
                df_heart["HeartDisease"]
                .map({0: "0 — Sem Doença", 1: "1 — Com Doença"})
                .value_counts()
            )
            st.bar_chart(dist_alvo)

        with g2:
            st.markdown("**Taxa de Doença Cardíaca por Tipo de Dor no Peito**")
            taxa_cp = (
                df_heart.groupby("ChestPainType")["HeartDisease"]
                .mean()
                .mul(100)
                .round(1)
            )
            st.bar_chart(taxa_cp)

        with st.expander("Visualizar amostra dos dados brutos"):
            st.dataframe(df_heart.head(20), use_container_width=True)

# ABA 3: CANVAS

with aba_canvas:
    st.subheader("Canvas de Projeto de Ciência de Dados")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            """
            ### 1. Caracterização do Problema
            - **Tipo:** Aprendizado supervisionado — **Classificação Binária**.
            - **Objetivo:** Prever a presença (`1`) ou ausência (`0`) de doença cardíaca a partir de 11 atributos clínicos e demográficos.
            - **Justificativa:** Auxiliar na triagem inicial e priorização de pacientes com maior risco cardiovascular.

            ### 2. Fontes de Dados
            - **Base:** `heart.csv` (*Heart Failure Prediction Dataset*), contendo **918 registros** e **12 colunas** (11 preditoras + alvo `HeartDisease`).
            - **Qualidade dos Dados:** Foram identificados valores biologicamente inválidos (`0` em `Cholesterol` e `RestingBP`), tratados como ausentes (`NaN`) e imputados pela mediana dentro do `Pipeline` sem vazamento de dados (*data leakage*).
            """
        )

    with c2:
        st.markdown(
            f"""
            ### 3. Solução Proposta
            - **Pré-processamento (`ColumnTransformer`):**
              - Numéricas (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`): `SimpleImputer(median)` + `StandardScaler`.
              - Categóricas (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`): `OneHotEncoder(handle_unknown='ignore')`.
              - Binária (`FastingBS`): `passthrough`.
            - **Modelagem e Seleção:** Comparação de 6 algoritmos via validação cruzada estratificada (5 folds) — Regressão Logística, KNN, SVM, Árvore de Decisão, Random Forest e MLP — seguida de `GridSearchCV` nos 2 melhores por F1-score.
            - **Modelo em Produção:** `{nome_estimador}`, serializado no pipeline completo (`modelo_doenca_cardiaca.pkl`) e consumido por este aplicativo Streamlit.

            ### 4. Indicadores Qualitativos e Governança
            - **Custo Assimétrico do Erro:** Em saúde, **falsos negativos** são mais críticos que falsos positivos; por isso, métricas como **Recall**, **F1-score** e **ROC-AUC** orientam a avaliação, e o app permite calibrar o limiar de decisão.
            - **Interpretabilidade:** Avaliação de *Permutation Importance* sobre as features originais para validar coerência clínica.
            - **Ética e Limitação:** Ferramenta de apoio à decisão/triagem; nunca substitui diagnóstico médico.
            """
        )