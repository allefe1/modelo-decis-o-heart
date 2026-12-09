"""Funções de apoio do app Streamlit (sem dependência do Streamlit, para facilitar testes)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "modelo_doenca_cardiaca.pkl"
DATA_PATH = BASE_DIR / "heart.csv"

RANDOM_STATE = 42  # mesmo valor do notebook

# Ordem exata das colunas usadas no treino
FEATURES = [
    "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
]

# Importância por permutação obtida no notebook (queda média no F1 no teste)
IMPORTANCIA_NOTEBOOK = {
    "ST_Slope": 0.107341,
    "ChestPainType": 0.030194,
    "Sex": 0.028357,
    "Oldpeak": 0.021930,
    "ExerciseAngina": 0.014720,
    "FastingBS": 0.012995,
    "Cholesterol": 0.002085,
    "Age": 0.001392,
    "RestingECG": 0.000216,
    "MaxHR": -0.000784,
    "RestingBP": -0.001772,
}

NOMES_AMIGAVEIS = {
    "Age": "Idade",
    "Sex": "Sexo",
    "ChestPainType": "Tipo de dor torácica",
    "RestingBP": "Pressão em repouso",
    "Cholesterol": "Colesterol",
    "FastingBS": "Glicemia em jejum > 120",
    "RestingECG": "ECG em repouso",
    "MaxHR": "Freq. cardíaca máxima",
    "ExerciseAngina": "Angina no exercício",
    "Oldpeak": "Oldpeak (depressão ST)",
    "ST_Slope": "Inclinação do segmento ST",
}


def carregar_modelo(caminho=MODEL_PATH):
    """Carrega o Pipeline completo (pré-processamento + modelo)."""
    return joblib.load(caminho)


def carregar_dados(caminho=DATA_PATH):
    """Carrega o dataset original."""
    return pd.read_csv(caminho)


def montar_paciente(age, sex, chest_pain, resting_bp, cholesterol, fasting_bs,
                    resting_ecg, max_hr, exercise_angina, oldpeak, st_slope):
    """Cria o DataFrame de 1 linha com os dados brutos que o Pipeline espera.

    Colesterol/pressão `None` viram NaN: o SimpleImputer do Pipeline usa a
    mediana aprendida no treino (mesmo tratamento dado aos zeros do dataset).
    """
    linha = {
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": np.nan if resting_bp is None else resting_bp,
        "Cholesterol": np.nan if cholesterol is None else cholesterol,
        "FastingBS": int(fasting_bs),
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope,
    }
    return pd.DataFrame([linha], columns=FEATURES)


def faixa_risco(prob):
    """Traduz a probabilidade em uma faixa interpretável (rótulo, cor, mensagem)."""
    if prob < 0.30:
        return ("Baixo", "#2E9E5B",
                "O perfil informado se parece mais com pacientes sem doença cardíaca.")
    if prob < 0.60:
        return ("Intermediário", "#E0A100",
                "Perfil com sinais mistos: o modelo está incerto. Vale avaliação clínica.")
    return ("Alto", "#D62839",
            "O perfil informado se parece com pacientes que tinham doença cardíaca. "
            "Recomenda-se avaliação médica.")


def avisos_de_faixa(paciente, df):
    """Lista valores digitados fora do intervalo visto no treino (extrapolação)."""
    avisos = []
    limpo = df.replace({"Cholesterol": {0: np.nan}, "RestingBP": {0: np.nan}})
    for col in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
        v = paciente.loc[0, col]
        if pd.isna(v):
            continue
        lo, hi = limpo[col].min(), limpo[col].max()
        if v < lo or v > hi:
            avisos.append(
                f"{NOMES_AMIGAVEIS[col]} = {v:g} está fora do intervalo observado "
                f"na base ({lo:g} a {hi:g}); a previsão é menos confiável."
            )
    return avisos


def dividir_teste(df):
    """Reproduz EXATAMENTE a divisão treino/teste do notebook (80/20, estratificada)."""
    df_clean = df.copy()
    df_clean["Cholesterol"] = df_clean["Cholesterol"].replace(0, np.nan)
    df_clean["RestingBP"] = df_clean["RestingBP"].replace(0, np.nan)
    X = df_clean.drop(columns=["HeartDisease"])
    y = df_clean["HeartDisease"]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def avaliar_no_teste(modelo, df):
    """Recalcula as métricas no conjunto de teste (20% nunca visto no treino)."""
    _, X_test, _, y_test = dividir_teste(df)
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]
    metricas = {
        "Acurácia": accuracy_score(y_test, y_pred),
        "Precisão": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    return metricas, y_test, y_pred, y_proba
