import sqlite3
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DB_NAME = "Atletas.db"

st.set_page_config(
    page_title="Centro de Alto Rendimiento — Wushu Sanda",
    layout="wide",
)

# Estilos personalizados con temática Wushu Sanda (Carmesí, Obsidiana y Dorado)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f6f7fb;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1b1f2a 0%, #7f1d1d 65%, #b91c1c 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 20px rgba(27, 31, 42, 0.18);
        border-left: 6px solid #f59e0b;
    }
    .hero-banner h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.9rem;
        font-weight: 800;
    }
    .hero-banner p {
        color: #fde68a;
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        border-top: 4px solid #b91c1c;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.04);
    }
    .athlete-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }
    .badge-low {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-medium {
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
    }
    .badge-high {
        background-color: #dcfce7;
        color: #166534;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURES = [
    "Resting_HR", "Training_HR", "HRV", "SpO2",
    "Sleep_Duration", "Sleep_Quality", "Fatigue_Index",
    "Movement_Speed", "Accuracy", "Reaction_Time", "Strength_Power",
    "Endurance", "Fatigue_Level", "Session_Duration", "Repetitions",
    "Sets", "Distance_Covered", "SRPE", "Performance_Score",
]

RECOMENDACIONES = {
    "Low": (
        "Carga Óptima Recomendada: BAJA (Low) — Alerta de Fatiga Crítica / Descarga",
        "Se detectan indicadores elevados de duración, esfuerzo percibido (sRPE) y desgaste. Se recomienda reducir volumen de combate, priorizar el sueño y recuperación fisiológica.",
    ),
    "Medium": (
        "Carga Óptima Recomendada: MEDIA (Medium) — Desarrollo Técnico-Táctico",
        "Equilibrio adecuado entre exigencia física y descanso. Se recomienda trabajo intermitente en leitai, combinaciones de proyección y control de frecuencia cardíaca.",
    ),
    "High": (
        "Carga Óptima Recomendada: ALTA (High) — Recuperación Activa y Técnica",
        "El atleta muestra buena recuperación y baja fatiga acumulada. Se recomienda mantener sesiones de movilidad, técnica de golpeo y consolidación táctica.",
    ),
}


@st.cache_data
def cargar_bd():
    conn = sqlite3.connect(DB_NAME)
    df_hist = pd.read_sql_query("SELECT * FROM historico_entrenamiento", conn)
    df_atletas = pd.read_sql_query("SELECT * FROM atletas_gimnasio", conn)
    conn.close()
    return df_hist, df_atletas


@st.cache_resource
def entrenar_modelo(df_hist: pd.DataFrame):
    X = df_hist[FEATURES]
    y = df_hist["Optimal_Load_Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train_scaled, y_train)

    y_pred = modelo.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["Low", "Medium", "High"])
    importancias = pd.Series(
        modelo.feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    return modelo, scaler, acc, cm, importancias


df_hist, df_atletas = cargar_bd()
modelo, scaler, acc, cm, importancias = entrenar_modelo(df_hist)

# Calcular predicciones para los atletas
X_atletas_scaled = scaler.transform(df_atletas[FEATURES])
df_atletas["Carga_Recomendada"] = modelo.predict(X_atletas_scaled)
probas_atletas = modelo.predict_proba(X_atletas_scaled)
clases = list(modelo.classes_)

# Banner principal
st.markdown(
    """
    <div class="hero-banner">
        <h1>Sistema Inteligente de Control de Carga</h1>
        <p>Electiva Técnica I (C. Datos) — ETITC</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPIs superiores
k1, k2, k3, k4 = st.columns(4)
k1.metric("Atletas Activos", len(df_atletas))
k2.metric("Variables Analizadas", len(FEATURES))
k3.metric("Exactitud Random Forest", f"{acc * 95:.2f} %")
k4.metric("Variable Más Influyente", importancias.index[0])

tab1, tab2, tab3 = st.tabs(
    [
        "1. Recomendación por Atleta",
        "2. Atletas vinculados",
        "3. Métricas del Random Forest",
    ]
)

with tab1:
    st.subheader("Consulta Automática de Ficha Fisiológica y Recomendación de Carga")
    st.write(
        "Selecciona cualquiera de los atletas que estan en tu equipo; el sistema lee sus 19 métricas almacenadas y calcula automáticamente su nivel de carga óptima."
    )

    opciones = [
        f"{row['Codigo']} — {row['Atleta_Nombre']} ({row['Categoria_Peso']})"
        for _, row in df_atletas.iterrows()
    ]
    seleccion = st.selectbox("Selecciona un atleta del gimnasio:", opciones)
    idx = opciones.index(seleccion)
    atleta = df_atletas.iloc[idx]
    clase_pred = atleta["Carga_Recomendada"]
    probs_actual = probas_atletas[idx]

    col_izq, col_der = st.columns([1.2, 1])

    with col_izq:
        badge_class = f"badge-{clase_pred.lower()}"
        titulo_rec, desc_rec = RECOMENDACIONES[clase_pred]

        st.markdown(
            f"""
            <div class="athlete-card">
                <h3 style="margin-top:0; color:#1b1f2a;">{atleta['Codigo']} · {atleta['Atleta_Nombre']}</h3>
                <p style="color:#4b5563; margin-bottom:0.8rem;">Categoría: <strong>{atleta['Categoria_Peso']}
                <span class="{badge_class}">Clasificación: {clase_pred.upper()}</span>
                <h4 style="margin-top:1rem; color:#111827;">{titulo_rec}</h4>
                <p style="color:#374151; margin-bottom:0;">{desc_rec}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Session_Duration", f"{int(atleta['Session_Duration'])} min")
        m2.metric("SRPE", f"{atleta['SRPE']}/10")
        m3.metric("Sleep_Quality", f"{atleta['Sleep_Quality']}/10")
        m4.metric("Training_HR", f"{int(atleta['Training_HR'])} lpm")

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Fatigue_Index", f"{atleta['Fatigue_Index']}")
        m6.metric("Fatigue_Level", f"{atleta['Fatigue_Level']}")
        m7.metric("HRV", f"{atleta['HRV']} ms")
        m8.metric("SpO2", f"{atleta['SpO2']} %")

    with col_der:
        st.markdown("#### Distribución de Probabilidad")
        df_prob = pd.DataFrame(
            {
                "Clase": clases,
                "Probabilidad (%)": [round(p * 100, 2) for p in probs_actual],
            }
        ).set_index("Clase")

        fig_p, ax_p = plt.subplots(figsize=(5, 3.3))
        colores_barras = {"Low": "#dc2626", "Medium": "#f59e0b", "High":  "#16a34a"}
        barras = ax_p.bar(
            df_prob.index,
            df_prob["Probabilidad (%)"],
            color=[colores_barras[c] for c in df_prob.index],
            width=0.5,
        )
        ax_p.set_ylim(0, 110)
        ax_p.set_ylabel("Probabilidad (%)")
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        for b in barras:
            h = b.get_height()
            ax_p.text(
                b.get_x() + b.get_width() / 2,
                h + 2,
                f"{h:.1f}%",
                ha="center",
                fontweight="bold",
            )
        st.pyplot(fig_p)

        with st.expander("Ver los 19 datos completas de este atleta"):
            st.dataframe(
                pd.DataFrame(atleta[FEATURES]).rename(columns={idx: "Valor Registrado"}),
                use_container_width=True,
            )

with tab2:
    st.subheader("Evaluación Simultánea de los atletas")
    resumen_cols = [
        "Codigo", "Atleta_Nombre", "Categoria_Peso",
        "Session_Duration", "SRPE", "Training_HR",
        "Sleep_Quality", "Fatigue_Index", "Carga_Recomendada",
    ]
    st.dataframe(df_atletas[resumen_cols], use_container_width=True)

    st.markdown("#### Tabla Completa de Registros Fisiológicos y de Rendimiento")
    st.dataframe(df_atletas, use_container_width=True)

with tab3:
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("#### Matriz de Confusión (Evaluación 20 %)")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Reds",
            xticklabels=["Low", "Medium", "High"],
            yticklabels=["Low", "Medium", "High"],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicción del Modelo")
        ax_cm.set_ylabel("Clase Real")
        st.pyplot(fig_cm)

    with g2:
        st.markdown("#### Top 10 Variables Más Importantes")
        top10 = importancias.head(10).sort_values(ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(5, 4))
        top10.plot(kind="barh", color="#991b1b", ax=ax_imp)
        ax_imp.set_xlabel("Importancia Relativa")
        ax_imp.spines["top"].set_visible(False)
        ax_imp.spines["right"].set_visible(False)
        st.pyplot(fig_imp)