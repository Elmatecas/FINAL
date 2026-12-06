import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import streamlit as st

# ==============================================================================
# CONFIGURACIÓN GENERAL DE LA APLICACIÓN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Proyecto Final INC-2505 | Calidad en Producción de PCB",
    page_icon="🔌",
    layout="wide",
)
sns.set_theme(style="whitegrid")


# ==============================================================================
# FUNCIONES DE DATOS, PRIVACIDAD (TEMA 1.3), LIMPIEZA (R3), INFERENCIA (R4) Y K-MEANS (R5)
# ==============================================================================
def enmascarar_dato(valor: str, tipo: str = "general") -> str:
    """Enmascara datos sensibles con asteriscos para proteger la privacidad (Tema 1.3)."""
    if valor is None or pd.isna(valor):
        return "***"
    s = str(valor).strip()
    if tipo == "correo" and "@" in s:
        usuario, dominio = s.split("@", 1)
        visible = usuario[:2] if len(usuario) >= 2 else usuario[:1]
        return f"{visible}***@{dominio}"
    if tipo == "telefono":
        digitos = "".join(ch for ch in s if ch.isdigit())
        return f"***-***-{digitos[-4:]}" if len(digitos) >= 4 else "***"
    if len(s) <= 2:
        return "*" * len(s)
    return f"{s[:2]}{'*' * (len(s) - 2)}"


@st.cache_data
def cargar_y_procesar_datos(n_lotes: int = 600, pct_nulos: float = 0.05) -> dict:
    """
    Genera datos deterministas de lotes de PCB en DuckDB (semilla 0.42),
    aplica limpieza R3 (nulos -> mediana, capping en vibration_peak_g, StandardScaler),
    calcula estadísticas R2, pruebas inferenciales R4 y segmentación K-Means R5.
    """
    con = duckdb.connect(database=":memory:")
    con.execute("SELECT setseed(0.42);")

    # Generación determinista de lotes de producción de PCB en DuckDB
    con.execute(f"""
    CREATE TABLE lotes_pcb AS
    WITH base AS (
        SELECT
            lote_id,
            CASE
                WHEN lote_id % 3 = 0 THEN 'PCB-Control-IoT'
                WHEN lote_id % 3 = 1 THEN 'PCB-Potencia-Driver'
                ELSE 'PCB-RF-Sensor'
            END AS product_type,
            CASE
                WHEN lote_id % 2 = 0 THEN 'Noche'
                ELSE 'Dia'
            END AS work_shift,
            CASE
                WHEN lote_id % 4 = 0 THEN 'Alta_Velocidad'
                ELSE 'Estandar'
            END AS operating_mode,
            CASE
                WHEN lote_id <= {int(n_lotes * 0.45)} THEN 1   -- Alta calidad
                WHEN lote_id <= {int(n_lotes * 0.78)} THEN 2   -- Defectos moderados
                ELSE 3                                          -- Defectuosos / alta temperatura
            END AS perfil_latente,
            -- Datos sensibles simulados (se enmascaran antes de exponer)
            'OP-' || LPAD(CAST(100 + (lote_id % 45) AS VARCHAR), 3, '0') AS operador_id,
            'tec' || CAST(10 + (lote_id % 30) AS VARCHAR) || '@planta-pcb.mx' AS correo_tecnico,
            '+52-55-' || LPAD(CAST(1000 + (lote_id * 13) % 8999 AS VARCHAR), 4, '0') AS telefono_planta
        FROM generate_series(1, {n_lotes}) AS t(lote_id)
    )
    SELECT
        lote_id,
        product_type,
        work_shift,
        operating_mode,
        operador_id,
        correo_tecnico,
        telefono_planta,
        -- Temperatura del horno de soldadura (°C)
        ROUND(CASE
            WHEN perfil_latente = 1 THEN 238 + (random() * 10)
            WHEN perfil_latente = 2 THEN 246 + (random() * 12)
            ELSE 262 + (random() * 16)
        END, 2) AS furnace_temp_c,
        -- Temperatura del motor de línea (°C)
        ROUND(CASE
            WHEN perfil_latente = 1 THEN 48 + (random() * 7)
            WHEN perfil_latente = 2 THEN 56 + (random() * 8)
            ELSE 68 + (random() * 11)
        END, 2) AS motor_temperature_c,
        -- Velocidad de cinta (m/min) y tiempo de ciclo (s)
        ROUND(CASE
            WHEN operating_mode = 'Alta_Velocidad' THEN 1.8 + (random() * 0.5)
            ELSE 1.2 + (random() * 0.4)
        END, 2) AS conveyor_speed_m_min,
        ROUND(CASE
            WHEN operating_mode = 'Alta_Velocidad' THEN 14 + (random() * 4)
            ELSE 20 + (random() * 5)
        END, 2) AS cycle_time_s,
        -- Vibración RMS (g)
        ROUND(CASE
            WHEN perfil_latente = 1 THEN 0.35 + (random() * 0.25)
            WHEN perfil_latente = 2 THEN 0.75 + (random() * 0.35)
            ELSE 1.35 + (random() * 0.50)
        END, 3) AS vibration_rms_g,
        -- Vibración pico (g) con algunos valores extremos intencionales para capping
        ROUND(CASE
            WHEN lote_id % 29 = 0 THEN 4.2 + (random() * 1.4)
            WHEN perfil_latente = 1 THEN 0.8 + (random() * 0.5)
            WHEN perfil_latente = 2 THEN 1.5 + (random() * 0.7)
            ELSE 2.5 + (random() * 0.9)
        END, 3) AS vibration_peak_g,
        -- Desviación dimensional base (mm)
        ROUND(CASE
            WHEN perfil_latente = 1 THEN 0.04 + (random() * 0.04)
            WHEN perfil_latente = 2 THEN 0.09 + (random() * 0.05)
            ELSE 0.16 + (random() * 0.08)
        END, 4) AS dimensional_deviation_mm,
        -- Puntuación de inspección visual de defectos (0 a 100)
        ROUND(CASE
            WHEN lote_id % 37 = 0 THEN 86 + (random() * 12) -- lote extremo por regla de Tukey
            WHEN perfil_latente = 1 THEN 6 + (random() * 10) + (CASE WHEN work_shift = 'Noche' THEN 4 ELSE 0 END)
            WHEN perfil_latente = 2 THEN 24 + (random() * 12) + (CASE WHEN work_shift = 'Noche' THEN 6 ELSE 0 END)
            ELSE 52 + (random() * 20) + (CASE WHEN work_shift = 'Noche' THEN 8 ELSE 0 END)
        END, 2) AS surface_defect_score
    FROM base;
    """)

    df_raw = con.execute("SELECT * FROM lotes_pcb").df()

    # --------------------------------------------------------------------------
    # R2: Estadísticos descriptivos y Regla de Tukey sobre defectos extremos
    # --------------------------------------------------------------------------
    q1_def = df_raw["surface_defect_score"].quantile(0.25)
    q3_def = df_raw["surface_defect_score"].quantile(0.75)
    iqr_def = q3_def - q1_def
    limite_inf_tukey = q1_def - 1.5 * iqr_def
    limite_sup_tukey = q3_def + 1.5 * iqr_def
    df_raw["es_defecto_extremo_tukey"] = (
        (df_raw["surface_defect_score"] < limite_inf_tukey)
        | (df_raw["surface_defect_score"] > limite_sup_tukey)
    )

    # --------------------------------------------------------------------------
    # R3: Simular 5% nulos en dimensional_deviation_mm e imputar con la mediana,
    #     aplicar capping a vibration_peak_g y estandarizar variables de sensores
    # --------------------------------------------------------------------------
    rng = np.random.default_rng(42)
    df_clean = df_raw.copy()
    n_nulos = max(1, int(round(len(df_clean) * pct_nulos)))
    idx_nulos = rng.choice(df_clean.index, size=n_nulos, replace=False)
    df_clean.loc[idx_nulos, "dimensional_deviation_mm"] = np.nan

    mediana_dev = df_clean["dimensional_deviation_mm"].median()
    df_clean["dimensional_deviation_mm"] = df_clean["dimensional_deviation_mm"].fillna(mediana_dev)

    # Capping por regla IQR en vibration_peak_g
    q1_vib = df_clean["vibration_peak_g"].quantile(0.25)
    q3_vib = df_clean["vibration_peak_g"].quantile(0.75)
    iqr_vib = q3_vib - q1_vib
    cap_bajo = max(0.0, q1_vib - 1.5 * iqr_vib)
    cap_alto = q3_vib + 1.5 * iqr_vib
    df_clean["vibration_peak_g_capped"] = df_clean["vibration_peak_g"].clip(lower=cap_bajo, upper=cap_alto)

    # Estandarización Z-score de variables de sensores para K-Means
    sensor_cols = [
        "furnace_temp_c",
        "motor_temperature_c",
        "conveyor_speed_m_min",
        "cycle_time_s",
        "vibration_rms_g",
        "vibration_peak_g_capped",
        "dimensional_deviation_mm",
        "surface_defect_score",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[sensor_cols])

    # Selección de k con Coeficiente de Silueta (forzamos o evaluamos k=3 para los 3 perfiles de R5)
    siluetas = {}
    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl_tmp = km_tmp.fit_predict(X_scaled)
        siluetas[k] = float(silhouette_score(X_scaled, lbl_tmp))

    k_final = 3
    kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)
    df_clean["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Mapear cada clúster a los nombres exactos de R5 según su severidad de defectos
    resumen_k = df_clean.groupby("cluster_id")["surface_defect_score"].mean().sort_values()
    orden_clusters = resumen_k.index.tolist()
    nombres_r5 = {
        orden_clusters[0]: "Lotes de alta calidad (bajo defecto, baja vibración)",
        orden_clusters[1]: "Lotes con defectos moderados",
        orden_clusters[2]: "Lotes defectuosos (alto defecto, alta temperatura)",
    }
    acciones_r5 = {
        "Lotes de alta calidad (bajo defecto, baja vibración)": (
            "Mantener parámetros nominales del horno y velocidad de cinta; auditar cada 25 lotes."
        ),
        "Lotes con defectos moderados": (
            "Revisar alineación de boquillas/cinta y calibrar tolerancias dimensionales en inspección AOI."
        ),
        "Lotes defectuosos (alto defecto, alta temperatura)": (
            "ACCIÓN PRIORITARIA: Reducir temperatura del horno de soldadura (-8 °C a -12 °C), "
            "verificar perfil térmico por zona y detener línea si se supera el umbral de defecto."
        ),
    }

    df_clean["segmento_calidad"] = df_clean["cluster_id"].map(nombres_r5)
    df_clean["accion_proceso"] = df_clean["segmento_calidad"].map(acciones_r5)

    # --------------------------------------------------------------------------
    # R4: Prueba t (Noche vs Día en surface_defect_score) y Regresión/Correlación
    #     entre motor_temperature_c y surface_defect_score
    # --------------------------------------------------------------------------
    noche = df_clean.loc[df_clean["work_shift"] == "Noche", "surface_defect_score"]
    dia = df_clean.loc[df_clean["work_shift"] == "Dia", "surface_defect_score"]
    t_stat, p_val_two = stats.ttest_ind(noche, dia, equal_var=False)
    # Valor p unilateral: Noche > Día
    p_val_one = p_val_two / 2 if t_stat > 0 else 1.0 - (p_val_two / 2)

    slope, intercept, r_val, p_val_reg, std_err = stats.linregress(
        df_clean["motor_temperature_c"], df_clean["surface_defect_score"]
    )

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "q1_def": q1_def,
        "q3_def": q3_def,
        "iqr_def": iqr_def,
        "limite_inf_tukey": limite_inf_tukey,
        "limite_sup_tukey": limite_sup_tukey,
        "n_nulos_simulados": n_nulos,
        "mediana_dev": mediana_dev,
        "cap_bajo": cap_bajo,
        "cap_alto": cap_alto,
        "sensor_cols": sensor_cols,
        "X_scaled_mean": X_scaled.mean(axis=0),
        "X_scaled_std": X_scaled.std(axis=0),
        "siluetas": siluetas,
        "t_stat": float(t_stat),
        "p_val_one": float(p_val_one),
        "media_noche": float(noche.mean()),
        "media_dia": float(dia.mean()),
        "slope": float(slope),
        "intercept": float(intercept),
        "r_val": float(r_val),
        "r2_val": float(r_val**2),
        "p_val_reg": float(p_val_reg),
        "acciones_r5": acciones_r5,
    }


data = cargar_y_procesar_datos()
df_raw = data["df_raw"]
df = data["df_clean"]


# ==============================================================================
# ENCABEZADO Y LAYOUT CON BOTONES A LA DERECHA (SEPARANDO CADA UNIDAD + R6)
# ==============================================================================
col_main, col_nav = st.columns([4.3, 1.3], gap="large")

with col_nav:
    st.markdown("### 🧭 Unidades y Rúbrica")
    st.caption("Selecciona una unidad para ver su teoría, explicación y desarrollo en PCB.")
    if "seccion_activa" not in st.session_state:
        st.session_state.seccion_activa = "U1"

    unidades_btns = [
        ("U1", "🔌 U1: Fundamentos y Ética (R1)"),
        ("U2", "📊 U2: Estadística y Tukey (R2)"),
        ("U3", "🧹 U3: Limpieza y Escalado (R3)"),
        ("U4", "📈 U4: T-Test y Regresión (R4)"),
        ("U5", "🎯 U5: K-Means y Calidad (R5)"),
        ("U6", "🖥️ U6: Dashboard PCB (R6)"),
    ]
    for key_sec, etiqueta_btn in unidades_btns:
        es_activa = st.session_state.seccion_activa == key_sec
        if st.button(
            etiqueta_btn,
            key=f"btn_{key_sec}",
            use_container_width=True,
            type="primary" if es_activa else "secondary",
        ):
            st.session_state.seccion_activa = key_sec
            st.rerun()

    st.divider()
    st.markdown("**Cobertura de Rúbrica**")
    st.progress(1.0)
    st.caption("R1 (10) · R2 (10) · R3 (15) · R4 (10) · R5 (15) · R6 (40) = **100 pts**")


with col_main:
    st.title("🔌 Calidad en la Producción de Componentes Electrónicos (PCB)")
    st.markdown(
        "**Asignatura:** Análisis y Exploración de Datos (`INC-2505`) · "
        "**Contexto:** Ensamblaje de placas de circuito impreso (PCB), inspección visual de defectos y segmentación de lotes."
    )

    sec = st.session_state.seccion_activa

    # ==========================================================================
    # UNIDAD 1: FUNDAMENTOS DEL ANÁLISIS DE DATOS (1.1, 1.2, 1.3 ÉTICA/PRIVACIDAD) & R1
    # ==========================================================================
    if sec == "U1":
        st.header("Unidad 1: Fundamentos de Análisis de Datos · Cumple R1 (10 pts)")
        st.info(
            "**R1 (10 pts) — Planteamiento del problema:** Reducir defectos en placas PCB "
            "(arañazos, cortocircuitos, componentes faltantes) analizando temperatura del horno, "
            "velocidad de cinta, tiempo de ciclo, vibración e inspección visual para segmentar lotes y bajar rechazos."
        )

        st.subheader("1.1 y 1.2 · Flujo Dato → Información → Decisión y Fuentes de Datos")
        st.write(
            "En una planta de ensamblaje PCB, los sensores de línea (horno de reflujo/soldadura, "
            "variadores de cinta, acelerómetros y cámaras de inspección óptica AOI) generan datos numéricos y categóricos. "
            "Al limpiarlos y analizarlos, se transforman en decisiones operativas concretas: ajustar temperaturas, "
            "frenar vibraciones anómalas o reasignar lotes críticos."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lotes Analizados", f"{len(df):,}")
        c2.metric("Tipos de PCB", df["product_type"].nunique())
        c3.metric("Turnos Operativos", df["work_shift"].nunique())
        c4.metric("Variables de Sensor", len(data["sensor_cols"]))

        st.subheader("1.3 · Ética y Privacidad en el Manejo de Datos (Enmascaramiento con Asteriscos)")
        st.warning(
            "**Ética y Privacidad (Subtema 1.3):** Aunque el análisis técnico se enfoca en variables de máquina y calidad "
            "de PCB, los registros de planta suelen incluir identificadores o datos de contacto de personal/soporte. "
            "Para cumplir principios de minimización y privacidad, los campos sensibles se enmascaran con **asteriscos (`***`)** "
            "antes de mostrarse o compartirse."
        )

        df_privacidad = pd.DataFrame({
            "lote_id": df_raw["lote_id"].head(8),
            "product_type": df_raw["product_type"].head(8),
            "operador_id_crudo": df_raw["operador_id"].head(8),
            "operador_id_protegido": df_raw["operador_id"].head(8).apply(lambda x: enmascarar_dato(x, "general")),
            "correo_protegido": df_raw["correo_tecnico"].head(8).apply(lambda x: enmascarar_dato(x, "correo")),
            "telefono_protegido": df_raw["telefono_planta"].head(8).apply(lambda x: enmascarar_dato(x, "telefono")),
            "surface_defect_score": df_raw["surface_defect_score"].head(8),
        })
        st.dataframe(df_privacidad, use_container_width=True)
        st.caption(
            "Observa cómo `operador_id`, `correo_tecnico` y `telefono_planta` quedan ocultos parcial o totalmente con asteriscos (`***`), "
            "preservando la trazabilidad técnica del `lote_id` sin exponer datos sensibles."
        )

    # ==========================================================================
    # UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA & R2
    # ==========================================================================
    elif sec == "U2":
        st.header("Unidad 2: Estadística Descriptiva y Exploratoria · Cumple R2 (10 pts)")
        st.write(
            "En esta unidad examinamos la tendencia central, dispersión, distribución visual y detección de valores atípicos "
            "mediante la **Regla de Tukey (IQR)** sobre los lotes de PCB."
        )

        media_def = df_raw["surface_defect_score"].mean()
        mediana_def = df_raw["surface_defect_score"].median()
        media_vib = df_raw["vibration_rms_g"].mean()
        mediana_vib = df_raw["vibration_rms_g"].median()

        st.subheader("Media y Mediana de `surface_defect_score` y `vibration_rms_g`")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Media `surface_defect_score`", f"{media_def:.2f}")
        m2.metric("Mediana `surface_defect_score`", f"{mediana_def:.2f}")
        m3.metric("Media `vibration_rms_g`", f"{media_vib:.3f} g")
        m4.metric("Mediana `vibration_rms_g`", f"{mediana_vib:.3f} g")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown("#### Histograma de `surface_defect_score`")
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.histplot(df_raw["surface_defect_score"], bins=25, kde=True, color="#2b5c8f", ax=ax)
            ax.axvline(media_def, color="red", linestyle="--", label=f"Media ({media_def:.1f})")
            ax.axvline(mediana_def, color="green", linestyle=":", linewidth=2, label=f"Mediana ({mediana_def:.1f})")
            ax.set_xlabel("surface_defect_score")
            ax.set_ylabel("Frecuencia de lotes")
            ax.legend()
            st.pyplot(fig)

        with col_g2:
            st.markdown("#### Boxplot de `surface_defect_score` por `work_shift`")
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.boxplot(data=df_raw, x="work_shift", y="surface_defect_score", palette="Set2", ax=ax)
            ax.set_xlabel("Turno (work_shift)")
            ax.set_ylabel("surface_defect_score")
            st.pyplot(fig)

        st.subheader("Regla de Tukey para Detectar Lotes con Defectos Extremos")
        st.write(
            f"Con **Q1 = {data['q1_def']:.2f}**, **Q3 = {data['q3_def']:.2f}** e **IQR = {data['iqr_def']:.2f}**, "
            f"los límites de Tukey son **[{data['limite_inf_tukey']:.2f}, {data['limite_sup_tukey']:.2f}]**. "
            f"Se identificaron **{int(df_raw['es_defecto_extremo_tukey'].sum())}** lotes extremos."
        )
        extremos = df_raw[df_raw["es_defecto_extremo_tukey"]][
            ["lote_id", "product_type", "work_shift", "furnace_temp_c", "vibration_rms_g", "surface_defect_score"]
        ]
        st.dataframe(extremos, use_container_width=True)

    # ==========================================================================
    # UNIDAD 3: PREPARACIÓN Y LIMPIEZA DE DATOS & R3
    # ==========================================================================
    elif sec == "U3":
        st.header("Unidad 3: Preparación y Limpieza de Datos · Cumple R3 (15 pts)")
        st.write(
            "Antes de modelar, garantizamos la calidad de los datos: simulamos **5% de nulos** en "
            "`dimensional_deviation_mm` y los imputamos con la **mediana**, aplicamos **capping** a los extremos de "
            "`vibration_peak_g`, y estandarizamos las variables de sensores con **`StandardScaler`**."
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Nulos Simulados (5%)", f"{data['n_nulos_simulados']} registros")
        c2.metric("Mediana Imputada (`dimensional_deviation_mm`)", f"{data['mediana_dev']:.4f} mm")
        c3.metric("Rango Capping (`vibration_peak_g`)", f"[{data['cap_bajo']:.2f}, {data['cap_alto']:.2f}] g")

        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.kdeplot(df_raw["vibration_peak_g"], label="Original (con extremos)", fill=True, ax=ax)
        sns.kdeplot(df["vibration_peak_g_capped"], label="Con Capping IQR", fill=True, ax=ax)
        ax.set_title("Efecto del Capping en vibration_peak_g")
        ax.set_xlabel("vibration_peak_g")
        ax.legend()
        st.pyplot(fig)

        st.subheader("Verificación de Estandarización (`StandardScaler`) en Variables de Sensores")
        df_esc = pd.DataFrame({
            "variable_sensor": data["sensor_cols"],
            "media_escalada_aprox_0": np.round(data["X_scaled_mean"], 4),
            "desv_std_escalada_aprox_1": np.round(data["X_scaled_std"], 4),
        })
        st.dataframe(df_esc, use_container_width=True)

    # ==========================================================================
    # UNIDAD 4: ANÁLISIS ESTADÍSTICO INFERENCIAL & R4
    # ==========================================================================
    elif sec == "U4":
        st.header("Unidad 4: Análisis Estadístico Inferencial · Cumple R4 (10 pts)")
        st.write(
            "Contrastamos hipótesis entre turnos y evaluamos la relación lineal entre la temperatura del motor "
            "y la puntuación de defectos superficiales."
        )

        st.subheader("4.1 · Prueba t: ¿Es `surface_defect_score` mayor en Noche que en Día?")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Media Turno Noche", f"{data['media_noche']:.2f}")
        c2.metric("Media Turno Día", f"{data['media_dia']:.2f}")
        c3.metric("Estadístico t", f"{data['t_stat']:.4f}")
        c4.metric("Valor p (Noche > Día)", f"{data['p_val_one']:.6f}")

        if data["p_val_one"] < 0.05:
            st.success(
                "Conclusión estadística (α = 0.05): Se rechaza la hipótesis nula; el puntaje de defectos "
                "es significativamente mayor en el turno de noche que en el de día."
            )
        else:
            st.info("No hay evidencia estadística suficiente al 5% para afirmar diferencia mayor en noche.")

        st.subheader("4.2 · Regresión Lineal y Correlación: `motor_temperature_c` vs. `surface_defect_score`")
        r1, r2, r3 = st.columns(3)
        r1.metric("Correlación de Pearson (r)", f"{data['r_val']:.4f}")
        r2.metric("Coeficiente de Determinación (R²)", f"{data['r2_val']:.4f}")
        r3.metric("Pendiente (slope)", f"{data['slope']:.4f} pts / °C")

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        sns.regplot(
            data=df,
            x="motor_temperature_c",
            y="surface_defect_score",
            scatter_kws={"alpha": 0.45, "s": 35, "color": "#2b5c8f"},
            line_kws={"color": "crimson", "linewidth": 2},
            ax=ax,
        )
        ax.set_title("Regresión Lineal: Temperatura del Motor vs. Defectos Superficiales")
        ax.set_xlabel("motor_temperature_c (°C)")
        ax.set_ylabel("surface_defect_score")
        st.pyplot(fig)

    # ==========================================================================
    # UNIDAD 5: TÉCNICAS DE EXPLORACIÓN / AGRUPAMIENTO K-MEANS & R5
    # ==========================================================================
    elif sec == "U5":
        st.header("Unidad 5: Agrupamiento K-Means y Calidad de Lotes · Cumple R5 (15 pts)")
        st.write(
            "Evaluamos el Coeficiente de Silueta y agrupamos los lotes en tres perfiles operativos para definir "
            "acciones concretas—en especial, **ajustar la temperatura del horno** en el clúster con mayor defecto."
        )

        st.markdown("#### Puntajes de Coeficiente de Silueta (k = 2 a 6)")
        df_sil = pd.DataFrame(
            [{"k": k, "coeficiente_silueta": round(v, 4)} for k, v in data["siluetas"].items()]
        )
        st.dataframe(df_sil, use_container_width=True)

        st.markdown("#### Perfilamiento de Clústeres y Reglas de Decisión (R5)")
        perfil = (
            df.groupby("segmento_calidad", as_index=False)
            .agg(
                lotes=("lote_id", "count"),
                defecto_prom=("surface_defect_score", "mean"),
                vibracion_rms_prom=("vibration_rms_g", "mean"),
                horno_c_prom=("furnace_temp_c", "mean"),
                motor_c_prom=("motor_temperature_c", "mean"),
            )
            .round(2)
        )
        st.dataframe(perfil, use_container_width=True)

        st.markdown("#### Acciones Recomendadas por Segmento")
        for seg_nombre, accion in data["acciones_r5"].items():
            if "defectuosos" in seg_nombre.lower():
                st.error(f"**{seg_nombre}:** {accion}")
            elif "moderados" in seg_nombre.lower():
                st.warning(f"**{seg_nombre}:** {accion}")
            else:
                st.success(f"**{seg_nombre}:** {accion}")

    # ==========================================================================
    # UNIDAD 6: COMUNICACIÓN DE RESULTADOS / DASHBOARD INTERACTIVO & R6 (40 PTS)
    # ==========================================================================
    elif sec == "U6":
        st.header("Unidad 6: Dashboard Interactivo por `product_type` · Cumple R6 (40 pts)")
        st.write(
            "Selecciona un tipo de placa (`product_type`) para inspeccionar sus clústeres de calidad, "
            "métricas clave y recomendaciones de ajuste del proceso."
        )

        tipos_pcb = sorted(df["product_type"].unique().tolist())
        producto_sel = st.selectbox("Selecciona `product_type`:", tipos_pcb)

        df_prod = df[df["product_type"] == producto_sel].copy()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Lotes del Producto", f"{len(df_prod)}")
        k2.metric("Defecto Promedio", f"{df_prod['surface_defect_score'].mean():.2f}")
        k3.metric("Horno Promedio", f"{df_prod['furnace_temp_c'].mean():.1f} °C")
        k4.metric(
            "Lotes Defectuosos",
            f"{int((df_prod['segmento_calidad'] == 'Lotes defectuosos (alto defecto, alta temperatura)').sum())}",
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.scatterplot(
                data=df_prod,
                x="furnace_temp_c",
                y="surface_defect_score",
                hue="segmento_calidad",
                palette="Set1",
                s=55,
                alpha=0.85,
                ax=ax,
            )
            ax.set_title(f"Clústeres de Calidad — {producto_sel}")
            ax.set_xlabel("Temperatura del Horno (furnace_temp_c, °C)")
            ax.set_ylabel("surface_defect_score")
            ax.legend(fontsize=8, loc="upper left")
            st.pyplot(fig)

        with col_d2:
            conteo_seg = df_prod["segmento_calidad"].value_counts().reset_index()
            conteo_seg.columns = ["segmento_calidad", "cantidad_lotes"]
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.barplot(data=conteo_seg, y="segmento_calidad", x="cantidad_lotes", palette="Set1", ax=ax)
            ax.set_title(f"Distribución por Clúster — {producto_sel}")
            ax.set_xlabel("Cantidad de Lotes")
            ax.set_ylabel("")
            st.pyplot(fig)

        st.subheader(f"Recomendaciones de Ajuste de Proceso para `{producto_sel}`")
        resumen_prod = (
            df_prod.groupby("segmento_calidad", as_index=False)
            .agg(
                lotes=("lote_id", "count"),
                defecto_medio=("surface_defect_score", "mean"),
                horno_medio_c=("furnace_temp_c", "mean"),
                vibracion_rms_media=("vibration_rms_g", "mean"),
            )
            .round(2)
        )
        resumen_prod["recomendacion_ajuste"] = resumen_prod["segmento_calidad"].map(data["acciones_r5"])
        st.dataframe(resumen_prod, use_container_width=True)