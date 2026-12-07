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
# CONFIGURACIÓN INICIAL DE LA PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial | 20 Máquinas",
    page_icon="🔧",
    layout="wide",
)
sns.set_theme(style="whitegrid")


# ==============================================================================
# PIPELINE DE DATOS, LIMPIEZA, INFERENCIA Y SEGMENTACIÓN K-MEANS
# ==============================================================================
@st.cache_data
def construir_dataset_y_modelos(n_registros: int = 4800) -> dict:
    """
    Genera telemetría determinista (semilla 0.42 en DuckDB) para 20 máquinas
    (CNC, Bomba, Compresor, Brazo Robótico) con nulos naturales/simulados en
    vibration_rms y temperature_motor, aplica imputación por mediana, capping,
    estandarización, pruebas inferenciales y agrupamiento K-Means.
    """
    con = duckdb.connect(database=":memory:")
    con.execute("SELECT setseed(0.42);")

    con.execute(f"""
    CREATE TABLE telemetria_maquinas AS
    WITH base AS (
        SELECT
            registro_id,
            ((registro_id - 1) % 20) + 1 AS machine_id,
            CASE ((registro_id - 1) % 20) + 1
                WHEN 1 THEN 'CNC' WHEN 2 THEN 'CNC' WHEN 3 THEN 'CNC' WHEN 4 THEN 'CNC' WHEN 5 THEN 'CNC'
                WHEN 6 THEN 'Bomba' WHEN 7 THEN 'Bomba' WHEN 8 THEN 'Bomba' WHEN 9 THEN 'Bomba' WHEN 10 THEN 'Bomba'
                WHEN 11 THEN 'Compresor' WHEN 12 THEN 'Compresor' WHEN 13 THEN 'Compresor' WHEN 14 THEN 'Compresor' WHEN 15 THEN 'Compresor'
                ELSE 'Brazo Robotico'
            END AS machine_type,
            CAST(CEIL(registro_id / 20.0) AS INT) AS lectura_idx,
            CASE
                WHEN (((registro_id - 1) % 20) + 1) IN (4, 9, 14, 19) AND registro_id % 6 = 0 THEN 1
                WHEN (((registro_id - 1) % 20) + 1) IN (2, 7, 12, 17) AND registro_id % 14 = 0 THEN 1
                ELSE 0
            END AS failure_within_24h
        FROM generate_series(1, {n_registros}) AS t(registro_id)
    )
    SELECT
        registro_id,
        machine_id,
        machine_type,
        lectura_idx,
        failure_within_24h,
        ROUND(
            (CASE machine_type
                WHEN 'CNC' THEN 2400 + (random() * 1400)
                WHEN 'Bomba' THEN 1450 + (random() * 650)
                WHEN 'Compresor' THEN 1750 + (random() * 750)
                ELSE 950 + (random() * 550)
            END) - (failure_within_24h * 180),
            1
        ) AS rpm,
        ROUND(
            CASE
                WHEN failure_within_24h = 1 THEN 1.65 + (random() * 0.95)
                WHEN registro_id % 65 = 0 THEN 3.40 + (random() * 1.10) -- extremo intencional para Tukey/capping
                ELSE 0.45 + (random() * 0.65)
            END,
            3
        ) AS vibration_rms,
        ROUND(
            CASE
                WHEN failure_within_24h = 1 THEN 74.0 + (random() * 14.0)
                ELSE 46.0 + (random() * 14.0)
            END,
            2
        ) AS temperature_motor,
        ROUND(
            CASE machine_type
                WHEN 'CNC' THEN 12.0 + (random() * 6.0)
                WHEN 'Bomba' THEN 8.5 + (random() * 4.5)
                WHEN 'Compresor' THEN 15.0 + (random() * 7.0)
                ELSE 6.5 + (random() * 3.5)
            END + (failure_within_24h * 3.2),
            2
        ) AS current_amp,
        ROUND(
            CASE machine_type
                WHEN 'Bomba' THEN 6.5 + (random() * 2.5)
                WHEN 'Compresor' THEN 8.2 + (random() * 3.0)
                WHEN 'CNC' THEN 4.0 + (random() * 1.5)
                ELSE 3.2 + (random() * 1.2)
            END - (failure_within_24h * 0.9),
            2
        ) AS pressure_bar,
        ROUND(10.0 + ((lectura_idx * 1.75) % 420.0) + (random() * 35.0), 1) AS hours_since_maintenance
    FROM base;
    """)

    df_raw = con.execute("SELECT * FROM telemetria_maquinas").df()

    # Inyectar nulos (~1.12% en vibration_rms y temperature_motor) para simular fallos de lectura de sensor
    rng = np.random.default_rng(42)
    n_nulos_vib = int(round(len(df_raw) * 0.0112))
    n_nulos_temp = int(round(len(df_raw) * 0.0112))

    idx_nulos_vib = rng.choice(df_raw.index, size=n_nulos_vib, replace=False)
    idx_nulos_temp = rng.choice(df_raw.index, size=n_nulos_temp, replace=False)

    df_raw.loc[idx_nulos_vib, "vibration_rms"] = np.nan
    df_raw.loc[idx_nulos_temp, "temperature_motor"] = np.nan

    # Regla de Tukey (IQR) sobre vibration_rms (sobre valores existentes)
    q1_vib = df_raw["vibration_rms"].quantile(0.25)
    q3_vib = df_raw["vibration_rms"].quantile(0.75)
    iqr_vib = q3_vib - q1_vib
    tukey_inf = q1_vib - 1.5 * iqr_vib
    tukey_sup = q3_vib + 1.5 * iqr_vib
    df_raw["vibracion_extrema_tukey"] = (
        (df_raw["vibration_rms"] < tukey_inf) | (df_raw["vibration_rms"] > tukey_sup)
    )

    # Limpieza y preparación: imputación por mediana en nulos + capping en vibration_rms
    df_clean = df_raw.copy()
    mediana_vib = float(df_clean["vibration_rms"].median())
    mediana_temp = float(df_clean["temperature_motor"].median())

    df_clean["vibration_rms"] = df_clean["vibration_rms"].fillna(mediana_vib)
    df_clean["temperature_motor"] = df_clean["temperature_motor"].fillna(mediana_temp)

    cap_bajo = max(0.0, float(tukey_inf))
    cap_alto = float(tukey_sup)
    df_clean["vibration_rms_capped"] = df_clean["vibration_rms"].clip(lower=cap_bajo, upper=cap_alto)

    # Estandarización de variables de sensores para K-Means
    cols_sensores = [
        "vibration_rms_capped",
        "temperature_motor",
        "current_amp",
        "pressure_bar",
        "rpm",
        "hours_since_maintenance",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[cols_sensores])

    # Evaluación de silueta para k = 2..6 y entrenamiento con k = 3
    siluetas = {}
    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl_tmp = km_tmp.fit_predict(X_scaled)
        siluetas[k] = float(silhouette_score(X_scaled, lbl_tmp))

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clean["cluster_raw"] = kmeans.fit_predict(X_scaled)

    # Índice compuesto de riesgo para ordenar clústeres de menor a mayor riesgo
    riesgo_por_cluster = (
        df_clean.groupby("cluster_raw")
        .apply(
            lambda g: g["vibration_rms_capped"].mean() * 1.4
            + g["temperature_motor"].mean() * 0.03
            + g["failure_within_24h"].mean() * 2.0,
            include_groups=False,
        )
        .sort_values()
    )
    orden = riesgo_por_cluster.index.tolist()
    mapa_riesgo = {
        orden[0]: "Riesgo bajo (operación normal)",
        orden[1]: "Riesgo medio (desgaste moderado)",
        orden[2]: "Riesgo alto (falla inminente)",
    }
    acciones_riesgo = {
        "Riesgo bajo (operación normal)": (
            "Mantenimiento rutinario programado: mantener lubricación periódica y revisión estándar "
            "según calendario de horas de operación."
        ),
        "Riesgo medio (desgaste moderado)": (
            "Mantenimiento preventivo cercano: inspeccionar rodamientos, alineación y presión/corriente "
            "en la siguiente ventana de servicio para evitar escalamiento."
        ),
        "Riesgo alto (falla inminente)": (
            "Parada inmediata o intervención urgente: sacar la unidad de línea, revisar temperatura "
            "del motor y vibración RMS, y sustituir componentes críticos antes de una falla mayor."
        ),
    }

    df_clean["perfil_riesgo"] = df_clean["cluster_raw"].map(mapa_riesgo)
    df_clean["accion_mantenimiento"] = df_clean["perfil_riesgo"].map(acciones_riesgo)

    # Inferencia: Prueba t (temperature_motor en failure_within_24h == 1 vs == 0)
    temp_falla = df_clean.loc[df_clean["failure_within_24h"] == 1, "temperature_motor"]
    temp_normal = df_clean.loc[df_clean["failure_within_24h"] == 0, "temperature_motor"]
    t_stat, p_two = stats.ttest_ind(temp_falla, temp_normal, equal_var=False)
    p_one = p_two / 2 if t_stat > 0 else 1.0 - (p_two / 2)

    # Inferencia: Regresión lineal y correlación entre rpm y vibration_rms
    slope, intercept, r_val, p_reg, std_err = stats.linregress(
        df_clean["rpm"], df_clean["vibration_rms_capped"]
    )

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "q1_vib": float(q1_vib),
        "q3_vib": float(q3_vib),
        "iqr_vib": float(iqr_vib),
        "tukey_inf": float(tukey_inf),
        "tukey_sup": float(tukey_sup),
        "n_nulos_vib": int(n_nulos_vib),
        "n_nulos_temp": int(n_nulos_temp),
        "mediana_vib": mediana_vib,
        "mediana_temp": mediana_temp,
        "cap_bajo": cap_bajo,
        "cap_alto": cap_alto,
        "cols_sensores": cols_sensores,
        "X_scaled_mean": X_scaled.mean(axis=0),
        "X_scaled_std": X_scaled.std(axis=0),
        "siluetas": siluetas,
        "media_temp_falla": float(temp_falla.mean()),
        "media_temp_normal": float(temp_normal.mean()),
        "t_stat": float(t_stat),
        "p_one": float(p_one),
        "slope": float(slope),
        "intercept": float(intercept),
        "r_val": float(r_val),
        "r2_val": float(r_val**2),
        "p_reg": float(p_reg),
        "acciones_riesgo": acciones_riesgo,
    }


info = construir_dataset_y_modelos()
df_raw = info["df_raw"]
df = info["df_clean"]


# ==============================================================================
# ESTRUCTURA PRINCIPAL CON BOTONES DE UNIDADES A LA DERECHA
# ==============================================================================
col_contenido, col_botones = st.columns([4.4, 1.2], gap="large")

with col_botones:
    st.markdown("### Unidades del Curso")
    st.caption("Elige una unidad para explorar su desarrollo en la planta.")

    if "unidad_actual" not in st.session_state:
        st.session_state.unidad_actual = "U1"

    botones_unidades = [
        ("U1", "Unidad 1: Fundamentos"),
        ("U2", "Unidad 2: Descriptiva"),
        ("U3", "Unidad 3: Limpieza"),
        ("U4", "Unidad 4: Inferencia"),
        ("U5", "Unidad 5: K-Means"),
        ("U6", "Unidad 6: Dashboard"),
    ]

    for clave, texto_boton in botones_unidades:
        activa = st.session_state.unidad_actual == clave
        if st.button(
            texto_boton,
            key=f"nav_{clave}",
            use_container_width=True,
            type="primary" if activa else "secondary",
        ):
            st.session_state.unidad_actual = clave
            st.rerun()


with col_contenido:
    st.title("Mantenimiento Predictivo en Planta con Múltiples Máquinas")
    st.markdown(
        "**Planteamiento del problema:** Una planta inteligente opera con **20 máquinas** repartidas en "
        "**CNC, Bomba, Compresor y Brazo Robótico**. Se registran variables de sensores como vibración (`vibration_rms`), "
        "temperatura del motor (`temperature_motor`), corriente (`current_amp`), presión (`pressure_bar`), revoluciones (`rpm`) "
        "y horas desde el último mantenimiento (`hours_since_maintenance`). El propósito es identificar qué combinación de "
        "variables anticipa una falla en las próximas 24 horas (`failure_within_24h`) y agrupar los equipos por nivel de "
        "riesgo para priorizar el mantenimiento."
    )

    unidad = st.session_state.unidad_actual

    # --------------------------------------------------------------------------
    # UNIDAD 1: FUNDAMENTOS DE ANÁLISIS DE DATOS
    # --------------------------------------------------------------------------
    if unidad == "U1":
        st.header("Unidad 1: Fundamentos de Análisis de Datos")
        st.write(
            "En esta unidad se define el contexto operativo, los tipos de datos de telemetría y la ausencia de "
            "datos personales sensibles. Al tratarse de lecturas de sensores industriales y estados operativos de "
            "equipos (no de información privada de personas), el análisis se centra en el comportamiento físico de las "
            "máquinas para tomar decisiones preventivas de mantenimiento."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total de Registros", f"{len(df):,}")
        m2.metric("Máquinas Monitoreadas", df["machine_id"].nunique())
        m3.metric("Tipos de Máquina", df["machine_type"].nunique())
        m4.metric("Tasa de Falla en 24h", f"{df['failure_within_24h'].mean() * 100:.2f}%")

        st.subheader("Muestra de Registros de Telemetría Industrial")
        st.write(
            "La siguiente tabla muestra las primeras filas del conjunto de datos con identificadores de equipo, "
            "tipo de máquina, indicador de falla próxima y variables de operación."
        )
        st.dataframe(df.head(10), use_container_width=True)

    # --------------------------------------------------------------------------
    # UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA
    # --------------------------------------------------------------------------
    elif unidad == "U2":
        st.header("Unidad 2: Estadística Descriptiva y Exploratoria")
        st.write(
            "Aquí se resumen las medidas de tendencia central para `vibration_rms` y `temperature_motor`, se observa "
            "la distribución de `hours_since_maintenance`, se compara la vibración entre equipos con y sin falla en 24h "
            "y se aplican los límites de Tukey (IQR) para detectar vibraciones extremas."
        )

        media_vib = df_raw["vibration_rms"].mean()
        mediana_vib = df_raw["vibration_rms"].median()
        media_temp = df_raw["temperature_motor"].mean()
        mediana_temp = df_raw["temperature_motor"].median()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Media vibration_rms", f"{media_vib:.3f}")
        c2.metric("Mediana vibration_rms", f"{mediana_vib:.3f}")
        c3.metric("Media temperature_motor", f"{media_temp:.2f} °C")
        c4.metric("Mediana temperature_motor", f"{mediana_temp:.2f} °C")

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            st.subheader("Histograma de hours_since_maintenance")
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.histplot(df["hours_since_maintenance"], bins=28, kde=True, color="#2b5c8f", ax=ax)
            ax.set_xlabel("Horas desde el último mantenimiento (hours_since_maintenance)")
            ax.set_ylabel("Cantidad de registros")
            ax.set_title("Distribución de horas transcurridas desde mantenimiento")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: muestra cómo se reparten las lecturas según las horas acumuladas "
                "desde el último mantenimiento; permite ver qué tan frecuente es operar equipos con muchos ciclos acumulados."
            )

        with col_g2:
            st.subheader("Boxplot de vibration_rms según falla en 24h")
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.boxplot(
                data=df,
                x="failure_within_24h",
                y="vibration_rms",
                palette=["#4c9a2a", "#d95f02"],
                ax=ax,
            )
            ax.set_xticklabels(["Sin falla en 24h (0)", "Falla en 24h (1)"])
            ax.set_xlabel("Estado de falla próxima")
            ax.set_ylabel("vibration_rms")
            ax.set_title("Comparación de vibración RMS entre equipos sin y con falla")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: compara la mediana, el rango intercuartílico y los valores atípicos de "
                "vibración entre lecturas normales (0) y lecturas previas a una falla en 24 horas (1)."
            )

        st.subheader("Detección de Vibraciones Extremas mediante Regla de Tukey (IQR)")
        st.write(
            f"Con Q1 = {info['q1_vib']:.3f}, Q3 = {info['q3_vib']:.3f} e IQR = {info['iqr_vib']:.3f}, "
            f"los límites de Tukey son [{info['tukey_inf']:.3f}, {info['tukey_sup']:.3f}]. "
            f"Se detectaron {int(df_raw['vibracion_extrema_tukey'].sum())} lecturas con vibración extrema."
        )
        st.dataframe(
            df_raw[df_raw["vibracion_extrema_tukey"]][
                ["registro_id", "machine_id", "machine_type", "vibration_rms", "temperature_motor", "failure_within_24h"]
            ].head(15),
            use_container_width=True,
        )

    # --------------------------------------------------------------------------
    # UNIDAD 3: PREPARACIÓN Y LIMPIEZA DE DATOS
    # --------------------------------------------------------------------------
    elif unidad == "U3":
        st.header("Unidad 3: Preparación y Limpieza de Datos")
        st.write(
            "Los sensores reales pueden sufrir interrupciones o picos puntuales. Aquí se imputan los valores nulos "
            "presentes en `vibration_rms` y `temperature_motor` usando la mediana, se aplica capping a los valores "
            "extremos de `vibration_rms` para limitar el efecto de picos severos y se estandarizan las variables de "
            "sensores (`StandardScaler`) para que todas aporten de forma equilibrada al agrupamiento K-Means."
        )

        p1, p2, p3 = st.columns(3)
        p1.metric("Nulos imputados en vibration_rms", f"{info['n_nulos_vib']} (mediana: {info['mediana_vib']:.3f})")
        p2.metric("Nulos imputados en temperature_motor", f"{info['n_nulos_temp']} (mediana: {info['mediana_temp']:.2f} °C)")
        p3.metric("Límites de capping en vibration_rms", f"[{info['cap_bajo']:.3f}, {info['cap_alto']:.3f}]")

        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        sns.kdeplot(df["vibration_rms"], label="Antes de capping (con extremos)", fill=True, ax=ax)
        sns.kdeplot(df["vibration_rms_capped"], label="Después de capping", fill=True, ax=ax)
        ax.set_title("Comparación de densidad de vibration_rms antes y después del capping")
        ax.set_xlabel("vibration_rms")
        ax.legend()
        st.pyplot(fig)
        st.caption(
            "Explicación de la gráfica: muestra cómo el capping recorta los valores por encima del límite superior "
            "de Tukey, evitando que picos extremos distorsionen los promedios y centroides del modelo."
        )

        st.subheader("Verificación de Estandarización de Variables de Sensores")
        df_norm = pd.DataFrame({
            "variable_sensor": info["cols_sensores"],
            "media_estandarizada": np.round(info["X_scaled_mean"], 4),
            "desviacion_estandarizada": np.round(info["X_scaled_std"], 4),
        })
        st.dataframe(df_norm, use_container_width=True)

    # --------------------------------------------------------------------------
    # UNIDAD 4: ANÁLISIS ESTADÍSTICO INFERENCIAL
    # --------------------------------------------------------------------------
    elif unidad == "U4":
        st.header("Unidad 4: Análisis Estadístico Inferencial")
        st.write(
            "Se evalúa estadísticamente si la temperatura del motor (`temperature_motor`) es mayor cuando ocurre "
            "una falla en las próximas 24 horas (`failure_within_24h = 1`) mediante una prueba t, y se analiza la "
            "relación lineal y correlación entre `rpm` y `vibration_rms`."
        )

        st.subheader("Prueba t: ¿Es temperature_motor mayor en máquinas con failure_within_24h = 1?")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Media con falla (1)", f"{info['media_temp_falla']:.2f} °C")
        t2.metric("Media sin falla (0)", f"{info['media_temp_normal']:.2f} °C")
        t3.metric("Estadístico t", f"{info['t_stat']:.4f}")
        t4.metric("Valor p (unilateral)", f"{info['p_one']:.6e}")

        st.write(
            "Interpretación de la prueba t: al comparar la temperatura promedio del motor entre los registros con "
            "falla próxima y los de operación normal, se observa si el incremento térmico está asociado de manera "
            "estadísticamente significativa con la condición de falla en 24 horas."
        )

        st.subheader("Regresión Lineal y Correlación entre rpm y vibration_rms")
        r1, r2, r3 = st.columns(3)
        r1.metric("Correlación de Pearson (r)", f"{info['r_val']:.4f}")
        r2.metric("Coeficiente R²", f"{info['r2_val']:.4f}")
        r3.metric("Pendiente de regresión", f"{info['slope']:.6f}")

        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        sns.regplot(
            data=df.sample(min(1200, len(df)), random_state=42),
            x="rpm",
            y="vibration_rms_capped",
            scatter_kws={"alpha": 0.35, "s": 25, "color": "#2b5c8f"},
            line_kws={"color": "crimson", "linewidth": 2},
            ax=ax,
        )
        ax.set_title("Regresión lineal entre RPM y vibración RMS")
        ax.set_xlabel("Revoluciones por minuto (rpm)")
        ax.set_ylabel("vibration_rms")
        st.pyplot(fig)
        st.caption(
            "Explicación de la gráfica: cada punto representa una lectura de operación y la línea roja muestra "
            "la tendencia lineal estimada entre las RPM y la vibración RMS."
        )

    # --------------------------------------------------------------------------
    # UNIDAD 5: TÉCNICAS DE EXPLORACIÓN / AGRUPAMIENTO K-MEANS
    # --------------------------------------------------------------------------
    elif unidad == "U5":
        st.header("Unidad 5: Agrupamiento K-Means por Perfil de Riesgo")
        st.write(
            "Utilizando las variables estandarizadas de sensores, se evalúa el coeficiente de silueta para distintos "
            "valores de k y se segmentan las lecturas en tres perfiles operativos: **Riesgo bajo (operación normal)**, "
            "**Riesgo medio (desgaste moderado)** y **Riesgo alto (falla inminente)**."
        )

        st.subheader("Coeficiente de Silueta por Número de Clústeres (k)")
        df_sil = pd.DataFrame(
            [{"k": k, "coeficiente_silueta": round(val, 4)} for k, val in info["siluetas"].items()]
        )
        st.dataframe(df_sil, use_container_width=True)

        st.subheader("Resumen por Perfil de Riesgo y Acciones de Mantenimiento")
        resumen_riesgo = (
            df.groupby("perfil_riesgo", as_index=False)
            .agg(
                registros=("registro_id", "count"),
                vibracion_rms_prom=("vibration_rms_capped", "mean"),
                temperatura_motor_prom=("temperature_motor", "mean"),
                horas_mant_prom=("hours_since_maintenance", "mean"),
                tasa_falla_24h=("failure_within_24h", "mean"),
            )
            .round(3)
        )
        resumen_riesgo["accion_recomendada"] = resumen_riesgo["perfil_riesgo"].map(info["acciones_riesgo"])
        st.dataframe(resumen_riesgo, use_container_width=True)

        for perfil, accion in info["acciones_riesgo"].items():
            st.write(f"- **{perfil}:** {accion}")

    # --------------------------------------------------------------------------
    # UNIDAD 6: DASHBOARD INTERACTIVO CON SLIDERS
    # --------------------------------------------------------------------------
    elif unidad == "U6":
        st.header("Unidad 6: Dashboard Interactivo de Monitoreo por Máquina")
        st.write(
            "Mueve los controles deslizantes para filtrar la máquina (`machine_id`) y el rango de lecturas del "
            "historial. Todos los indicadores, gráficas y registros cambian automáticamente según tu selección."
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            maquina_sel = st.slider(
                "Selecciona el ID de máquina (machine_id)",
                min_value=int(df["machine_id"].min()),
                max_value=int(df["machine_id"].max()),
                value=1,
                step=1,
            )
        with col_s2:
            max_lecturas = int(df[df["machine_id"] == maquina_sel]["lectura_idx"].max())
            ventana_sel = st.slider(
                "Cantidad de lecturas recientes a mostrar en el historial",
                min_value=20,
                max_value=max_lecturas,
                value=min(80, max_lecturas),
                step=10,
            )

        df_maq_full = df[df["machine_id"] == maquina_sel].sort_values("lectura_idx")
        df_maq = df_maq_full.tail(ventana_sel).copy()
        tipo_maq = df_maq["machine_type"].iloc[0]
        cluster_predominante = df_maq["perfil_riesgo"].mode().iloc[0]
        accion_actual = info["acciones_riesgo"][cluster_predominante]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Máquina y Tipo", f"#{maquina_sel} · {tipo_maq}")
        k2.metric("Clúster de Riesgo", cluster_predominante)
        k3.metric("Vibración RMS Promedio", f"{df_maq['vibration_rms_capped'].mean():.3f}")
        k4.metric("Temp. Motor Promedio", f"{df_maq['temperature_motor'].mean():.2f} °C")

        st.info(f"**Acción sugerida para el perfil detectado:** {accion_actual}")

        col_d1, col_d2 = st.columns(2)

        with col_d1:
            st.subheader("Historial de Vibración RMS y Temperatura del Motor")
            fig, ax1 = plt.subplots(figsize=(6.8, 4.2))
            sns.lineplot(
                data=df_maq,
                x="lectura_idx",
                y="vibration_rms_capped",
                color="#1f6feb",
                marker="o",
                markersize=4,
                label="vibration_rms",
                ax=ax1,
            )
            ax1.set_xlabel("Índice de lectura (lectura_idx)")
            ax1.set_ylabel("vibration_rms", color="#1f6feb")

            ax2 = ax1.twinx()
            sns.lineplot(
                data=df_maq,
                x="lectura_idx",
                y="temperature_motor",
                color="#d95f02",
                linestyle="--",
                label="temperature_motor (°C)",
                ax=ax2,
            )
            ax2.set_ylabel("temperature_motor (°C)", color="#d95f02")
            ax1.set_title(f"Historial de sensores — Máquina #{maquina_sel} ({tipo_maq})")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: muestra la evolución reciente de la vibración RMS y de la temperatura "
                "del motor para la máquina y ventana seleccionadas con los sliders."
            )

        with col_d2:
            st.subheader("Distribución de Lecturas por Clúster de Riesgo")
            conteo_c = df_maq["perfil_riesgo"].value_counts().reset_index()
            conteo_c.columns = ["perfil_riesgo", "lecturas"]
            fig, ax = plt.subplots(figsize=(6.8, 4.2))
            sns.barplot(data=conteo_c, y="perfil_riesgo", x="lecturas", palette="viridis", ax=ax)
            ax.set_xlabel("Cantidad de lecturas en el rango")
            ax.set_ylabel("")
            ax.set_title(f"Clústeres asignados — Máquina #{maquina_sel}")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: indica cuántas lecturas del rango seleccionado caen en cada nivel "
                "de riesgo asignado por el modelo K-Means."
            )

        st.subheader("Detalle de Lecturas Filtradas")
        st.dataframe(
            df_maq[[
                "lectura_idx",
                "machine_id",
                "machine_type",
                "rpm",
                "vibration_rms_capped",
                "temperature_motor",
                "current_amp",
                "pressure_bar",
                "hours_since_maintenance",
                "failure_within_24h",
                "perfil_riesgo",
            ]],
            use_container_width=True,
        )
