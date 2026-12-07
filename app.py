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
# CONFIGURACIÓN GENERAL DE LA APLICACIÓN
# ==============================================================================
st.set_page_config(
    page_title="🔌 Diagnóstico de Fallos en Circuitos Analógicos (ACFD)",
    page_icon="🔌",
    layout="wide",
)
sns.set_theme(style="whitegrid")


def enmascarar_sensible(valor: str, modo: str = "general") -> str:
    """Oculta datos sensibles con asteriscos (***) para proteger la privacidad."""
    if valor is None or pd.isna(valor):
        return "***"
    texto = str(valor).strip()
    if modo == "correo" and "@" in texto:
        usuario, dominio = texto.split("@", 1)
        prefijo = usuario[:2] if len(usuario) >= 2 else usuario[:1]
        return f"{prefijo}***@{dominio}"
    if modo == "clave":
        return "*" * max(6, len(texto))
    if len(texto) <= 2:
        return "*" * len(texto)
    return f"{texto[:2]}{'*' * (len(texto) - 2)}"


@st.cache_data
def simular_y_analizar_acfd(n_simulaciones: int = 3000) -> dict:
    """
    Genera 3,000 simulaciones de un filtro activo analógico con 51 puntos de frecuencia
    en DuckDB (semilla 0.42), con tres estados:
      0 -> Sano
      1 -> Fallo resistencia (resistencia degradada)
      2 -> Fallo condensador (condensador degradado)
    Calcula métricas descriptivas (Tukey), limpieza (5% nulos + mediana + capping +
    StandardScaler en 51 frecuencias), pruebas inferenciales (T-test y regresión)
    y agrupamiento K-Means en 3 niveles de degradación/riesgo.
    """
    con = duckdb.connect(database=":memory:")
    con.execute("SELECT setseed(0.42);")

    freqs_hz = np.geomspace(100.0, 100000.0, 51)
    idx_1khz = int(np.argmin(np.abs(freqs_hz - 1000.0)))
    col_1khz = f"gain_db_f{idx_1khz + 1:02d}"
    col_corte_sim = "gain_db_f26"

    con.execute(f"""
    CREATE TABLE simulaciones_acfd AS
    SELECT
        sim_id,
        CASE
            WHEN sim_id <= {int(n_simulaciones * 0.45)} THEN 0
            WHEN sim_id <= {int(n_simulaciones * 0.75)} THEN 1
            ELSE 2
        END AS fault_code,
        'ING-' || LPAD(CAST(100 + (sim_id % 35) AS VARCHAR), 3, '0') AS responsable_id,
        'lab' || CAST(1 + (sim_id % 20) AS VARCHAR) || '@ic-analog.org' AS correo_contacto,
        'CAL-' || LPAD(CAST(5000 + (sim_id * 17) % 4999 AS VARCHAR), 4, '0') AS token_acceso,
        ROUND(
            CASE
                WHEN sim_id <= {int(n_simulaciones * 0.45)} THEN 3162.0 + (random() - 0.5) * 320.0
                WHEN sim_id <= {int(n_simulaciones * 0.75)} THEN 4450.0 + (random() - 0.5) * 650.0
                ELSE 2180.0 + (random() - 0.5) * 580.0
            END,
            2
        ) AS cutoff_freq_hz,
        ROUND(
            CASE
                WHEN sim_id <= {int(n_simulaciones * 0.45)} THEN 12.0 + (random() - 0.5) * 0.8
                WHEN sim_id <= {int(n_simulaciones * 0.75)} THEN 9.6 + (random() - 0.5) * 1.4
                ELSE 10.8 + (random() - 0.5) * 1.3
            END,
            2
        ) AS passband_gain_db,
        random() AS ruido_1,
        random() AS ruido_2,
        random() AS ruido_3
    FROM generate_series(1, {n_simulaciones}) AS t(sim_id);
    """)

    df_meta = con.execute("SELECT * FROM simulaciones_acfd").df()

    curvas_db = np.zeros((len(df_meta), 51), dtype=float)
    for i in range(len(df_meta)):
        f_code = int(df_meta.loc[i, "fault_code"])
        fc = float(df_meta.loc[i, "cutoff_freq_hz"])
        g_pass = float(df_meta.loc[i, "passband_gain_db"])
        r1 = float(df_meta.loc[i, "ruido_1"])
        r2 = float(df_meta.loc[i, "ruido_2"])
        r3 = float(df_meta.loc[i, "ruido_3"])

        magnitud = g_pass / np.sqrt(1.0 + (freqs_hz / fc) ** 4)

        if f_code == 1:
            pico_resistencia = 2.8 * np.exp(-0.5 * ((np.log10(freqs_hz) - np.log10(fc * 1.15)) / 0.22) ** 2)
            magnitud = magnitud + pico_resistencia * (0.6 + 0.8 * r1) - 1.2 * r2
        elif f_code == 2:
            pico_condensador = 4.6 * np.exp(-0.5 * ((np.log10(freqs_hz) - np.log10(fc * 0.85)) / 0.18) ** 2)
            magnitud = magnitud + pico_condensador * (0.7 + 0.7 * r2) - 0.8 * r3
        else:
            pico_sano = 0.4 * np.exp(-0.5 * ((np.log10(freqs_hz) - np.log10(fc)) / 0.25) ** 2)
            magnitud = magnitud + pico_sano * r1

        # Picos de resonancia anómalos en frecuencias fuera de la referencia de corte (índice 25)
        if i % 83 == 0:
            magnitud[21] += 12.5
        if i % 137 == 0:
            magnitud[29] += 14.0

        ruido_curva = np.random.default_rng(1000 + i).normal(0.0, 0.25, size=51)
        curvas_db[i] = np.round(magnitud + ruido_curva, 3)

    freq_cols = [f"freq_{k + 1:02d}" for k in range(51)]
    gain_cols = [f"gain_db_f{k + 1:02d}" for k in range(51)]

    df_gains = pd.DataFrame(curvas_db, columns=gain_cols)
    df_raw = pd.concat(
        [
            df_meta[[
                "sim_id",
                "fault_code",
                "responsable_id",
                "correo_contacto",
                "token_acceso",
                "cutoff_freq_hz",
                "passband_gain_db",
            ]],
            df_gains,
        ],
        axis=1,
    )

    etiqueta_fallo = {
        0: "Sano",
        1: "Fallo resistencia",
        2: "Fallo condensador",
    }
    df_raw["tipo_fallo"] = df_raw["fault_code"].map(etiqueta_fallo)
    df_raw["max_gain_db"] = df_raw[gain_cols].max(axis=1)
    df_raw["peak_resonance_db"] = df_raw[gain_cols].max(axis=1) - df_raw[col_corte_sim]

    q1_res = float(df_raw["peak_resonance_db"].quantile(0.25))
    q3_res = float(df_raw["peak_resonance_db"].quantile(0.75))
    iqr_res = q3_res - q1_res
    tukey_inf = q1_res - 1.5 * iqr_res
    tukey_sup = q3_res + 1.5 * iqr_res
    df_raw["resonancia_anomala_tukey"] = (
        (df_raw["peak_resonance_db"] < tukey_inf) | (df_raw["peak_resonance_db"] > tukey_sup)
    )

    rng = np.random.default_rng(42)
    df_clean = df_raw.copy()
    n_nulos = int(round(len(df_clean) * 0.05))
    idx_nulos = rng.choice(df_clean.index, size=n_nulos, replace=False)
    df_clean.loc[idx_nulos, col_corte_sim] = np.nan

    mediana_corte = float(df_clean[col_corte_sim].median())
    df_clean[col_corte_sim] = df_clean[col_corte_sim].fillna(mediana_corte)

    vals_all = df_clean[gain_cols].values
    q1_g = float(np.percentile(vals_all, 25))
    q3_g = float(np.percentile(vals_all, 75))
    iqr_g = q3_g - q1_g
    cap_g_inf = q1_g - 1.5 * iqr_g
    cap_g_sup = q3_g + 1.5 * iqr_g
    df_clean[gain_cols] = df_clean[gain_cols].clip(lower=cap_g_inf, upper=cap_g_sup)

    df_clean["max_gain_db"] = df_clean[gain_cols].max(axis=1)
    df_clean["peak_resonance_db"] = df_clean[gain_cols].max(axis=1) - df_clean[col_corte_sim]

    scaler = StandardScaler()
    X_51_scaled = scaler.fit_transform(df_clean[gain_cols])

    siluetas = {}
    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl_tmp = km_tmp.fit_predict(X_51_scaled)
        siluetas[k] = float(silhouette_score(X_51_scaled, lbl_tmp))

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clean["cluster_raw"] = kmeans.fit_predict(X_51_scaled)

    orden_clusters = (
        df_clean.groupby("cluster_raw")["peak_resonance_db"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    nombres_r5 = {
        orden_clusters[0]: "Circuito sano",
        orden_clusters[1]: "Degradación temprana",
        orden_clusters[2]: "Degradación crítica",
    }
    acciones_r5 = {
        "Circuito sano": (
            "Operación dentro de especificación: mantener diseño nominal y registro de control de calidad."
        ),
        "Degradación temprana": (
            "Monitoreo preventivo: programar inspección de tolerancias en Fallo resistencia y Fallo condensador "
            "y verificar deriva térmica."
        ),
        "Degradación crítica": (
            "Priorizar sustitución del componente degradado (Fallo resistencia o Fallo condensador) y ajustar "
            "parámetros del filtro antes de que el circuito falle por completo."
        ),
    }

    df_clean["estado_cluster"] = df_clean["cluster_raw"].map(nombres_r5)
    df_clean["accion_circuito"] = df_clean["estado_cluster"].map(acciones_r5)

    gmax_sano = df_clean.loc[df_clean["fault_code"] == 0, "max_gain_db"]
    gmax_resistencia = df_clean.loc[df_clean["fault_code"] == 1, "max_gain_db"]
    t_stat, p_val_ttest = stats.ttest_ind(gmax_resistencia, gmax_sano, equal_var=False)

    slope, intercept, r_val, p_val_reg, std_err = stats.linregress(
        df_clean["cutoff_freq_hz"], df_clean["passband_gain_db"]
    )

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "freqs_hz": freqs_hz,
        "freq_cols": freq_cols,
        "gain_cols": gain_cols,
        "col_1khz": col_1khz,
        "col_corte_sim": col_corte_sim,
        "media_ganancia_corte": float(df_raw[col_corte_sim].mean()),
        "q1_res": q1_res,
        "q3_res": q3_res,
        "iqr_res": iqr_res,
        "tukey_inf": tukey_inf,
        "tukey_sup": tukey_sup,
        "n_nulos": n_nulos,
        "mediana_corte": mediana_corte,
        "cap_g_inf": cap_g_inf,
        "cap_g_sup": cap_g_sup,
        "X_51_mean": X_51_scaled.mean(axis=0),
        "X_51_std": X_51_scaled.std(axis=0),
        "siluetas": siluetas,
        "media_gmax_sano": float(gmax_sano.mean()),
        "media_gmax_resistencia": float(gmax_resistencia.mean()),
        "t_stat": float(t_stat),
        "p_val_ttest": float(p_val_ttest),
        "slope": float(slope),
        "intercept": float(intercept),
        "r_val": float(r_val),
        "r2_val": float(r_val**2),
        "p_val_reg": float(p_val_reg),
        "acciones_r5": acciones_r5,
    }


res = simular_y_analizar_acfd()
df_raw = res["df_raw"]
df = res["df_clean"]


# ==============================================================================
# NAVEGACIÓN LATERAL DERECHA (SOLO U1..U6 CON EMOJI ALUSIVO AL TEMA)
# ==============================================================================
col_main, col_nav = st.columns([4.7, 1.0], gap="large")

with col_nav:
    st.markdown("### Unidades")
    if "unidad_sel" not in st.session_state:
        st.session_state.unidad_sel = "U1"

    menu_unidades = [
        ("U1", "🔌 U1"),
        ("U2", "📉 U2"),
        ("U3", "🧼 U3"),
        ("U4", "📐 U4"),
        ("U5", "🎛️ U5"),
        ("U6", "📡 U6"),
    ]

    for codigo, etiqueta in menu_unidades:
        activa = st.session_state.unidad_sel == codigo
        if st.button(
            etiqueta,
            key=f"btn_u_{codigo}",
            use_container_width=True,
            type="primary" if activa else "secondary",
        ):
            st.session_state.unidad_sel = codigo
            st.rerun()


with col_main:
    st.title("🔌 Diagnóstico de Fallos en Circuitos Analógicos (ACFD)")
    st.markdown(
        "**Situación del problema:** En el diseño de circuitos integrados, un componente de un filtro activo "
        "puede degradarse progresivamente antes de fallar por completo. A partir de **3,000 simulaciones** con "
        "**51 puntos de frecuencia** cada una, se busca identificar si el circuito está **Sano (0)**, presenta "
        "**Fallo resistencia (1)** o **Fallo condensador (2)**, anticipar fallos antes de la pérdida total de función y "
        "agrupar los circuitos según su nivel de degradación."
    )

    unidad = st.session_state.unidad_sel

    # --------------------------------------------------------------------------
    # UNIDAD 1: FUNDAMENTOS DE ANÁLISIS DE DATOS (1.1, 1.2, 1.3)
    # --------------------------------------------------------------------------
    if unidad == "U1":
        st.header("🔌 Unidad 1: Fundamentos de Análisis de Datos")

        st.subheader("1.1. Introducción al análisis de datos y su importancia en la toma de decisiones")
        st.write(
            "Transformar las curvas de respuesta en frecuencia en indicadores claros permite decidir a tiempo "
            "qué filtros requieren revisión o sustitución de componentes antes de que fallen en operación."
        )

        st.subheader("1.2. Tipos de datos y fuentes de datos")
        st.write(
            "El conjunto corresponde a simulaciones eléctricas de un filtro activo (datos numéricos continuos en "
            "frecuencia y ganancia en dB, junto con etiquetas de estado: Sano, Fallo resistencia y Fallo condensador)."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulaciones ACFD", f"{len(df):,}")
        m2.metric("Puntos de Frecuencia", len(res["freqs_hz"]))
        m3.metric("Rango de Frecuencia", "100 Hz – 100 kHz")
        m4.metric("Estados de Circuito", "3 (Sano, Fallo resistencia, Fallo condensador)")

        st.subheader("1.3. Ética y privacidad en el manejo de datos")
        st.write(
            "Aunque las curvas de Bode provienen de simulaciones de circuitos y no contienen datos personales "
            "de usuarios finales, cualquier metadato de laboratorio o acceso asociado a las corridas debe "
            "protegerse mediante enmascaramiento con asteriscos (***) para evitar exposiciones indebidas."
        )
        df_etica = pd.DataFrame({
            "sim_id": df_raw["sim_id"].head(8),
            "tipo_fallo": df_raw["tipo_fallo"].head(8),
            "responsable_protegido": df_raw["responsable_id"].head(8).apply(lambda v: enmascarar_sensible(v, "general")),
            "correo_protegido": df_raw["correo_contacto"].head(8).apply(lambda v: enmascarar_sensible(v, "correo")),
            "token_protegido": df_raw["token_acceso"].head(8).apply(lambda v: enmascarar_sensible(v, "clave")),
            "passband_gain_db": df_raw["passband_gain_db"].head(8),
        })
        st.dataframe(df_etica, use_container_width=True)
        st.caption(
            "Explicación de la tabla: los campos de identificación, correo y token aparecen ocultos con asteriscos (***) "
            "mientras se conservan las variables técnicas de la simulación."
        )

    # --------------------------------------------------------------------------
    # UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA (2.1, 2.2, 2.3)
    # --------------------------------------------------------------------------
    elif unidad == "U2":
        st.header("📉 Unidad 2: Estadística Descriptiva y Exploratoria")

        st.subheader("2.1. Medidas de tendencia central y dispersión")
        st.write(
            "Se calcula la ganancia promedio en la frecuencia clave de corte de referencia y se resumen "
            "las métricas de dispersión y resonancia."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Media ganancia en corte", f"{res['media_ganancia_corte']:.2f} dB")
        c2.metric("Ganancia media a ~1 kHz", f"{df_raw[res['col_1khz']].mean():.2f} dB")
        c3.metric("Mediana ganancia a ~1 kHz", f"{df_raw[res['col_1khz']].median():.2f} dB")
        c4.metric("Picos anómalos (Tukey)", f"{int(df_raw['resonancia_anomala_tukey'].sum())}")

        st.subheader("2.2. Visualización de datos para análisis exploratorio")
        col_v1, col_v2 = st.columns(2)

        with col_v1:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.histplot(data=df_raw, x=res["col_1khz"], hue="tipo_fallo", kde=True, palette="Set2", ax=ax)
            ax.set_title("Distribución de ganancia a ~1 kHz por estado")
            ax.set_xlabel("Ganancia a ~1 kHz (dB)")
            ax.set_ylabel("Cantidad de simulaciones")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: compara cómo se distribuye la ganancia cerca de 1 kHz entre circuitos "
                "sanos, con Fallo resistencia y con Fallo condensador."
            )

        with col_v2:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.boxplot(data=df_raw, x="tipo_fallo", y="peak_resonance_db", palette="Set2", ax=ax)
            ax.set_title("Pico de resonancia respecto a frecuencia de corte")
            ax.set_xlabel("Estado del circuito")
            ax.set_ylabel("Diferencia de ganancia (dB)")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: muestra la mediana y dispersión del pico de resonancia en cada tipo "
                "de circuito, destacando los picos elevados asociados a degradación."
            )

        st.subheader("2.3. Identificación de patrones y anomalías en los datos")
        st.write(
            f"Con la regla de Tukey (Q1 = {res['q1_res']:.2f} dB, Q3 = {res['q3_res']:.2f} dB, "
            f"IQR = {res['iqr_res']:.2f} dB), el límite superior es {res['tukey_sup']:.2f} dB. "
            "Los valores por encima de ese umbral señalan picos de resonancia anómalos."
        )
        st.dataframe(
            df_raw[df_raw["resonancia_anomala_tukey"]][
                ["sim_id", "tipo_fallo", "cutoff_freq_hz", "peak_resonance_db", res["col_1khz"]]
            ].head(15),
            use_container_width=True,
        )

    # --------------------------------------------------------------------------
    # UNIDAD 3: PREPARACIÓN Y LIMPIEZA DE DATOS (3.1, 3.2, 3.3)
    # --------------------------------------------------------------------------
    elif unidad == "U3":
        st.header("🧼 Unidad 3: Preparación y Limpieza de Datos")

        st.subheader("3.1. Técnicas de limpieza y preprocesamiento de datos")
        st.write(
            "Se organiza el flujo de preparación sobre las 3,000 simulaciones y sus 51 puntos de frecuencia "
            "para dejar el conjunto listo para inferencia y segmentación."
        )

        st.subheader("3.2. Manejo de datos faltantes y outliers")
        st.write(
            f"Se simuló un 5% de valores faltantes ({res['n_nulos']} registros) en la ganancia de frecuencia "
            f"de corte y se imputaron con la mediana ({res['mediana_corte']:.2f} dB). Además, se aplicó capping "
            f"a las ganancias extremas en el rango [{res['cap_g_inf']:.2f}, {res['cap_g_sup']:.2f}] dB."
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Nulos simulados (5%)", f"{res['n_nulos']}")
        p2.metric("Mediana imputada", f"{res['mediana_corte']:.2f} dB")
        p3.metric("Límite superior capping", f"{res['cap_g_sup']:.2f} dB")

        st.subheader("3.3. Transformación y normalización de datos")
        st.write(
            "Se estandarizaron los 51 puntos de frecuencia mediante Z-score (StandardScaler) para que todas "
            "las frecuencias aporten de manera equilibrada al cálculo de distancias en K-Means."
        )
        df_norm_resumen = pd.DataFrame({
            "punto_frecuencia": [res["freq_cols"][0], res["freq_cols"][25], res["freq_cols"][-1]],
            "media_estandarizada": [
                round(float(res["X_51_mean"][0]), 4),
                round(float(res["X_51_mean"][25]), 4),
                round(float(res["X_51_mean"][-1]), 4),
            ],
            "desv_estandarizada": [
                round(float(res["X_51_std"][0]), 4),
                round(float(res["X_51_std"][25]), 4),
                round(float(res["X_51_std"][-1]), 4),
            ],
        })
        st.dataframe(df_norm_resumen, use_container_width=True)

    # --------------------------------------------------------------------------
    # UNIDAD 4: ANÁLISIS ESTADÍSTICO INFERENCIAL (4.1, 4.2, 4.3)
    # --------------------------------------------------------------------------
    elif unidad == "U4":
        st.header("📐 Unidad 4: Análisis Estadístico Inferencial")

        st.subheader("4.1. Pruebas de hipótesis e intervalos de confianza")
        st.write(
            "Prueba t entre circuitos sanos y circuitos con Fallo resistencia sobre la ganancia máxima (dB):"
        )
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Ganancia máx. Sano", f"{res['media_gmax_sano']:.2f} dB")
        t2.metric("Ganancia máx. Fallo resistencia", f"{res['media_gmax_resistencia']:.2f} dB")
        t3.metric("Estadístico t", f"{res['t_stat']:.4f}")
        t4.metric("Valor p", f"{res['p_val_ttest']:.4e}")

        st.subheader("4.2. Regresión lineal y correlación")
        st.write(
            "Relación lineal entre la frecuencia de corte (cutoff_freq_hz) y la ganancia en la banda de paso "
            "(passband_gain_db):"
        )
        r1, r2, r3 = st.columns(3)
        r1.metric("Correlación de Pearson (r)", f"{res['r_val']:.4f}")
        r2.metric("Coeficiente R²", f"{res['r2_val']:.4f}")
        r3.metric("Pendiente", f"{res['slope']:.6f}")

        st.subheader("4.3. Aplicación de técnicas inferenciales en proyectos reales")
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        muestra = df.sample(min(1000, len(df)), random_state=42)
        sns.regplot(
            data=muestra,
            x="cutoff_freq_hz",
            y="passband_gain_db",
            scatter_kws={"alpha": 0.35, "s": 25, "color": "#2b5c8f"},
            line_kws={"color": "crimson", "linewidth": 2},
            ax=ax,
        )
        ax.set_title("Regresión: frecuencia de corte vs. ganancia en banda de paso")
        ax.set_xlabel("Frecuencia de corte (Hz)")
        ax.set_ylabel("Ganancia en banda de paso (dB)")
        st.pyplot(fig)
        st.caption(
            "Explicación de la gráfica: muestra la dispersión entre la frecuencia de corte y la ganancia en banda "
            "de paso junto con la recta de ajuste lineal."
        )

    # --------------------------------------------------------------------------
    # UNIDAD 5: TÉCNICAS DE EXPLORACIÓN / K-MEANS (5.1, 5.2, 5.3)
    # --------------------------------------------------------------------------
    elif unidad == "U5":
        st.header("🎛️ Unidad 5: Técnicas de Exploración y Agrupamiento")

        st.subheader("5.1. Análisis de agrupamiento y segmentación")
        st.write(
            "Con las 51 frecuencias estandarizadas se agrupa el conjunto en tres estados operativos: "
            "**Circuito sano**, **Degradación temprana** y **Degradación crítica**."
        )

        st.subheader("5.2. Reducción de dimensionalidad / Coeficiente de Silueta")
        df_sil = pd.DataFrame(
            [{"k": k, "coeficiente_silueta": round(v, 4)} for k, v in res["siluetas"].items()]
        )
        st.dataframe(df_sil, use_container_width=True)

        st.subheader("5.3. Uso de herramientas de software para la exploración de datos")
        tabla_k = (
            df.groupby("estado_cluster", as_index=False)
            .agg(
                simulaciones=("sim_id", "count"),
                resonancia_prom_db=("peak_resonance_db", "mean"),
                ganancia_max_prom_db=("max_gain_db", "mean"),
            )
            .round(3)
        )
        tabla_k["accion_sugerida"] = tabla_k["estado_cluster"].map(res["acciones_r5"])
        st.dataframe(tabla_k, use_container_width=True)

    # --------------------------------------------------------------------------
    # UNIDAD 6: COMUNICACIÓN DE RESULTADOS / DASHBOARD (6.1, 6.2, 6.3, 6.4)
    # --------------------------------------------------------------------------
    elif unidad == "U6":
        st.header("📡 Unidad 6: Comunicación de Resultados y Dashboard")
        st.write(
            "Subtemas 6.1 a 6.4: elige el tipo de fallo con el selectbox y mueve las barras deslizantes "
            "(frecuencia de corte mínima y cantidad de curvas superpuestas) para actualizar las curvas de "
            "Bode, los clústeres de riesgo y los datos mostrados."
        )

        col_f1, col_f2, col_f3 = st.columns([1.4, 1.3, 1.3])
        with col_f1:
            fallo_elegido = st.selectbox(
                "Tipo de fallo del circuito:",
                ["Sano", "Fallo resistencia", "Fallo condensador"],
            )
        with col_f2:
            fc_min_sel = st.slider(
                "Frecuencia de corte mínima (Hz)",
                min_value=1500,
                max_value=5000,
                value=1800,
                step=100,
            )
        with col_f3:
            n_curvas_sel = st.slider(
                "Curvas de Bode superpuestas",
                min_value=10,
                max_value=80,
                value=35,
                step=5,
            )

        df_sel = df[
            (df["tipo_fallo"] == fallo_elegido) & (df["cutoff_freq_hz"] >= fc_min_sel)
        ].copy()

        if df_sel.empty:
            st.warning(
                f"No hay simulaciones para '{fallo_elegido}' con frecuencia de corte >= {fc_min_sel} Hz. "
                "Reduce el slider de frecuencia de corte mínima."
            )
        else:
            cluster_dom = df_sel["estado_cluster"].mode().iloc[0]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Simulaciones filtradas", f"{len(df_sel):,}")
            k2.metric("Clúster predominante", cluster_dom)
            k3.metric("Resonancia promedio", f"{df_sel['peak_resonance_db'].mean():.2f} dB")
            k4.metric("Frec. corte media", f"{df_sel['cutoff_freq_hz'].mean():.0f} Hz")

            st.info(f"**Acción técnica:** {res['acciones_r5'][cluster_dom]}")

            col_d1, col_d2 = st.columns(2)

            with col_d1:
                st.subheader(f"Curvas de Bode superpuestas — {fallo_elegido}")
                fig, ax = plt.subplots(figsize=(6.8, 4.3))
                muestra_curvas = df_sel.head(n_curvas_sel)
                for _, fila in muestra_curvas.iterrows():
                    ax.plot(
                        res["freqs_hz"],
                        fila[res["gain_cols"]].values.astype(float),
                        alpha=0.35,
                        linewidth=1.1,
                    )
                curva_media = df_sel[res["gain_cols"]].mean().values.astype(float)
                ax.plot(
                    res["freqs_hz"],
                    curva_media,
                    color="black",
                    linewidth=2.5,
                    label=f"Promedio ({len(df_sel)} sims)",
                )
                ax.set_xscale("log")
                ax.set_xlabel("Frecuencia (Hz, escala log)")
                ax.set_ylabel("Ganancia (dB)")
                ax.set_title(f"Respuesta en frecuencia (fc >= {fc_min_sel} Hz)")
                ax.legend()
                st.pyplot(fig)
                st.caption(
                    "Explicación de la gráfica: superpone curvas de respuesta en frecuencia filtradas por "
                    "estado y frecuencia de corte mínima, destacando en negro la curva promedio."
                )

            with col_d2:
                st.subheader(f"Clústeres de riesgo — {fallo_elegido}")
                conteo_cl = df_sel["estado_cluster"].value_counts().reset_index()
                conteo_cl.columns = ["estado_cluster", "simulaciones"]
                fig, ax = plt.subplots(figsize=(6.8, 4.3))
                sns.barplot(data=conteo_cl, y="estado_cluster", x="simulaciones", palette="Set1", ax=ax)
                ax.set_xlabel("Cantidad de simulaciones")
                ax.set_ylabel("")
                ax.set_title(f"Distribución por clúster (fc >= {fc_min_sel} Hz)")
                st.pyplot(fig)
                st.caption(
                    "Explicación de la gráfica: muestra cómo se reparten las simulaciones filtradas entre "
                    "Circuito sano, Degradación temprana y Degradación crítica."
                )

            st.subheader("Simulaciones filtradas")
            st.dataframe(
                df_sel[[
                    "sim_id",
                    "tipo_fallo",
                    "cutoff_freq_hz",
                    "passband_gain_db",
                    "max_gain_db",
                    "peak_resonance_db",
                    "estado_cluster",
                ]].head(20),
                use_container_width=True,
            )
