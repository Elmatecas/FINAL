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
    page_title="🔌 Diagnóstico de Fallos en Circuitos Analógicos (ACFD)",
    page_icon="🔌",
    layout="wide",
)
sns.set_theme(style="whitegrid")


def enmascarar_sensible(valor: str, modo: str = "general") -> str:
    """Enmascara metadatos sensibles con asteriscos (***) como protocolo de privacidad."""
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
    Genera 3,000 simulaciones reproducibles en DuckDB (semilla 0.42) de un filtro activo
    con 51 frecuencias entre 100 Hz y 100 kHz:
      0 -> Sano
      1 -> Fallo resistencia
      2 -> Fallo condensador
    Ejecuta estadística descriptiva (Tukey), limpieza (5% nulos -> mediana, capping IQR,
    estandarización Z-score), inferencia (t de Student con IC 95% y regresión/Pearson)
    y agrupamiento K-Means evaluado con coeficiente de silueta.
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

        # Picos de resonancia anómalos en frecuencias adyacentes para detección con regla de Tukey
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

    # Estadística descriptiva y Regla de Tukey (IQR)
    q1_res = float(df_raw["peak_resonance_db"].quantile(0.25))
    q3_res = float(df_raw["peak_resonance_db"].quantile(0.75))
    iqr_res = q3_res - q1_res
    tukey_inf = q1_res - 1.5 * iqr_res
    tukey_sup = q3_res + 1.5 * iqr_res
    df_raw["resonancia_anomala_tukey"] = (
        (df_raw["peak_resonance_db"] < tukey_inf) | (df_raw["peak_resonance_db"] > tukey_sup)
    )

    # Preparación y limpieza: 5% nulos -> mediana, capping IQR y estandarización Z-score
    rng = np.random.default_rng(42)
    df_clean = df_raw.copy()
    n_nulos = int(round(len(df_clean) * 0.05))
    idx_nulos = rng.choice(df_clean.index, size=n_nulos, replace=False)
    df_clean.loc[idx_nulos, col_corte_sim] = np.nan

    # Estadísticos antes de limpieza (con nulos y extremos)
    stats_antes = {
        "nulos_corte": int(df_clean[col_corte_sim].isna().sum()),
        "media_corte": float(df_clean[col_corte_sim].mean()),
        "std_corte": float(df_clean[col_corte_sim].std()),
        "max_global_db": float(df_clean[gain_cols].max().max()),
        "min_global_db": float(df_clean[gain_cols].min().min()),
    }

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

    stats_despues = {
        "nulos_corte": int(df_clean[col_corte_sim].isna().sum()),
        "media_corte": float(df_clean[col_corte_sim].mean()),
        "std_corte": float(df_clean[col_corte_sim].std()),
        "max_global_db": float(df_clean[gain_cols].max().max()),
        "min_global_db": float(df_clean[gain_cols].min().min()),
    }

    scaler = StandardScaler()
    X_51_scaled = scaler.fit_transform(df_clean[gain_cols])

    # Selección de k con Coeficiente de Silueta (k = 2..6)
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
    nombres_segmentos = {
        orden_clusters[0]: "Circuito sano",
        orden_clusters[1]: "Degradación temprana",
        orden_clusters[2]: "Degradación crítica",
    }
    acciones_segmentos = {
        "Circuito sano": (
            "Mantener operación nominal: el filtro conserva su respuesta en frecuencia esperada sin "
            "deriva relevante en resistencia o condensador; continuar monitoreo rutinario."
        ),
        "Degradación temprana": (
            "Inspección preventiva y recalibración: verificar tolerancias de Fallo resistencia y "
            "Fallo condensador ante deriva térmica o envejecimiento moderado antes de que aparezca resonancia severa."
        ),
        "Degradación crítica": (
            "Acción prioritaria — sustitución inmediata del componente degradado: reemplazar la resistencia o el "
            "condensador afectado y revalidar la curva de Bode antes de liberar el circuito integrado."
        ),
    }

    df_clean["estado_cluster"] = df_clean["cluster_raw"].map(nombres_segmentos)
    df_clean["accion_circuito"] = df_clean["estado_cluster"].map(acciones_segmentos)

    # Inferencia: Prueba t de Student con Intervalo de Confianza al 95%
    gmax_sano = df_clean.loc[df_clean["fault_code"] == 0, "max_gain_db"]
    gmax_resistencia = df_clean.loc[df_clean["fault_code"] == 1, "max_gain_db"]
    t_res = stats.ttest_ind(gmax_resistencia, gmax_sano, equal_var=False)
    ci_95 = t_res.confidence_interval(confidence_level=0.95)
    diff_medias = float(gmax_resistencia.mean() - gmax_sano.mean())

    # Regresión lineal simple y correlación de Pearson
    reg_res = stats.linregress(df_clean["cutoff_freq_hz"], df_clean["passband_gain_db"])

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "freqs_hz": freqs_hz,
        "freq_cols": freq_cols,
        "gain_cols": gain_cols,
        "col_1khz": col_1khz,
        "col_corte_sim": col_corte_sim,
        "q1_res": q1_res,
        "q3_res": q3_res,
        "iqr_res": iqr_res,
        "tukey_inf": tukey_inf,
        "tukey_sup": tukey_sup,
        "n_nulos": n_nulos,
        "mediana_corte": mediana_corte,
        "cap_g_inf": cap_g_inf,
        "cap_g_sup": cap_g_sup,
        "stats_antes": stats_antes,
        "stats_despues": stats_despues,
        "X_51_mean": X_51_scaled.mean(axis=0),
        "X_51_std": X_51_scaled.std(axis=0),
        "siluetas": siluetas,
        "media_gmax_sano": float(gmax_sano.mean()),
        "media_gmax_resistencia": float(gmax_resistencia.mean()),
        "diff_medias": diff_medias,
        "t_stat": float(t_res.statistic),
        "p_val_ttest": float(t_res.pvalue),
        "ci_low": float(ci_95.low),
        "ci_high": float(ci_95.high),
        "slope": float(reg_res.slope),
        "intercept": float(reg_res.intercept),
        "r_val": float(reg_res.rvalue),
        "r2_val": float(reg_res.rvalue**2),
        "p_val_reg": float(reg_res.pvalue),
        "acciones_segmentos": acciones_segmentos,
    }


res = simular_y_analizar_acfd()
df_raw = res["df_raw"]
df = res["df_clean"]


# ==============================================================================
# NAVEGACIÓN LATERAL DERECHA POR UNIDAD (U1 A U6 CON EMOJIS)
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
        "**Situación y pregunta de decisión:** En el diseño y verificación de circuitos integrados analógicos, "
        "un componente pasivo dentro de un filtro activo puede degradarse gradualmente antes de causar una falla total. "
        "**¿Cómo podemos identificar si un circuito está Sano o si presenta Fallo resistencia o Fallo condensador "
        "a partir de su respuesta en frecuencia (curvas de Bode), y cómo segmentar los circuitos para priorizar su "
        "reemplazo antes de que dejen de funcionar?**"
    )

    unidad = st.session_state.unidad_sel

    # ==========================================================================
    # UNIDAD 1: SITUACIÓN, DATOS Y PROTOCOLO ÉTICO
    # ==========================================================================
    if unidad == "U1":
        st.header("🔌 Unidad 1: Situación, Descripción de Datos y Protocolo Ético")
        st.write(
            "El estudio analiza **3,000 simulaciones** de un filtro activo analógico (inspirado en el conjunto "
            "*Analog Circuit Fault Diagnosis — ACFD*), donde cada simulación registra **51 puntos de frecuencia** "
            "espaciados logarítmicamente entre **100 Hz y 100 kHz**."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulaciones Totales", f"{len(df):,}")
        m2.metric("Puntos de Frecuencia", len(res["freqs_hz"]))
        m3.metric("Banda Analizada", "100 Hz – 100 kHz")
        m4.metric("Estados Evaluados", "Sano · Fallo resistencia · Fallo condensador")

        st.markdown("### Tipos de datos y justificación frente a la pregunta de decisión")
        st.write(
            "- **Variables numéricas continuas:** Ganancia en decibelios (`gain_db_f01` a `gain_db_f51`), frecuencia "
            "de corte (`cutoff_freq_hz`), ganancia en banda de paso (`passband_gain_db`), ganancia máxima (`max_gain_db`) "
            "y pico de resonancia (`peak_resonance_db`).\n"
            "- **Variables categóricas:** Estado físico del circuito (`Sano`, `Fallo resistencia`, `Fallo condensador`) "
            "y clúster operativo asignado.\n"
            "- **Por qué sirve este dataset:** La degradación de una resistencia altera la ganancia y el amortiguamiento, "
            "mientras que la degradación de un condensador desplaza la frecuencia de corte y provoca resonancias; por eso "
            "las 51 frecuencias de la curva de Bode permiten detectar fallos incipientes antes de la pérdida total de señal."
        )

        st.markdown("### Protocolo de manejo ético y privacidad de los datos")
        st.write(
            "Las curvas eléctricas provienen de simulaciones de laboratorio y no contienen datos personales de usuarios "
            "finales. Sin embargo, para cumplir el principio de minimización y evitar la exposición de identificadores "
            "internos de ingenieros, correos de laboratorio o tokens de calibración, se aplica un **protocolo de "
            "enmascaramiento con asteriscos (`***`)** antes de visualizar o compartir los registros."
        )
        df_etica = pd.DataFrame({
            "sim_id": df_raw["sim_id"].head(8),
            "tipo_fallo": df_raw["tipo_fallo"].head(8),
            "responsable_protegido": df_raw["responsable_id"].head(8).apply(lambda v: enmascarar_sensible(v, "general")),
            "correo_protegido": df_raw["correo_contacto"].head(8).apply(lambda v: enmascarar_sensible(v, "correo")),
            "token_protegido": df_raw["token_acceso"].head(8).apply(lambda v: enmascarar_sensible(v, "clave")),
            "cutoff_freq_hz": df_raw["cutoff_freq_hz"].head(8),
            "passband_gain_db": df_raw["passband_gain_db"].head(8),
        })
        st.dataframe(df_etica, use_container_width=True)
        st.caption(
            "Explicación de la tabla: se conserva la trazabilidad técnica (`sim_id`, `tipo_fallo`, frecuencia y ganancia) "
            "mientras los identificadores sensibles aparecen ocultos con asteriscos (`***`)."
        )

    # ==========================================================================
    # UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA
    # ==========================================================================
    elif unidad == "U2":
        st.header("📉 Unidad 2: Estadística Descriptiva y Exploratoria")
        st.write(
            "Se calculan las medidas de tendencia central y dispersión (media, mediana, desviación estándar y rango) "
            "sobre la ganancia en la frecuencia de corte de referencia y cerca de 1 kHz, se visualizan las distribuciones "
            "y se detectan picos de resonancia anómalos mediante la regla de Tukey (IQR)."
        )

        s_corte = df_raw[res["col_corte_sim"]]
        s_1khz = df_raw[res["col_1khz"]]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Media ganancia en corte", f"{s_corte.mean():.2f} dB")
        c2.metric("Mediana ganancia en corte", f"{s_corte.median():.2f} dB")
        c3.metric("Desv. estándar en corte", f"{s_corte.std():.2f} dB")
        c4.metric("Rango en corte (Max - Min)", f"{(s_corte.max() - s_corte.min()):.2f} dB")

        st.markdown("### Comparación entre subgrupos (`Sano`, `Fallo resistencia`, `Fallo condensador`)")
        resumen_subgrupos = (
            df_raw.groupby("tipo_fallo", as_index=False)
            .agg(
                simulaciones=("sim_id", "count"),
                media_1khz_db=(res["col_1khz"], "mean"),
                mediana_1khz_db=(res["col_1khz"], "median"),
                std_1khz_db=(res["col_1khz"], "std"),
                rango_1khz_db=(res["col_1khz"], lambda s: s.max() - s.min()),
                resonancia_media_db=("peak_resonance_db", "mean"),
            )
            .round(3)
        )
        st.dataframe(resumen_subgrupos, use_container_width=True)
        st.caption(
            "Interpretación: mientras los circuitos Sano mantienen una ganancia estable alrededor de 1 kHz, "
            "Fallo resistencia reduce el nivel promedio de ganancia y Fallo condensador incrementa la variabilidad "
            "y el pico de resonancia."
        )

        col_v1, col_v2 = st.columns(2)
        with col_v1:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.histplot(data=df_raw, x=res["col_1khz"], hue="tipo_fallo", kde=True, palette="Set2", ax=ax)
            ax.set_title("Histograma de ganancia a ~1 kHz por estado")
            ax.set_xlabel("Ganancia a ~1 kHz (dB)")
            ax.set_ylabel("Frecuencia de simulaciones")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: muestra cómo se desplaza y ensancha la distribución de ganancia "
                "a 1 kHz cuando existe Fallo resistencia o Fallo condensador frente al circuito Sano."
            )

        with col_v2:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            sns.boxplot(data=df_raw, x="tipo_fallo", y="peak_resonance_db", palette="Set2", ax=ax)
            ax.set_title("Diagrama de caja de picos de resonancia por estado")
            ax.set_xlabel("Estado del circuito")
            ax.set_ylabel("Pico de resonancia (dB)")
            st.pyplot(fig)
            st.caption(
                "Explicación de la gráfica: exhibe la mediana, los cuartiles y los puntos atípicos superiores "
                "que evidencian resonancias anómalas por degradación."
            )

        st.markdown("### Detección de anomalías con la Regla de Tukey (IQR)")
        n_anom = int(df_raw["resonancia_anomala_tukey"].sum())
        st.write(
            f"Con **Q1 = {res['q1_res']:.2f} dB**, **Q3 = {res['q3_res']:.2f} dB** e **IQR = {res['iqr_res']:.2f} dB**, "
            f"los límites de Tukey son **[{res['tukey_inf']:.2f} dB, {res['tukey_sup']:.2f} dB]**. Se detectaron "
            f"**{n_anom} simulaciones con picos de resonancia anómalos**, lo que permite aislar unidades con "
            "inestabilidad en su respuesta en frecuencia."
        )
        st.dataframe(
            df_raw[df_raw["resonancia_anomala_tukey"]][
                ["sim_id", "tipo_fallo", "cutoff_freq_hz", "peak_resonance_db", res["col_1khz"]]
            ].head(15),
            use_container_width=True,
        )

    # ==========================================================================
    # UNIDAD 3: PREPARACIÓN Y LIMPIEZA DE DATOS
    # ==========================================================================
    elif unidad == "U3":
        st.header("🧼 Unidad 3: Preparación y Limpieza de Datos")
        st.write(
            "Para asegurar que los modelos estadísticos y de agrupamiento no se vean distorsionados por datos "
            "faltantes, picos extremos o diferencias de escala entre frecuencias, se aplican tres técnicas:"
        )
        st.write(
            f"1. **Imputación por mediana (5% de nulos simulados = {res['n_nulos']} registros en `{res['col_corte_sim']}`):** "
            f"Se eligió la **mediana ({res['mediana_corte']:.2f} dB)** en lugar de la media porque la mediana es robusta "
            "ante los picos de resonancia asimétricos presentes en circuitos degradados.\n"
            f"2. **Capping (winsorización por límites IQR en `[{res['cap_g_inf']:.2f}, {res['cap_g_sup']:.2f}] dB`):** "
            "Se acotan los valores extremos en lugar de eliminar filas para conservar las 3,000 simulaciones y evitar "
            "que picos aislados arrastren los centroides.\n"
            "3. **Estandarización Z-score (`StandardScaler` en las 51 frecuencias):** Se eligió Z-score sobre Min-Max "
            "para centrar cada frecuencia en media 0 y desviación estándar 1, evitando que un valor extremo comprima "
            "el rango de las demás simulaciones."
        )

        st.markdown("### Comparativa Antes y Después de la Limpieza")
        df_comparativa = pd.DataFrame({
            "Indicador": [
                "Valores nulos en frecuencia de corte",
                "Media en frecuencia de corte (dB)",
                "Desviación estándar en corte (dB)",
                "Ganancia máxima global (dB)",
                "Ganancia mínima global (dB)",
            ],
            "Antes de limpieza": [
                res["stats_antes"]["nulos_corte"],
                round(res["stats_antes"]["media_corte"], 3),
                round(res["stats_antes"]["std_corte"], 3),
                round(res["stats_antes"]["max_global_db"], 3),
                round(res["stats_antes"]["min_global_db"], 3),
            ],
            "Después de limpieza": [
                res["stats_despues"]["nulos_corte"],
                round(res["stats_despues"]["media_corte"], 3),
                round(res["stats_despues"]["std_corte"], 3),
                round(res["stats_despues"]["max_global_db"], 3),
                round(res["stats_despues"]["min_global_db"], 3),
            ],
        })
        st.dataframe(df_comparativa, use_container_width=True)
        st.caption(
            "Explicación de la tabla: se eliminan los 150 valores nulos mediante imputación por mediana y se estabilizan "
            "los extremos de ganancia tras el capping."
        )

        st.markdown("### Verificación de Estandarización Z-score en los 51 Puntos de Frecuencia")
        df_norm = pd.DataFrame({
            "frecuencia_muestra": [res["freq_cols"][0], res["freq_cols"][25], res["freq_cols"][-1]],
            "media_estandarizada": [
                round(float(res["X_51_mean"][0]), 4),
                round(float(res["X_51_mean"][25]), 4),
                round(float(res["X_51_mean"][-1]), 4),
            ],
            "desviacion_estandarizada": [
                round(float(res["X_51_std"][0]), 4),
                round(float(res["X_51_std"][25]), 4),
                round(float(res["X_51_std"][-1]), 4),
            ],
        })
        st.dataframe(df_norm, use_container_width=True)

    # ==========================================================================
    # UNIDAD 4: ANÁLISIS ESTADÍSTICO INFERENCIAL
    # ==========================================================================
    elif unidad == "U4":
        st.header("📐 Unidad 4: Análisis Estadístico Inferencial")

        st.markdown("### Prueba t de Student (IC 95%): Ganancia máxima en `Sano` vs. `Fallo resistencia`")
        st.write(
            "- **Hipótesis nula ($H_0$):** La ganancia máxima media es igual en circuitos Sano y con Fallo resistencia ($\\mu_{\\text{R}} = \\mu_{\\text{Sano}}$).\n"
            "- **Hipótesis alternativa ($H_1$):** La ganancia máxima media es diferente entre ambos estados ($\\mu_{\\text{R}} \\neq \\mu_{\\text{Sano}}$)."
        )
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Media Sano", f"{res['media_gmax_sano']:.2f} dB")
        t2.metric("Media Fallo resistencia", f"{res['media_gmax_resistencia']:.2f} dB")
        t3.metric("Estadístico t · Valor p", f"t = {res['t_stat']:.2f} · p = {res['p_val_ttest']:.2e}")
        t4.metric("IC 95% diferencia", f"[{res['ci_low']:.2f}, {res['ci_high']:.2f}] dB")

        st.write(
            f"**Interpretación:** Con una diferencia media de **{res['diff_medias']:.2f} dB**, un intervalo de confianza "
            f"al 95% de **[{res['ci_low']:.2f}, {res['ci_high']:.2f}] dB** que no incluye el cero y un valor "
            f"**p = {res['p_val_ttest']:.2e} < 0.05**, se rechaza $H_0$: existe diferencia estadísticamente significativa "
            "en la ganancia máxima cuando ocurre Fallo resistencia."
        )

        st.markdown("### Regresión lineal simple y correlación: Frecuencia de corte vs. Ganancia en banda de paso")
        r1, r2, r3 = st.columns(3)
        r1.metric("Correlación de Pearson (r)", f"{res['r_val']:.4f}")
        r2.metric("Coeficiente de determinación (R²)", f"{res['r2_val']:.4f}")
        r3.metric("Valor p de pendiente", f"{res['p_val_reg']:.2e}")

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
        ax.set_title("Regresión lineal: frecuencia de corte vs. ganancia en banda de paso")
        ax.set_xlabel("Frecuencia de corte (Hz)")
        ax.set_ylabel("Ganancia en banda de paso (dB)")
        st.pyplot(fig)
        st.caption(
            "Explicación de la gráfica: muestra la relación lineal negativa entre el desplazamiento de la frecuencia "
            "de corte y la ganancia en banda de paso; sin embargo, se reconoce como limitación que la correlación "
            "observada describe asociación estadística y no implica causalidad directa por sí sola, ya que ambas "
            "magnitudes dependen de la degradación física subyacente de los componentes del filtro."
        )

    # ==========================================================================
    # UNIDAD 5: TÉCNICA DE EXPLORACIÓN — AGRUPAMIENTO K-MEANS
    # ==========================================================================
    elif unidad == "U5":
        st.header("🎛️ Unidad 5: Agrupamiento K-Means y Selección por Coeficiente de Silueta")
        st.write(
            "Se aplica **K-Means** sobre las **51 frecuencias estandarizadas** para descubrir grupos naturales de "
            "comportamiento eléctrico sin usar las etiquetas previas, evaluando $k$ desde 2 hasta 6 mediante el "
            "**Coeficiente de Silueta**."
        )

        col_k1, col_k2 = st.columns([1.2, 1.3])
        with col_k1:
            df_sil = pd.DataFrame(
                [{"k": k, "coeficiente_silueta": round(v, 4)} for k, v in res["siluetas"].items()]
            )
            st.dataframe(df_sil, use_container_width=True)
            st.write(
                f"**Justificación de k = 3:** Aunque $k=2$ separa solo extremos globales, **$k=3$ alcanza un "
                f"coeficiente de silueta alto ({res['siluetas'][3]:.4f})** y permite distinguir con precisión tres "
                "regímenes operativos del circuito integrado: operación nominal, desgaste incipiente y falla crítica."
            )

        with col_k2:
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            ks = list(res["siluetas"].keys())
            vals = list(res["siluetas"].values())
            ax.plot(ks, vals, marker="o", linewidth=2, color="#d95f02")
            ax.axvline(3, color="green", linestyle="--", label="k elegido = 3")
            ax.set_title("Coeficiente de Silueta según número de clústeres (k)")
            ax.set_xlabel("Número de clústeres (k)")
            ax.set_ylabel("Puntaje promedio de silueta")
            ax.set_xticks(ks)
            ax.legend()
            st.pyplot(fig)

        st.markdown("### Perfilamiento de Segmentos y Acciones Diferenciadas")
        tabla_k = (
            df.groupby("estado_cluster", as_index=False)
            .agg(
                simulaciones=("sim_id", "count"),
                resonancia_prom_db=("peak_resonance_db", "mean"),
                ganancia_max_prom_db=("max_gain_db", "mean"),
                frec_corte_prom_hz=("cutoff_freq_hz", "mean"),
            )
            .round(2)
        )
        tabla_k["accion_diferenciada"] = tabla_k["estado_cluster"].map(res["acciones_segmentos"])
        st.dataframe(tabla_k, use_container_width=True)
        st.caption(
            "Explicación de la tabla: cada clúster recibe un nombre propio del dominio electrónico y una acción "
            "operativa distinta, priorizando la sustitución del componente en el grupo de Degradación crítica."
        )

    # ==========================================================================
    # UNIDAD 6: DASHBOARD INTERACTIVO Y NARRATIVA DE DATOS
    # ==========================================================================
    elif unidad == "U6":
        st.header("📡 Unidad 6: Dashboard Interactivo de Diagnóstico de Circuitos")
        st.write(
            "**Narrativa de diagnóstico:** Los análisis descriptivos, inferenciales y de agrupamiento demuestran que "
            "la degradación de componentes modifica de forma medible la curva de Bode: **Fallo resistencia** reduce la "
            "ganancia en banda de paso y altera la ganancia máxima, mientras que **Fallo condensador** desplaza la "
            "frecuencia de corte y eleva los picos de resonancia. Usa el selector de estado y las barras deslizantes "
            "para inspeccionar cada escenario y validar la recomendación de mantenimiento."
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
                "Desliza hacia la izquierda la frecuencia de corte mínima."
            )
        else:
            cluster_dom = df_sel["estado_cluster"].mode().iloc[0]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Simulaciones filtradas", f"{len(df_sel):,}")
            k2.metric("Clúster predominante", cluster_dom)
            k3.metric("Resonancia promedio", f"{df_sel['peak_resonance_db'].mean():.2f} dB")
            k4.metric("Frec. corte media", f"{df_sel['cutoff_freq_hz'].mean():.0f} Hz")

            st.info(f"**Recomendación sustentada en el análisis:** {res['acciones_segmentos'][cluster_dom]}")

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
                    "Explicación de la gráfica: muestra la proporción de simulaciones asignadas a Circuito sano, "
                    "Degradación temprana y Degradación crítica dentro del filtro seleccionado."
                )

            st.subheader("Detalle de simulaciones filtradas")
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
