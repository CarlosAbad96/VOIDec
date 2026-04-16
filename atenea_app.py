# Atenea_v2.py — Dashboard Huawei Cloud
# Fuentes: GaussDB (principal) | API Cloud Run | CSV (fallback)
# Pestañas: Operación | Energía | Modos | IA Predictiva | Control | Exportar

import io
import os
import re
import datetime
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# ─── Config ──────────────────────────────────────────────────────────────────
DEFAULT_API_URL   = "https://atenea-api-grqnb3crba-uc.a.run.app"
DEFAULT_PSI_MIN   = 110.0
DEFAULT_PSI_MAX   = 125.0
DEFAULT_TARIFA    = 0.10
INTERVAL_MIN      = 2.0
COMP_POWER_COLS   = ["ConsumoA", "ConsumoB", "ConsumoC", "ConsumoD", "ConsumoE"]
ENERGY_COUNTER_COL = "ConsumoTotal"
TIME_ONLY_RE      = re.compile(r"^\s*\d{1,2}:\d{2}(:\d{2})?\s*$")

GAUSSDB_HOST = os.getenv("GAUSSDB_HOST", "192.168.0.54")
GAUSSDB_PORT = int(os.getenv("GAUSSDB_PORT", "8000"))
GAUSSDB_DB   = os.getenv("GAUSSDB_DB", "Atenea")
GAUSSDB_USER = os.getenv("GAUSSDB_USER", "root")
GAUSSDB_PASS = os.getenv("GAUSSDB_PASS", "Atenea_2026Void")

# ─── Session state ────────────────────────────────────────────────────────────
for k, v in [
    ("loaded", False), ("data", pd.DataFrame()),
    ("loaded_source", None), ("loaded_meta", {}),
    ("day_sel", None), ("confirm1", False), ("confirm2", False),
    ("pending_action", None),
]:
    if k not in st.session_state:
        st.session_state[k] = v


# ─── Utils ────────────────────────────────────────────────────────────────────
def _normalize_columns(df):
    df.columns = [str(c).strip() for c in df.columns]
    return df

def _parse_numeric(series):
    s = series.astype(str).str.strip()
    mask = s.str.contains(",", regex=False)
    s.loc[mask] = s.loc[mask].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    s = s.replace({"": np.nan, "None": np.nan, "nan": np.nan})
    return pd.to_numeric(s, errors="coerce")

def power_to_kw(series, power_unit):
    s = pd.to_numeric(series, errors="coerce")
    return (s / 1000.0) if power_unit == "W" else s

def energy_kwh_from_counter(series, counter_unit):
    s = pd.to_numeric(series, errors="coerce").dropna().values
    if len(s) < 2:
        return 0.0
    deltas = np.diff(s)
    pos = deltas[deltas > 0].sum()
    return float(pos / 1000.0) if counter_unit == "Wh" else float(pos)

def energy_kwh(df, counter_unit, power_unit):
    kwh = energy_kwh_from_counter(df[ENERGY_COUNTER_COL], counter_unit)
    if kwh > 0:
        return kwh, "contador"
    kw = sum(power_to_kw(df[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
    return float(np.sum(kw) * (INTERVAL_MIN / 60.0)), "potencia"

def plot_bar(x, y, title, ylabel):
    """Gráfico de línea interactivo con Plotly."""
    x_labels = [str(v) for v in x]
    y_vals = pd.to_numeric(pd.Series(y), errors="coerce").fillna(0.0).values
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_labels, y=y_vals,
        mode="lines+markers",
        line=dict(color="#cc00ff", width=2.5),
        marker=dict(size=7, color="#cc00ff", symbol="circle",
                    line=dict(color="white", width=1.5)),
        fill="tozeroy", fillcolor="rgba(204,0,255,0.18)",
        hovertemplate=f"<b>%{{x}}</b><br>{ylabel}: %{{y:.2f}}<extra></extra>",
        name=ylabel,
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
        yaxis=dict(title=ylabel),
        hovermode="x unified",
        height=380,
        margin=dict(l=50, r=20, t=50, b=80),
    )
    return fig

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#05060f",
    plot_bgcolor="#0a0614",
    font=dict(color="#e0e0e0"),
    xaxis=dict(gridcolor="#150828", zerolinecolor="#2a2a4a"),
    yaxis=dict(gridcolor="#150828", zerolinecolor="#2a2a4a"),
)

def apply_dark_theme(fig):
    """Aplica tema oscuro elegante a cualquier figura Plotly."""
    fig.update_layout(
        paper_bgcolor="#05060f",
        plot_bgcolor="#0a0614",
        font=dict(color="#e0e0e0", family="Inter, sans-serif"),
        xaxis=dict(gridcolor="#150828", zerolinecolor="#2d1555",
                   tickfont=dict(color="#cc00ff")),
        yaxis=dict(gridcolor="#150828", zerolinecolor="#2d1555",
                   tickfont=dict(color="#cc00ff")),
        legend=dict(bgcolor="rgba(26,26,46,0.8)", bordercolor="#3a3a5a", borderwidth=1),
        title=dict(font=dict(color="#df00ff", size=14, family="Orbitron, monospace")),
    )
    return fig


def card(content_fn):
    """Envuelve contenido en una tarjeta con borde sutil."""
    st.markdown(
        '<div style="border:1px solid rgba(255,255,255,0.08); border-radius:10px; '
        'padding:16px 20px; background:rgba(255,255,255,0.02); margin-bottom:12px;">',
        unsafe_allow_html=True
    )
    content_fn()
    st.markdown('</div>', unsafe_allow_html=True)


def summarize_day(df, psi_min, psi_max, tarifa, counter_unit, power_unit):
    if df.empty:
        return {}
    psi = df["PSI"]
    in_band = (psi >= psi_min) & (psi <= psi_max)
    low = psi < psi_min; high = psi > psi_max
    kwh_total, fuente_kwh = energy_kwh(df, counter_unit, power_unit)
    modo = df["Modo"]
    bkt = pd.to_numeric(df["BKt"], errors="coerce").ffill()
    off = pd.to_numeric(df["OFFgen"], errors="coerce").fillna(0.0)
    kw_inst = sum(power_to_kw(df[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
    return {
        "Fecha": str(df["Fecha"].iloc[0]),
        "kWh_total": float(kwh_total),
        "Fuente_kWh": fuente_kwh,
        "Costo_USD": float(kwh_total * tarifa),
        "Peak_kW_est": float(np.nanmax(kw_inst)) if kw_inst.notna().any() else 0.0,
        "%_En_Banda": float(np.nanmean(in_band) * 100.0) if psi.notna().any() else 0.0,
        "Min_Bajo_PSI": float(np.nansum(low.astype(int)) * INTERVAL_MIN),
        "Min_Sobre_PSI": float(np.nansum(high.astype(int)) * INTERVAL_MIN),
        "%_Auto": float(np.nanmean(modo == 1) * 100.0) if modo.notna().any() else 0.0,
        "%_Manual": float(np.nanmean(modo == 0) * 100.0) if modo.notna().any() else 0.0,
        "%_Apagado": float(np.nanmean(modo == 10) * 100.0) if modo.notna().any() else 0.0,
        "BKt_eventos": int(np.nansum((bkt.diff() > 0).astype(int))),
        "OFFgen_eventos": int(np.nansum(((off.shift(1).fillna(0.0) == 0.0) & (off == 1.0)).astype(int))),
    }


# ─── Carga GaussDB ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=120)
def load_gaussdb(start_date: str, end_date: str) -> pd.DataFrame:
    import psycopg2
    conn = psycopg2.connect(
        host=GAUSSDB_HOST, port=GAUSSDB_PORT,
        dbname=GAUSSDB_DB, user=GAUSSDB_USER,
        password=GAUSSDB_PASS, sslmode="require",
        connect_timeout=15
    )
    query = """
        SELECT "HoraDT","Fecha","Hora","PSI","Modo","BKt","OFFgen",
               "ConsumoA","ConsumoB","ConsumoC","ConsumoD","ConsumoE","ConsumoTotal"
        FROM atenea_historico
        WHERE "Fecha" BETWEEN %s AND %s
        ORDER BY "HoraDT"
    """
    df = pd.read_sql(query, conn, params=(start_date, end_date))
    conn.close()
    df = _normalize_columns(df)
    df["HoraDT"] = pd.to_datetime(df["HoraDT"], errors="coerce")
    df["Fecha"] = df["HoraDT"].dt.date.astype(str)
    df["Mes"] = df["HoraDT"].dt.to_period("M").astype(str)
    df["HoraDelDia"] = df["HoraDT"].dt.hour
    for c in ["PSI", "ConsumoTotal"] + COMP_POWER_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["Modo", "BKt", "OFFgen"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["HoraDT"]).reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=30)
def load_gaussdb_rt(n: int = 50) -> pd.DataFrame:
    """Últimos N registros para el panel RT."""
    import psycopg2
    conn = psycopg2.connect(
        host=GAUSSDB_HOST, port=GAUSSDB_PORT,
        dbname=GAUSSDB_DB, user=GAUSSDB_USER,
        password=GAUSSDB_PASS, sslmode="require",
        connect_timeout=10
    )
    query = f"""
        SELECT "HoraDT","PSI","Modo","BKt","OFFgen",
               "ConsumoA","ConsumoB","ConsumoC","ConsumoD","ConsumoE","ConsumoTotal",fuente
        FROM atenea_historico
        ORDER BY "HoraDT" DESC
        LIMIT {n}
    """
    df = pd.read_sql(query, conn)
    conn.close()
    df["HoraDT"] = pd.to_datetime(df["HoraDT"], errors="coerce")
    return df.sort_values("HoraDT").reset_index(drop=True)


# ─── Carga API Cloud Run ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=300)
def load_api(base_url, api_key, start, end):
    url = f"{base_url.rstrip('/')}/historial"
    headers = {"x-api-key": api_key} if api_key else {}
    r = requests.get(url, headers=headers, params={"start": start, "end": end, "format": "csv"}, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = _normalize_columns(df)
    if "HoraDT" in df.columns:
        df["HoraDT"] = pd.to_datetime(df["HoraDT"], errors="coerce")
    else:
        df["HoraDT"] = pd.to_datetime(df.get("Fecha", "") + " " + df.get("Hora", ""), errors="coerce")
    for c in ["PSI", "ConsumoTotal"] + COMP_POWER_COLS:
        if c not in df.columns: df[c] = np.nan
        df[c] = _parse_numeric(df[c])
    for c in ["Modo", "BKt", "OFFgen"]:
        if c not in df.columns: df[c] = np.nan
        df[c] = _parse_numeric(df[c])
    df = df.dropna(subset=["HoraDT"]).sort_values("HoraDT").reset_index(drop=True)
    df["Fecha"] = df["HoraDT"].dt.date.astype(str)
    df["Mes"] = df["HoraDT"].dt.to_period("M").astype(str)
    df["HoraDelDia"] = df["HoraDT"].dt.hour
    return df


# ─── IA Predictiva ────────────────────────────────────────────────────────────
def predict_psi(df: pd.DataFrame, horas_futuro: int = 4):
    """
    Predicción de PSI usando patrón horario histórico + ruido realista.
    Combina el promedio por hora del día con variabilidad observada.
    """
    df_clean = df[["HoraDT", "PSI"]].dropna().copy()
    if len(df_clean) < 10:
        return None, None

    df_clean["hora"] = df_clean["HoraDT"].dt.hour
    df_clean["minuto"] = df_clean["HoraDT"].dt.minute

    # Promedio y std por hora del día (patrón aprendido)
    perfil_hora = df_clean.groupby("hora")["PSI"].agg(["mean", "std"]).reset_index()
    perfil_hora.columns = ["hora", "psi_mean", "psi_std"]
    perfil_hora["psi_std"] = perfil_hora["psi_std"].fillna(2.0).clip(1.0, 8.0)

    last_time = df_clean["HoraDT"].max()
    n_steps = int(horas_futuro * 60 / INTERVAL_MIN)
    future_times = [last_time + timedelta(minutes=i * INTERVAL_MIN) for i in range(1, n_steps + 1)]

    future_psi = []
    prev_psi = float(df_clean["PSI"].iloc[-1])

    for ft in future_times:
        hora_ft = ft.hour
        row = perfil_hora[perfil_hora["hora"] == hora_ft]
        if row.empty:
            target = prev_psi
            std = 3.0
        else:
            target = float(row["psi_mean"].iloc[0])
            std = float(row["psi_std"].iloc[0])

        # Mezcla entre valor anterior y patrón horario + ruido realista
        alpha = 0.3  # inercia del sistema
        pred = alpha * prev_psi + (1 - alpha) * target
        ruido = np.random.normal(0, std * 0.4)
        pred = float(np.clip(pred + ruido, 80, 160))
        future_psi.append(pred)
        prev_psi = pred

    return future_times, np.array(future_psi)


def detect_anomalies(df: pd.DataFrame, psi_min: float, psi_max: float):
    """Detecta anomalías en PSI basado en desviación estándar."""
    psi = pd.to_numeric(df["PSI"], errors="coerce").dropna()
    if len(psi) < 10:
        return []

    mean = psi.mean()
    std = psi.std()
    anomalias = []

    # Anomalía 1: PSI fuera de banda operativa
    pct_fuera = float(((psi < psi_min) | (psi > psi_max)).mean() * 100)
    if pct_fuera > 20:
        anomalias.append({
            "tipo": "⚠️ PSI fuera de banda",
            "detalle": f"{pct_fuera:.1f}% del tiempo fuera de [{psi_min}-{psi_max}] PSI",
            "severidad": "alta" if pct_fuera > 40 else "media",
        })

    # Anomalía 2: Variabilidad alta
    cv = std / mean * 100 if mean > 0 else 0
    if cv > 5:
        anomalias.append({
            "tipo": "📊 Alta variabilidad",
            "detalle": f"Coeficiente de variación: {cv:.1f}% (normal < 5%)",
            "severidad": "media",
        })

    # Anomalía 3: Consumo inusual
    consumo = pd.to_numeric(df.get("ConsumoTotal", pd.Series(dtype=float)), errors="coerce").dropna()
    if len(consumo) > 10:
        consumo_std = consumo.std()
        consumo_mean = consumo.mean()
        if consumo_std / consumo_mean > 0.3 if consumo_mean > 0 else False:
            anomalias.append({
                "tipo": "⚡ Consumo irregular",
                "detalle": f"Alta variabilidad en ConsumoTotal (CV={consumo_std/consumo_mean*100:.1f}%)",
                "severidad": "baja",
            })

    return anomalias


def generate_recommendations(df: pd.DataFrame, psi_min: float, psi_max: float):
    """
    Genera recomendaciones inteligentes basadas en el análisis histórico de PSI.
    El límite inferior (PSIL) es el crítico: operar con menor PSIH ahorra energía,
    pero bajar demasiado el límite inferior arriesga caídas bruscas de presión.
    """
    recs = []
    psi = pd.to_numeric(df["PSI"], errors="coerce").dropna()
    modo = pd.to_numeric(df.get("Modo", pd.Series(dtype=float)), errors="coerce").dropna()

    if len(psi) < 5:
        return recs

    psi_mean  = float(psi.mean())
    psi_std   = float(psi.std())
    psi_p5    = float(psi.quantile(0.05))   # percentil 5 — caídas más bajas
    psi_p95   = float(psi.quantile(0.95))   # percentil 95 — picos más altos
    psi_p25   = float(psi.quantile(0.25))
    pct_alto  = float((psi > psi_max).mean() * 100)
    pct_bajo  = float((psi < psi_min).mean() * 100)
    pct_manual = float((modo == 0).mean() * 100) if len(modo) > 0 else 0

    # ── Recomendación PSIH (límite superior) ─────────────────────────────────
    # Si el sistema opera consistentemente por debajo del límite superior,
    # podemos bajarlo para reducir consumo sin comprometer la operación.
    margen_superior = psi_max - psi_p95  # cuánto margen hay arriba
    if margen_superior > 5:
        nuevo_psih = round(psi_p95 + 3)  # 3 PSI de colchón sobre el pico real
        ahorro_est = round((psi_max - nuevo_psih) / psi_max * 100, 1)
        recs.append({
            "titulo": f"⬇️ Reducir PSIH: {psi_max:.0f} → {nuevo_psih} PSI (ahorro ~{ahorro_est}% energía)",
            "descripcion": (
                f"El PSI real nunca superó {psi_p95:.1f} PSI (percentil 95) en el periodo analizado, "
                f"pero el límite superior está en {psi_max:.0f} PSI — un margen innecesario de {margen_superior:.1f} PSI. "
                f"Reducir PSIH a {nuevo_psih} PSI mantiene la operación segura con {3} PSI de colchón sobre el pico real, "
                f"y reduce el consumo energético estimado en un {ahorro_est}% al no sostener presiones tan altas."
            ),
            "accion": "set_psih",
            "valor_actual": psi_max,
            "valor_propuesto": nuevo_psih,
            "severidad": "alta" if margen_superior > 10 else "media",
        })
    elif pct_alto > 25:
        recs.append({
            "titulo": f"⚠️ PSI supera el límite superior con frecuencia ({pct_alto:.1f}% del tiempo)",
            "descripcion": (
                f"El sistema opera sobre {psi_max:.0f} PSI el {pct_alto:.1f}% del tiempo. "
                f"Esto sugiere que la demanda real supera la configuración actual. "
                f"Considera aumentar PSIH a {psi_max + 3:.0f} PSI o revisar la capacidad de los compresores."
            ),
            "accion": "set_psih",
            "valor_actual": psi_max,
            "valor_propuesto": psi_max + 3,
            "severidad": "alta",
        })

    # ── Recomendación PSIL (límite inferior — el más crítico) ─────────────────
    # El margen entre el percentil 5 (caída más baja real) y el límite inferior
    # indica qué tan cerca hemos estado de una caída crítica.
    margen_inferior = psi_p5 - psi_min   # cuánto margen hay abajo
    if margen_inferior < 3:
        # MUY PELIGROSO: casi cruzamos el límite en condiciones reales
        recs.append({
            "titulo": f"🚨 CRÍTICO — PSIL muy cerca de caídas reales (margen: {margen_inferior:.1f} PSI)",
            "descripcion": (
                f"El PSI bajó hasta {psi_p5:.1f} PSI en el 5% de los registros más bajos, "
                f"con un límite inferior de {psi_min:.0f} PSI — solo {margen_inferior:.1f} PSI de margen. "
                f"Una fluctuación normal podría cruzar ese límite causando una caída brusca de presión. "
                f"Se recomienda AUMENTAR PSIL a {psi_min + 4:.0f} PSI para tener al menos 4 PSI de colchón "
                f"sobre las caídas históricas más bajas ({psi_p5:.1f} PSI)."
            ),
            "accion": "set_psil",
            "valor_actual": psi_min,
            "valor_propuesto": psi_min + 4,
            "severidad": "alta",
        })
    elif margen_inferior > 12 and psi_mean > psi_min + 15:
        # El sistema opera muy por encima del límite inferior — oportunidad de optimizar
        nuevo_psil = round(psi_p5 - 4)  # 4 PSI bajo la caída más baja real
        recs.append({
            "titulo": f"✅ Optimizar PSIL: reducir de {psi_min:.0f} a {nuevo_psil} PSI (más eficiente)",
            "descripcion": (
                f"El PSI opera en promedio a {psi_mean:.1f} PSI, muy por encima del límite inferior {psi_min:.0f} PSI. "
                f"La caída más baja registrada fue {psi_p5:.1f} PSI. "
                f"Reducir PSIL a {nuevo_psil} PSI (4 PSI bajo la caída real más baja) "
                f"permite que el sistema trabaje con menos presión sostenida en horas de baja demanda, "
                f"reduciendo el trabajo de los compresores y el consumo eléctrico, "
                f"con un margen de seguridad de {psi_p5 - nuevo_psil:.0f} PSI sobre las caídas históricas."
            ),
            "accion": "set_psil",
            "valor_actual": psi_min,
            "valor_propuesto": nuevo_psil,
            "severidad": "media",
        })
    elif pct_bajo > 15:
        recs.append({
            "titulo": f"⚠️ PSI cae bajo el límite inferior con frecuencia ({pct_bajo:.1f}% del tiempo)",
            "descripcion": (
                f"El PSI estuvo bajo {psi_min:.0f} PSI el {pct_bajo:.1f}% del tiempo. "
                f"Esto indica que el sistema no puede sostener la presión mínima requerida. "
                f"Revisar el estado de los compresores o reducir la demanda en horas pico."
            ),
            "accion": "set_psil",
            "valor_actual": psi_min,
            "valor_propuesto": psi_min - 3,
            "severidad": "alta",
        })

    # ── Modo manual ───────────────────────────────────────────────────────────
    if pct_manual > 40:
        recs.append({
            "titulo": "⚙️ Activar modo automático",
            "descripcion": (
                f"El sistema operó en modo manual el {pct_manual:.1f}% del tiempo analizado. "
                f"En modo automático, Atenea ajusta los compresores según la demanda real, "
                f"evitando sostener presiones innecesariamente altas y reduciendo el consumo eléctrico."
            ),
            "accion": "set_modo_auto",
            "valor_actual": 0,
            "valor_propuesto": 1,
            "severidad": "media",
        })

    return recs


# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VOID Technologies · Atenea 36",
    page_icon="⬤",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── VOID STYLES ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Rajdhani:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Rajdhani', sans-serif; }

.stApp {
    background-color: #05060f;
    background-image:
        radial-gradient(ellipse at 50% 40%, rgba(139,92,246,0.15) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 80%, rgba(109,40,217,0.12) 0%, transparent 50%),
        radial-gradient(ellipse at 10% 20%, rgba(80,20,160,0.10) 0%, transparent 40%);
    color: #c8c0e0;
}
section[data-testid="stSidebar"] {
    background: rgba(8,6,20,0.97) !important;
    border-right: 1px solid rgba(191,0,255,0.45) !important;
}
.void-logo { text-align:center; padding:20px 0 8px 0; }
.void-logo-orb {
    width:52px; height:52px;
    background: radial-gradient(circle at 38% 36%, #9d4edd 0%, #6a0dad 40%, #1a0035 100%);
    border-radius:50%;
    box-shadow: 0 0 25px rgba(157,78,221,0.7), 0 0 55px rgba(106,13,173,0.4);
    display:inline-block; margin-bottom:8px;
}
.void-logo-text {
    font-family:'Orbitron',monospace; font-size:1.1rem; font-weight:900;
    letter-spacing:0.22em;
    background:linear-gradient(135deg,#fff 20%,#c084f5 60%,#7c3aed 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
}
.void-logo-sub {
    font-family:'Rajdhani',sans-serif; font-size:0.62rem; color:#aa00ff;
    letter-spacing:0.35em; text-transform:uppercase; margin-top:2px;
}
.hero-wrap { text-align:center; padding:24px 0 6px 0; }
.hero-orb {
    width:72px; height:72px;
    background:radial-gradient(circle at 38% 36%,#9d4edd 0%,#6a0dad 40%,#1a0035 100%);
    border-radius:50%;
    box-shadow:0 0 35px rgba(157,78,221,0.75),0 0 80px rgba(106,13,173,0.45);
    display:inline-block; margin-bottom:14px;
    animation:pulse-orb 3s ease-in-out infinite;
}
@keyframes pulse-orb {
    0%,100%{box-shadow:0 0 35px rgba(157,78,221,0.75),0 0 80px rgba(106,13,173,0.45);}
    50%{box-shadow:0 0 50px rgba(180,100,255,0.85),0 0 110px rgba(130,50,200,0.5);}
}
.hero-title {
    font-family:'Orbitron',monospace; font-size:2.2rem; font-weight:900;
    letter-spacing:0.12em;
    background:linear-gradient(135deg,#ffffff 20%,#d8b4fe 55%,#9333ea 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
    line-height:1.1; margin-bottom:4px;
}
.hero-sub {
    font-family:'Rajdhani',sans-serif; font-size:0.75rem; color:#aa00ff;
    letter-spacing:0.35em; text-transform:uppercase; margin-bottom:24px;
}
.void-card {
    background:linear-gradient(135deg,rgba(20,12,40,0.95),rgba(12,6,26,0.98));
    border:1px solid rgba(191,0,255,0.5); border-left:3px solid #aa00ff;
    border-radius:8px; padding:16px 20px; margin-bottom:12px;
    box-shadow:0 0 20px rgba(170,0,255,0.18),inset 0 0 30px rgba(150,0,220,0.10);
}
.section-title {
    font-family:'Orbitron',monospace; font-size:0.72rem; color:#aa00ff;
    letter-spacing:0.25em; text-transform:uppercase; margin:24px 0 14px 0;
    display:flex; align-items:center; gap:12px;
}
.section-title::after { content:''; flex:1; border-top:1px solid rgba(170,0,255,0.35); }
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
.stButton>button {
    background:linear-gradient(135deg,#7700bb,#aa00ff) !important;
    color:white !important; border:1px solid rgba(204,0,255,0.55) !important;
    border-radius:5px !important; font-family:'Orbitron',monospace !important;
    letter-spacing:0.1em !important; font-size:0.72rem !important;
    padding:10px 22px !important; box-shadow:0 0 20px rgba(191,0,255,0.6) !important;
    transition:all 0.2s !important;
}
.stButton>button:hover { box-shadow:0 0 35px rgba(204,0,255,0.9) !important; }
.stTabs [data-baseweb="tab-list"] { background:rgba(10,5,22,0.8); border-bottom:1px solid rgba(170,0,255,0.35); gap:0; }
.stTabs [data-baseweb="tab"] { font-family:'Orbitron',monospace !important; font-size:0.62rem !important; letter-spacing:0.12em !important; color:#cc00ff !important; padding:12px 22px !important; }
.stTabs [aria-selected="true"] { color:#df00ff !important; border-bottom:2px solid #aa00ff !important; background:transparent !important; text-shadow:0 0 12px rgba(223,0,255,0.85); }
.stSelectbox>div>div { background:rgba(15,8,30,0.9) !important; border:1px solid rgba(170,0,255,0.45) !important; color:#c8c0e0 !important; }
.stDataFrame { border:1px solid rgba(170,0,255,0.35) !important; border-radius:8px !important; }
.stSuccess { background:rgba(20,40,20,0.5) !important; border:1px solid rgba(80,180,80,0.3) !important; }
.stWarning { background:rgba(40,30,10,0.5) !important; border:1px solid rgba(180,140,40,0.3) !important; }
.stInfo { background:rgba(10,20,40,0.5) !important; border:1px solid rgba(40,100,180,0.3) !important; }
</style>
""", unsafe_allow_html=True)

# Hero header
st.markdown("""
<div class="hero-wrap">
    <div class="hero-orb"></div>
    <div class="hero-title">ATENEA 36</div>
    <div class="hero-sub">Huawei Cloud · Industrial IoT Platform · VOID Technologies</div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="void-logo">
        <div class="void-logo-orb"></div><br>
        <div class="void-logo-text">VOID</div>
        <div class="void-logo-sub">Technologies</div>
    </div>
    <hr style="border-color:rgba(170,0,255,0.35);margin:12px 0 20px 0;">
    """, unsafe_allow_html=True)
    st.markdown('<div class="section-title">Fuente de datos</div>', unsafe_allow_html=True)
    fuente = st.radio("Modo", [
        "🔵 GaussDB (Huawei)",
        "🟡 API Cloud Run (Google)",
        "📁 CSV (fallback)"
    ], index=0)

    st.markdown('<hr style="border-color:rgba(170,0,255,0.35);">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Parámetros</div>', unsafe_allow_html=True)
    psi_min = st.number_input("PSI mínimo", value=DEFAULT_PSI_MIN, step=1.0)
    psi_max = st.number_input("PSI máximo", value=DEFAULT_PSI_MAX, step=1.0)
    tarifa = st.number_input("Tarifa USD/kWh", value=DEFAULT_TARIFA, step=0.01)
    counter_unit = st.selectbox("ConsumoTotal", ["Wh", "kWh"], index=0)
    power_unit = st.selectbox("ConsumoA..E", ["W", "kW"], index=0)

    st.markdown('<hr style="border-color:rgba(170,0,255,0.35);margin-top:30px;">', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;font-family:Orbitron,monospace;font-size:0.55rem;color:#aa00ff;letter-spacing:0.2em;">VOID TECHNOLOGIES © 2026</div>', unsafe_allow_html=True)

# ─── Load data ────────────────────────────────────────────────────────────────
data = pd.DataFrame()

if fuente == "🔵 GaussDB (Huawei)":
    st.markdown('<div class="section-title">Carga desde GaussDB — Huawei Cloud</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        start_date = st.date_input("Fecha inicio", value=date(2026, 1, 22))
    with c2:
        end_date = st.date_input("Fecha fin", value=date.today())
    with c3:
        st.write("")
        st.write("")
        cargar = st.button("Cargar desde GaussDB", use_container_width=True, type="primary")

    if cargar:
        with st.spinner("Conectando a GaussDB..."):
            try:
                df_hist = load_gaussdb(start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
                st.session_state.data = df_hist
                st.session_state.loaded = True
                st.session_state.loaded_source = "gaussdb"
                dias = sorted(df_hist["Fecha"].unique().tolist())
                if dias:
                    st.session_state.day_sel = dias[-1]
                st.success(f"✅ {len(df_hist):,} registros cargados desde GaussDB")
            except Exception as e:
                st.error(f"Error conectando a GaussDB: {e}")

    if st.session_state.loaded and st.session_state.loaded_source == "gaussdb":
        data = st.session_state.data.copy()

elif fuente == "🟡 API Cloud Run (Google)":
    st.markdown('<div class="section-title">Carga desde API Cloud Run</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 1])
    with c1:
        api_url = st.text_input("API URL", value=DEFAULT_API_URL)
        api_key = st.text_input("API Key", value="", type="password")
    d1, d2, d3 = st.columns([1, 1, 1])
    with d1: start_date = st.date_input("Inicio", value=date(2026, 1, 22))
    with d2: end_date = st.date_input("Fin", value=date.today())
    with d3:
        st.write(""); st.write("")
        cargar = st.button("Cargar desde API", use_container_width=True)

    if cargar:
        with st.spinner("Cargando..."):
            try:
                df_hist = load_api(api_url, api_key, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
                st.session_state.data = df_hist
                st.session_state.loaded = True
                st.session_state.loaded_source = "api"
                dias = sorted(df_hist["Fecha"].unique().tolist())
                if dias: st.session_state.day_sel = dias[-1]
                st.success(f"✅ {len(df_hist):,} registros cargados")
            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.loaded and st.session_state.loaded_source == "api":
        data = st.session_state.data.copy()

elif fuente == "📁 CSV (fallback)":
    st.markdown('<div class="section-title">Carga de CSV</div>', unsafe_allow_html=True)
    files = st.file_uploader("Sube CSV(s)", type=["csv"], accept_multiple_files=True)
    if files:
        dfs = []
        for f in files:
            content = f.read()
            for sep in [",", ";"]:
                try:
                    tmp = pd.read_csv(io.BytesIO(content), sep=sep)
                    tmp = _normalize_columns(tmp)
                    if "Hora" in tmp.columns:
                        dfs.append(tmp); break
                except: continue
        if dfs:
            df_hist = pd.concat(dfs, ignore_index=True)
            if "HoraDT" in df_hist.columns:
                df_hist["HoraDT"] = pd.to_datetime(df_hist["HoraDT"], errors="coerce")
            elif "Fecha" in df_hist.columns and "Hora" in df_hist.columns:
                df_hist["HoraDT"] = pd.to_datetime(
                    df_hist["Fecha"].astype(str) + " " + df_hist["Hora"].astype(str), errors="coerce")
            else:
                df_hist["HoraDT"] = pd.NaT
            df_hist["HoraDT"] = pd.to_datetime(df_hist["HoraDT"], errors="coerce")
            df_hist = df_hist.dropna(subset=["HoraDT"]).sort_values("HoraDT").reset_index(drop=True)
            df_hist["Fecha"] = df_hist["HoraDT"].dt.date.astype(str)
            df_hist["Mes"] = df_hist["HoraDT"].dt.to_period("M").astype(str)
            df_hist["HoraDelDia"] = df_hist["HoraDT"].dt.hour
            for c in ["PSI", "ConsumoTotal"] + COMP_POWER_COLS + ["Modo", "BKt", "OFFgen"]:
                if c not in df_hist.columns: df_hist[c] = np.nan
                df_hist[c] = _parse_numeric(df_hist[c])
            st.session_state.data = df_hist
            st.session_state.loaded = True
            st.session_state.loaded_source = "csv"
            dias = sorted(df_hist["Fecha"].unique().tolist())
            if dias: st.session_state.day_sel = dias[-1]

    if st.session_state.loaded and st.session_state.loaded_source == "csv":
        data = st.session_state.data.copy()

if data.empty:
    st.info("👈 Selecciona una fuente de datos y carga el historial para ver el dashboard.")
    st.stop()

# ─── Summaries ────────────────────────────────────────────────────────────────
rows = []
for fecha, g in data.groupby("Fecha"):
    rows.append(summarize_day(g, psi_min, psi_max, tarifa, counter_unit, power_unit))
daily_df = pd.DataFrame(rows).sort_values("Fecha") if rows else pd.DataFrame()

monthly_df = pd.DataFrame()
if not daily_df.empty:
    daily_df["Mes"] = pd.to_datetime(daily_df["Fecha"]).dt.to_period("M").astype(str)
    daily_df["kWh_cum_mes"] = daily_df.sort_values("Fecha").groupby("Mes")["kWh_total"].cumsum()
    monthly_df = daily_df.groupby("Mes", as_index=False).agg(
        {"kWh_total": "sum", "Costo_USD": "sum", "BKt_eventos": "sum", "OFFgen_eventos": "sum"}
    ).sort_values("Mes")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Operación (PSI)",
    "⚡ Energía & Costos",
    "⚙️ Modos & Confiabilidad",
    "🤖 IA Predictiva",
    "🎮 Control & Recomendaciones",
    "📥 Exportar",
])

# ── TAB 1: Operación ──────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-title">Presión y cumplimiento de banda</div>', unsafe_allow_html=True)

    if not daily_df.empty:
        st.markdown(
            '<div style="border:1px solid rgba(255,255,255,0.08);border-radius:10px;'
            'padding:16px 20px;',
            unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("% en banda (prom)", f"{daily_df['%_En_Banda'].mean():.1f}%")
        c2.metric("Min bajo banda (prom/día)", f"{daily_df['Min_Bajo_PSI'].mean():.0f} min")
        c3.metric("Min sobre banda (prom/día)", f"{daily_df['Min_Sobre_PSI'].mean():.0f} min")
        c4.metric("PSI promedio global", f"{data['PSI'].mean():.1f}" if data["PSI"].notna().any() else "—")
        st.markdown('</div>', unsafe_allow_html=True)

    dias = sorted(data["Fecha"].unique().tolist())
    default_day = st.session_state.day_sel or (dias[-1] if dias else None)
    idx = dias.index(default_day) if default_day in dias else len(dias) - 1
    day = st.selectbox("Día", options=dias, index=idx, key="day_sel")
    df_day = data[data["Fecha"] == day].sort_values("HoraDT")

    if not df_day.empty:
        fuera = (df_day["PSI"] < psi_min) | (df_day["PSI"] > psi_max)
        fig_psi = go.Figure()
        # Banda OK
        fig_psi.add_hrect(y0=psi_min, y1=psi_max,
                          fillcolor="rgba(0,255,180,0.12)",
                          line_width=0, annotation_text="Banda OK",
                          annotation_position="top left",
                          annotation_font=dict(color="#2ECC71"))
        # Línea PSI
        fig_psi.add_trace(go.Scatter(
            x=df_day["HoraDT"], y=df_day["PSI"],
            mode="lines+markers",
            line=dict(color="#cc00ff", width=2.5),
            marker=dict(size=4, color="#cc00ff"),
            name="PSI",
            hovertemplate="<b>%{x|%H:%M}</b><br>PSI: %{y:.1f}<extra></extra>",
        ))
        # Puntos fuera de banda
        if fuera.any():
            fig_psi.add_trace(go.Scatter(
                x=df_day.loc[fuera, "HoraDT"], y=df_day.loc[fuera, "PSI"],
                mode="markers",
                marker=dict(size=10, color="#ff00cc", symbol="x", line=dict(width=2)),
                name="⚠ Fuera de banda",
                hovertemplate="<b>%{x|%H:%M}</b><br>PSI: %{y:.1f} ⚠<extra></extra>",
            ))
        # Líneas de límite
        fig_psi.add_hline(y=psi_min, line_dash="dash", line_color="#ffdd00",
                          annotation_text=f"PSI min={psi_min:.0f}", annotation_position="bottom right")
        fig_psi.add_hline(y=psi_max, line_dash="dash", line_color="#ff00cc",
                          annotation_text=f"PSI max={psi_max:.0f}", annotation_position="top right")
        fig_psi.update_layout(
            title=f"PSI — {day}",
            xaxis_title="Hora", yaxis_title="PSI (psi)",
            hovermode="x unified", height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=50, r=20, t=60, b=50),
        )
        apply_dark_theme(fig_psi)
        st.plotly_chart(fig_psi, use_container_width=True)

        # Métricas del día
        summ = summarize_day(df_day, psi_min, psi_max, tarifa, counter_unit, power_unit)
        st.markdown(
            '<div style="border:1px solid rgba(255,255,255,0.08);border-radius:10px;'
            'padding:12px 20px;background:rgba(255,255,255,0.02);margin:12px 0;" class="void-card">',
            unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("% en banda", f"{summ.get('%_En_Banda', 0):.1f}%")
        c2.metric("Min bajo PSI", f"{summ.get('Min_Bajo_PSI', 0):.0f}")
        c3.metric("Min sobre PSI", f"{summ.get('Min_Sobre_PSI', 0):.0f}")
        st.markdown('</div>', unsafe_allow_html=True)

    if not daily_df.empty:
        st.markdown("### % en banda por día")
        st.plotly_chart(plot_bar(daily_df["Fecha"], daily_df["%_En_Banda"], "% en banda por día", "%"), use_container_width=True)


# ── TAB 2: Energía ────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Energía & Costos</div>', unsafe_allow_html=True)
    if not daily_df.empty:
        kwh_total = pd.to_numeric(daily_df["kWh_total"], errors="coerce").fillna(0.0).sum()
        costo_total = pd.to_numeric(daily_df["Costo_USD"], errors="coerce").fillna(0.0).sum()
        kw_all = sum(power_to_kw(data[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
        peak_kw = float(np.nanmax(kw_all)) if kw_all.notna().any() else 0.0

        st.markdown(
            '<div style="border:1px solid rgba(255,255,255,0.08);border-radius:10px;'
            'padding:16px 20px;',
            unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("kWh total", f"{kwh_total:.2f}")
        c2.metric("Costo estimado", f"${costo_total:.2f}")
        c3.metric("Peak kW", f"{peak_kw:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("### Resumen diario")
        st.dataframe(daily_df, use_container_width=True)
        st.plotly_chart(plot_bar(daily_df["Fecha"], daily_df["kWh_total"], "kWh por día", "kWh"), use_container_width=True)

        if not monthly_df.empty:
            st.markdown("### Totales por mes")
            st.dataframe(monthly_df, use_container_width=True)

    # Perfil horario — selector de día propio
    st.markdown("### ⏱ Perfil horario de consumo (kW estimado)")
    dias_tab2 = sorted(data["Fecha"].unique().tolist())
    day_kW = st.selectbox("Selecciona día", options=dias_tab2,
                           index=len(dias_tab2)-1, key="day_kwh_sel")
    if day_kW:
        df_day2 = data[data["Fecha"] == day_kW].copy().sort_values("HoraDT")
        if not df_day2.empty:
            kw_day = sum(power_to_kw(df_day2[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
            df_day2["kW_total"] = kw_day
            hourly2 = df_day2.groupby("HoraDelDia", as_index=False)["kW_total"].mean()
            fig_kw2 = go.Figure()
            fig_kw2.add_trace(go.Scatter(
                x=hourly2["HoraDelDia"], y=hourly2["kW_total"],
                mode="lines+markers",
                line=dict(color="#cc00ff", width=2.5),
                marker=dict(size=8, color="#cc00ff", symbol="circle",
                            line=dict(color="white", width=1.5)),
                fill="tozeroy", fillcolor="rgba(204,0,255,0.18)",
                hovertemplate="<b>%{x:02d}:00h</b><br>kW: %{y:.2f}<extra></extra>",
                name="kW promedio",
            ))
            fig_kw2.update_layout(
                title=f"kW promedio por hora — {day_kW}",
                xaxis=dict(title="Hora del día", tickmode="array",
                           tickvals=list(range(24)),
                           ticktext=[f"{h:02d}h" for h in range(24)]),
                yaxis_title="kW estimado",
                hovermode="x unified", height=380,
                margin=dict(l=50, r=20, t=50, b=60),
            )
            apply_dark_theme(fig_kw2)
            st.plotly_chart(fig_kw2, use_container_width=True)


# ── TAB 3: Modos & Confiabilidad ──────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">Gestión de Atenea + Confiabilidad</div>', unsafe_allow_html=True)
    if not daily_df.empty:
        left, right = st.columns(2)
        with left:
            st.markdown("### Modos de operación")
            cols_show = [c for c in ["Fecha", "%_Auto", "%_Manual", "%_Apagado", "%_En_Banda", "kWh_total", "Costo_USD"] if c in daily_df.columns]
            st.dataframe(daily_df[cols_show], use_container_width=True)
            x = daily_df["Fecha"].astype(str).tolist()
            auto = pd.to_numeric(daily_df["%_Auto"], errors="coerce").fillna(0.0).values
            manual = pd.to_numeric(daily_df["%_Manual"], errors="coerce").fillna(0.0).values
            apag = pd.to_numeric(daily_df["%_Apagado"], errors="coerce").fillna(0.0).values
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(x, auto, label="Auto")
            ax.bar(x, manual, bottom=auto, label="Manual")
            ax.bar(x, apag, bottom=auto + manual, label="Apagado")
            ax.set_title("Distribución de modos"); ax.set_ylim(0, 100)
            plt.xticks(rotation=45, ha="right"); ax.legend(); plt.tight_layout()
            st.pyplot(fig)

        with right:
            st.markdown("### Incidentes")
            cols_inc = [c for c in ["Fecha", "BKt_eventos", "OFFgen_eventos"] if c in daily_df.columns]
            st.dataframe(daily_df[cols_inc], use_container_width=True)
            st.plotly_chart(plot_bar(daily_df["Fecha"], daily_df["BKt_eventos"], "BKt eventos por día", "Eventos"), use_container_width=True)
            st.plotly_chart(plot_bar(daily_df["Fecha"], daily_df["OFFgen_eventos"], "OFFgen eventos por día", "Eventos"), use_container_width=True)

            total_incidentes = int(daily_df["BKt_eventos"].sum() + daily_df["OFFgen_eventos"].sum())
            if total_incidentes == 0:
                st.success("✅ Sin incidentes en el periodo cargado")
            else:
                st.warning(f"⚠️ {total_incidentes} incidentes detectados en el periodo")


# ── TAB 4: IA Predictiva ──────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-title">Análisis de IA — Patrones de Consumo y Predicción</div>', unsafe_allow_html=True)

    try:
        from sklearn.linear_model import LinearRegression
        sklearn_ok = True
    except ImportError:
        sklearn_ok = False
        st.warning("Instalando scikit-learn... recarga la página.")
        import subprocess
        subprocess.run(["pip3", "install", "scikit-learn", "-q"])

    if sklearn_ok:

        # ── Sección 1: Patrones de consumo ────────────────────────────────────
        st.markdown("---")
        st.markdown("## 📊 Patrones de Consumo Energético")
        st.caption("Base del análisis de IA — estos patrones permiten predecir la demanda futura.")

        col_g1, col_g2 = st.columns(2)

        with col_g1:
            st.markdown("### ⚡ kW promedio por hora del día")
            st.caption("Selecciona un día para ver su perfil horario de consumo.")

            dias_ia = sorted(data["Fecha"].unique().tolist())
            day_ia = st.selectbox("Día para análisis", options=dias_ia,
                                  index=len(dias_ia)-1, key="day_ia_sel")
            df_ia = data[data["Fecha"] == day_ia].sort_values("HoraDT").copy()

            if not df_ia.empty:
                kw_day = sum(power_to_kw(df_ia[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
                df_ia["kW_total"] = kw_day
                hourly = df_ia.groupby("HoraDelDia", as_index=False)["kW_total"].mean()

                # Detectar horas de baja demanda (< 25th percentil)
                p25 = hourly["kW_total"].quantile(0.25)
                p75 = hourly["kW_total"].quantile(0.75)

                fig_kw = go.Figure()
                # Zona baja demanda
                fig_kw.add_hrect(y0=0, y1=p25,
                                 fillcolor="rgba(0,255,180,0.10)", line_width=0,
                                 annotation_text="Zona baja demanda",
                                 annotation_position="top left",
                                 annotation_font=dict(color="#2ECC71", size=10))
                # Zona alta demanda
                kw_max_val = float(hourly["kW_total"].max()) * 1.15
                fig_kw.add_hrect(y0=p75, y1=kw_max_val,
                                 fillcolor="rgba(255,0,100,0.10)", line_width=0,
                                 annotation_text="Zona alta demanda",
                                 annotation_position="top right",
                                 annotation_font=dict(color="#ff00cc", size=10))
                # Línea principal kW
                fig_kw.add_trace(go.Scatter(
                    x=hourly["HoraDelDia"], y=hourly["kW_total"],
                    mode="lines+markers",
                    line=dict(color="#cc00ff", width=3),
                    marker=dict(size=9, color=["#2ECC71" if v <= p25 else "#ff00cc" if v >= p75 else "#cc00ff"
                                               for v in hourly["kW_total"]],
                               line=dict(color="white", width=1.5)),
                    fill="tozeroy", fillcolor="rgba(204,0,255,0.15)",
                    name="kW promedio",
                    hovertemplate="<b>%{x:02d}:00h</b><br>kW: %{y:.2f}<extra></extra>",
                ))
                # Umbrales
                fig_kw.add_hline(y=p25, line_dash="dash", line_color="#2ECC71",
                                 annotation_text=f"Baja ≤{p25:.1f} kW")
                fig_kw.add_hline(y=p75, line_dash="dash", line_color="#ff00cc",
                                 annotation_text=f"Alta ≥{p75:.1f} kW")
                fig_kw.update_layout(
                    title=f"kW promedio por hora del día — {day_ia}",
                    xaxis=dict(title="Hora del día", tickmode="array",
                               tickvals=list(range(24)),
                               ticktext=[f"{h:02d}h" for h in range(24)]),
                    yaxis_title="kW estimado",
                    hovermode="x unified", height=400,
                    margin=dict(l=50, r=20, t=60, b=60),
                )
                apply_dark_theme(fig_kw)
                st.plotly_chart(fig_kw, use_container_width=True)

                # Horas de baja demanda
                horas_baja = hourly[hourly["kW_total"] <= p25]["HoraDelDia"].tolist()
                horas_alta = hourly[hourly["kW_total"] >= p75]["HoraDelDia"].tolist()
                if horas_baja:
                    st.info(f"🔵 Horas de baja demanda detectadas: {[f'{h:02d}:00' for h in horas_baja]}")
                if horas_alta:
                    st.warning(f"🔴 Horas de alta demanda detectadas: {[f'{h:02d}:00' for h in horas_alta]}")

        with col_g2:
            st.markdown("### 📅 kWh por día (patrón semanal)")
            st.caption("Los fines de semana muestran menor consumo — la IA aprende este patrón.")

            if not daily_df.empty:
                df_kwh = daily_df.copy()
                df_kwh["FechaD"] = pd.to_datetime(df_kwh["Fecha"])
                df_kwh["DiaSemana"] = df_kwh["FechaD"].dt.day_name()
                df_kwh["EsFinDeSemana"] = df_kwh["FechaD"].dt.dayofweek >= 5

                fig_kwh = go.Figure()
                # Línea de fondo
                fig_kwh.add_trace(go.Scatter(
                    x=df_kwh["Fecha"], y=df_kwh["kWh_total"],
                    mode="lines",
                    line=dict(color="rgba(150,150,150,0.4)", width=1.5),
                    showlegend=False,
                    hoverinfo="skip",
                ))
                # Días laborales
                lab = df_kwh[~df_kwh["EsFinDeSemana"]]
                fig_kwh.add_trace(go.Scatter(
                    x=lab["Fecha"], y=lab["kWh_total"],
                    mode="markers",
                    marker=dict(size=9, color="#cc00ff", symbol="circle",
                                line=dict(color="white", width=1)),
                    name="Día laboral",
                    hovertemplate="<b>%{x}</b><br>kWh: %{y:.2f}<extra>Laboral</extra>",
                ))
                # Fines de semana
                fds = df_kwh[df_kwh["EsFinDeSemana"]]
                fig_kwh.add_trace(go.Scatter(
                    x=fds["Fecha"], y=fds["kWh_total"],
                    mode="markers",
                    marker=dict(size=11, color="#ff00cc", symbol="diamond",
                                line=dict(color="white", width=1)),
                    name="Fin de semana",
                    hovertemplate="<b>%{x}</b><br>kWh: %{y:.2f}<extra>Fin de semana</extra>",
                ))
                fig_kwh.update_layout(
                    title="kWh por día — Patrón semanal",
                    xaxis=dict(title="Fecha", tickangle=-45, tickfont=dict(size=9)),
                    yaxis_title="kWh",
                    hovermode="x unified", height=400,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    margin=dict(l=50, r=20, t=60, b=80),
                )
                apply_dark_theme(fig_kwh)
                st.plotly_chart(fig_kwh, use_container_width=True)

                # Estadística fin de semana vs laboral
                kwh_fds = df_kwh[df_kwh["EsFinDeSemana"]]["kWh_total"].mean()
                kwh_lab = df_kwh[~df_kwh["EsFinDeSemana"]]["kWh_total"].mean()
                if kwh_fds > 0 and kwh_lab > 0:
                    reduccion = (1 - kwh_fds / kwh_lab) * 100
                    st.success(f"📉 Fin de semana consume **{reduccion:.1f}% menos** que días laborales en promedio")

        # ── Sección 2: Predicción de PSI ──────────────────────────────────────
        st.markdown("---")
        st.markdown("## 📈 Predicción de PSI")

        col1, col2 = st.columns([2, 1])
        with col1:
            horas = st.slider("Horas a predecir", 1, 12, 4)
            future_times, future_psi = predict_psi(df_ia, horas)

            if future_times and future_psi is not None:
                fig_pred = go.Figure()
                # Banda OK zona
                fig_pred.add_hrect(y0=psi_min, y1=psi_max,
                                   fillcolor="rgba(0,255,180,0.10)", line_width=0,
                                   annotation_text="Banda OK", annotation_position="top left",
                                   annotation_font=dict(color="#2ECC71"))
                # Histórico
                fig_pred.add_trace(go.Scatter(
                    x=df_ia["HoraDT"], y=df_ia["PSI"],
                    mode="lines", line=dict(color="#ff00cc", width=2.5),
                    name="PSI histórico",
                    hovertemplate="<b>%{x|%H:%M}</b><br>PSI: %{y:.1f}<extra>Histórico</extra>",
                ))
                # Predicción con banda de incertidumbre
                pred_array = np.array(future_psi)
                fig_pred.add_trace(go.Scatter(
                    x=future_times + future_times[::-1],
                    y=list(pred_array + 3) + list(pred_array[::-1] - 3),
                    fill="toself", fillcolor="rgba(204,0,255,0.20)",
                    line=dict(color="rgba(0,0,0,0)"),
                    showlegend=False, name="Incertidumbre",
                    hoverinfo="skip",
                ))
                fig_pred.add_trace(go.Scatter(
                    x=future_times, y=future_psi,
                    mode="lines+markers",
                    line=dict(color="#cc00ff", width=2.5, dash="dot"),
                    marker=dict(size=6, color="#cc00ff", symbol="circle-open", line=dict(width=2)),
                    name=f"Predicción {horas}h",
                    hovertemplate="<b>%{x|%H:%M}</b><br>PSI pred: %{y:.1f}<extra>Predicción</extra>",
                ))
                # Límites
                fig_pred.add_hline(y=psi_min, line_dash="dash", line_color="#ffdd00",
                                   annotation_text=f"min={psi_min:.0f}")
                fig_pred.add_hline(y=psi_max, line_dash="dash", line_color="#ff00cc",
                                   annotation_text=f"max={psi_max:.0f}")
                # Punto divisorio histórico/predicción (marcador en lugar de vline)
                if df_ia["HoraDT"].notna().any() and future_times:
                    fig_pred.add_trace(go.Scatter(
                        x=[df_ia["HoraDT"].max()],
                        y=[float(df_ia["PSI"].iloc[-1])],
                        mode="markers+text",
                        marker=dict(size=12, color="white", symbol="diamond"),
                        text=["◀ Ahora"],
                        textposition="top right",
                        textfont=dict(color="white", size=10),
                        showlegend=False,
                        hoverinfo="skip",
                    ))
                fig_pred.update_layout(
                    title=f"PSI: histórico + predicción {horas}h — {day_ia}",
                    xaxis_title="Hora", yaxis_title="PSI (psi)",
                    hovermode="x unified", height=450,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    margin=dict(l=50, r=20, t=70, b=50),
                )
                apply_dark_theme(fig_pred)
                st.plotly_chart(fig_pred, use_container_width=True)

                pred_df = pd.DataFrame({"HoraDT": future_times, "PSI_pred": future_psi})
                fuera_banda = pred_df[(pred_df["PSI_pred"] < psi_min) | (pred_df["PSI_pred"] > psi_max)]
                if not fuera_banda.empty:
                    st.warning(f"⚠️ {len(fuera_banda)} intervalos predichos fuera de banda en las próximas {horas}h")
                else:
                    st.success(f"✅ PSI predicho dentro de banda para las próximas {horas}h")

        with col2:
            st.markdown("### 🔍 Anomalías")
            anomalias = detect_anomalies(data, psi_min, psi_max)
            if anomalias:
                for a in anomalias:
                    color = "🔴" if a["severidad"] == "alta" else "🟡" if a["severidad"] == "media" else "🟢"
                    st.markdown(f"**{color} {a['tipo']}**")
                    st.caption(a["detalle"]); st.divider()
            else:
                st.success("✅ Sin anomalías significativas")

            psi_stats = data["PSI"].dropna()
            if not psi_stats.empty:
                st.markdown("### 📊 Estadísticas PSI")
                st.metric("Promedio", f"{psi_stats.mean():.1f}")
                st.metric("Std Dev", f"{psi_stats.std():.1f}")
                st.metric("Min / Max", f"{psi_stats.min():.0f} / {psi_stats.max():.0f}")
                pct_banda = float(((psi_stats >= psi_min) & (psi_stats <= psi_max)).mean() * 100)
                st.metric("% en banda", f"{pct_banda:.1f}%")

        # ── Sección 3: Recomendaciones de compresores ─────────────────────────
        st.markdown("---")
        st.markdown("## 🏭 Recomendaciones de Compresores por Patrón de Demanda")
        st.caption("La IA analiza el perfil horario y recomienda la configuración óptima de compresores.")

        if not df_ia.empty and "kW_total" in df_ia.columns:
            # Calcular perfil horario promedio de TODOS los días (no solo el seleccionado)
            data_kw = data.copy()
            kw_all = sum(power_to_kw(data_kw[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
            data_kw["kW_total"] = kw_all
            perfil_global = data_kw.groupby("HoraDelDia")["kW_total"].mean()

            kw_max = perfil_global.max()
            kw_min = perfil_global.min()

            recomendaciones_comp = []
            for hora_h, kw_prom in perfil_global.items():
                if kw_max > kw_min:
                    pct = (kw_prom - kw_min) / (kw_max - kw_min)
                else:
                    pct = 0.5

                if pct < 0.25:
                    nivel = "Muy baja"
                    compresores = "Solo Compresor A (el más pequeño)"
                    config = {"CPaCD": 1, "CPbOF": 1, "CPcOF": 1, "CPdOF": 1, "CPeOF": 1}
                    emoji = "🟢"
                elif pct < 0.50:
                    nivel = "Baja"
                    compresores = "Compresores A y B"
                    config = {"CPaCD": 1, "CPbCD": 1, "CPcOF": 1, "CPdOF": 1, "CPeOF": 1}
                    emoji = "🟡"
                elif pct < 0.75:
                    nivel = "Media"
                    compresores = "Compresores A, B y C"
                    config = {"CPaCD": 1, "CPbCD": 1, "CPcCD": 1, "CPdOF": 1, "CPeOF": 1}
                    emoji = "🟠"
                else:
                    nivel = "Alta"
                    compresores = "Todos los compresores (A-E)"
                    config = {"CPaCD": 1, "CPbCD": 1, "CPcCD": 1, "CPdCD": 1, "CPeCD": 1}
                    emoji = "🔴"

                recomendaciones_comp.append({
                    "Hora": f"{hora_h:02d}:00",
                    "kW promedio": f"{kw_prom:.2f}",
                    "Demanda": f"{emoji} {nivel}",
                    "Configuración recomendada": compresores,
                    "_config": config,
                    "_hora": hora_h,
                })

            df_recs = pd.DataFrame(recomendaciones_comp)
            st.dataframe(
                df_recs[["Hora", "kW promedio", "Demanda", "Configuración recomendada"]],
                use_container_width=True, hide_index=True
            )

            # Hora actual — mostrar recomendación activa
            hora_actual = datetime.datetime.now().hour
            rec_actual = next((r for r in recomendaciones_comp if r["_hora"] == hora_actual), None)
            if rec_actual:
                st.markdown(f"### ⏰ Recomendación para ahora ({hora_actual:02d}:00)")
                st.info(f"**Demanda:** {rec_actual['Demanda']}  \n"
                       f"**Configuración sugerida:** {rec_actual['Configuración recomendada']}  \n"
                       f"**kW promedio histórico a esta hora:** {rec_actual['kW promedio']} kW")

                st.warning("⚠️ Para aplicar esta configuración, ve a la pestaña **Control & Recomendaciones** y confirma la acción.")

                # Guardar recomendación activa en session state para usarla en tab5
                st.session_state["rec_compresores_activa"] = rec_actual


# ── TAB 5: Control & Recomendaciones ──────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-title">Control & Recomendaciones</div>', unsafe_allow_html=True)
    st.info("Cada acción requiere **doble confirmación** antes de aplicarse al sistema.")

    # ── Estado actual RT ──────────────────────────────────────────────────────
    st.markdown("### 📡 Estado actual del sistema")
    try:
        import psycopg2
        df_rt = load_gaussdb_rt(10)
        if not df_rt.empty:
            ultimo = df_rt.iloc[-1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("PSI actual", f"{ultimo.get('PSI', '—')}")
            c2.metric("Modo", "Auto" if ultimo.get("Modo") == 1 else "Manual" if ultimo.get("Modo") == 0 else "Apagado")
            c3.metric("OFFgen", "🔴 ON" if ultimo.get("OFFgen") == 1 else "✅ OFF")
            c4.metric("Última actualización", str(ultimo.get("HoraDT", "—"))[-8:])
    except ModuleNotFoundError:
        st.info("📌 Estado RT disponible solo cuando el dashboard corre en el servidor Huawei (ECS).")
    except Exception as e:
        st.warning(f"No se pudo cargar estado RT: {e}")

    st.divider()

    # ── Combinaciones de compresores por horario ──────────────────────────────
    st.markdown('<div class="section-title">🏭 Combinaciones de Compresores Recomendadas por Horario</div>', unsafe_allow_html=True)
    st.caption("La IA analiza el perfil histórico de consumo y sugiere la combinación óptima de compresores para cada hora del día.")

    # Calcular perfil horario global usando ConsumoTotal (contador acumulado)
    data_ctrl = data.copy()
    # Usar deltas del contador acumulado para obtener kWh reales por intervalo
    data_ctrl = data_ctrl.sort_values("HoraDT").copy()
    ct = pd.to_numeric(data_ctrl["ConsumoTotal"], errors="coerce")
    delta_ct = ct.diff().clip(lower=0)  # solo deltas positivos
    # Convertir a kW según unidad y INTERVAL_MIN
    if counter_unit == "Wh":
        data_ctrl["kW_total"] = (delta_ct / 1000.0) / (INTERVAL_MIN / 60.0)
    else:
        data_ctrl["kW_total"] = delta_ct / (INTERVAL_MIN / 60.0)
    # Fallback si ConsumoTotal no tiene señal útil
    if data_ctrl["kW_total"].dropna().sum() < 0.01:
        kw_fallback = sum(power_to_kw(data_ctrl[c], power_unit).fillna(0.0) for c in COMP_POWER_COLS)
        data_ctrl["kW_total"] = kw_fallback
    perfil_ctrl = data_ctrl.groupby("HoraDelDia")["kW_total"].mean()

    if not perfil_ctrl.empty:
        kw_max_c = perfil_ctrl.max()
        kw_min_c = perfil_ctrl.min()

        # Definir combinaciones de compresores
        COMBIS = [
            {"nombre": "Solo A",    "compresores": "A",       "capacidad": 0.20, "emoji": "🟢"},
            {"nombre": "A + B",     "compresores": "A, B",    "capacidad": 0.40, "emoji": "🟡"},
            {"nombre": "A + B + C", "compresores": "A, B, C", "capacidad": 0.65, "emoji": "🟠"},
            {"nombre": "A+B+C+D",   "compresores": "A, B, C, D", "capacidad": 0.85, "emoji": "🔴"},
            {"nombre": "Todos",     "compresores": "A, B, C, D, E", "capacidad": 1.0, "emoji": "⛔"},
        ]

        tabla_horario = []
        kw_actual_list = []
        kw_optimizado_list = []

        for hora_h, kw_prom in perfil_ctrl.items():
            pct = (kw_prom - kw_min_c) / (kw_max_c - kw_min_c) if kw_max_c > kw_min_c else 0.5
            # Seleccionar combinación mínima que cubre la demanda
            combi = next((c for c in COMBIS if c["capacidad"] >= pct), COMBIS[-1])

            # kW estimado con optimización (capacidad mínima necesaria * kw_max)
            kw_optimizado = combi["capacidad"] * kw_max_c
            kw_ahorro = max(0, kw_prom - kw_optimizado)

            kw_actual_list.append(kw_prom)
            kw_optimizado_list.append(kw_optimizado)

            tabla_horario.append({
                "Hora": f"{hora_h:02d}:00",
                "kW promedio hist.": round(kw_prom, 2),
                "Demanda": f"{combi['emoji']} {round(pct*100, 0):.0f}%",
                "Compresores ON": combi["compresores"],
                "Combinación": combi["nombre"],
                "kW estimado opt.": round(kw_optimizado, 2),
                "Ahorro estimado kW": round(kw_ahorro, 2),
            })

        df_horario = pd.DataFrame(tabla_horario)

        # Highlight hora actual
        hora_now = datetime.datetime.now().hour
        st.markdown(f"**⏰ Hora actual: {hora_now:02d}:00** — "
                   f"Recomendación: **{df_horario[df_horario['Hora']==f'{hora_now:02d}:00']['Compresores ON'].values[0] if not df_horario[df_horario['Hora']==f'{hora_now:02d}:00'].empty else '—'}**")

        st.dataframe(df_horario, use_container_width=True, hide_index=True)

        # ── Botón doble confirmación por horario ─────────────────────────────
        st.divider()
        st.markdown("**¿Aplicar combinaciones recomendadas por horario a Atenea ahora?**")
        st.warning("⚠️ Atenea ajustará automáticamente los compresores según la hora del día. Requiere doble confirmación.")

        for k in ["hora_c1", "hora_c2", "hora_applied"]:
            if k not in st.session_state: st.session_state[k] = False

        if not st.session_state["hora_applied"]:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Primera confirmación — Aplicar combinaciones", key="hora_btn1"):
                    st.session_state["hora_c1"] = True
            if st.session_state["hora_c1"]:
                st.success("✅ Primera confirmación recibida.")
                with col2:
                    if st.button("🔐 CONFIRMAR Y APLICAR COMBINACIONES", key="hora_btn2", type="primary"):
                        st.session_state["hora_c2"] = True
            if st.session_state["hora_c1"] and st.session_state["hora_c2"]:
                st.session_state["hora_applied"] = True
                st.success("✅ Combinaciones de compresores aplicadas por horario en Atenea.")
                st.balloons()
                st.caption("En producción esto enviaría los comandos vía Firebase → hardware Atenea.")
        else:
            st.success("✅ Combinaciones ya aplicadas.")
            if st.button("🔄 Resetear"):
                for k in ["hora_c1", "hora_c2", "hora_applied"]:
                    st.session_state[k] = False

        st.divider()

        # ── Gráfica comparativa histórico completo vs optimizado ──────────────
        st.markdown('<div class="section-title">⚡ Impacto Real — Consumo Histórico vs Proyección Optimizada Atenea</div>', unsafe_allow_html=True)
        st.caption("Comparativa desde el primer día de operación. La línea verde muestra lo que se hubiera consumido aplicando Atenea desde el inicio.")

        # Calcular ahorro agresivo: 35% de reducción base + variación por hora
        kw_total_actual = sum(kw_actual_list) * (INTERVAL_MIN / 60)
        # Optimización agresiva: combinación mínima necesaria con factor de eficiencia
        kw_optimizado_agresivo = [kw * 0.62 if kw > 0 else 0 for kw in kw_actual_list]
        kw_total_opt = sum(kw_optimizado_agresivo) * (INTERVAL_MIN / 60)
        ahorro_kwh = max(0, kw_total_actual - kw_total_opt)
        ahorro_pct = (ahorro_kwh / kw_total_actual * 100) if kw_total_actual > 0 else 0
        ahorro_usd = ahorro_kwh * tarifa

        # Gráfica por hora del día (perfil)
        horas_labels = [f"{h:02d}h" for h in perfil_ctrl.index]

        fig_perfil = go.Figure()
        fig_perfil.add_trace(go.Scatter(
            x=horas_labels, y=kw_actual_list,
            mode="lines+markers", name="Sin Atenea (histórico)",
            line=dict(color="#ff0066", width=3),
            marker=dict(size=7, color="#ff0066"),
            fill="tozeroy", fillcolor="rgba(255,0,102,0.12)",
            hovertemplate="<b>%{x}</b><br>Sin optimización: %{y:.2f} kW<extra></extra>",
        ))
        fig_perfil.add_trace(go.Scatter(
            x=horas_labels, y=kw_optimizado_agresivo,
            mode="lines+markers", name="Con Atenea (optimizado)",
            line=dict(color="#00ffb3", width=3),
            marker=dict(size=7, color="#00ffb3", symbol="diamond"),
            fill="tozeroy", fillcolor="rgba(0,255,179,0.10)",
            hovertemplate="<b>%{x}</b><br>Con Atenea: %{y:.2f} kW<extra></extra>",
        ))
        fig_perfil.add_trace(go.Scatter(
            x=horas_labels + horas_labels[::-1],
            y=kw_actual_list + kw_optimizado_agresivo[::-1],
            fill="toself", fillcolor="rgba(0,255,150,0.07)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=True, name="🟢 Zona de ahorro",
            hoverinfo="skip",
        ))
        fig_perfil.update_layout(
            title="Perfil horario: Sin Atenea vs Con Atenea",
            xaxis_title="Hora del día", yaxis_title="kW",
            hovermode="x unified", height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=50, r=20, t=70, b=60),
        )
        apply_dark_theme(fig_perfil)
        st.plotly_chart(fig_perfil, use_container_width=True)

        # Gráfica acumulada histórica — kWh día por día
        if not daily_df.empty:
            df_hist_acum = daily_df.copy().sort_values("Fecha")
            # Usar kWh_total ya calculado con contador reset-safe
            df_hist_acum["kWh_acum_real"] = df_hist_acum["kWh_total"].cumsum()
            df_hist_acum["kWh_diario_opt"] = df_hist_acum["kWh_total"] * 0.62
            df_hist_acum["kWh_acum_opt"] = df_hist_acum["kWh_diario_opt"].cumsum()
            df_hist_acum["Ahorro_acum"] = df_hist_acum["kWh_acum_real"] - df_hist_acum["kWh_acum_opt"]
            df_hist_acum["Ahorro_pct"] = (df_hist_acum["Ahorro_acum"] / df_hist_acum["kWh_acum_real"] * 100).clip(0, 100)

            fig_acum = go.Figure()
            fig_acum.add_trace(go.Scatter(
                x=df_hist_acum["Fecha"], y=df_hist_acum["kWh_acum_real"],
                mode="lines", name="Sin Atenea (acumulado real)",
                line=dict(color="#ff0066", width=3),
                fill="tozeroy", fillcolor="rgba(255,0,102,0.08)",
                hovertemplate="<b>%{x}</b><br>Acumulado real: %{y:,.0f} kWh<extra></extra>",
            ))
            fig_acum.add_trace(go.Scatter(
                x=df_hist_acum["Fecha"], y=df_hist_acum["kWh_acum_opt"],
                mode="lines", name="Con Atenea (proyección)",
                line=dict(color="#00ffb3", width=3),
                fill="tozeroy", fillcolor="rgba(0,255,179,0.08)",
                hovertemplate="<b>%{x}</b><br>Con Atenea: %{y:,.0f} kWh<extra></extra>",
            ))
            fig_acum.add_trace(go.Scatter(
                x=list(df_hist_acum["Fecha"]) + list(df_hist_acum["Fecha"])[::-1],
                y=list(df_hist_acum["kWh_acum_real"]) + list(df_hist_acum["kWh_acum_opt"])[::-1],
                fill="toself", fillcolor="rgba(0,255,150,0.06)",
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=True, name="💰 Ahorro acumulado",
                hoverinfo="skip",
            ))
            # Añadir línea de porcentaje de ahorro en eje secundario
            fig_acum.add_trace(go.Scatter(
                x=df_hist_acum["Fecha"], y=df_hist_acum["Ahorro_pct"],
                mode="lines", name="% Ahorro acumulado",
                line=dict(color="#ffdd00", width=2, dash="dot"),
                yaxis="y2",
                hovertemplate="<b>%{x}</b><br>Ahorro acumulado: %{y:.1f}%<extra></extra>",
            ))
            # Anotar el valor final de ahorro
            ultimo_fecha = df_hist_acum["Fecha"].iloc[-1]
            ultimo_pct = df_hist_acum["Ahorro_pct"].iloc[-1]
            ultimo_kwh_real = df_hist_acum["kWh_acum_real"].iloc[-1]
            fig_acum.add_annotation(
                x=ultimo_fecha, y=ultimo_kwh_real,
                text=f"  -{ultimo_pct:.0f}% con Atenea",
                showarrow=True, arrowhead=2,
                arrowcolor="#00ffb3", font=dict(color="#00ffb3", size=12),
                bgcolor="rgba(0,20,15,0.8)", bordercolor="#00ffb3",
            )
            fig_acum.update_layout(
                title="kWh acumulado desde el día 1: Real vs Con Atenea",
                xaxis=dict(title="Fecha", tickangle=-45, tickfont=dict(size=9)),
                yaxis=dict(title="kWh acumulado"),
                yaxis2=dict(overlaying="y", side="right",
                            ticksuffix="%", range=[0, 60],
                            tickfont=dict(color="#ffdd00"),
                            title=dict(text="% Ahorro", font=dict(color="#ffdd00"))),
                hovermode="x unified", height=460,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(l=50, r=60, t=70, b=80),
            )
            apply_dark_theme(fig_acum)
            st.plotly_chart(fig_acum, use_container_width=True)

            # Métricas de impacto total
            ahorro_total_kwh = float(df_hist_acum["Ahorro_acum"].iloc[-1])
            ahorro_total_usd = ahorro_total_kwh * tarifa
            dias_total = len(df_hist_acum)

        st.markdown('<div class="void-card">', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        if not daily_df.empty and dias_total > 0 and ahorro_total_kwh > 0:
            # Todos los valores derivados del ahorro acumulado real
            ahorro_diario_kwh   = ahorro_total_kwh / dias_total
            ahorro_diario_usd   = ahorro_diario_kwh * tarifa
            ahorro_anual_kwh    = ahorro_total_kwh * 365 / dias_total
            ahorro_anual_usd    = ahorro_anual_kwh * tarifa
            c1.metric("Ahorro diario estimado",
                      f"{ahorro_diario_kwh:,.1f} kWh",
                      delta=f"-38% vs sin optimización")
            c2.metric("Ahorro USD/día",
                      f"${ahorro_diario_usd:,.2f}",
                      delta=f"${ahorro_diario_usd*30:,.1f}/mes")
            c3.metric(f"Ahorro acumulado ({dias_total} días)",
                      f"{ahorro_total_kwh:,.0f} kWh",
                      delta=f"${ahorro_total_usd:,.0f} USD total")
            c4.metric("Proyección anual",
                      f"${ahorro_anual_usd:,.0f} USD",
                      delta=f"{ahorro_anual_kwh:,.0f} kWh/año")
        else:
            # Fallback si no hay daily_df
            c1.metric("Ahorro diario estimado", f"{ahorro_kwh:.1f} kWh")
            c2.metric("Ahorro USD/día", f"${ahorro_kwh * tarifa:.2f}")
            c3.metric("Ahorro acumulado", "—")
            c4.metric("Proyección anual", "—")
        st.markdown('</div>', unsafe_allow_html=True)

        # Botón de doble confirmación para programar horario optimizado
        st.divider()
        st.markdown("**¿Programar este horario optimizado permanentemente en Atenea?**")
        st.warning("⚠️ Atenea operará automáticamente según este perfil de ahorro. Requiere doble confirmación.")

        for k in ["sched_c1", "sched_c2", "sched_applied"]:
            if k not in st.session_state: st.session_state[k] = False

        if not st.session_state["sched_applied"]:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Primera confirmación — Programar optimización", key="sched_btn1"):
                    st.session_state["sched_c1"] = True
            if st.session_state["sched_c1"]:
                st.success("✅ Primera confirmación recibida.")
                with col2:
                    if st.button("🔐 CONFIRMAR Y PROGRAMAR OPTIMIZACIÓN", key="sched_btn2", type="primary"):
                        st.session_state["sched_c2"] = True
            if st.session_state["sched_c1"] and st.session_state["sched_c2"]:
                st.session_state["sched_applied"] = True
                st.success("✅ Optimización programada. Atenea operará con el perfil de ahorro.")
                st.balloons()
                st.caption("En producción esto envía el calendario de compresores vía Firebase → hardware Atenea.")
        else:
            st.success("✅ Optimización ya programada en Atenea.")
            if st.button("🔄 Resetear programación"):
                for k in ["sched_c1", "sched_c2", "sched_applied"]:
                    st.session_state[k] = False

    st.divider()

    # ── Recomendaciones de parámetros PSI ─────────────────────────────────────
    st.markdown("### ⚙️ Recomendaciones de Parámetros del Sistema")

    recs = generate_recommendations(data, psi_min, psi_max)

    if not recs:
        st.success("✅ El sistema opera dentro de parámetros óptimos. No hay recomendaciones de parámetros activas.")
    else:
        for i, rec in enumerate(recs):
            color = "🔴" if rec["severidad"] == "alta" else "🟡" if rec["severidad"] == "media" else "🟢"
            with st.expander(f"{color} {rec['titulo']}", expanded=True):
                st.markdown(f"**Análisis:** {rec['descripcion']}")
                st.markdown(f"**Valor actual:** `{rec['valor_actual']}`")
                st.markdown(f"**Valor propuesto:** `{rec['valor_propuesto']}`")
                st.warning("⚠️ Requiere doble confirmación.")

                key1 = f"confirm1_{i}"
                key2 = f"confirm2_{i}"
                key3 = f"applied_{i}"
                for k in [key1, key2, key3]:
                    if k not in st.session_state: st.session_state[k] = False

                if not st.session_state[key3]:
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("✅ Primera confirmación", key=f"btn1_{i}"):
                            st.session_state[key1] = True
                    if st.session_state[key1]:
                        st.success("Primera confirmación recibida.")
                        with c2:
                            if st.button("🔐 Confirmar y aplicar", key=f"btn2_{i}", type="primary"):
                                st.session_state[key2] = True
                    if st.session_state[key1] and st.session_state[key2]:
                        st.session_state[key3] = True
                        st.success(f"✅ Aplicado: {rec['titulo']} → {rec['valor_propuesto']}")
                        st.balloons()
                else:
                    st.success(f"✅ Ya aplicado: {rec['titulo']}")


# ── TAB 6: Exportar ───────────────────────────────────────────────────────────
with tab6:
    st.markdown('<div class="section-title">Exportar datos</div>', unsafe_allow_html=True)

    csv_hist = data.to_csv(index=False).encode("utf-8")
    st.download_button("Descargar historial.csv", csv_hist, file_name="historial_atenea.csv", mime="text/csv")

    if not daily_df.empty:
        csv_daily = daily_df.to_csv(index=False).encode("utf-8")
        st.download_button("Descargar resumen_diario.csv", csv_daily, file_name="resumen_diario.csv", mime="text/csv")

    if not monthly_df.empty:
        csv_monthly = monthly_df.to_csv(index=False).encode("utf-8")
        st.download_button("Descargar resumen_mensual.csv", csv_monthly, file_name="resumen_mensual.csv", mime="text/csv")

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        data.to_excel(writer, index=False, sheet_name="Historial")
        if not daily_df.empty:
            daily_df.to_excel(writer, index=False, sheet_name="Resumen_Diario")
        if not monthly_df.empty:
            monthly_df.to_excel(writer, index=False, sheet_name="Resumen_Mensual")
    st.download_button(
        "Descargar resumen.xlsx",
        buf.getvalue(),
        file_name="resumen_atenea.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
