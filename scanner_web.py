import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── CONFIGURACION DE PAGINA ────────────────────────────────
st.set_page_config(
    page_title="Scanner Financiero",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CSS PERSONALIZADO ──────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; }

    h1 { color: #00d4ff !important; }
    h2, h3 { color: #f7c948 !important; }

    .metric-card {
        background-color: #1a1f2e;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .metric-number {
        font-size: 2.5em;
        font-weight: bold;
    }
    .metric-label {
        color: #8890a0;
        font-size: 0.85em;
    }
    .senal-fuerte   { color: #98c379; font-weight: bold; }
    .senal-impulso  { color: #f7c948; font-weight: bold; }
    .senal-rsi      { color: #e06c75; font-weight: bold; }
    .senal-ninguna  { color: #8890a0; }

    .reglas-box {
        background-color: #161b22;
        border-radius: 8px;
        padding: 10px 15px;
        color: #8890a0;
        font-size: 0.85em;
        margin-bottom: 15px;
    }
    div[data-testid="stDataFrame"] {
        background-color: #161b22;
    }
    .stButton > button {
        background-color: #1e6e3a;
        color: white;
        font-size: 1.1em;
        font-weight: bold;
        height: 55px;
        width: 100%;
        border-radius: 10px;
        border: none;
    }
    .stButton > button:hover {
        background-color: #165a2f;
    }
</style>
""", unsafe_allow_html=True)

# ── ACTIVOS ────────────────────────────────────────────────
ACTIVOS = {
    "Acciones USA": [
        "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA",
        "JPM","BAC","XOM","JNJ","WMT","V","MA","UNH"
    ],
    "ETFs": [
        # ── RENTA VARIABLE USA ─────────────────────────────
        "SPY",   # SPDR S&P 500 — el más líquido del mundo
        "QQQ",   # Invesco Nasdaq 100
        "IVV",   # iShares S&P 500
        "VOO",   # Vanguard S&P 500
        "VTI",   # Vanguard Total Market
        "IWM",   # iShares Russell 2000 (small caps)
        "DIA",   # SPDR Dow Jones Industrial
        "VUG",   # Vanguard Growth
        "VTV",   # Vanguard Value
        "IJH",   # iShares S&P MidCap 400
        # ── SECTORES USA ───────────────────────────────────
        "XLF",   # Financiero
        "XLK",   # Tecnología
        "XLE",   # Energía
        "XLV",   # Salud
        "XLI",   # Industrial
        "XLY",   # Consumo discrecional
        "XLP",   # Consumo básico
        "XLU",   # Utilities
        "XLB",   # Materiales
        "XLRE",  # Real Estate
        # ── RENTA FIJA ─────────────────────────────────────
        "TLT",   # iShares Bonos 20+ años
        "HYG",   # iShares High Yield
        "LQD",   # iShares Investment Grade
        "SHY",   # iShares Bonos 1-3 años
        "IEF",   # iShares Bonos 7-10 años
        # ── MATERIAS PRIMAS ────────────────────────────────
        "GLD",   # SPDR Gold Trust
        "SLV",   # iShares Silver Trust
        "IAU",   # iShares Gold Trust
        "USO",   # United States Oil Fund
        "UNG",   # United States Natural Gas
        # ── INTERNACIONALES ────────────────────────────────
        "EEM",   # iShares Mercados Emergentes
        "EFA",   # iShares MSCI EAFE (Europa/Asia)
        "VEA",   # Vanguard Developed Markets
        "FXI",   # iShares China Large Cap
        "EWJ",   # iShares Japan
        "EWZ",   # iShares Brazil
        # ── TEMÁTICOS ─────────────────────────────────────
        "ARKK",  # ARK Innovation
        "ARKW",  # ARK Next Generation Internet
        "SOXX",  # iShares Semiconductores
        "VNQ",   # Vanguard Real Estate
        "IBIT",  # iShares Bitcoin ETF
    ],
    "Cripto": [
        "BTC-USD","ETH-USD","BNB-USD","SOL-USD","XRP-USD",
        "ADA-USD","AVAX-USD","DOT-USD","LINK-USD","MATIC-USD"
    ]
}


# ── MOTOR DE INDICADORES ───────────────────────────────────
def calcular_rsi(serie, periodo=14):
    delta    = serie.diff()
    ganancia = delta.clip(lower=0)
    perdida  = (-delta).clip(lower=0)
    avg_g    = ganancia.ewm(com=periodo - 1, min_periods=periodo).mean()
    avg_p    = perdida.ewm(com=periodo - 1, min_periods=periodo).mean()
    rs       = avg_g / avg_p
    return 100 - (100 / (1 + rs))

def calcular_ema(serie, periodo):
    return serie.ewm(span=periodo, adjust=False).mean()

def calcular_ppo(serie, rapida=12, lenta=26, senal=9):
    ema_r     = calcular_ema(serie, rapida)
    ema_l     = calcular_ema(serie, lenta)
    ppo_linea = ((ema_r - ema_l) / ema_l) * 100
    ppo_senal = calcular_ema(ppo_linea, senal)
    return ppo_linea, ppo_senal

def calcular_sma(serie, periodo=200):
    return serie.rolling(window=periodo).mean()

def analizar(ticker):
    try:
        datos = yf.download(ticker, period="5y", interval="1wk",
                            progress=False, auto_adjust=True)
        if datos is None or len(datos) < 50:
            return None

        cierre = datos["Close"].squeeze()

        rsi            = calcular_rsi(cierre)
        sma200         = calcular_sma(cierre, 200)
        ppo_l, ppo_s   = calcular_ppo(cierre)

        rsi_actual    = float(rsi.iloc[-1])
        sma200_actual = float(sma200.iloc[-1]) if not pd.isna(sma200.iloc[-1]) else None
        precio_actual = float(cierre.iloc[-1])
        ppo_actual    = float(ppo_l.iloc[-1])
        ppo_anterior  = float(ppo_l.iloc[-2])
        ppo_s_actual  = float(ppo_s.iloc[-1])
        ppo_s_ant     = float(ppo_s.iloc[-2])

        sobre_sma200     = sma200_actual is not None and precio_actual > sma200_actual
        rsi_sobrevendido = rsi_actual < 30
        ppo_cruza_cero   = ppo_anterior <= 0 and ppo_actual > 0
        ppo_cruza_senal  = ppo_anterior <= ppo_s_ant and ppo_actual > ppo_s_actual

        if rsi_sobrevendido and (ppo_cruza_cero or ppo_cruza_senal):
            tipo_senal = "COMPRA FUERTE"
        elif (not rsi_sobrevendido) and (ppo_cruza_cero or ppo_cruza_senal):
            tipo_senal = "IMPULSO ALCISTA"
        elif rsi_sobrevendido and not (ppo_cruza_cero or ppo_cruza_senal):
            tipo_senal = "OPORTUNIDAD RSI"
        else:
            tipo_senal = None

        return {
            "Categoria"     : "",
            "Ticker"        : ticker,
            "Precio"        : round(precio_actual, 2),
            "RSI(14)"       : round(rsi_actual, 2),
            "PPO"           : round(ppo_actual, 4),
            "PPO Senal"     : round(ppo_s_actual, 4),
            "SMA200"        : round(sma200_actual, 2) if sma200_actual else None,
            "Pos.SMA200"    : "ARRIBA" if sobre_sma200 else "ABAJO",
            "PPO Cero"      : "SI" if ppo_cruza_cero  else "—",
            "PPO Senal X"   : "SI" if ppo_cruza_senal else "—",
            "SENAL"         : tipo_senal if tipo_senal else "Sin senal",
            "_tipo"         : tipo_senal,
            "_rsi"          : rsi_actual,
        }
    except Exception:
        return None


# ── UI PRINCIPAL ───────────────────────────────────────────
st.markdown("# 📊 Scanner Financiero")
st.markdown("**RSI(14) + PPO + SMA(200) — Temporalidad Semanal**")

st.markdown("""
<div class="reglas-box">
RSI &lt; 30 = OPORTUNIDAD (barato) &nbsp;|&nbsp;
PPO cruza CERO = Tendencia alcista estructural &nbsp;|&nbsp;
PPO linea &gt; señal = Impulso alcista &nbsp;|&nbsp;
RSI &lt; 30 + Cruce PPO = COMPRA FUERTE
</div>
""", unsafe_allow_html=True)

# ── FILTROS ────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    filtro_senal = st.selectbox(
        "Filtrar por señal",
        ["TODAS", "COMPRA FUERTE", "IMPULSO ALCISTA", "OPORTUNIDAD RSI"]
    )

with col2:
    filtro_cat = st.selectbox(
        "Filtrar por categoria",
        ["TODAS"] + list(ACTIVOS.keys())
    )

# ── BOTON ESCANEAR ─────────────────────────────────────────
escanear = st.button("ESCANEAR AHORA")

if escanear:
    lista = [(cat, t) for cat, tickers in ACTIVOS.items() for t in tickers]
    total = len(lista)

    resultados = []
    progress_bar = st.progress(0, text="Iniciando escaneo...")

    for i, (cat, ticker) in enumerate(lista):
        progress_bar.progress(
            (i + 1) / total,
            text=f"Analizando {ticker}  ({i+1}/{total})..."
        )
        res = analizar(ticker)
        if res:
            res["Categoria"] = cat
            resultados.append(res)

    progress_bar.progress(1.0, text="Escaneo completado")
    st.session_state["resultados"] = resultados
    st.session_state["hora"]       = datetime.now().strftime("%d/%m/%Y  %H:%M:%S")

# ── MOSTRAR RESULTADOS ─────────────────────────────────────
if "resultados" in st.session_state:
    resultados = st.session_state["resultados"]

    fuerte  = sum(1 for r in resultados if r["_tipo"] == "COMPRA FUERTE")
    impulso = sum(1 for r in resultados if r["_tipo"] == "IMPULSO ALCISTA")
    rsi_op  = sum(1 for r in resultados if r["_tipo"] == "OPORTUNIDAD RSI")
    total_r = len(resultados)

    # Tarjetas resumen
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("⭐ Compra Fuerte",    fuerte)
    c2.metric("🟡 Impulso Alcista",  impulso)
    c3.metric("🔴 Oportunidad RSI",  rsi_op)
    c4.metric("📊 Total Analizados", total_r)

    st.caption(f"Ultima consulta: {st.session_state['hora']}")
    st.markdown("---")

    # Aplicar filtros
    filtrado = list(resultados)

    if filtro_senal != "TODAS":
        filtrado = [r for r in filtrado if r["_tipo"] == filtro_senal]

    if filtro_cat != "TODAS":
        filtrado = [r for r in filtrado if r["Categoria"] == filtro_cat]

    orden = {"COMPRA FUERTE": 0, "IMPULSO ALCISTA": 1, "OPORTUNIDAD RSI": 2}
    filtrado.sort(key=lambda x: (orden.get(x["_tipo"], 9), x["_rsi"]))

    if not filtrado:
        st.warning("No hay activos que cumplan los criterios seleccionados.")
    else:
        st.markdown(f"### Resultados — {len(filtrado)} activos")

        # Preparar dataframe
        cols_mostrar = ["Categoria","Ticker","Precio","RSI(14)","PPO",
                        "PPO Senal","SMA200","Pos.SMA200","PPO Cero","PPO Senal X","SENAL"]
        df = pd.DataFrame(filtrado)[cols_mostrar]

        # Colorear segun señal
        def colorear(row):
            senal = row["SENAL"]
            if senal == "COMPRA FUERTE":
                return ["background-color: #1e3a1e"] * len(row)
            elif senal == "IMPULSO ALCISTA":
                return ["background-color: #1e2a1a"] * len(row)
            elif senal == "OPORTUNIDAD RSI":
                return ["background-color: #2a1a1a"] * len(row)
            else:
                return [""] * len(row)

        st.dataframe(
            df.style.apply(colorear, axis=1),
            use_container_width=True,
            hide_index=True,
            height=600
        )

        # Boton exportar
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Descargar resultados CSV",
            data=csv,
            file_name=f"scanner_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )