"""
app.py
================================================================
Florida Bebidas · Distribucion Nacional · CVRP Provincia de Cartago
Curso II-1122 · Clase 12 · Flujos de Redes · UCR Sede Alajuela

App de Streamlit que resuelve el problema de ruteo de vehiculos
con capacidad (CVRP, con entregas divididas) para los 8 cantones
de Cartago, minimizando los kilometros totales recorridos por la
flota de camiones de 24 pallets.

Restricciones del modelo:
  - Camion entra - Camion sale = 0           (conservacion de flujo)
  - Entradas - Salidas = Demanda del canton  (balance de carga, Big-M)
  - Big-M acota cuantos camiones salen del CD
  - Capacidad maxima por camion = 24 pallets (entregas divididas si
    la demanda de un canton supera la capacidad)
================================================================
"""

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from solver_cvrp import build_dist_dict, solve_cvrp

# ==================================================================
# CONFIGURACION GENERAL DE LA PAGINA
# ==================================================================
st.set_page_config(
    page_title="Florida Bebidas · CVRP Cartago",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#1F3864"
ACCENT = "#C99A1F"
GREEN = "#2E7D32"
RED = "#C0392B"
LIGHT_BG = "#EAF1FB"

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #F7F9FC; }}

    .main-header {{
        background: linear-gradient(135deg, {PRIMARY} 0%, #2A4A7F 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(31,56,100,0.25);
    }}
    .main-header h1 {{
        margin: 0; font-size: 1.9rem; font-weight: 800; letter-spacing: 0.5px;
    }}
    .main-header p {{ margin: 0.35rem 0 0 0; font-size: 1.0rem; opacity: 0.92; }}

    .badge {{
        display: inline-block;
        background-color: {ACCENT};
        color: {PRIMARY};
        font-weight: 700;
        font-size: 0.72rem;
        letter-spacing: 1.5px;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
    }}

    .section-card {{
        background-color: white;
        border-radius: 14px;
        padding: 1.5rem 1.7rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        border: 1px solid #E3E9F2;
        margin-bottom: 1.4rem;
    }}
    .section-title {{
        font-size: 1.25rem;
        font-weight: 800;
        color: {PRIMARY};
        margin-bottom: 0.2rem;
    }}
    .section-sub {{
        color: #5A6B85;
        font-size: 0.92rem;
        margin-bottom: 1rem;
    }}

    .kpi-row {{ display: flex; gap: 0.8rem; flex-wrap: wrap; margin-bottom: 1rem; }}
    .kpi-box {{
        flex: 1;
        min-width: 140px;
        background-color: {LIGHT_BG};
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
        border: 1px solid #D6E2F5;
    }}
    .kpi-value {{ font-size: 1.7rem; font-weight: 800; color: {PRIMARY}; }}
    .kpi-label {{
        font-size: 0.78rem; color: #5A6B85; text-transform: uppercase;
        letter-spacing: 1px; font-weight: 600;
    }}

    .footer-note {{
        text-align: center; color: #8A97AC; font-size: 0.8rem;
        margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid #E3E9F2;
    }}

    div[data-testid="stExpander"] {{
        border-radius: 12px; border: 1px solid #E3E9F2; background-color: white;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================================================
# HEADER
# ==================================================================
st.markdown(
    """
    <div class="main-header">
        <span class="badge">CVRP · Bloque 03 · Trabajo Grupal</span>
        <h1>🚚 Distribución Nacional Florida Bebidas — Provincia de Cartago</h1>
        <p>Ruteo óptimo de camiones (24 pallets) desde el CD de Cartago hacia los 8 cantones,
        minimizando los kilómetros totales recorridos por la flota (con entregas divididas
        cuando la demanda de un cantón supera la capacidad de un camión).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================================================================
# DATOS BASE (Caso original — Cartago)
# ==================================================================
CANTONES = {
    1: "Cartago",
    2: "Paraíso",
    3: "La Unión",
    4: "Jiménez",
    5: "Turrialba",
    6: "Alvarado",
    7: "Oreamuno",
    8: "El Guarco",
}

DEMANDA_PRODUCTOS_BASE = pd.DataFrame(
    {
        "nodo": [1, 2, 3, 4, 5, 6, 7, 8],
        "Cantón": [CANTONES[i] for i in range(1, 9)],
        "Imperial": [62, 24, 37, 7, 31, 6, 18, 17],
        "Pilsen": [31, 12, 19, 4, 15, 3, 9, 9],
        "Tropical": [31, 12, 19, 4, 15, 3, 9, 9],
    }
)
DEMANDA_PRODUCTOS_BASE["Demanda total"] = (
    DEMANDA_PRODUCTOS_BASE["Imperial"]
    + DEMANDA_PRODUCTOS_BASE["Pilsen"]
    + DEMANDA_PRODUCTOS_BASE["Tropical"]
)

DIST_MATRIX_BASE = pd.DataFrame(
    [
        [0, 0, 9, 10, 34, 34, 20, 6, 6],
        [0, 0, 9, 10, 34, 34, 20, 6, 6],
        [9, 9, 0, 19, 26, 28, 13, 7, 12],
        [10, 10, 19, 0, 45, 43, 29, 14, 11],
        [34, 34, 26, 45, 0, 20, 21, 31, 37],
        [34, 34, 28, 43, 20, 0, 15, 29, 40],
        [20, 20, 13, 29, 21, 15, 0, 14, 25],
        [6, 6, 7, 14, 31, 29, 14, 0, 12],
        [6, 6, 12, 11, 37, 40, 25, 12, 0],
    ],
    index=range(0, 9),
    columns=range(0, 9),
)

COORDS = {
    0: (9.8644, -83.9194, "CD Cartago (depósito)"),
    1: (9.8644, -83.9194, "Cartago"),
    2: (9.8378, -83.8625, "Paraíso"),
    3: (9.9167, -84.0167, "La Unión"),
    4: (9.8000, -83.7833, "Jiménez"),
    5: (9.9020, -83.6711, "Turrialba"),
    6: (9.8956, -83.7794, "Alvarado"),
    7: (9.8961, -83.8500, "Oreamuno"),
    8: (9.7833, -83.9333, "El Guarco"),
}

CAPACIDAD_DEFAULT = 24  # pallets

ROUTE_COLORS = [
    "#C0392B", "#1F77B4", "#2E7D32", "#8E44AD",
    "#D68910", "#16A085", "#E67E22", "#34495E",
    "#7F8C8D", "#2980B9", "#A93226", "#27AE60",
]

# ==================================================================
# FUNCIONES AUXILIARES
# ==================================================================
def total_demand_from_products(df_prod: pd.DataFrame) -> dict[int, float]:
    return {
        int(row["nodo"]): float(row["Imperial"] + row["Pilsen"] + row["Tropical"])
        for _, row in df_prod.iterrows()
    }


def run_solver(demand: dict[int, float], dist_df: pd.DataFrame, capacity: float):
    dist_dict = build_dist_dict(dist_df)
    return solve_cvrp(demand, dist_dict, capacity=capacity, time_limit_s=30)


def routes_table(result, cantones_map: dict[int, str], capacity: float) -> pd.DataFrame:
    """Tabla detallada: 1 fila por camion/viaje, mostrando ruta y carga."""
    rows = []
    for idx, (route_real, load, km) in enumerate(
        zip(result.routes_real, result.route_loads, result.route_km), start=1
    ):
        nombres = " → ".join(
            "CD" if n == 0 else cantones_map.get(n, str(n)) for n in route_real
        )
        cantones_visitados = [cantones_map.get(n, str(n)) for n in route_real if n != 0]
        rows.append(
            {
                "Camión / Viaje": f"Camión {idx}",
                "Ruta (CD → cantones → CD)": nombres,
                "Cantones visitados": ", ".join(dict.fromkeys(cantones_visitados)),
                "Carga (pallets)": round(load, 1),
                "% capacidad": f"{load / capacity * 100:.0f}%" if capacity else "-",
                "Distancia (km)": round(km, 1),
            }
        )
    return pd.DataFrame(rows)


def draw_map(result, cantones_map: dict[int, str], coords: dict[int, tuple]):
    center = coords[0][:2]
    m = folium.Map(location=center, zoom_start=10, tiles="CartoDB positron")

    folium.Marker(
        location=coords[0][:2],
        popup="CD Cartago (depósito)",
        tooltip="Centro de Distribución",
        icon=folium.Icon(color="darkblue", icon="industry", prefix="fa"),
    ).add_to(m)

    for nodo, (lat, lon, nombre) in coords.items():
        if nodo == 0:
            continue
        folium.CircleMarker(
            location=(lat, lon),
            radius=7,
            popup=nombre,
            tooltip=nombre,
            color=PRIMARY,
            fill=True,
            fill_color="#FFFFFF",
            fill_opacity=1,
            weight=2,
        ).add_to(m)
        folium.map.Marker(
            (lat, lon),
            icon=folium.DivIcon(
                html=f'<div style="font-size:11px;font-weight:700;color:{PRIMARY};'
                f'transform:translate(8px,-6px);white-space:nowrap;">{nombre}</div>'
            ),
        ).add_to(m)

    # Dibujar cada ruta (en rojo, las "mejores rutas" del CVRP)
    for idx, route_real in enumerate(result.routes_real):
        points = [coords[n][:2] for n in route_real]
        folium.PolyLine(
            points,
            color="#E60000",
            weight=4.5,
            opacity=0.8,
            tooltip=f"Camión {idx + 1} · {result.route_loads[idx]:.0f} pallets",
        ).add_to(m)

    return m


def plot_load_chart(result, capacity: float):
    fig = go.Figure()
    n = len(result.route_loads)
    for idx, load in enumerate(result.route_loads, start=1):
        fig.add_trace(
            go.Bar(
                x=[f"Camión {idx}"],
                y=[load],
                marker_color=ROUTE_COLORS[(idx - 1) % len(ROUTE_COLORS)],
                text=[f"{load:.1f}"],
                textposition="outside",
                showlegend=False,
            )
        )
    fig.add_hline(
        y=capacity,
        line_dash="dash",
        line_color=RED,
        annotation_text=f"Capacidad máxima ({capacity:.0f} pallets)",
        annotation_position="top left",
    )
    fig.update_layout(
        title="Carga por camión vs. capacidad máxima",
        yaxis_title="Pallets",
        plot_bgcolor="white",
        height=380,
        margin=dict(t=60, b=20),
    )
    return fig


def show_results(result, capacity: float, map_key: str, chart_key: str):
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-box"><div class="kpi-value">{result.objective_km:.1f} km</div>'
            f'<div class="kpi-label">Distancia total</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-box"><div class="kpi-value">{result.n_vehicles}</div>'
            f'<div class="kpi-label">Camiones / viajes</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-box"><div class="kpi-value">{sum(result.route_loads):.0f}</div>'
            f'<div class="kpi-label">Pallets transportados</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        estado = {"Optimal": "Óptimo ✅", "Infeasible": "Infactible ❌"}.get(result.status, result.status)
        st.markdown(
            f'<div class="kpi-box"><div class="kpi-value" style="font-size:1.2rem;">{estado}</div>'
            f'<div class="kpi-label">Estado del solver</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    col_map, col_table = st.columns([1.5, 1])

    with col_map:
        st.markdown("**🗺️ Mapa de rutas óptimas — en rojo**")
        m = draw_map(result, CANTONES, COORDS)
        st_folium(m, width=None, height=480, returned_objects=[], key=map_key)

    with col_table:
        st.markdown("**📋 Detalle de viajes (camiones)**")
        df_rt = routes_table(result, CANTONES, capacity)
        st.dataframe(df_rt, use_container_width=True, hide_index=True)
        st.plotly_chart(plot_load_chart(result, capacity), use_container_width=True, key=chart_key)


# ==================================================================
# SECCIÓN 1 · CASO BASE (DATOS ESTABLECIDOS — RESOLUCIÓN DIRECTA)
# ==================================================================
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📊 Sección 1 · Caso base de Cartago (datos del enunciado)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Usa directamente los datos de la diapositiva '
    '<i>Provincia: Cartago</i> (8 cantones, demanda total 406 pallets/semana, matriz de '
    'distancias por carretera). Se resuelve el CVRP minimizando los kilómetros totales '
    'recorridos, permitiendo entregas divididas cuando la demanda de un cantón supera '
    'la capacidad de 24 pallets por camión.</div>',
    unsafe_allow_html=True,
)

col_tab, col_kpi = st.columns([2.4, 1])

with col_tab:
    st.markdown("**Demanda por producto y cantón (pallets/semana)**")
    df_base_display = DEMANDA_PRODUCTOS_BASE.drop(columns=["nodo"]).set_index("Cantón")
    st.dataframe(df_base_display.style.format("{:.0f}"), use_container_width=True)

    total_row = pd.DataFrame(
        {
            "Imperial": [df_base_display["Imperial"].sum()],
            "Pilsen": [df_base_display["Pilsen"].sum()],
            "Tropical": [df_base_display["Tropical"].sum()],
            "Demanda total": [df_base_display["Demanda total"].sum()],
        },
        index=["TOTAL"],
    )
    st.dataframe(total_row.style.format("{:.0f}"), use_container_width=True)

with col_kpi:
    st.markdown("**Resumen del caso**")
    st.markdown(
        f"""
        <div class="kpi-box" style="margin-bottom:0.6rem;">
            <div class="kpi-value">8</div><div class="kpi-label">Cantones</div>
        </div>
        <div class="kpi-box" style="margin-bottom:0.6rem;">
            <div class="kpi-value">406</div><div class="kpi-label">Pallets / semana</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-value">24</div><div class="kpi-label">Pallets / camión</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

if st.button("🚀 Resolver CVRP — Caso base de Cartago", type="primary", key="solve_base"):
    with st.spinner("Optimizando rutas... minimizando kilómetros totales..."):
        demand_base = total_demand_from_products(DEMANDA_PRODUCTOS_BASE)
        st.session_state["result_base"] = run_solver(demand_base, DIST_MATRIX_BASE, CAPACIDAD_DEFAULT)
        st.session_state["demand_base"] = demand_base

if "result_base" in st.session_state:
    show_results(st.session_state["result_base"], CAPACIDAD_DEFAULT, "map_base", "chart_base")

st.markdown("</div>", unsafe_allow_html=True)


# ==================================================================
# SECCIÓN 2 · PARÁMETROS AJUSTABLES (SIMULADOR)
# ==================================================================
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🎛️ Sección 2 · Simulador con parámetros ajustables</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Modifique la demanda de cada producto (Imperial, Pilsen, '
    'Tropical) por cantón y/o la capacidad del camión para explorar escenarios '
    'alternativos. El modelo recalcula la demanda total por cantón automáticamente y '
    'vuelve a resolver el CVRP.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🎛️ Parámetros del simulador")

    capacidad_custom = st.slider(
        "Capacidad del camión (pallets)",
        min_value=10, max_value=40, value=24, step=1,
        help="Cada camión solo puede llevar como máximo esta cantidad de pallets.",
    )

    st.markdown("---")
    st.markdown("**Demanda por producto (pallets/semana)**")

    demanda_custom_rows = []
    for _, row in DEMANDA_PRODUCTOS_BASE.iterrows():
        with st.expander(f"{row['Cantón']}", expanded=False):
            c1, c2, c3 = st.columns(3)
            imp = c1.number_input("Imperial", min_value=0, value=int(row["Imperial"]), key=f"imp_{row['nodo']}")
            pil = c2.number_input("Pilsen", min_value=0, value=int(row["Pilsen"]), key=f"pil_{row['nodo']}")
            tro = c3.number_input("Tropical", min_value=0, value=int(row["Tropical"]), key=f"tro_{row['nodo']}")
        demanda_custom_rows.append(
            {"nodo": int(row["nodo"]), "Cantón": row["Cantón"], "Imperial": imp, "Pilsen": pil, "Tropical": tro}
        )

    st.markdown("---")
    reset = st.button("↩️ Restaurar valores del caso base")

if reset:
    for key in list(st.session_state.keys()):
        if key.startswith(("imp_", "pil_", "tro_")):
            del st.session_state[key]
    st.rerun()

df_custom = pd.DataFrame(demanda_custom_rows)
df_custom["Demanda total"] = df_custom["Imperial"] + df_custom["Pilsen"] + df_custom["Tropical"]

col_tab2, col_kpi2 = st.columns([2.4, 1])

with col_tab2:
    st.markdown("**Tabla de demanda ajustada por producto y cantón (pallets/semana)**")
    df_custom_display = df_custom.drop(columns=["nodo"]).set_index("Cantón")
    st.dataframe(df_custom_display.style.format("{:.0f}"), use_container_width=True)

    total_row2 = pd.DataFrame(
        {
            "Imperial": [df_custom_display["Imperial"].sum()],
            "Pilsen": [df_custom_display["Pilsen"].sum()],
            "Tropical": [df_custom_display["Tropical"].sum()],
            "Demanda total": [df_custom_display["Demanda total"].sum()],
        },
        index=["TOTAL"],
    )
    st.dataframe(total_row2.style.format("{:.0f}"), use_container_width=True)

    total_demand_custom = df_custom_display["Demanda total"].sum()
    delta_total = total_demand_custom - df_base_display["Demanda total"].sum()
    flota_min = max(1, int(-(-total_demand_custom // capacidad_custom)))
    st.caption(
        f"Variación vs. caso base: **{delta_total:+.0f} pallets**. "
        f"Flota mínima estimada (cota inferior, demanda/capacidad): **{flota_min} camiones** "
        f"de {capacidad_custom} pallets."
    )

with col_kpi2:
    st.markdown("**Resumen del escenario**")
    st.markdown(
        f"""
        <div class="kpi-box" style="margin-bottom:0.6rem;">
            <div class="kpi-value">{total_demand_custom:.0f}</div><div class="kpi-label">Pallets / semana</div>
        </div>
        <div class="kpi-box" style="margin-bottom:0.6rem;">
            <div class="kpi-value">{capacidad_custom}</div><div class="kpi-label">Pallets / camión</div>
        </div>
        <div class="kpi-box">
            <div class="kpi-value">{flota_min}</div><div class="kpi-label">Flota mínima (cota)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

if st.button("🚀 Resolver CVRP — Escenario ajustado", type="primary", key="solve_custom"):
    with st.spinner("Optimizando rutas con los nuevos parámetros..."):
        demand_custom = total_demand_from_products(df_custom)
        st.session_state["result_custom"] = run_solver(demand_custom, DIST_MATRIX_BASE, capacidad_custom)
        st.session_state["demand_custom"] = demand_custom
        st.session_state["capacidad_custom_used"] = capacidad_custom

if "result_custom" in st.session_state:
    show_results(
        st.session_state["result_custom"],
        st.session_state["capacidad_custom_used"],
        "map_custom",
        "chart_custom",
    )

st.markdown("</div>", unsafe_allow_html=True)


# ==================================================================
# SECCIÓN 3 · MODELO MATEMÁTICO (referencia)
# ==================================================================
with st.expander("📐 Ver formulación matemática del modelo (CVRP — Big-M, entregas divididas)"):
    st.markdown(
        r"""
**Conjuntos**
- $N = \{0, 1, \dots, m\}$, donde $0$ es el CD y $1..m$ son los **nodos de entrega**
  (cada cantón con demanda mayor a la capacidad $Q$ se expande en varios nodos
  de entrega, todos en la misma ubicación, con carga $\le Q$ cada uno).

**Parámetros**
- $d_i$: carga del nodo de entrega $i$ (pallets), con $d_i \le Q$
- $c_{ij}$: distancia en km entre $i$ y $j$ (0 si ambos pertenecen al mismo cantón)
- $Q = 24$: capacidad máxima del camión (pallets)
- $M = Q + \max_i d_i$: constante Big-M

**Variables**
- $x_{ij} \in \{0,1\}$: 1 si un camión viaja directo de $i$ a $j$
- $u_i \ge 0$: carga acumulada del camión al llegar al nodo $i$

**Función objetivo**
$$\min \sum_{i \in N}\sum_{j \in N,\, j\ne i} c_{ij}\, x_{ij}$$

**Restricciones**

1. *Conservación de flujo* — Camión entra − Camión sale $= 0$:
$$\sum_{j} x_{ji} - \sum_{j} x_{ij} = 0 \quad \forall i \in N \setminus \{0\}$$

2. *Balance de carga (Entradas − Salidas = Demanda)*:
$$u_j \ge u_i + d_j - M(1 - x_{ij}) \quad \forall i \in N,\ j \ne 0,\ i \ne j$$

3. *Capacidad del camión*:
$$d_i \le u_i \le Q \quad \forall i \in N \setminus \{0\}$$

4. *Flota (Big-M sobre el número de salidas del CD)*:
$$\sum_{j} x_{0j} \le K$$

**Entregas divididas:** si la demanda de un cantón supera $Q$, se reparte en
varios nodos de entrega del mismo cantón (cada uno $\le Q$), que el modelo
puede asignar a camiones distintos. Al final, las rutas se mapean de vuelta
a los cantones reales para el mapa y las tablas.
        """
    )

# ==================================================================
# FOOTER
# ==================================================================
st.markdown(
    """
    <div class="footer-note">
        Florida Bebidas · CVRP Provincia de Cartago · CD Río Segundo (Cartago) ·
        Modelo basado en Clase 12 — Flujos de Redes · Prof. David Benavides · UCR Sede Alajuela · I-2026
    </div>
    """,
    unsafe_allow_html=True,
)
