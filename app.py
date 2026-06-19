from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


DATA_FILE = Path(__file__).with_name("properati_ml.csv")
DATA_SCHEMA_VERSION = "validation-v2"
MONEY_FMT = "${:,.0f}"
PERCENT_FMT = "{:.1f}%"


st.set_page_config(
    page_title='Detector de "Ofertas Ocultas"',
    page_icon="🏠",
    layout="wide",
)


@st.cache_data
def load_data(uploaded_file=None, schema_version: str = DATA_SCHEMA_VERSION) -> pd.DataFrame:
    _ = schema_version
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    else:
        data = pd.read_csv(DATA_FILE)
    return prepare_data(data)


def property_type(row: pd.Series) -> str:
    if row.get("apartment", 0) == 1:
        return "Departamento"
    if row.get("house", 0) == 1:
        return "Casa"
    return "Otro"


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    required = {
        "price_usd",
        "surface_total",
        "surface_covered",
        "rooms",
        "lat",
        "lon",
        "apartment",
        "house",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(missing)}")

    df = data.copy()
    df = df.dropna(subset=["price_usd", "surface_total", "rooms", "lat", "lon"])
    df = df[(df["price_usd"] > 0) & (df["surface_total"] > 0)]
    df["tipo_propiedad"] = df.apply(property_type, axis=1)
    df["precio_m2"] = df["price_usd"] / df["surface_total"]

    df["banda_superficie"] = pd.cut(
        df["surface_total"],
        bins=[0, 45, 67, 105, 239, float("inf")],
        labels=["Hasta 45 m²", "46-67 m²", "68-105 m²", "106-239 m²", "240+ m²"],
        include_lowest=True,
    )
    df["banda_ambientes"] = pd.cut(
        df["rooms"],
        bins=[0, 1, 2, 3, 4, float("inf")],
        labels=["1 amb.", "2 amb.", "3 amb.", "4 amb.", "5+ amb."],
        include_lowest=True,
    )

    comparable_keys = ["tipo_propiedad", "banda_superficie", "banda_ambientes"]
    segment_stats = (
        df.groupby(comparable_keys, observed=True)
        .agg(
            mediana_precio_m2=("precio_m2", "median"),
            mediana_precio=("price_usd", "median"),
            comparables=("price_usd", "size"),
        )
        .reset_index()
    )
    df = df.merge(segment_stats, on=comparable_keys, how="left")

    fallback_price_m2 = df.groupby("tipo_propiedad", observed=True)["precio_m2"].transform("median")
    df["mediana_precio_m2"] = df["mediana_precio_m2"].fillna(fallback_price_m2)
    df["comparables"] = df["comparables"].fillna(0).astype(int)

    broad_keys = ["tipo_propiedad", "banda_superficie"]
    broad_stats = (
        df.groupby(broad_keys, observed=True)
        .agg(mediana_precio_m2_amplia=("precio_m2", "median"), comparables_amplios=("price_usd", "size"))
        .reset_index()
    )
    df = df.merge(broad_stats, on=broad_keys, how="left")
    df["mediana_precio_m2_amplia"] = df["mediana_precio_m2_amplia"].fillna(fallback_price_m2)
    df["comparables_amplios"] = df["comparables_amplios"].fillna(0).astype(int)

    df["precio_esperado"] = df["mediana_precio_m2"] * df["surface_total"]
    df["precio_esperado_amplio"] = df["mediana_precio_m2_amplia"] * df["surface_total"]
    df["ahorro_estimado"] = (df["precio_esperado"] - df["price_usd"]).clip(lower=0)
    df["ahorro_estimado_amplio"] = (df["precio_esperado_amplio"] - df["price_usd"]).clip(lower=0)
    df["descuento_estimado_pct"] = (df["ahorro_estimado"] / df["precio_esperado"]).fillna(0)
    df["descuento_amplio_pct"] = (df["ahorro_estimado_amplio"] / df["precio_esperado_amplio"]).fillna(0)
    df["confianza_segmento"] = pd.cut(
        df["comparables"],
        bins=[-1, 39, 149, float("inf")],
        labels=["Baja", "Media", "Alta"],
    ).astype(str)

    df["score_oportunidad"] = (
        df["descuento_estimado_pct"] * 70
        + (df["ahorro_estimado"] / df["ahorro_estimado"].quantile(0.95)).clip(upper=1).fillna(0) * 30
    ).round(1)
    return df.sort_values("score_oportunidad", ascending=False).reset_index(drop=True)


def money(value: float) -> str:
    return MONEY_FMT.format(value)


def pct(value: float) -> str:
    return PERCENT_FMT.format(value * 100)


def metric_card(label: str, value: str, help_text: Optional[str] = None):
    st.metric(label, value, help=help_text)


def apply_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, float, int]:
    st.sidebar.header("Filtros")
    uploaded = st.sidebar.file_uploader("Cargar otro CSV", type=["csv"])
    if uploaded is not None:
        df = load_data(uploaded)

    type_options = sorted(df["tipo_propiedad"].dropna().unique())
    selected_types = st.sidebar.multiselect(
        "Tipo de propiedad",
        type_options,
        default=type_options,
    )
    discount_threshold = st.sidebar.slider(
        "Descuento mínimo para considerar oferta",
        min_value=0,
        max_value=40,
        value=12,
        step=1,
        help="Compara el precio publicado contra el precio esperado por propiedades comparables.",
    )
    min_price, max_price = int(df["price_usd"].min()), int(df["price_usd"].quantile(0.99))
    price_range = st.sidebar.slider(
        "Rango de precio publicado",
        min_value=min_price,
        max_value=max_price,
        value=(min_price, max_price),
        step=10_000,
    )
    min_surface, max_surface = int(df["surface_total"].min()), int(df["surface_total"].max())
    surface_range = st.sidebar.slider(
        "Rango de superficie total",
        min_value=min_surface,
        max_value=max_surface,
        value=(min_surface, max_surface),
        step=5,
    )
    min_rooms, max_rooms = int(df["rooms"].min()), int(df["rooms"].max())
    rooms_range = st.sidebar.slider(
        "Ambientes",
        min_value=min_rooms,
        max_value=max_rooms,
        value=(min_rooms, max_rooms),
        step=1,
    )
    top_n = st.sidebar.slider("Top oportunidades a mostrar", 5, 50, 15, 5)

    filtered = df[
        df["tipo_propiedad"].isin(selected_types)
        & df["price_usd"].between(price_range[0], price_range[1])
        & df["surface_total"].between(surface_range[0], surface_range[1])
        & df["rooms"].between(rooms_range[0], rooms_range[1])
    ].copy()
    filtered["es_oferta_oculta"] = filtered["descuento_estimado_pct"] >= (discount_threshold / 100)
    return filtered, discount_threshold / 100, top_n


def build_scatter(df: pd.DataFrame) -> go.Figure:
    sample = df.sample(min(len(df), 2500), random_state=7) if len(df) > 2500 else df
    fig = px.scatter(
        sample,
        x="surface_total",
        y="price_usd",
        color="es_oferta_oculta",
        color_discrete_map={True: "#F0986E", False: "#A3BEFA"},
        hover_data={
            "tipo_propiedad": True,
            "rooms": ":.0f",
            "surface_total": ":.0f",
            "price_usd": ":,.0f",
            "precio_esperado": ":,.0f",
            "descuento_estimado_pct": ":.1%",
            "ahorro_estimado": ":,.0f",
            "es_oferta_oculta": False,
        },
        labels={
            "surface_total": "Superficie total (m²)",
            "price_usd": "Precio publicado (USD)",
            "es_oferta_oculta": "Oferta oculta",
        },
        title="Precio publicado vs. superficie total",
    )
    fig.update_traces(marker={"size": 7, "opacity": 0.72, "line": {"width": 0.4, "color": "#1F2430"}})
    fig.update_layout(
        legend_title_text="Detectada",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        xaxis_ticksuffix=" m²",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return fig


def build_top_bar(top_df: pd.DataFrame) -> go.Figure:
    plot_df = top_df.sort_values("ahorro_estimado", ascending=True)
    labels = [
        f"{row.tipo_propiedad} | {row.surface_total:.0f} m² | {row.rooms:.0f} amb."
        for row in plot_df.itertuples()
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df["ahorro_estimado"],
            y=labels,
            orientation="h",
            marker={"color": "#F0986E", "line": {"color": "#804126", "width": 1}},
            customdata=plot_df[["price_usd", "precio_esperado", "descuento_estimado_pct"]],
            hovertemplate=(
                "Ahorro estimado: $%{x:,.0f}<br>"
                "Precio publicado: $%{customdata[0]:,.0f}<br>"
                "Precio esperado: $%{customdata[1]:,.0f}<br>"
                "Descuento: %{customdata[2]:.1%}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Top oportunidades por ahorro estimado",
        xaxis_title="Ahorro estimado (USD)",
        yaxis_title="",
        xaxis_tickprefix="$",
        xaxis_tickformat=",.0f",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        height=max(420, 32 * len(plot_df)),
    )
    return fig


def build_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x="descuento_estimado_pct",
        nbins=35,
        color="es_oferta_oculta",
        color_discrete_map={True: "#F0986E", False: "#A3BEFA"},
        labels={
            "descuento_estimado_pct": "Descuento estimado",
            "count": "Propiedades",
            "es_oferta_oculta": "Oferta oculta",
        },
        title="Distribución de descuento estimado",
    )
    fig.update_layout(
        bargap=0.05,
        xaxis_tickformat=".0%",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return fig


def build_map(df: pd.DataFrame) -> go.Figure:
    map_df = df[df["es_oferta_oculta"]].head(500)
    if map_df.empty:
        map_df = df.head(1)
    fig = px.scatter_map(
        map_df,
        lat="lat",
        lon="lon",
        size="ahorro_estimado",
        color="descuento_estimado_pct",
        color_continuous_scale=["#FFE15B", "#F0986E", "#804126"],
        hover_data={
            "tipo_propiedad": True,
            "price_usd": ":,.0f",
            "precio_esperado": ":,.0f",
            "descuento_estimado_pct": ":.1%",
            "ahorro_estimado": ":,.0f",
            "surface_total": ":.0f",
            "rooms": ":.0f",
            "lat": False,
            "lon": False,
        },
        zoom=11,
        height=520,
        title='Ubicación de posibles "ofertas ocultas"',
    )
    fig.update_layout(
        map_style="open-street-map",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
        coloraxis_colorbar={"title": "Descuento"},
    )
    return fig


def build_surface_price_chart(df: pd.DataFrame) -> go.Figure:
    band_order = ["Hasta 45 m²", "46-67 m²", "68-105 m²", "106-239 m²", "240+ m²"]
    summary = (
        df.groupby("banda_superficie", observed=True)
        .agg(
            propiedades=("price_usd", "size"),
            precio_mediano=("price_usd", "median"),
            superficie_mediana=("surface_total", "median"),
        )
        .reindex(band_order)
        .dropna()
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary["banda_superficie"].astype(str),
            y=summary["precio_mediano"],
            name="Precio mediano",
            marker={"color": "#A3BEFA", "line": {"color": "#2E4780", "width": 1}},
            customdata=summary[["propiedades", "superficie_mediana"]],
            hovertemplate=(
                "Precio mediano: $%{y:,.0f}<br>"
                "Propiedades: %{customdata[0]:,.0f}<br>"
                "Superficie mediana: %{customdata[1]:.0f} m²<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Precio vs. superficie: el precio sube por bandas de tamaño",
        xaxis_title="Banda de superficie total",
        yaxis_title="Precio mediano (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def build_volume_price_chart(df: pd.DataFrame) -> go.Figure:
    band_order = ["Hasta 45 m²", "46-67 m²", "68-105 m²", "106-239 m²", "240+ m²"]
    summary = (
        df.groupby("banda_superficie", observed=True)
        .agg(propiedades=("price_usd", "size"), precio_mediano=("price_usd", "median"))
        .reindex(band_order)
        .dropna()
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary["banda_superficie"].astype(str),
            y=summary["propiedades"],
            name="Volumen de propiedades",
            marker={"color": "#FFE15B", "line": {"color": "#736422", "width": 1}},
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=summary["banda_superficie"].astype(str),
            y=summary["precio_mediano"],
            name="Precio mediano",
            mode="lines+markers",
            marker={"color": "#F0986E", "size": 10, "line": {"color": "#804126", "width": 1}},
            line={"color": "#F0986E", "width": 2},
            yaxis="y2",
            hovertemplate="Precio mediano: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Volumen y precio por superficie",
        xaxis_title="Banda de superficie total",
        yaxis={"title": "Cantidad de propiedades"},
        yaxis2={
            "title": "Precio mediano (USD)",
            "overlaying": "y",
            "side": "right",
            "tickprefix": "$",
            "tickformat": ",.0f",
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return fig


def issue_table(df: pd.DataFrame, columns: list[str], top_n: int) -> pd.DataFrame:
    readable = df[columns].head(top_n).rename(
        columns={
            "tipo_propiedad": "tipo",
            "price_usd": "precio_publicado",
            "precio_esperado": "precio_esperado_segmento",
            "precio_esperado_amplio": "precio_esperado_amplio",
            "ahorro_estimado": "ahorro_segmento",
            "ahorro_estimado_amplio": "ahorro_amplio",
            "descuento_estimado_pct": "descuento_segmento",
            "descuento_amplio_pct": "descuento_amplio",
            "surface_total": "superficie_total",
            "rooms": "ambientes",
            "comparables": "comparables_segmento",
            "confianza_segmento": "confianza",
        }
    )
    for col in ["descuento_segmento", "descuento_amplio"]:
        if col in readable:
            readable[col] = readable[col] * 100
    return readable


def main():
    st.title('Detector de "Ofertas Ocultas"')
    st.caption(
        "Herramienta visual para encontrar propiedades cuyo precio publicado parece estar por debajo "
        "de comparables del mismo tipo, superficie y cantidad de ambientes."
    )

    try:
        df = load_data()
    except FileNotFoundError:
        st.error("No encontré properati_ml.csv en la misma carpeta que app.py.")
        st.stop()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    filtered, threshold, top_n = apply_filters(df)
    if filtered.empty:
        st.warning("No hay propiedades con los filtros seleccionados.")
        st.stop()

    offers = filtered[filtered["es_oferta_oculta"]].copy()
    avg_discount = offers["descuento_estimado_pct"].mean() if not offers.empty else 0
    total_savings = offers["ahorro_estimado"].sum() if not offers.empty else 0

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        metric_card("Propiedades filtradas", f"{len(filtered):,}", "Total de registros visibles con los filtros actuales.")
    with kpi2:
        metric_card('"Ofertas ocultas"', f"{len(offers):,}", f"Propiedades con descuento estimado >= {pct(threshold)}.")
    with kpi3:
        metric_card("Descuento promedio", pct(avg_discount), "Promedio solo sobre las oportunidades detectadas.")
    with kpi4:
        metric_card("Ahorro potencial total", money(total_savings), "Suma del ahorro estimado de las oportunidades detectadas.")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Radar comercial", "Mapa y distribución", "Validación de hipótesis", "Metodología"]
    )

    with tab1:
        left, right = st.columns([1.1, 0.9])
        with left:
            st.plotly_chart(build_scatter(filtered), use_container_width=True)
        with right:
            top = offers.head(top_n)
            if top.empty:
                st.info("Sube o baja el umbral de descuento para ver oportunidades.")
            else:
                st.plotly_chart(build_top_bar(top), use_container_width=True)

        st.subheader("Ranking accionable")
        display_cols = [
            "score_oportunidad",
            "tipo_propiedad",
            "price_usd",
            "precio_esperado",
            "ahorro_estimado",
            "descuento_estimado_pct",
            "surface_total",
            "surface_covered",
            "rooms",
            "comparables",
            "lat",
            "lon",
        ]
        table = offers[display_cols].head(top_n).rename(
            columns={
                "score_oportunidad": "score",
                "tipo_propiedad": "tipo",
                "price_usd": "precio_publicado",
                "precio_esperado": "precio_esperado",
                "ahorro_estimado": "ahorro_estimado",
                "descuento_estimado_pct": "descuento",
                "surface_total": "superficie_total",
                "surface_covered": "superficie_cubierta",
                "rooms": "ambientes",
                "comparables": "comparables_segmento",
            }
        )
        table["descuento"] = table["descuento"] * 100
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "precio_publicado": st.column_config.NumberColumn(format="$%d"),
                "precio_esperado": st.column_config.NumberColumn(format="$%d"),
                "ahorro_estimado": st.column_config.NumberColumn(format="$%d"),
                "descuento": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
                "superficie_total": st.column_config.NumberColumn(format="%.0f m²"),
                "superficie_cubierta": st.column_config.NumberColumn(format="%.0f m²"),
                "ambientes": st.column_config.NumberColumn(format="%.0f"),
            },
        )

    with tab2:
        map_col, dist_col = st.columns([1, 1])
        with map_col:
            st.plotly_chart(build_map(filtered), use_container_width=True)
        with dist_col:
            st.plotly_chart(build_distribution(filtered), use_container_width=True)

    with tab3:
        st.subheader("Cómo leer falsos positivos y falsos negativos")
        st.markdown(
            """
            En esta demo, una **predicción positiva** significa que la plataforma marca una propiedad como
            posible oferta oculta. Una **predicción negativa** significa que no la marca. Como el dataset no
            trae precio final de cierre ni una etiqueta real de oportunidad, aquí evidenciamos **posibles**
            falsos positivos y falsos negativos con señales de revisión.
            """
        )

        fp_candidates = offers[
            (offers["comparables"] < 40) | (offers["descuento_amplio_pct"] < threshold * 0.35)
        ].copy()
        fp_candidates["motivo_revision"] = "Señal fuerte en segmento, pero referencia amplia o volumen sugieren cautela"
        fp_candidates = fp_candidates.sort_values(
            ["comparables", "descuento_amplio_pct"], ascending=[True, True]
        )

        fn_candidates = filtered[
            (~filtered["es_oferta_oculta"])
            & (
                (filtered["descuento_amplio_pct"] >= threshold)
                | (
                    (filtered["descuento_estimado_pct"] >= threshold * 0.75)
                    & (filtered["descuento_estimado_pct"] < threshold)
                )
            )
        ].copy()
        fn_candidates["motivo_revision"] = "No superó el umbral principal, pero queda cerca o aparece como oportunidad en referencia amplia"
        fn_candidates = fn_candidates.sort_values(
            ["descuento_amplio_pct", "descuento_estimado_pct"], ascending=False
        )

        boundary_cases = filtered[
            (filtered["descuento_estimado_pct"] >= max(0, threshold - 0.02))
            & (filtered["descuento_estimado_pct"] <= threshold + 0.02)
        ]

        v1, v2, v3, v4 = st.columns(4)
        with v1:
            metric_card("Positivos", f"{len(offers):,}", "Propiedades marcadas como posible oferta oculta.")
        with v2:
            metric_card(
                "Posibles falsos positivos",
                f"{len(fp_candidates):,}",
                "Casos marcados, pero con señal menos robusta o baja cantidad de comparables.",
            )
        with v3:
            metric_card(
                "Posibles falsos negativos",
                f"{len(fn_candidates):,}",
                "Casos no marcados que podrían merecer revisión por quedar cerca o por referencia amplia.",
            )
        with v4:
            metric_card(
                "Casos frontera",
                f"{len(boundary_cases):,}",
                "Propiedades cerca del umbral; pequeños cambios en el criterio cambian la decisión.",
            )

        st.markdown(
            """
            **Falso positivo:** la plataforma marca una propiedad como oportunidad, pero al revisar más contexto
            podría no serlo. Ejemplo: pocos comparables, segmento muy pequeño o referencia amplia que no confirma
            el descuento.

            **Falso negativo:** la plataforma no marca una propiedad, pero podría ser oportunidad. Ejemplo: quedó
            justo debajo del umbral o una referencia más amplia sí la ve barata.

            **Otros casos importantes:** verdaderos positivos, verdaderos negativos y casos frontera. Para confirmar
            esos resultados con precisión haría falta una etiqueta real: precio final de venta, validación de un asesor
            o resultado comercial posterior.
            """
        )

        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.plotly_chart(build_surface_price_chart(filtered), use_container_width=True)
        with chart_right:
            st.plotly_chart(build_volume_price_chart(filtered), use_container_width=True)

        st.info(
            "Lectura clave: las propiedades grandes son menos frecuentes y suelen tener mayor precio mediano. "
            "Eso no significa que 'menos volumen cause más precio'; significa que los rangos grandes combinan "
            "menor oferta observada y tickets naturalmente más altos por superficie."
        )

        table_cols = [
            "motivo_revision",
            "tipo_propiedad",
            "price_usd",
            "precio_esperado",
            "precio_esperado_amplio",
            "descuento_estimado_pct",
            "descuento_amplio_pct",
            "surface_total",
            "rooms",
            "comparables",
            "confianza_segmento",
        ]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Posibles falsos positivos")
            if fp_candidates.empty:
                st.success("No hay casos con señal clara de falso positivo bajo los filtros actuales.")
            else:
                fp_table = issue_table(fp_candidates, table_cols, top_n)
                st.dataframe(
                    fp_table,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "precio_publicado": st.column_config.NumberColumn(format="$%d"),
                        "precio_esperado_segmento": st.column_config.NumberColumn(format="$%d"),
                        "precio_esperado_amplio": st.column_config.NumberColumn(format="$%d"),
                        "descuento_segmento": st.column_config.NumberColumn(format="%.1f%%"),
                        "descuento_amplio": st.column_config.NumberColumn(format="%.1f%%"),
                        "superficie_total": st.column_config.NumberColumn(format="%.0f m²"),
                        "ambientes": st.column_config.NumberColumn(format="%.0f"),
                    },
                )
        with c2:
            st.subheader("Posibles falsos negativos")
            if fn_candidates.empty:
                st.success("No hay casos con señal clara de falso negativo bajo los filtros actuales.")
            else:
                fn_table = issue_table(fn_candidates, table_cols, top_n)
                st.dataframe(
                    fn_table,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "precio_publicado": st.column_config.NumberColumn(format="$%d"),
                        "precio_esperado_segmento": st.column_config.NumberColumn(format="$%d"),
                        "precio_esperado_amplio": st.column_config.NumberColumn(format="$%d"),
                        "descuento_segmento": st.column_config.NumberColumn(format="%.1f%%"),
                        "descuento_amplio": st.column_config.NumberColumn(format="%.1f%%"),
                        "superficie_total": st.column_config.NumberColumn(format="%.0f m²"),
                        "ambientes": st.column_config.NumberColumn(format="%.0f"),
                    },
                )

    with tab4:
        st.subheader("Cómo se detecta una oferta oculta")
        st.markdown(
            f"""
            1. Se calcula el precio por metro cuadrado: `price_usd / surface_total`.
            2. Se crean grupos comparables por tipo de propiedad, banda de superficie y ambientes.
            3. Para cada grupo se calcula la mediana de precio por m².
            4. El precio esperado es: `mediana_precio_m2_del_grupo * surface_total`.
            5. Se marca como oferta oculta cuando el precio publicado está al menos **{pct(threshold)}**
               por debajo del precio esperado.
            6. En la sección de validación se compara contra una referencia más amplia para revisar posibles
               falsos positivos, falsos negativos y casos frontera.

            Esta lógica es intencionalmente simple y explicable para una demo comercial. No reemplaza una
            tasación formal ni un modelo final de valuación.
            """
        )
        st.subheader("Caveats para presentar")
        st.markdown(
            """
            - El dataset no incluye barrio, fecha de publicación, estado de la propiedad, amenities ni precio final de cierre.
            - `floor_replaced` y `expenses_replaced` parecen columnas imputadas, por eso no son el centro de la metodología.
            - Hay más departamentos que casas; la confianza es mayor en departamentos.
            - La herramienta sirve para priorizar oportunidades, no para cerrar una tasación definitiva.
            """
        )


if __name__ == "__main__":
    main()
