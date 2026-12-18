
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
 

# KONFIGURATION

DATA_DIR = Path(__file__).resolve().parent / "data"

STATIONS = {
    2480: "Kahl/Main",
    3136: "Mühlheim/Main",
    7341: "Offenbach-Wetterpark"
}

COLORS = {
    "Kahl/Main": "#2563eb",
    "Mühlheim/Main": "#0891b2",
    "Offenbach-Wetterpark": "#ea580c"
}

MEASURES = [
    "Regen", "Tmin", "Tmittel", "Tmax", "Sonne"
]


# DATENIMPORT

def product_file(name):

    name = Path(name).name.lower()

    return (
        name.endswith(".txt")
        and name.startswith(
            ("produkt_klima_tag", "produkt_rr_tag")
        )
    )


def discover_files(folder):

    if not folder.exists():
        return tuple()

    files = [
        p for p in folder.rglob("*")
        if p.is_file()
        and (
            product_file(p.name)
            or p.suffix.lower() == ".zip"
        )
    ]

    return tuple(
        (str(p), p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(files)
    )


def read_product(source, label, priority):

    df = pd.read_csv(
        source,
        sep=";",
        encoding="latin1",
        skipinitialspace=True,
        low_memory=False
    )

    df.columns = df.columns.str.strip()

    if not {"STATIONS_ID", "MESS_DATUM"}.issubset(df.columns):
        raise ValueError("Stations-ID oder Datum fehlt")

    if not ({"RSK", "RS"} & set(df.columns)):
        raise ValueError("Niederschlagsspalte fehlt")

    result = pd.DataFrame()

    result["ID"] = pd.to_numeric(
        df["STATIONS_ID"],
        errors="coerce"
    )

    result["Datum"] = pd.to_datetime(
        df["MESS_DATUM"].astype(str).str.strip(),
        format="%Y%m%d",
        errors="coerce"
    )

    mapping = {
        "Regen": ["RSK", "RS"],
        "Tmin": ["TNK"],
        "Tmittel": ["TMK"],
        "Tmax": ["TXK"],
        "Sonne": ["SDK"]
    }

    for target, candidates in mapping.items():

        col = next(
            (c for c in candidates if c in df.columns),
            None
        )

        result[target] = (
            pd.to_numeric(
                df[col], errors="coerce"
            ).replace(-999, np.nan)
            if col else np.nan
        )

    for col in ["Regen", "Sonne"]:
        result.loc[result[col] < 0, col] = np.nan

    result["Quelle"] = label
    result["Priorität"] = priority

    return result.dropna(subset=["ID", "Datum"])


@st.cache_data(show_spinner=False)
def load_data(signature):

    frames = []
    issues = []

    for path, _, _ in signature:

        p = Path(path)

        # Historische qualitätsgeprüfte Daten bevorzugen
        priority = 0 if "_hist" in str(p).lower() else 1

        try:

            if p.suffix.lower() == ".zip":

                with ZipFile(p) as z:

                    for member in z.namelist():

                        if product_file(member):

                            frames.append(
                                read_product(
                                    BytesIO(z.read(member)),
                                    member,
                                    priority
                                )
                            )

            else:

                frames.append(
                    read_product(p, str(p), priority)
                )

        except Exception as exc:

            issues.append(f"{p.name}: {exc}")

    if not frames:
        return pd.DataFrame(), issues

    df = pd.concat(frames, ignore_index=True)

    df = df[df["ID"].isin(STATIONS)].copy()

    if df.empty:
        return df, issues

    df["ID"] = df["ID"].astype(int)

    # Doppelte Messwerte zusammenführen
    df = (
        df.sort_values("Priorität", kind="stable")
        .groupby(["ID", "Datum"], as_index=False)[MEASURES]
        .first()
    )

    df["Station"] = df["ID"].map(STATIONS)
    df["Jahr"] = df["Datum"].dt.year
    df["Tag"] = df["Datum"].dt.day

    # Nur Oktober
    df = df[df["Datum"].dt.month == 10]

    return df.sort_values(["Datum", "ID"]), issues


# HILFSFUNKTIONEN

def weighted_mean(values, weights):

    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(v)
        & np.isfinite(w)
        & (w > 0)
    )

    if not valid.any():
        return np.nan

    return float(
        np.average(v[valid], weights=w[valid])
    )


def pct(value):

    if pd.isna(value):
        return "–"

    return f"{value:.1f} %".replace(".", ",")


def unit(value, suffix):

    if pd.isna(value):
        return "–"

    return f"{value:.1f} {suffix}".replace(".", ",")


def style(fig, title=None):

    fig.update_layout(
        title=title,
        template="plotly_white",
        font=dict(family="Arial"),
        margin=dict(l=12, r=12, t=48, b=12),
        legend_title_text=""
    )

    return fig


# DATEN FILTERUNG

def filter_data(
    df, selected_stations, years, dates,
    last_year, threshold, half_life
):

    selected = df[
        df["Station"].isin(selected_stations)
        & df["Jahr"].isin(years)
        & df["Tag"].isin(dates)
    ].copy()

    # Fehlende Messwerte sichtbar machen
    idx = pd.MultiIndex.from_product(
        [selected_stations, years, dates],
        names=["Station", "Jahr", "Tag"]
    )

    selected = (
        selected
        .set_index(["Station", "Jahr", "Tag"])
        .reindex(idx)
        .reset_index()
    )

    selected["ID"] = selected["Station"].map(
        {v: k for k, v in STATIONS.items()}
    )

    selected["Datum"] = pd.to_datetime(
        dict(
            year=selected["Jahr"],
            month=10,
            day=selected["Tag"]
        )
    )

    selected["Gewicht"] = (
        2.0 ** (
            -(last_year - selected["Jahr"]) / half_life
        )
        if half_life else 1.0
    )

    selected["Regentag"] = np.where(
        selected["Regen"].notna(),
        selected["Regen"].ge(threshold).astype(float),
        np.nan
    )

    selected["Oktobertag"] = (
        selected["Tag"].astype(str) + ". Okt."
    )

    return selected


# KENNZAHLEN

def show_metrics(selected):

    rain_pct = weighted_mean(
        selected["Regentag"],
        selected["Gewicht"]
    ) * 100

    avg_temp = weighted_mean(
        selected["Tmax"],
        selected["Gewicht"]
    )

    avg_rain = weighted_mean(
        selected["Regen"],
        selected["Gewicht"]
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Niederschlagswerte",
        f"{selected['Regen'].notna().sum()} / {len(selected)}"
    )

    b.metric("Historischer Regenanteil", pct(rain_pct))
    c.metric("Ø Höchsttemperatur", unit(avg_temp, "°C"))
    d.metric("Ø Niederschlag", unit(avg_rain, "mm"))

    st.caption(
        "Fehlende Messwerte werden nicht als 0 mm gewertet. "
        "Messungen verschiedener Stationen am gleichen Datum "
        "sind keine unabhängigen Wetterereignisse."
    )


# NIEDERSCHLAGSGRAFIKEN

def show_rain(selected, selected_stations, years, dates):

    if not selected["Regen"].notna().any():

        st.info("Keine gültigen Niederschlagsdaten.")
        return

    st.subheader("Niederschlag im Jahresvergleich")

    fig = px.bar(
        selected,
        x="Jahr",
        y="Regen",
        color="Station",
        facet_col="Oktobertag",
        facet_col_wrap=3,
        barmode="group",
        color_discrete_map=COLORS,
        labels={"Regen": "Niederschlag (mm)"},
        category_orders={
            "Oktobertag": [f"{d}. Okt." for d in dates]
        }
    )

    fig.update_xaxes(dtick=1)

    fig.for_each_annotation(
        lambda a: a.update(
            text=a.text.split("=")[-1]
        )
    )

    fig.update_layout(
        height=max(360, 280 * ((len(dates) + 2) // 3))
    )

    st.plotly_chart(
        style(fig),
        use_container_width=True
    )

    # Heatmap
    st.subheader("Niederschlags-Heatmap")

    station = st.selectbox(
        "Station für Heatmap",
        selected_stations
    )

    heat = (
        selected[selected["Station"] == station]
        .pivot(index="Jahr", columns="Tag", values="Regen")
        .reindex(index=years, columns=dates)
    )

    fig = px.imshow(
        heat.values,
        x=[str(d) for d in dates],
        y=[str(y) for y in years],
        aspect="auto",
        color_continuous_scale="Blues",
        zmin=0,
        text_auto=".1f",
        labels={
            "x": "Oktobertag",
            "y": "Jahr",
            "color": "mm"
        }
    )

    st.plotly_chart(
        style(fig),
        use_container_width=True
    )

    # Regenhäufigkeit
    st.subheader("Historische Regenhäufigkeit")

    rows = []

    for (station, tag), group in selected.groupby(
        ["Station", "Tag"]
    ):

        rows.append({
            "Station": station,
            "Tag": tag,
            "Regenanteil (%)": weighted_mean(
                group["Regentag"],
                group["Gewicht"]
            ) * 100,
            "Messungen": group["Regen"].notna().sum()
        })

    fig = px.bar(
        pd.DataFrame(rows),
        x="Tag",
        y="Regenanteil (%)",
        color="Station",
        barmode="group",
        color_discrete_map=COLORS,
        hover_data=["Messungen"],
        text_auto=".1f"
    )

    fig.update_yaxes(range=[0, 105])
    fig.update_xaxes(dtick=1)

    st.plotly_chart(
        style(fig),
        use_container_width=True
    )


# TEMPERATURGRAFIKEN

def show_temperature(selected, selected_stations, dates):

    st.subheader("Temperaturvergleich")

    measure = st.radio(
        "Temperaturmessgröße",
        ["Tmax", "Tmittel", "Tmin"],
        horizontal=True,
        format_func=lambda x: {
            "Tmax": "Maximum",
            "Tmittel": "Tagesmittel",
            "Tmin": "Minimum"
        }[x]
    )

    temp = selected.dropna(subset=[measure])

    if temp.empty:

        st.info("Keine Temperaturdaten vorhanden.")
        return

    fig = px.line(
        temp.sort_values(["Jahr", "Tag"]),
        x="Jahr",
        y=measure,
        color="Station",
        facet_col="Oktobertag",
        facet_col_wrap=3,
        markers=True,
        color_discrete_map=COLORS,
        labels={measure: "Temperatur (°C)"},
        category_orders={
            "Oktobertag": [f"{d}. Okt." for d in dates]
        }
    )

    fig.update_xaxes(dtick=1)

    fig.for_each_annotation(
        lambda a: a.update(
            text=a.text.split("=")[-1]
        )
    )

    fig.update_layout(
        height=max(360, 260 * ((len(dates) + 2) // 3))
    )

    st.plotly_chart(
        style(fig),
        use_container_width=True
    )

    st.subheader("Temperaturverteilung")

    fig = px.box(
        temp,
        x="Tag",
        y=measure,
        color="Station",
        points="all",
        color_discrete_map=COLORS,
        labels={
            "Tag": "Oktobertag",
            measure: "Temperatur (°C)"
        }
    )

    st.plotly_chart(
        style(fig),
        use_container_width=True
    )


# ROHDATEN

def show_raw_data(selected):

    st.subheader("Gefilterte Rohdaten")

    export = selected[
        [
            "Station", "ID", "Datum",
            "Regen", "Tmin", "Tmittel",
            "Tmax", "Sonne"
        ]
    ].copy()

    export["Datum"] = export["Datum"].dt.date

    st.dataframe(
        export,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        label="CSV herunterladen",
        data=export.to_csv(
            index=False,
            sep=";",
            decimal=","
        ).encode("utf-8-sig"),
        file_name="oktober_wetterdaten.csv",
        mime="text/csv"
    )

    st.subheader("Datenvollständigkeit")

    coverage = selected.groupby("Station")[MEASURES].count()

    coverage.insert(
        0,
        "Erwartete Tage",
        selected.groupby("Station").size()
    )

    st.dataframe(
        coverage,
        use_container_width=True
    )
