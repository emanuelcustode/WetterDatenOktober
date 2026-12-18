
import streamlit as st

from aktuell_auswerten import (
    DATA_DIR,
    STATIONS,
    discover_files,
    load_data,
    filter_data,
    show_metrics,
    show_rain,
    show_temperature,
    show_raw_data
)

from forecast import show_forecast


def main():

    st.set_page_config(
        page_title="Oktoberwetter Hanau",
        page_icon="🌦️",
        layout="wide"
    )

    st.title("🌦️ Oktoberwetter Hanau")

    st.caption(
        "Historische Wetterdaten für Kahl/Main, "
        "Mühlheim/Main und Offenbach-Wetterpark"
    )

    # Daten laden
    with st.spinner("Wetterdaten werden geladen ..."):

        df, issues = load_data(
            discover_files(DATA_DIR)
        )

    if issues:

        with st.expander("Importhinweise"):

            for issue in issues:
                st.warning(issue)

    if df.empty:

        st.error("Keine Wetterdaten gefunden.")
        st.stop()

    # Sidebar
    st.sidebar.header("Einstellungen")

    last_year = int(df["Jahr"].max())
    first_year = int(df["Jahr"].min())

    available = [
        name for name in STATIONS.values()
        if name in set(df["Station"])
    ]

    stations = st.sidebar.multiselect(
        "Wetterstationen",
        available,
        default=available
    )

    years_n = st.sidebar.radio(
        "Vergleichszeitraum",
        [3, 5, 8],
        index=2,
        format_func=lambda x: f"{x} Jahre"
    )

    start_year = max(
        first_year,
        last_year - years_n + 1
    )

    years = list(range(start_year, last_year + 1))

    days = st.sidebar.slider(
        "Oktobertage",
        1, 31, (8, 10)
    )

    threshold = st.sidebar.selectbox(
        "Regengrenze (mm)",
        [0.1, 1.0, 5.0, 10.0]
    )

    weighting = st.sidebar.radio(
        "Gewichtung",
        ["Gleichmäßig", "Jüngere stärker"]
    )

    half_life = None

    if weighting == "Jüngere stärker":

        half_life = st.sidebar.slider(
            "Halbwertszeit (Jahre)",
            1, 8, 3
        )

    if not stations:

        st.warning("Bitte eine Wetterstation auswählen.")
        st.stop()

    dates = list(range(days[0], days[1] + 1))

    selected = filter_data(
        df, stations, years, dates,
        last_year, threshold, half_life
    )

    show_metrics(selected)

    # Navigation
    rain, temp, forecast, raw = st.tabs([
        "🌧️ Niederschlag",
        "🌡️ Temperatur",
        "📅 Prognose",
        "📋 Rohdaten"
    ])

    with rain:
        show_rain(selected, stations, years, dates)

    with temp:
        show_temperature(selected, stations, dates)

    with forecast:
        show_forecast(
            selected, dates, last_year,
            threshold, half_life
        )

    with raw:
        show_raw_data(selected)

    st.divider()

    st.caption("Datenquelle: Deutscher Wetterdienst (DWD)")


if __name__ == "__main__":
    main()
