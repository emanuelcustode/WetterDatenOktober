
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from aktuell_auswerten import weighted_mean, style


# STATISTISCHE PROGNOSE

def calculate_forecast(selected, last_year):

    # Stationswerte zunächst pro Jahr und Tag mitteln
    regional = (
        selected
        .groupby(["Jahr", "Tag"], as_index=False)[
            ["Regentag", "Regen", "Tmax", "Tmin", "Gewicht"]
        ]
        .mean()
    )

    rows = []

    for day, group in regional.groupby("Tag"):

        rows.append({

            "Datum": f"{day:02d}.10.{last_year + 1}",

            "Ø Maximum (°C)": weighted_mean(
                group["Tmax"],
                group["Gewicht"]
            ),

            "Ø Minimum (°C)": weighted_mean(
                group["Tmin"],
                group["Gewicht"]
            ),

            "Ø Regen (mm)": weighted_mean(
                group["Regen"],
                group["Gewicht"]
            ),

            "Regenanteil (%)": weighted_mean(
                group["Regentag"],
                group["Gewicht"]
            ) * 100,

            "Jahre mit Regenmessung": (
                group["Regentag"].notna().sum()
            ),

            "Niedrigster regionaler Höchstwert (°C)": (
                group["Tmax"].min()
            ),

            "Höchster regionaler Höchstwert (°C)": (
                group["Tmax"].max()
            )
        })

    return pd.DataFrame(rows)


# KOMPLETT TROCKENE ZEITRÄUME

def calculate_dry_periods(
    selected, dates, last_year, half_life
):

    rows = []

    for station, group in selected.groupby("Station"):

        by_year = (
            group.groupby("Jahr")["Regentag"]
            .agg(["count", "sum"])
        )

        complete = by_year[
            by_year["count"] == len(dates)
        ]

        dry = int(
            complete["sum"].eq(0).sum()
        )

        if len(complete):

            weights = (
                2.0 ** (
                    -(last_year - complete.index.to_numpy())
                    / half_life
                )
                if half_life else np.ones(len(complete))
            )

            dry_pct = weighted_mean(
                complete["sum"].eq(0),
                weights
            ) * 100

        else:

            dry_pct = np.nan

        rows.append({

            "Station": station,

            "Vollständige Jahre": len(complete),

            "Komplett trockene Zeiträume": dry,

            "Historischer Anteil (%)": dry_pct
        })

    return pd.DataFrame(rows)


# STREAMLIT-ANSICHT

def show_forecast(
    selected, dates, last_year, threshold, half_life
):

    forecast_year = last_year + 1

    st.subheader(
        f"Statistische Prognose für Oktober {forecast_year}"
    )

    st.info(
        "Diese Prognose basiert auf historischen Wetterdaten. "
        "Sie ist keine meteorologische Wettervorhersage."
    )

    forecast = calculate_forecast(
        selected,
        last_year
    )

    st.dataframe(
        forecast.round(1),
        hide_index=True,
        use_container_width=True
    )

    # Regenanteil
    st.subheader("Historischer Regenanteil")

    fig = px.bar(
        forecast,
        x="Datum",
        y="Regenanteil (%)",
        color_discrete_sequence=["#2563eb"],
        text_auto=".1f",
        hover_data=["Jahre mit Regenmessung"]
    )

    fig.update_yaxes(range=[0, 105])

    st.plotly_chart(
        style(fig),
        use_container_width=True
    )

    # Temperaturprognose
    st.subheader("Erwartete Temperaturen")

    temp = forecast.melt(
        id_vars=["Datum"],
        value_vars=[
            "Ø Minimum (°C)",
            "Ø Maximum (°C)"
        ],
        var_name="Temperaturtyp",
        value_name="Temperatur"
    )

    if temp["Temperatur"].notna().any():

        fig = px.line(
            temp,
            x="Datum",
            y="Temperatur",
            color="Temperaturtyp",
            markers=True,
            labels={"Temperatur": "Temperatur (°C)"}
        )

        st.plotly_chart(
            style(fig),
            use_container_width=True
        )

    # Komplett trockene Zeiträume
    st.subheader("Zusammenhängende trockene Zeiträume")

    dry = calculate_dry_periods(
        selected,
        dates,
        last_year,
        half_life
    )

    st.dataframe(
        dry.round(1),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        f"Ein Tag gilt als trocken, wenn weniger als "
        f"{threshold:g} mm Niederschlag gemessen wurde."
        " Nur vollständige Zeiträume werden berücksichtigt."
    )
