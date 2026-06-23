"""
Moduł pomocniczy zawierający funkcje do tworzenia wykresów
z danych rynkowych przy użyciu biblioteki Altair / Streamlit.
"""

import pandas as pd
import streamlit as st


def render_price_chart(dataframe: pd.DataFrame, asset_name: str) -> None:
    """
    Wyświetla wykres ceny zamknięcia z nałożonymi średnimi kroczącymi.

    Args:
        dataframe: DataFrame z cechami (musi zawierać: Date, Close, ma_7, ma_30).
        asset_name: Nazwa aktywa – używana w tytule wykresu.
    """
    chart_data = dataframe[["Date", "Close", "ma_7", "ma_30"]].copy()
    chart_data = chart_data.rename(columns={
        "Close": "Cena zamknięcia",
        "ma_7": "Śr. 7-dniowa",
        "ma_30": "Śr. 30-dniowa",
    })
    chart_data = chart_data.set_index("Date")

    st.subheader(f"📈 Historia ceny – {asset_name}")
    st.line_chart(chart_data, height=300)


def render_return_chart(dataframe: pd.DataFrame) -> None:
    """
    Wyświetla wykres dziennych zwrotów procentowych.

    Args:
        dataframe: DataFrame z kolumnami Date i return_1d.
    """
    return_data = dataframe[["Date", "return_1d"]].copy()
    return_data = return_data.rename(columns={"return_1d": "Dzienny zwrot"})
    return_data = return_data.set_index("Date")

    st.subheader("📊 Dzienne zwroty")
    st.area_chart(return_data, height=200)


def render_metrics_row(dataframe: pd.DataFrame, asset_name: str) -> None:
    """
    Wyświetla wiersz kluczowych metryk dla ostatniego dnia notowań.

    Args:
        dataframe: DataFrame z cechami.
        asset_name: Nazwa aktywa.
    """
    last_row = dataframe.iloc[-1]
    prev_row = dataframe.iloc[-2]

    price_change = last_row["Close"] - prev_row["Close"]
    price_change_pct = (price_change / prev_row["Close"]) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label="Ostatnia cena",
        value=f"${last_row['Close']:,.2f}",
        delta=f"{price_change_pct:+.2f}%",
    )
    col2.metric(
        label="MA 7 dni",
        value=f"${last_row['ma_7']:,.2f}",
    )
    col3.metric(
        label="MA 30 dni",
        value=f"${last_row['ma_30']:,.2f}",
    )
    col4.metric(
        label="Zmienność 7d",
        value=f"{last_row['volatility_7']:.4f}",
    )
