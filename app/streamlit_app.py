"""
Aplikacja webowa Streamlit do predykcji kierunku ceny aktywów finansowych.
Obsługuje NASDAQ, S&P 500, Bitcoin i Ethereum.
"""

import sys
from pathlib import Path

import streamlit as st

# Dodanie katalogu głównego projektu do ścieżki importów
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.charts import render_metrics_row, render_price_chart, render_return_chart  # noqa: E402
from data.preprocess import AVAILABLE_ASSETS, prepare_data  # noqa: E402
from model.train import load_artifacts, predict_next_day  # noqa: E402


# Etykiety wyświetlane w interfejsie dla każdego aktywa
ASSET_LABELS = {
    "NASDAQ": "📊 NASDAQ",
    "SP500": "📊 S&P 500",
    "BITCOIN": "₿ Bitcoin",
    "ETHEREUM": "🔷 Ethereum",
}

# Konfiguracja strony
st.set_page_config(
    page_title="Market Predictor",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_prepared_data(asset_name: str) -> dict:
    """
    Wczytuje i przygotowuje dane dla wybranego aktywa (cache).

    Args:
        asset_name: Nazwa aktywa.

    Returns:
        Słownik z przygotowanymi danymi lub None przy błędzie.
    """
    try:
        return prepare_data(asset_name)
    except FileNotFoundError as error:
        st.error(f"⚠️ Błąd wczytywania danych: {error}")
        return None


@st.cache_resource(show_spinner=False)
def get_model(asset_name: str) -> tuple:
    """
    Wczytuje artefakty modelu dla wybranego aktywa (cache).

    Args:
        asset_name: Nazwa aktywa.

    Returns:
        Tuple (classifier, scaler) lub (None, None) przy błędzie.
    """
    try:
        return load_artifacts(asset_name)
    except FileNotFoundError as error:
        st.warning(f"⚠️ {error}")
        return None, None


def render_prediction_card(prediction_result: dict) -> None:
    """
    Wyświetla kartę z wynikiem predykcji na następny dzień.

    Args:
        prediction_result: Słownik z kluczami 'prediction' i 'probability'.
    """
    probability_pct = prediction_result["probability"] * 100

    st.subheader("🔮 Predykcja na następną sesję")

    if prediction_result["prediction"] == 1:
        st.success(
            f"**📈 Prognoza: WZROST**\n\n"
            f"Prawdopodobieństwo wzrostu: **{probability_pct:.1f}%**"
        )
    else:
        st.error(
            f"**📉 Prognoza: SPADEK**\n\n"
            f"Prawdopodobieństwo wzrostu: **{probability_pct:.1f}%**"
        )

    st.progress(prediction_result["probability"])
    st.caption(
        "⚠️ Predykcja opiera się na historycznych danych technicznych. "
        "Nie stanowi porady inwestycyjnej."
    )


def render_accuracy_badge(asset_name: str, prepared_data: dict) -> None:
    """
    Wyświetla dokładność modelu na danych testowych.

    Args:
        asset_name: Nazwa aktywa.
        prepared_data: Słownik z danymi testowymi.
    """
    from sklearn.metrics import accuracy_score
    from model.train import get_model_paths

    classifier, _ = get_model(asset_name)
    if classifier is None:
        return

    predictions = classifier.predict(prepared_data["X_test"])
    accuracy = accuracy_score(prepared_data["y_test"], predictions)

    st.caption(f"Dokładność modelu na danych testowych: **{accuracy:.1%}**")


def main() -> None:
    """Główna funkcja uruchamiająca aplikację Streamlit."""
    st.title("📈 Market Predictor")
    st.markdown(
        "Predykcja kierunku ceny aktywów finansowych "
        "z wykorzystaniem Gradient Boosting i analizy technicznej."
    )

    # Wybór aktywa w sidebarze
    with st.sidebar:
        st.header("⚙️ Ustawienia")
        selected_asset = st.selectbox(
            "Wybierz aktywo",
            options=list(AVAILABLE_ASSETS.keys()),
            format_func=lambda name: ASSET_LABELS.get(name, name),
        )

        show_returns = st.checkbox("Pokaż wykres zwrotów", value=False)

        st.divider()
        st.caption("Dane historyczne: Yahoo Finance")
        st.caption("Model: Gradient Boosting Classifier")

    # Wczytaj dane i model
    with st.spinner(f"Wczytywanie danych dla {selected_asset}..."):
        prepared_data = get_prepared_data(selected_asset)

    if prepared_data is None:
        st.stop()

    raw_df = prepared_data["raw_df"]

    # Metryki bieżące
    render_metrics_row(raw_df, selected_asset)
    st.divider()

    # Wykres ceny
    render_price_chart(raw_df, ASSET_LABELS[selected_asset])

    if show_returns:
        render_return_chart(raw_df)

    st.divider()

    # Sekcja predykcji
    col_pred, col_info = st.columns([1, 1])

    with col_pred:
        classifier, scaler = get_model(selected_asset)

        if classifier is None:
            st.info(
                "Model nie został jeszcze wytrenowany. "
                "Uruchom: `python model/train.py`"
            )
        else:
            # Pobierz cechy ostatniego dnia jako słownik
            last_row_features = raw_df.iloc[-1].to_dict()

            result = predict_next_day(last_row_features, classifier, scaler)
            render_prediction_card(result)
            render_accuracy_badge(selected_asset, prepared_data)

    with col_info:
        st.subheader("📋 Cechy modelu")
        st.markdown("""
        Model wykorzystuje następujące wskaźniki techniczne:

        | Cecha | Opis |
        |---|---|
        | `return_1d` | Dzienny zwrot procentowy |
        | `ma_7` | Średnia krocząca 7 dni |
        | `ma_30` | Średnia krocząca 30 dni |
        | `ma_ratio` | Stosunek MA7 / MA30 |
        | `volatility_7` | Zmienność 7-dniowa |
        | `high_low_range` | Zasięg dzienny / cena |
        | `volume_change` | Zmiana wolumenu |
        """)

        last_date = raw_df["Date"].iloc[-1].strftime("%Y-%m-%d")
        total_records = len(raw_df)
        st.caption(f"Ostatnia sesja w danych: **{last_date}**")
        st.caption(f"Liczba rekordów: **{total_records}**")


if __name__ == "__main__":
    main()
