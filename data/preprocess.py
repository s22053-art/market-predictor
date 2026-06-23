"""
Moduł odpowiedzialny za wczytywanie i przygotowanie danych rynkowych.
Tworzy rozbudowane cechy techniczne (feature engineering) na podstawie danych OHLCV.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


# Dostępne aktywa i odpowiadające im pliki CSV
AVAILABLE_ASSETS = {
    "NASDAQ": "NASDAQ_historical_data.csv",
    "SP500": "SP500_historical_data.csv",
    "BITCOIN": "BITCOIN_historical_data.csv",
    "ETHEREUM": "ETHEREUM_historical_data.csv",
}

# Okna czasowe dla wskaźników kroczących
WINDOW_SHORT = 7
WINDOW_MED = 14
WINDOW_LONG = 30

# Proporcja danych testowych (ostatnie 20% chronologicznie)
TEST_SIZE = 0.2

# Katalog z danymi
DATA_DIR = Path(__file__).resolve().parent


def load_raw_data(asset_name: str) -> pd.DataFrame:
    """
    Wczytuje surowe dane historyczne dla wybranego aktywa.

    Args:
        asset_name: Nazwa aktywa (np. 'NASDAQ', 'BITCOIN').

    Returns:
        DataFrame z kolumnami: Date, Close, High, Low, Open, Volume.

    Raises:
        ValueError: Gdy podana nazwa aktywa jest nieznana.
        FileNotFoundError: Gdy plik CSV nie istnieje.
    """
    if asset_name not in AVAILABLE_ASSETS:
        raise ValueError(
            f"Nieznane aktywo: '{asset_name}'. "
            f"Dostępne: {list(AVAILABLE_ASSETS.keys())}"
        )

    filepath = DATA_DIR / AVAILABLE_ASSETS[asset_name]
    if not filepath.exists():
        raise FileNotFoundError(f"Brak pliku danych: {filepath}")

    # Pomiń wiersz z nazwą tickera (wiersz 2 w pliku yfinance)
    dataframe = pd.read_csv(filepath, skiprows=[1], parse_dates=["Date"])
    dataframe = dataframe.sort_values("Date").reset_index(drop=True)

    for column in ["Close", "High", "Low", "Open", "Volume"]:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    dataframe = dataframe.dropna(subset=["Close"])
    return dataframe


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """
    Oblicza wskaźnik RSI (Relative Strength Index).

    Args:
        series: Seria cen zamknięcia.
        window: Liczba okresów (domyślnie 14).

    Returns:
        Seria wartości RSI w przedziale 0–100.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs_ratio = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs_ratio))


def compute_bollinger_position(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Oblicza pozycję ceny względem wstęg Bollingera (0 = dolna, 1 = górna).

    Args:
        series: Seria cen zamknięcia.
        window: Liczba okresów (domyślnie 20).

    Returns:
        Seria wartości pozycji w przedziale [0, 1].
    """
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    upper_band = rolling_mean + 2 * rolling_std
    lower_band = rolling_mean - 2 * rolling_std
    band_width = upper_band - lower_band + 1e-10
    return (series - lower_band) / band_width


def compute_macd_signal(series: pd.Series) -> pd.Series:
    """
    Oblicza różnicę MACD minus linia sygnału (MACD histogram).

    Args:
        series: Seria cen zamknięcia.

    Returns:
        Seria wartości histogramu MACD.
    """
    ema_12 = series.ewm(span=12, adjust=False).mean()
    ema_26 = series.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal_line


def build_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Tworzy rozbudowane cechy techniczne na podstawie danych OHLCV.

    Cechy obejmują:
        - zwroty za 1, 3, 5 dni
        - średnie kroczące i ich stosunki
        - RSI (14 dni)
        - Bollinger Band position
        - MACD histogram
        - zmienność krótko- i średnioterminowa
        - zasięg dzienny i wolumen

    Args:
        dataframe: Surowy DataFrame z danymi rynkowymi.

    Returns:
        DataFrame z cechami i kolumną target (bez braków danych).
    """
    df = dataframe.copy()

    # Zwroty za różne okresy
    df["return_1d"] = df["Close"].pct_change(1)
    df["return_3d"] = df["Close"].pct_change(3)
    df["return_5d"] = df["Close"].pct_change(5)

    # Średnie kroczące i ich relacje
    df["ma_7"] = df["Close"].rolling(window=WINDOW_SHORT).mean()
    df["ma_14"] = df["Close"].rolling(window=WINDOW_MED).mean()
    df["ma_30"] = df["Close"].rolling(window=WINDOW_LONG).mean()
    df["ma_ratio_short"] = df["ma_7"] / (df["ma_14"] + 1e-10)
    df["ma_ratio_long"] = df["ma_14"] / (df["ma_30"] + 1e-10)
    df["price_above_ma30"] = (df["Close"] > df["ma_30"]).astype(int)

    # Oscylatory momentum
    df["rsi_14"] = compute_rsi(df["Close"], window=WINDOW_MED)
    df["bollinger_pos"] = compute_bollinger_position(df["Close"])
    df["macd_hist"] = compute_macd_signal(df["Close"])

    # Zmienność
    df["volatility_7"] = df["return_1d"].rolling(window=WINDOW_SHORT).std()
    df["volatility_14"] = df["return_1d"].rolling(window=WINDOW_MED).std()

    # Cechy cenowe
    df["high_low_range"] = (df["High"] - df["Low"]) / (df["Close"] + 1e-10)
    df["open_close_gap"] = (df["Close"] - df["Open"]) / (df["Open"] + 1e-10)

    # Wolumen
    df["volume_change"] = df["Volume"].pct_change()
    df["volume_ma7"] = df["Volume"].rolling(window=WINDOW_SHORT).mean()
    df["volume_ratio"] = df["Volume"] / (df["volume_ma7"] + 1e-10)

    # Zmienna docelowa: czy cena wzrośnie następnego dnia?
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLUMNS = [
    "return_1d", "return_3d", "return_5d",
    "ma_ratio_short", "ma_ratio_long", "price_above_ma30",
    "rsi_14", "bollinger_pos", "macd_hist",
    "volatility_7", "volatility_14",
    "high_low_range", "open_close_gap",
    "volume_change", "volume_ratio",
]


def split_and_scale(dataframe: pd.DataFrame) -> dict:
    """
    Rozdziela dane chronologicznie na zbiory treningowy i testowy
    oraz standaryzuje cechy.

    Uwaga: shuffle=False zachowuje kolejność czasową – niezbędne
    przy danych szeregów czasowych.

    Args:
        dataframe: DataFrame z cechami i kolumną 'target'.

    Returns:
        Słownik z X_train, X_test, y_train, y_test, scaler, dates_test.
    """
    cutoff = int(len(dataframe) * (1 - TEST_SIZE))

    train_df = dataframe.iloc[:cutoff]
    test_df = dataframe.iloc[cutoff:]

    features_train = train_df[FEATURE_COLUMNS]
    features_test = test_df[FEATURE_COLUMNS]
    target_train = train_df["target"]
    target_test = test_df["target"]
    dates_test = test_df["Date"]

    scaler = StandardScaler()
    features_train_scaled = scaler.fit_transform(features_train)
    features_test_scaled = scaler.transform(features_test)

    return {
        "X_train": features_train_scaled,
        "X_test": features_test_scaled,
        "y_train": target_train,
        "y_test": target_test,
        "scaler": scaler,
        "dates_test": dates_test,
        "feature_names": FEATURE_COLUMNS,
    }


def prepare_data(asset_name: str) -> dict:
    """
    Główna funkcja przygotowania danych – łączy wszystkie kroki.

    Args:
        asset_name: Nazwa aktywa (np. 'NASDAQ', 'BITCOIN').

    Returns:
        Słownik gotowy do trenowania modelu oraz surowy DataFrame.
    """
    raw_df = load_raw_data(asset_name)
    featured_df = build_features(raw_df)
    prepared = split_and_scale(featured_df)
    prepared["raw_df"] = featured_df
    return prepared
