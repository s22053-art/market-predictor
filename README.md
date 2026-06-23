# 📈 Market Predictor

Aplikacja webowa zbudowana w Streamlit, która przewiduje kierunek ceny
aktywów finansowych na następną sesję giełdową przy użyciu modelu
uczenia maszynowego (Gradient Boosting Classifier).

Obsługiwane aktywa: **NASDAQ**, **S&P 500**, **Bitcoin**, **Ethereum**.

---

## Opis działania

Model analizuje historyczne dane OHLCV (Open, High, Low, Close, Volume)
i na ich podstawie oblicza wskaźniki analizy technicznej:

- dzienne zwroty procentowe,
- średnie kroczące (7 i 30 dni),
- zmienność krótkoterminową,
- zasięg dzienny oraz zmiany wolumenu.

Na podstawie tych cech model klasyfikuje, czy cena zamknięcia następnej
sesji będzie **wyższa** (wzrost) czy **niższa** (spadek) od bieżącej.

> ⚠️ Predykcja cen aktywów finansowych jest zadaniem trudnym – rynki są
> bliskie hipotezie rynku efektywnego. Dokładność modelu (~50–55%) jest
> typowa dla tego rodzaju zadań i odzwierciedla losowość rynku.
> Aplikacja ma charakter edukacyjny i **nie stanowi porady inwestycyjnej**.

---

## Struktura projektu

```
market-predictor/
│
├── data/                       # Przygotowanie danych
│   ├── __init__.py
│   ├── preprocess.py           # Wczytywanie, feature engineering, skalowanie
│   ├── NASDAQ_historical_data.csv
│   ├── SP500_historical_data.csv
│   ├── BITCOIN_historical_data.csv
│   └── ETHEREUM_historical_data.csv
│
├── model/                      # Trenowanie i predykcja
│   ├── __init__.py
│   ├── train.py                # Trenowanie, ocena, zapis/wczytanie modelu
│   └── saved/                  # Artefakty .pkl – generowane automatycznie
│
├── app/                        # Serwowanie aplikacji
│   ├── __init__.py
│   ├── streamlit_app.py        # Główny interfejs Streamlit
│   └── charts.py               # Moduł pomocniczy do tworzenia wykresów
│
├── requirements.txt            # Zależności projektu
├── run.sh                      # Skrypt uruchamiający (Linux/macOS)
└── README.md                   # Dokumentacja projektu
```

---

## Uruchomienie

### Wymagania wstępne

- Python 3.10 lub nowszy
- pip

### Sposób 1 – skrypt automatyczny (Linux / macOS)

```bash
chmod +x run.sh
./run.sh
```

Skrypt automatycznie:
1. zainstaluje wymagane pakiety,
2. wytrenuje modele dla wszystkich aktywów (jeśli nie istnieją),
3. uruchomi aplikację Streamlit.

### Sposób 2 – ręczne uruchomienie (Windows i inne)

```bash
# 1. Instalacja zależności
pip install -r requirements.txt

# 2. Trenowanie modeli (wszystkie 4 aktywa)
python model/train.py

# 3. Uruchomienie aplikacji
streamlit run app/streamlit_app.py
```

Aplikacja będzie dostępna pod adresem: **http://localhost:8501**

---

## Dane wejściowe

Pliki CSV wygenerowane przez `yfinance` dla okresu 2000–2026.
Każdy plik zawiera kolumny: `Date, Close, High, Low, Open, Volume`.

Aby pobrać świeże dane, uruchom:

```bash
pip install yfinance
python download_market_data.py
```

---

## Cechy modelu (feature engineering)

| Cecha | Opis |
|---|---|
| `return_1d` | Dzienny zwrot procentowy ceny zamknięcia |
| `ma_7` | 7-dniowa średnia krocząca (Short MA) |
| `ma_30` | 30-dniowa średnia krocząca (Long MA) |
| `ma_ratio` | Stosunek MA7/MA30 – sygnał trendu |
| `volatility_7` | 7-dniowe odchylenie standardowe zwrotów |
| `high_low_range` | (High − Low) / Close – zasięg dzienny |
| `volume_change` | Procentowa zmiana wolumenu |

Zmienna docelowa (`target`): `1` jeśli cena następnego dnia > cena dzisiaj, `0` wpp.

---

## Technologie

- **Python 3.10+**
- **Streamlit** – interfejs webowy
- **scikit-learn** – Gradient Boosting Classifier
- **pandas / numpy** – przetwarzanie danych

---

## Jakość kodu

Projekt spełnia wymogi **PEP8** i uzyskuje ≥ 8 punktów w pylint:

```bash
pylint data/ model/ app/
```
