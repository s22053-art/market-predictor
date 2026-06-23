"""
Moduł odpowiedzialny za trenowanie modelu predykcji kierunku ceny,
jego ocenę i zapis/wczytywanie artefaktów dla każdego aktywa osobno.
Wykorzystuje GridSearchCV z TimeSeriesSplit – poprawna walidacja
krzyżowa dla danych szeregów czasowych.
"""

import pickle
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from data.preprocess import AVAILABLE_ASSETS, prepare_data


# Katalog zapisu modeli
MODEL_DIR = Path(__file__).resolve().parent / "saved"

# Siatka hiperparametrów – zbilansowana między jakością a czasem trenowania
PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
}

# Liczba foldów TimeSeriesSplit (nie miesza przyszłości z przeszłością)
CV_SPLITS = 3


def get_model_paths(asset_name: str) -> dict:
    """
    Zwraca ścieżki do plików modelu i scalera dla danego aktywa.

    Args:
        asset_name: Nazwa aktywa (np. 'NASDAQ').

    Returns:
        Słownik ze ścieżkami: model_path, scaler_path.
    """
    return {
        "model_path": MODEL_DIR / f"{asset_name}_model.pkl",
        "scaler_path": MODEL_DIR / f"{asset_name}_scaler.pkl",
    }


def train_model(prepared_data: dict) -> GradientBoostingClassifier:
    """
    Trenuje GradientBoostingClassifier z przeszukiwaniem hiperparametrów.
    Używa TimeSeriesSplit zamiast zwykłego k-fold, aby nie dopuścić
    do wycieku danych z przyszłości do zbioru treningowego.

    Args:
        prepared_data: Słownik z danymi z modułu data.preprocess.

    Returns:
        Najlepszy wytrenowany klasyfikator.
    """
    base_classifier = GradientBoostingClassifier(random_state=42)
    time_series_cv = TimeSeriesSplit(n_splits=CV_SPLITS)

    grid_search = GridSearchCV(
        estimator=base_classifier,
        param_grid=PARAM_GRID,
        cv=time_series_cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(prepared_data["X_train"], prepared_data["y_train"])

    print(f"  Najlepsze parametry: {grid_search.best_params_}")
    print(f"  CV accuracy (train): {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def evaluate_model(classifier: GradientBoostingClassifier, prepared_data: dict) -> dict:
    """
    Ocenia skuteczność modelu na zbiorze testowym.

    Args:
        classifier: Wytrenowany klasyfikator.
        prepared_data: Słownik z danymi testowymi.

    Returns:
        Słownik z metrykami: accuracy i report tekstowy.
    """
    predictions = classifier.predict(prepared_data["X_test"])
    accuracy = accuracy_score(prepared_data["y_test"], predictions)
    report = classification_report(prepared_data["y_test"], predictions)
    return {"accuracy": accuracy, "report": report}


def save_artifacts(asset_name: str, classifier, scaler) -> None:
    """
    Zapisuje model i scaler do plików .pkl dla danego aktywa.

    Args:
        asset_name: Nazwa aktywa.
        classifier: Wytrenowany model.
        scaler: Dopasowany StandardScaler.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    paths = get_model_paths(asset_name)

    with open(paths["model_path"], "wb") as model_file:
        pickle.dump(classifier, model_file)

    with open(paths["scaler_path"], "wb") as scaler_file:
        pickle.dump(scaler, scaler_file)


def load_artifacts(asset_name: str) -> tuple:
    """
    Wczytuje model i scaler dla danego aktywa.

    Args:
        asset_name: Nazwa aktywa.

    Returns:
        Tuple (classifier, scaler).

    Raises:
        FileNotFoundError: Gdy model nie został jeszcze wytrenowany.
    """
    paths = get_model_paths(asset_name)

    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(
                f"Brak modelu dla '{asset_name}'. "
                f"Uruchom: python model/train.py"
            )

    with open(paths["model_path"], "rb") as model_file:
        classifier = pickle.load(model_file)

    with open(paths["scaler_path"], "rb") as scaler_file:
        scaler = pickle.load(scaler_file)

    return classifier, scaler


def predict_next_day(latest_features: dict, classifier, scaler) -> dict:
    """
    Przewiduje kierunek ceny na następny dzień.

    Args:
        latest_features: Słownik z wartościami cech dla ostatniego dnia.
        classifier: Wytrenowany klasyfikator.
        scaler: Dopasowany scaler.

    Returns:
        Słownik z prediction (0/1) i probability wzrostu.
    """
    import pandas as pd
    from data.preprocess import FEATURE_COLUMNS

    features_df = pd.DataFrame([latest_features])[FEATURE_COLUMNS]
    features_scaled = scaler.transform(features_df)

    prediction = classifier.predict(features_scaled)[0]
    probability = classifier.predict_proba(features_scaled)[0][1]

    return {
        "prediction": int(prediction),
        "probability": float(probability),
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    for asset in AVAILABLE_ASSETS:
        print(f"\n{'='*45}")
        print(f"  Aktywo: {asset}")
        print(f"{'='*45}")

        print("  Przygotowanie danych...")
        data = prepare_data(asset)

        print("  Trenowanie (GridSearchCV + TimeSeriesSplit)...")
        model = train_model(data)

        print("  Ocena modelu na zbiorze testowym...")
        metrics = evaluate_model(model, data)
        print(f"  Dokładność (test): {metrics['accuracy']:.4f}")
        print(metrics["report"])

        print("  Zapisywanie artefaktów...")
        save_artifacts(asset, model, data["scaler"])
        print(f"  ✓ Zapisano.")

    print("\n✓ Wszystkie modele gotowe.")
