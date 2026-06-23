#!/bin/bash
# Skrypt uruchamiający aplikację Market Predictor.
# Automatycznie instaluje zależności, trenuje modele i uruchamia aplikację.

set -e

echo "📦 Instalowanie zależności..."
pip install -r requirements.txt --quiet

echo "🧠 Trenowanie modeli (jeśli jeszcze nie istnieją)..."
MODELS_EXIST=true
for ASSET in NASDAQ SP500 BITCOIN ETHEREUM; do
    if [ ! -f "model/saved/${ASSET}_model.pkl" ]; then
        MODELS_EXIST=false
        break
    fi
done

if [ "$MODELS_EXIST" = false ]; then
    python model/train.py
else
    echo "   Modele już istnieją – pomijam trenowanie."
fi

echo "🚀 Uruchamianie aplikacji..."
streamlit run app/streamlit_app.py
