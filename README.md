# VisualChess Move Tracker

System rozpoznający ruchy szachowe z nagrania wideo, sprawdzający ich zgodność z zasadami i zapisujący partię w notacji szachowej.

## Założenia
* Klasyczne przetwarzanie obrazu (OpenCV, NumPy) — bez sieci neuronowych.
* Walidacja ruchów i zapis partii przez `python-chess`.

## Uruchomienie
```bash
pip install -r requirements.txt
python src/main.py