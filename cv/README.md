# CV Pipeline — Magyar Bábus Biliárd

Biliárd videó elemző pipeline, ami overhead kamerából detektálja a golyókat, követi a mozgásukat, és felismeri az eseményeket.

## Telepítés

```bash
cd cv
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Futtatás

```bash
# Debug vizualizációval (ablakban mutatja az eredményt)
python -m cv.src.main --source "data/samples/sample.mp4" --debug

# Háttérben, JSON exporttal
python -m cv.src.main --source "data/samples/sample.mp4"
```

A kimenet a `data/processed/` mappába kerül JSON formátumban.

## Konfiguráció

A `cv/config.yaml` fájlban állítható:
- `camera.source` — videó fájl elérési útja
- `table.bounds` — asztal határok (automatikusan is detektálja)
- `table.game_type` — játéktípus ("5pin" = magyar bábus)
- `runtime.debug` — vizualizáció be/ki

## Tesztek

```bash
python -m pytest cv/tests/ -v
```

## Projekt felépítés

```
cv/src/pipeline/
├── capture.py       — Videó betöltés, frame előfeldolgozás
├── detect.py        — Golyó detektálás (szín-alapú: piros, sárga, fehér)
├── track.py         — Golyó követés (Kalman-szűrő + Hungarian algoritmus)
├── table_detect.py  — Asztal terület automatikus felismerése
├── pin_detect.py    — Bábu detektálás (fejlesztés alatt)
├── events.py        — Esemény felismerés (ütközés, bábu eldöntés)
├── stats.py         — Statisztika számítás
├── export.py        — JSON/WebSocket export
└── pipeline.py      — Pipeline összekötés, debug vizualizáció
```
