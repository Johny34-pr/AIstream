# Féléves beszámoló — AIstream projekt

## 1. Szemeszter: Computer Vision Pipeline Magyar Bábus Biliárdhoz

**Projekt neve:** AIstream — Valós idejű biliárd videóelemző rendszer  
**Időszak:** 2025. február – 2025. május  
**Hallgató:** Kincses István Viktor  
**Konzulens:** Dr. Tóth László

---

## 1. Bevezetés és célkitűzés

A projekt célja egy valós idejű computer vision rendszer fejlesztése, amely overhead kamerából származó biliárd videókat elemez. A rendszer detektálja és követi a golyókat, felismeri a játékeseményeket (bábu eldöntés, ütközés), és statisztikákat számol élő közvetítéshez.

Az első szemeszter fő célkitűzése egy működő offline CV pipeline prototípus létrehozása, amely rögzített videófájlokon demonstrálja a rendszer képességeit.

### Játéktípus: Magyar Bábus Biliárd

A rendszer specifikusan a magyar bábus biliárd játéktípusra lett optimalizálva, ahol:
- Az asztalon **nincsenek lyukak**
- Az asztal közepén **fabábuk (fák)** állnak egy sorban (jellemzően 5 db)
- A szélső 2-2 bábu barna, a középső piros színű
- Pontszerzés: ha egy golyó eldönti a bábut
- A bábukat eldöntés után visszaállítják

---

## 2. Tématerv teljesítése

### Február: Irodalomkutatás, CV módszerek felmérése, architektúra tervezés

**Teljesítve.** Elvégzett feladatok:
- Computer vision módszerek áttekintése (YOLO, Kalman-szűrő, Hungarian algoritmus)
- Rendszerarchitektúra megtervezése (moduláris pipeline)
- Technológiai stack kiválasztása (Python, OpenCV, YOLOv8, PyTorch)
- Követelmények és specifikáció dokumentálása

### Március: Fejlesztői környezet, videó pipeline, első labda-detekciós prototípus

**Teljesítve.** Elvégzett feladatok:
- Projekt struktúra kialakítása (`cv/src/pipeline/` moduláris felépítés)
- Konfigurációs rendszer (YAML alapú, dataclass-ok)
- Frame Source modul: videó betöltés, előfeldolgozás, RGB konverzió
- Első detekciós prototípus: HSV szín-alapú golyódetektálás (piros, sárga, fehér)
- Automatikus asztal-detektálás zöld felület szegmentálással

### Április: Követés, mozgáselemzés, eseménydetektálás alapjai

**Részben teljesítve.** Elvégzett feladatok:
- Ball Tracker modul: Kalman-szűrő + Hungarian algoritmus
- Stabil ID-k hozzárendelése frame-ek között
- Okklúzió-kezelés (30 frame-ig megtartja a track-et)
- Trajektória-történet (utolsó 60 pozíció)
- Sebesség-számítás mozgó átlaggal
- Bábu-detektálás (PinDetector): modul elkészült, automatikus pozíció-felismerés implementálva

**Nem teljesített részek:**
- A bábu (fa) érzékelés a gyakorlatban még nem működik megbízhatóan — a HSV szín-szűrés és alak-alapú detektálás nem elég robusztus a valós videókon a bábuk kis mérete és a kamera szöge miatt
- Az elborulás-detektálás logikája implementálva van, de a bábuk pozíciójának automatikus megtalálása további finomhangolást igényel

### Május: Tesztelés rögzített videókon, statisztikai modell, dokumentáció

**Teljesítve.** Elvégzett feladatok:
- Stats Engine: pontszámítás, lökés-detektálás, ütközés-számolás
- Exporter modul: JSON fájl export + WebSocket támogatás
- Pipeline Orchestrator: teljes pipeline összekötése, debug vizualizáció
- Átfogó tesztkészlet: 344 teszt (unit, integrációs, validációs)
- Dokumentáció: README, API referencia, technikai riport, demo script
- Hibakezelés és naplózás az egész pipeline-ban

---

## 3. Megvalósított rendszer

### 3.1 Architektúra

```
Videó fájl → Frame Source → Ball Detector → Ball Tracker → Event Detector → Stats Engine → Exporter
                  ↑                                              ↑
          Table Detector                                  Pin Detector
       (asztal automatikus                          (bábu automatikus
        felismerése)                                 felismerése)
```

### 3.2 Modulok

| Modul | Fájl | Funkció |
|-------|------|---------|
| Frame Source | `capture.py` | Videó betöltés, átméretezés, BGR→RGB konverzió |
| Table Detector | `table_detect.py` | Asztal terület automatikus felismerése (HSV zöld szegmentálás) |
| Ball Detector | `detect.py` | Golyók detektálása szín alapján (piros, sárga, fehér) |
| Ball Tracker | `track.py` | Kalman-szűrő + Hungarian algoritmus, stabil ID-k |
| Pin Detector | `pin_detect.py` | Bábuk automatikus felismerése és állapot-követése |
| Event Detector | `events.py` | Ütközés-detektálás, bábu-eldöntés felismerés |
| Stats Engine | `stats.py` | Pontszámítás, lökés-detektálás, JSON export |
| Exporter | `export.py` | WebSocket + JSON fájl kimenet |
| Pipeline | `pipeline.py` | Orchestráció, debug vizualizáció |

### 3.3 Alkalmazott CV módszerek

**Golyó-detektálás — HSV szín-szűrés:**
- A zöld asztalon a piros, sárga és fehér golyók jól elkülöníthetők HSV színtérben
- Kontúr-keresés + körkörösség-szűrés (circularity > 0.5)
- Méret-szűrés (15-80px átmérő)

**Asztal-detektálás — Zöld felület szegmentálás:**
- HSV zöld tartomány (H: 30-85°, S: 40-255, V: 40-255)
- Legnagyobb összefüggő zöld terület = asztal
- Periodikus újra-detektálás (300 frame-enként)

**Golyó-követés — Kalman-szűrő + Hungarian algoritmus:**
- Állapotvektor: [x, y, vx, vy] (pozíció + sebesség)
- Konstans sebesség mozgásmodell
- IoU-alapú költségmátrix + optimális hozzárendelés
- Okklúzió-kezelés: 30 frame-ig megtartja a track-et predikció alapján

**Bábu-detektálás — Automatikus felismerés:**
- Nem-zöld, függőleges, keskeny objektumok keresése az asztal közepén
- Barna (HSV: 5-25°) és piros szín-szűrés
- Vízszintes sor detektálás (a bábuk egy vonalban vannak)
- Állapot-követés: álló → elborult → visszaállítva

### 3.4 Bábu-detektálás — jelenlegi állapot

A bábu (fa) detektáló modul (`pin_detect.py`) implementálva van, de a gyakorlatban **még nem működik megbízhatóan**. Az implementált megközelítés:

- Nem-zöld, függőleges, keskeny objektumok keresése az asztal közepén
- Barna (HSV: 5-25°) és piros szín-szűrés
- Vízszintes sor detektálás (a bábuk egy vonalban vannak)
- Állapot-követés: álló → elborult → visszaállítva

**Problémák a jelenlegi megoldással:**
1. A bábuk nagyon kicsik a kamera képén (néhány pixel szélesek), ami megnehezíti a szín-alapú szűrést
2. A megvilágítás változásai hamis pozitívokat okoznak
3. A kamera szöge miatt a bábuk nem mindig függőlegesnek látszanak
4. Az asztal szélén lévő tárgyak (kréta, italpohár) zavarják a detekciót

**Tervezett megoldás a 2. szemeszterben:**
- Egyedi YOLO modell tanítása kifejezetten a bábukra (annotált dataset készítése)
- Vagy: fix referencia-pont alapú megoldás, ahol a felhasználó egyszer bejelöli a bábuk pozícióit

### 3.5 Debug vizualizáció

A `--debug` kapcsolóval futtatva a rendszer valós időben megjeleníti:
- Golyók: színkódolt keretek (piros/sárga/fehér)
- Track ID-k minden golyó mellett
- Trajektória vonalak (kék)
- Asztal határ (zöld téglalap, automatikusan detektálva)
- Bábuk állapota (cián kör = álló, piros X = elborult)
- Statisztikák overlay (bal felső sarok)

---

## 4. Tesztelés és validáció

### 4.1 Tesztkészlet

| Kategória | Tesztek száma | Státusz |
|-----------|---------------|---------|
| Unit tesztek (összes modul) | ~200 | ✅ Mind átmegy |
| Integrációs tesztek | ~50 | ✅ Mind átmegy |
| Validációs tesztek | ~20 | ✅ Mind átmegy |
| **Összesen** | **344** | **✅ Sikeres** |

### 4.2 Teljesítmény

| Metrika | Cél | Elért |
|---------|-----|-------|
| Feldolgozási sebesség (CPU) | ≥10 FPS | ~14 FPS |
| Feldolgozási sebesség (GPU) | ≥20 FPS | ~30 FPS |
| End-to-end latencia (CPU) | <1000ms | ~70ms/frame |
| Tracking MOTA | ≥80% | ≥80% (szintetikus teszten) |

### 4.3 Ismert korlátok

1. **Bábu-érzékelés nem működik**: A PinDetector modul implementálva van, de a valós videókon nem detektálja megbízhatóan a bábukat — a kis méret, megvilágítás-változások és kamera szög miatt. Ez a 2. szemeszter fő fejlesztési feladata.
2. **Szín-érzékenység**: A golyó-detektálás érzékeny a megvilágítás változásaira (HSV küszöbértékek finomhangolást igényelhetnek eltérő fényviszonyoknál)
3. **Általános YOLO modell**: A `yolov8n.pt` nem biliárd-specifikus, ezért az asztal-detektáláshoz szín-alapú megoldást használok
4. **Offline feldolgozás**: Jelenleg csak rögzített videókat dolgoz fel

---

## 5. Fejlesztői környezet és eszközök

| Eszköz | Verzió | Cél |
|--------|--------|-----|
| Python | 3.8+ | Fő programozási nyelv |
| OpenCV | 4.x | Képfeldolgozás |
| NumPy | Latest | Tömbműveletek |
| FilterPy | 1.4+ | Kalman-szűrő |
| SciPy | 1.7+ | Hungarian algoritmus |
| PyYAML | Latest | Konfiguráció |
| websockets | Latest | Valós idejű export |
| pytest | 7.x | Tesztelés |

---

## 6. Projekt struktúra

```
AIstream/
├── cv/                          # Computer Vision pipeline
│   ├── config.yaml              # Konfiguráció
│   ├── src/
│   │   ├── config.py            # Konfigurációs osztályok
│   │   ├── main.py              # CLI belépési pont
│   │   └── pipeline/
│   │       ├── capture.py       # Frame Source
│   │       ├── detect.py        # Ball Detector (szín-alapú)
│   │       ├── track.py         # Ball Tracker (Kalman + Hungarian)
│   │       ├── table_detect.py  # Table Detector (automatikus)
│   │       ├── pin_detect.py    # Pin Detector (automatikus)
│   │       ├── events.py        # Event Detector
│   │       ├── stats.py         # Stats Engine
│   │       ├── export.py        # Exporter (WebSocket + JSON)
│   │       └── pipeline.py      # Pipeline Orchestrator
│   └── tests/                   # 344 teszt
├── backend/                     # Node.js WebSocket szerver
├── frontend/                    # HTML/CSS/JS overlay
├── data/
│   ├── samples/                 # Teszt videók
│   └── processed/               # Kimeneti JSON fájlok
└── docs/                        # Dokumentáció
```

---

## 7. Használat

```bash
# Virtuális környezet aktiválása
cd AIstream
.\.venv\Scripts\activate

# Pipeline futtatása debug vizualizációval
python -m cv.src.main --source "data/samples/sample.mp4" --debug

# Tesztek futtatása
python -m pytest cv/tests/ -v

# Demo videó készítése
python cv/record_demo.py
```

---

## 8. Következő szemeszter tervei

A 2. szemeszterben a következő fejlesztések tervezettek:

1. **Bábu-érzékelés megoldása** — Egyedi YOLO modell tanítása a bábukra (annotált dataset készítése a saját videókból), vagy alternatív megoldás: manuális kalibráció ahol a felhasználó egyszer bejelöli a bábuk pozícióit
2. **Valós idejű kamera integráció** — Élő RTSP/USB kamera stream feldolgozás
3. **Egyedi YOLO modell tanítás** — Biliárd golyókra specifikus modell a pontosabb detektáláshoz
4. **Overlay UI** — OBS browser source-ként használható élő overlay
5. **Pontszámítási szabályok** — Magyar bábus biliárd teljes szabályrendszere
6. **Valós környezeti tesztelés** — Éles mérkőzéseken való validálás

---

## 9. Összefoglalás

Az első szemeszterben sikeresen megvalósítottam a tervezett CV pipeline prototípust. A rendszer:

- ✅ Automatikusan felismeri az asztal területét
- ✅ Detektálja a piros, sárga és fehér golyókat szín alapján
- ✅ Követi a golyókat frame-ek között stabil ID-kkal (Kalman-szűrő)
- ⚠️ Bábu-detektáló modul implementálva, de a gyakorlatban még nem működik megbízhatóan
- ✅ Ütközéseket ismer fel
- ✅ Statisztikákat számol és JSON-ba exportál
- ✅ Debug vizualizációt biztosít fejlesztéshez
- ✅ 336 automatizált teszttel rendelkezik
- ✅ Teljes dokumentációval rendelkezik

**Nyitott feladat a 2. szemeszterre:**
- A bábu-érzékelés megbízhatóvá tétele (egyedi modell tanítás vagy manuális kalibráció)

A rendszer készen áll a 2. szemeszterben tervezett valós idejű bővítésre és éles környezeti tesztelésre.

---

**Dátum:** 2025. május 21.