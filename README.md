# BrawlBotUltimate

Mac-App, die den iPhone-Bildschirm per USB spiegelt und Brawl Stars automatisch spielt – ohne KI-Modell (klassische Bildverarbeitung, OpenCV/numpy, macOS-Texterkennung).

## Bilder
![Erkennung im Kampf](docs/screenshots/tracking.jpg)
*Erkennung auf einem gespeicherten Kampfbild (Overlay ⌘O): Mauern (weiß), Tonnen (lila), Spieler (grün) und Gegner (rot) mit Trefferoval, Wege mit Abständen in Kacheln, Reichweite des Brawlers als dünne Ellipse, oben der Sicherheitsfaktor. Aus dem Bild gerendert mit denselben Erkennern wie in der App, nicht live aufgenommen – in diesem Bild werden Mitspieler und Ball nicht erkannt, und die kleine lila Fläche rechts neben dem Ball ist eine falsch erkannte Tonne.*

![Bot-Fenster](docs/screenshots/settings.png)
*Bot-Fenster (⚙︎-Knopf): Spielart, Modus, Brawler, Zielen, Trophäen-Ziel und der AN/AUS-Schalter (rot = aus, grün = an, gelb = an mit Trophäen-Ziel).*

## Ordner
```
BrawlBot.app            Start per Doppelklick (kein Terminal-Fenster)
settings.json           Fenster-/Bot-Einstellungen (wird von der App geschrieben; nicht im Git – Vorlage: settings.example.json, dort `player_name` eintragen)
requirements.lock.txt   Python-Abhängigkeiten (.venv)
src/                    der gesamte Programmcode + screen_refs.npz (Referenzen der Bildschirm-Erkennung)
tools/                  Hilfsprogramme: ctl.py (Befehle an die laufende App), measure.py (Stream messen), replay.py (Taktik-Wiedergabe), render_screenshots.py (README-Bilder ohne iPhone), test_brawlers.py (Live-Test der Brawler-Wahl), harvest_brawlers.py (Brawler-Daten aus dem Spiel lesen), build_brawler_db.py
tests/                  automatische Tests (unittest)
data/menus/             beschriftete Menü-Schnappschüsse (Grundlage der Bildschirm-Erkennung)
logs/                   app.log, games/ (Spielprotokolle), shots/ (Schnappschüsse)
```

## Start
`BrawlBot.app` doppelklicken. Meldungen landen in `logs/app.log`. iPhone entsperren, Entwicklermodus an.
Der Viewer findet das iPhone selbst: USB (bevorzugt) → WLAN (Bonjour) → direkt per IP (`172.20.10.1` = Hotspot; andere IP in `src/wifi_host.txt`).
Für WLAN einmalig mit Kabel: `.venv/bin/python -m pymobiledevice3 lockdown remotepairing --pair`.
Es kann immer nur ein Programm den Bildschirm-Stream holen (Schraubenpilot und dieser Viewer nicht gleichzeitig).

Stream (gemessen): 1328×2896 mit 60 Bildern/s, vom iPhone fest vorgegeben; USB ohne Lücken, WLAN mit Lücken von ~100 ms. Das Fenster ist 1:1 (1 Bildpixel = 1 Bildschirmpixel).

## Bedienung (Menüs)
- ⌘[ / ⌘] iPhone drehen, ⌘0 Hochformat, ⌘R / ⌘T Bild um 90° / 180° drehen (Querformat-Spiele kommen gedreht an; Wahl steht in `settings.json`)
- ⌘S Screenshot, ⌃⌘F Vollbild, ⌘O Overlay (Mauern, Figuren, Wege, Reichweite) an/aus
- ⚙︎-Knopf im Kamera-Ausschnitt: Bot-Fenster (siehe unten)

## Erkennung (src/)
- `tracker.py`: Spieler, Mitspieler, Gegner (Lebensbalken, Ringe), Kampf-Start.
- `scene.py`: Mauern, Tonnen, Ball, Spieler-Leben, Abstände in Kacheln (TILE_W, TILE_VY), Sicherheitsfaktor.
- `pathing.py`: A*-Wege um Mauern/Tonnen.
- `screens.py` + `screen_refs.npz`: Bildschirm-Erkennung (Hauptmenü, Shop, Kampf, Ergebnis, …) per Nachbar-Vergleich.
- `iphone_stream.py`: Video-Stream und Touch (Mehrfinger) über CoreDevice.

## Steuerung und Bot (src/)
- `navigator.py`: Brawler/Modus wechseln, Testspiel betreten/verlassen/starten, Kampf verlassen, Ergebnisbild verlassen – per Touch + Texterkennung.
  Brawler-Wahl: Suchfeld antippen, Name tippen (Tastaturbelegung QWERTZ/AZERTY wird an der Leertaste abgelesen und der Text im Suchfeld geprüft, falscher Text gelöscht), genau die Karte mit dem Namen antippen (bei Namen wie `R-T`, `Mr. P` über die ganze Trefferliste blättern; das Raster läuft seitwärts), Detailseite prüfen, AUSWÄHLEN. Klappt die Eingabe nicht, wird die ganze Liste durchblättert. Gesperrte Brawler ergeben die Meldung „nicht freigeschaltet“. Die Auswahlliste im Bot-Fenster kommt aus `ranges.py` (alle bekannten Brawler; eigene Namen lassen sich eintippen).
- `controls.py`: Joystick (Bewegen/Zielen/Autoaim), Gadget, Super, Hypercharge. `LiveControls` (vom Bot benutzt) wartet nie auf das iPhone: Bewegung wird nur abgeschickt, Schüsse und Knöpfe laufen in eigenen Spuren (ist eine Spur belegt, wird der Auftrag verworfen).
- `bot.py` + `botui.py`: Bot-Fenster (Spielart Normal/Testspiel, Modus, Brawler, Zielen Autoaim/Manuell, Trophäen-Ziel, AN/AUS). Rahmenfarbe des ⚙︎: rot = aus, grün = an, gelb = an mit Trophäen-Ziel.
- `strategy.py` + `ranges.py`: Taktik für die feste Brawl-Ball-Karte (gegnerisches Tor oben, eigenes unten; Angriff = Bildschirm oben, per `attack` änderbar). Reihenfolge: Flucht > Ball führen > **verteidigen** (Gegner trägt den Ball: Nahkämpfer greifen an, Fernkämpfer stellen sich zwischen Träger und eigenes Tor) > **begleiten** (Mitspieler trägt den Ball: vor ihm laufen statt hinterher) > Ball holen > Gegner bekämpfen > letzte Richtung > Mitte suchen. Ist die Luftlinie durch eine Mauer blockiert, läuft der Spieler den A*-Weg (`pathing.route`), sonst wird seitlich gedreht. Reichweiten aller Brawler in Kacheln; im Bild als dünne Ellipse um den Spieler.
- `brawlers.py` + `brawlers.json`: Brawler-Datenbank (108 Brawler im Spiel): Reichweite (Kacheln), `over_walls` (geworfener Angriff fliegt über Mauern – bisher Schätzung, bitte prüfen), Leben, Schaden, Leistungsstufe, Klasse, Seltenheit, Super (im Spiel gelesen). Je Feld steht unter `sources`, woher es kommt (`list`, `game`, `guess`). Gesperrte Brawler (Spiel zeigt nur Stufe 1) haben keine Leben/Schaden-Werte. Die Taktik schießt nicht durch Mauern, wenn der Angriff nicht darüber fliegt. Neu einlesen: `.venv/bin/python tools/harvest_brawlers.py` (~3 Minuten, wählt nichts, startet keinen Kampf). Tempo (`speed` in Kacheln/s, `speed_units`), Grundwerte (`base_hp`, `base_attack` auf Stufe 1, `reload`) und Beschreibungen kommen von brawlplanet.com (`tools/import_brawl_stats.py`, Daten aus den Spieldateien; Leben × 2 = Leben auf Stufe 11 stimmt für 82 von 84 im Spiel gelesenen Brawlern). `range_web` ist die Reichweite des Hauptangriffs laut Webseite; wo sie um mehr als 0,2 Kacheln von der Reichweitenliste abweicht (Alli, Fang, Hank, Janet, Kaze, Kenji, Larry & Lawrie, Moe, Najia, Nori), gilt die Webseite (`range`, Herkunft `web`), die alte Zahl steht als `range_list`.
- Kampf-Erkennung (`tracker.py`): ein Bild mit mehr als 2 % leuchtend grüner Fläche (Sternbelohnung, Tägliche Siege) ist nie ein Kampf – dort stand sonst die grüne Schrift mit schwarzem Rand als „eigener Name“. Steht ein unbekannter Bildschirm länger als 10 s, versucht der Bot Schließen/Zurück (`go_lobby`).
- Verbindungs-Hinweis („Verbindungstrennung durch Inaktivität“ → Knopf „Neu laden“, auch „Erneut versuchen“): auf unbekanntem Bildschirm sucht der Bot alle 1,5 s per Texterkennung danach und tippt den Knopf (`navigator.find_popup` / `dismiss_popup`); `go_lobby` prüft es ebenfalls vor jedem Zurück-Tipp.
- Passen (`strategy.py`): hat der Spieler den Ball und ist ein Mitspieler erkannt (1,2–8 Kacheln, Bahn nicht von einer Mauer versperrt), schießt der Bot den Ball zum nächsten Mitspieler – immer manuell gezielt, auch bei eingeschaltetem Autoaim. Sonst Richtung Gegnertor; mit dem Ball wird nie auf Gegner gezielt (der Angriff würde den Ball dorthin schießen).
- Eingabe-Gesundheit (`controls.py`/`bot.py`): zählt fehlgeschlagene Eingaben; nach 6 in Folge wird die Touch-Verbindung neu aufgebaut, nach 3 Neuaufbauten in 2 Minuten hält der Bot mit Meldung an.
- Protokoll (`logsetup.py`): `logs/app.log` mit Zeitstempel, rotiert bei 2 MB (3 Sicherungen); die Konsolenzeile „play …“ erscheint nur alle 5 s.
- Eigenbewegung (`motion.py`): Phasenkorrelation des Spielfelds → Weltbewegung des Spielers. Bewegt sich der Bot trotz gleichbleibender Befehlsrichtung 2,5 s kaum (< 1 Kachel), weicht er 1,2 s lang seitlich aus („befreien“); wechselnde Befehlsrichtung zählt nicht. Steuerbefehl `world` (Hintergrundverschiebung + Figur).
- Gelände (`scene.TerrainMemory`): Kartenart per Abstimmung, bleibt im Kampf stabil; abgedunkelte Bilder (tot) nutzen das letzte gute Gelände.
- Fähigkeiten (`abilities.py`): Super (orange) und Gadget (grün) werden nur gedrückt, wenn der Knopf bereit ist; Hypercharge nach Zeitabstand (Farbe nicht zuverlässig). Spielstand (`score.py`): Tore oben links/rechts; der Vorsprung verschiebt die Fluchtschwellen (in Führung vorsichtiger, im Rückstand mutiger).
- Taktik: Flucht-Schwellen nach Leben des Brawlers (Datenbank; zerbrechlich früher, Tank später), Rückzug in Unterzahl (zum Mitspieler/eigenen Tor), Flucht/Rückzug mindestens 1 s durchhalten, Laufrichtung dreht höchstens 240°/s (außer Flucht/Rückzug/Ball-zum-Tor). Pässe: Rückpässe werden bestraft (> 3 Kacheln hinter dem Spieler nie); Pässe werden gezählt (abgeschickt/angekommen/verloren).
- Tracker (`tracker.py`, gemessen an Bildfolgen aus echten Spielen mit `tools/track_eval.py`; Aufnahme: Steuerbefehl `burst`): ein Lebensbalken zählt nur mit weißer Lebenszahl darüber (Büsche und Kulisse hatten die Balkenfarbe – sie machten 60 % der „Mitspieler“ aus), Porträts der oberen Ecken (bis 25 % Höhe) und das untere Bildband (Verl.-Knopf) sind ausgeschlossen, eine Figur erscheint erst nach 3 Sichtungen (kein Aufblitzen für ein Bild), eingespielte Figuren behalten ihren Platz gegenüber neuen, ohne eigene Figur (tot) werden alle Spuren gelöscht. Verlorene Gegner bleiben 2 s mit hochgerechneter Position (`stale`) – nur für Flucht/Bedrohung, nie als Schussziel, im Overlay nicht gezeichnet. Ring-Figuren (`USE_RING_ONLY`) sind aus: mehr falsche als richtige Treffer.
- Gelände: vom Namens-/Lebensblock verdeckte Mauern werden aus dem vorigen Bild (um die Kameraverschiebung versetzt) ergänzt (`scene.occlusion_boxes`, `TerrainMemory.update(shift=, occ=)`).
- Aufzeichnung: jeder Kampf bekommt eine `game_id`; `logs/replays/<id>.json` fasst Ergebnis, Drücke, Pässe, Festhänger, Tode, Stand und die Aufzeichnungen zusammen und steht auch als `kampf` im Spielprotokoll. Das Spielprotokoll nennt den tatsächlich gespielten Brawler (auch im Modus „niedrigster“); die Statistik-Tabelle wird robuster gelesen (Takedowns/Tode, Namen mit OCR-Fehlern).
- Wächter in `bot.py`: tut sich 40 s nichts (gleicher Bildschirm, keine neue Runde, kein Kampf, keine laufende Navigation; auf Such-/Lade-/Vorspann-Bildschirmen 120 s), tippt der Bot in die Mitte des Bildschirms; nach 2 erfolglosen Tipps wird zusätzlich die Touch-Verbindung neu aufgebaut (`STUCK_S`, `STUCK_WAIT_S`).
- `recorder.py`: schreibt jeden Kampf Takt für Takt nach `logs/replays/<Zeit>.jsonl.gz` (Figuren, Ball, Gelände, Entscheidung).
- `control.py`: Steuerschnittstelle 127.0.0.1:47321 (JSON-Zeilen); `tools/ctl.py` ist die Kurzform, z. B. `.venv/bin/python tools/ctl.py mode:Brawlball brawler:Bull move:1:0 wait:1 stop state shot:name`.

## Wahrnehmung v2 und Messwerkzeuge (Phase 0/1, siehe ROADMAP.md)
- `perception.py`: alles aus EINEM Bild mit dessen Aufnahmezeit (Eigenbewegung, Figuren, Gelände, Büsche, Ball, Leben, Sicherheit); der Bot entscheidet, sobald ein neues Bild ausgewertet ist.
- `tracker.WorldTracker`: Verfolgung in Weltkoordinaten (Kamera abgezogen), Kalman-Filter, optimale Zuordnung; Belege über dem Balken (Lebenszahl + Name) trennen Spieler von beschworenen Objekten (`spawns`) und Fehltreffern; bildfeste Spuren bei wandernder Kamera = Bedienelement; Leben der Gegner (`hp`), Geschwindigkeit (`vx`, `vy`), im Busch verschwundene Gegner 4 s gemerkt.
- `ball.py`: Ball-Verfolgung (kein Springen zwischen Fehlgriffen, Ball folgt seinem Halter, `state` = seen/held/predicted).
- `scene.find_bushes` + `palettes.json`: Büsche je Kartenstil; neuer Stil mit `tools/calibrate_colors.py`.
- `tools/bench.py` (alt gegen neu auf logs/burst), `tools/replay_metrics.py` (Kennzahlen echter Spiele), `tools/judge.py` (Bericht je Kampf mit auffälligen Stellen und Schlüsselbildern aus `logs/replays/<game_id>/`), Handprüfung `tests/labels/burst_detections.json`.

## Spielprotokolle (logs/games/)
Nach jedem Spiel drückt der Bot im Ergebnisbild **STATS**, liest die Tabelle (Takedowns/Tode, Schaden, Heilung, Stern-Wert, Tore je Spieler),
schließt sie mit dem X und verlässt das Spiel. Pro Spiel entstehen `<Zeit>.json` (Ergebnis, Modus, Karte, Tabelle, Bot-Einstellungen und der
Entscheidungsverlauf im Sekundentakt: Leben, Sicherheit, Gegner, Position, Aktion), `<Zeit>.jpg` (Bild der Statistik) und eine Zeile in `summary.log`.
Zellen, die die Texterkennung nicht liefert, werden einzeln vergrößert nachgelesen; Werte aus Zellen ohne lesbare Ziffer gelten als 0 (Liste `nachgelesen` im JSON).

## Tests und Wiedergabe
Automatische Tests (ohne iPhone, < 1 s): `.venv/bin/python -m unittest discover -s tests -t .`
Taktik auf einer aufgezeichneten Runde neu laufen lassen und mit damals vergleichen (Aktionen, Richtungswechsel/min, Anteil Richtung Gegnertor):
`.venv/bin/python tools/replay.py logs/replays/<Zeit>.jsonl.gz [--brawler Bull] [--attack 0,-1] [--rows]`

`viewer.py --selftest` (10 s laufen, Bild und Werte in `logs/`), `--rotate-test`, `--restore-portrait`.
Abhängigkeiten: `requirements.lock.txt` (pymobiledevice3 11.50.3 – die App nutzt interne Teile der Bibliothek, Version nicht ungeprüft ändern).
