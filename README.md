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
settings.json           Fenster-/Bot-Einstellungen (wird von der App geschrieben)
requirements.lock.txt   Python-Abhängigkeiten (.venv)
src/                    der gesamte Programmcode + screen_refs.npz (Referenzen der Bildschirm-Erkennung)
tools/                  Hilfsprogramme: ctl.py (Befehle an die laufende App), measure.py (Stream messen)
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
- `controls.py`: Joystick (Bewegen/Zielen/Autoaim), Gadget, Super, Hypercharge.
- `bot.py` + `botui.py`: Bot-Fenster (Spielart Normal/Testspiel, Modus, Brawler, Zielen Autoaim/Manuell, Trophäen-Ziel, AN/AUS). Rahmenfarbe des ⚙︎: rot = aus, grün = an, gelb = an mit Trophäen-Ziel.
- `strategy.py` + `ranges.py`: Taktik (Ball führen Richtung Gegnertor – aktuelle Karte: Angriff = Bildschirm oben, per `attack` änderbar –, Ball holen, Abstand nach Reichweite, Wände umlaufen, Flucht, Fähigkeiten; ohne Sicht: letzte Richtung, dann Mitte suchen). Reichweiten aller Brawler in Kacheln; im Bild als dünne Ellipse um den Spieler.
- `control.py`: Steuerschnittstelle 127.0.0.1:47321 (JSON-Zeilen); `tools/ctl.py` ist die Kurzform, z. B. `.venv/bin/python tools/ctl.py mode:Brawlball brawler:Bull move:1:0 wait:1 stop state shot:name`.

## Spielprotokolle (logs/games/)
Nach jedem Spiel drückt der Bot im Ergebnisbild **STATS**, liest die Tabelle (Takedowns/Tode, Schaden, Heilung, Stern-Wert, Tore je Spieler),
schließt sie mit dem X und verlässt das Spiel. Pro Spiel entstehen `<Zeit>.json` (Ergebnis, Modus, Karte, Tabelle, Bot-Einstellungen und der
Entscheidungsverlauf im Sekundentakt: Leben, Sicherheit, Gegner, Position, Aktion), `<Zeit>.jpg` (Bild der Statistik) und eine Zeile in `summary.log`.
Zellen, die die Texterkennung nicht liefert, werden einzeln vergrößert nachgelesen; Werte aus Zellen ohne lesbare Ziffer gelten als 0 (Liste `nachgelesen` im JSON).

## Tests
`viewer.py --selftest` (10 s laufen, Bild und Werte in `logs/`), `--rotate-test`, `--restore-portrait`.
Abhängigkeiten: `requirements.lock.txt` (pymobiledevice3 11.50.3 – die App nutzt interne Teile der Bibliothek, Version nicht ungeprüft ändern).
