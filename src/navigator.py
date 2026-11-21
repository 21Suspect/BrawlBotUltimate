"""Selbstständig Brawler und Spielmodus wechseln – nur mit Touch-Eingaben und Bildschirmerkennung.

Navigator(app) braucht von der App: .stream (tap/drag/type_text), .screen_key (screens.py), .last_small (Bild 1448x664).
Texte werden mit der macOS-Texterkennung (Vision) gelesen, um Karten/Knöpfe zu finden und das Ergebnis zu prüfen.
Alles läuft über den schon offenen iPhone-Strom der App; Fehler kommen als Ergebnis-Dict zurück, nie als Absturz."""
import difflib
import re
import threading
import time

TABS = {'sonder1': .105, 'sonder2': .27, 'trophaeen': .427, 'rangliste': .585, 'freies spiel': .74, 'community': .90}
TAB_Y = .946
TAB_ORDER = ('trophaeen', 'freies spiel', 'rangliste', 'sonder1', 'sonder2')
MODE_PANEL = (.55, .93)                # Spielmodus-Feld unten in der Lobby
BRAWLER_BTN = (.097, .46)              # BRAWLER-Knopf links in der Lobby
SEARCH_BTN = (.76, .048)
SORT_BTN = (.46, .048)                 # Sortier-Knopf oben in der Brawler-Liste ('Meiste Trophäen')
KEYBOARD_OK = (.915, .9)
KEYBOARD_OK_SOFT = (.80, .915)          # blaue Haken-Taste der Bildschirmtastatur
FIRST_CARD = (.276, .286)
SELECT_BTN = (.164, .904)
LEAVE_BTN, RESULT_LEAVE = (.505, .93), (.86, .915)
MENU_BTN, PLAY_BTN = (.918, .045), (.845, .89)
BACK, HOME, CLOSE_X = (.103, .048), (.908, .042), (.86, .17)
ALIASES = {'brawlball': ('brawlball', 'brawl ball'), 'juwelenjagd': ('juwelenjagd', 'gem grab'),
           'showdown': ('showdown',), 'kopfgeldjagd': ('kopfgeldjagd', 'bounty'), 'tresorraub': ('tresorraub', 'heist'),
           'heist': ('tresorraub', 'heist'), 'gem grab': ('juwelenjagd',), 'bounty': ('kopfgeldjagd',)}


def _norm(s):
    s = s.lower().replace('ä', 'a').replace('ö', 'o').replace('ü', 'u').replace('ß', 'ss')
    return re.sub(r'[^a-z0-9 ]', '', s).strip()


QUICK_EXIT = True                 # nach dem Spiel nicht erst die STATS-Tabelle öffnen, sondern sofort WEITER (das Ergebnisbild zeigt Takedowns/Schaden schon)


def _end_title(text, titles):
    """Ergebnis-Titel, tolerant gegen Texterkennungsfehler im verzierten Schriftzug ('STEG!' statt 'SIEG!', live gesehen):
    Anfang passt, oder das erste Wort weicht höchstens um einen Buchstaben ab (bei Wörtern ab 4 Buchstaben)."""
    n = _norm(text)
    titles = [v for w in titles for v in sorted(variants(w)) if len(v) >= 3]          # 'sieg' -> also 'victory' (English client)
    if any(n.startswith(w) for w in titles):
        return True
    first = n.split(' ')[0] if n else ''
    for w in titles:
        if len(w) >= 4 and len(first) == len(w) and sum(x != y for x, y in zip(first, w)) <= 1:
            return True
    return False


def canon_title(text):
    """'STEG!' -> 'SIEG!' usw.: Ergebnis-Titel in die richtige Schreibweise bringen (für Spielprotokoll/Statistik)."""
    if not text:
        return text
    first = _norm(text).split(' ')[0] if _norm(text) else ''
    for w in ('niederlage', 'sieg', 'unentschieden'):
        for v in {w, *(x.split(' ')[0] for x in variants(w))}:                       # English 'VICTORY!' / 'DEFEAT' / 'DRAW' too
            if len(v) >= 3 and (first == v or (len(first) == len(v) >= 4 and sum(x != y for x, y in zip(first, v)) <= 1)):
                return w.upper() + ('!' if w == 'sieg' else '')
    return text


# ---- English client: every German word the navigator looks for also matches its English text (data/game/ui_strings.json, the game's
# own DE/EN tables). Stems the code checks with startswith/in get hand-written equivalents (not single table entries).
STEM_EN = {'ausw': ('select', 'choose', 'pick'), 'ausgew': ('selected', 'equipped'), 'freischalten': ('unlock',),
           'verlassen': ('leave',), 'team verlassen': ('leave team', 'leave'), 'troph': ('troph',), 'wenigste': ('least',),
           'wenigste trophaen': ('least trophies',), 'zufalligen': ('random',), 'brawler frei': ('unlocked',), 'trefferpunkte': ('health',),
           'freies spiel': ('free play', 'friendly'), 'wiederverbinden': ('reconnect',), 'wieder verbinden': ('reconnect',),
           'verbindung': ('connection',), 'verbinden': ('connect',), 'platz': ('rank', 'place'), 'unbekannt': ('unknown',)}
_VARIANTS = None


def _variants():
    global _VARIANTS
    if _VARIANTS is None:
        out = {}
        try:
            import json
            from pathlib import Path
            d = json.loads((Path(__file__).resolve().parent.parent / 'data' / 'game' / 'ui_strings.json').read_text())
            pairs = [(de, v.get('en') or []) for de, v in (d.get('bot_literals') or {}).items()]
            pairs += [(de, en if isinstance(en, list) else [en]) for de, en in (d.get('de_to_en') or {}).items()]
            for de, ens in pairs:
                k = _norm(de)
                if not k:
                    continue
                for en in ens:
                    e = _norm(re.sub(r'<[^>]*>', '', str(en)))
                    if e:
                        out.setdefault(k, set()).add(e)
        except (OSError, ValueError):
            pass
        for k, ens in STEM_EN.items():
            out.setdefault(k, set()).update(ens)
        _VARIANTS = out
    return _VARIANTS


def variants(word):
    """German word as the navigator writes it -> {itself, English texts of the same button/label}."""
    w = _norm(word)
    return {w} | _variants().get(w, set())


def has_stem(text_norm, stem, mode='start'):
    """text_norm.startswith(stem) (mode 'start') or stem in text_norm (mode 'in'), for the German stem or one of its English words."""
    return any(text_norm.startswith(v) if mode == 'start' else v in text_norm for v in variants(stem))


def _similar1(a, b):
    return bool(a and b) and (a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= .8)


def similar(a, b):
    b = _norm(b)
    return any(_similar1(v, b) for v in variants(a))


# ---- Brawler-Auswahl: reine Hilfsfunktionen über Texterkennungs-Ergebnisse [(text, x, y, w, h)] ------------------------
LAYOUT_LABELS = {'deen': 'de', 'de': 'de', 'fren': 'fr', 'fr': 'fr', 'en': 'us', 'enus': 'us', 'engb': 'us', 'enuk': 'us'}


def brawler_key(name):
    """Name ohne Leerzeichen/Satzzeichen zum Vergleichen ('Mr. P' -> 'mrp', 'R-T' -> 'rt', 'El Primo' -> 'elprimo')."""
    return _norm(name).replace(' ', '')


def brawler_query(name):
    """Suchtext fürs Suchfeld: das längste Wort aus Buchstaben (Satzzeichen lassen sich je nach Tastaturbelegung nicht sicher tippen)."""
    words = re.findall(r'[A-Za-z]+', name)
    return max(words, key=len) if words else name.strip()


def detect_layout(texts):
    """Tastaturbelegung aus der Sprachanzeige auf der Leertaste ('DE EN' -> 'de', 'FR EN' -> 'fr'); None, wenn nicht lesbar/keine Tastatur."""
    for t in texts:
        if t[2] > .85 and .55 < t[1] < .85:
            lay = LAYOUT_LABELS.get(_norm(t[0]).replace(' ', ''))
            if lay:
                return lay
    return None


def keyboard_open(texts):
    """Bildschirmtastatur offen? (Taste '123' unten links.)"""
    return any(t[0].strip() == '123' and t[1] < .25 and t[2] > .8 for t in texts)


def search_shows(texts, query):
    """Steht der Suchtext im Suchfeld? Gelesen wird oben im Suchfeld (die Lupe kommt oft als O/Q davor mit), in der Eingabeleiste über
    der Tastatur (nur genau der Text) und im Wortvorschlag. Karten- und Tastennamen zählen nicht."""
    want = brawler_key(query)
    for t in texts:
        w = brawler_key(t[0])
        if not w:
            continue
        if t[2] < .1 and t[1] > .66 and want in w:
            return True
        if (.36 < t[2] < .58 or t[2] > .86) and w == want:
            return True
    return False


def pick_card(texts, name):
    """Karte des Brawlers in der Liste: Name auf der Karte (rechts unten). Rückgabe (text, x, y, w, h, locked) oder None.
    locked = Karte steht in der Gruppe 'BRAWLER ZUM FREISCHALTEN' (nicht freigeschaltet, nicht wählbar)."""
    want = brawler_key(name)
    lock_x = next((t[1] for t in texts if t[2] < .2 and has_stem(_norm(t[0]), 'freischalten', 'in')), None)
    best = None
    for t in texts:
        if not (.14 < t[2] < .93 and .08 < t[1] < .97) or t[4] > .06:
            continue
        w = brawler_key(t[0])
        if not w:
            continue
        exact = w == want
        if not exact and not (len(want) > 3 and difflib.SequenceMatcher(None, w, want).ratio() >= .85):
            continue
        locked = lock_x is not None and t[1] >= lock_x - .03
        key = (exact, not locked, -t[2], -t[1])                  # exakt vor ähnlich, freigeschaltet vor gesperrt, oben/links zuerst
        if best is None or key > best[0]:
            best = (key, t + (locked,))
    return best[1] if best else None


def detail_state(texts, name):
    """Detailseite eines Brawlers: dict(title=gelesener Name, match=Seite gehört zu name, select=AUSWÄHLEN da, selected=schon gewählt,
    locked=gesperrt). Der große Titel zeigt bei Brawlern mit getragenem Skin den Skin-Namen ('Mr. P' -> 'MR. FLY'): match gilt darum
    auch, wenn der Brawler-Name im Beschreibungstext steht."""
    want = brawler_key(name)
    title = None
    for t in texts:
        if t[1] < .45 and .15 < t[2] < .3 and t[4] > .035:       # großer Name links oben
            w = brawler_key(t[0])
            if w and (title is None or t[4] > title[1]):
                title = (t[0], t[4], w)
    norm = [_norm(t[0]).replace(' ', '') for t in texts]
    match = bool(title) and (title[2] == want or (len(want) > 3 and difflib.SequenceMatcher(None, title[2], want).ratio() >= .8))
    if not match and len(want) >= 3:                               # Beschreibungstext (Zeilen links, y .45-.75) nennt den Brawler
        body = ''.join(brawler_key(t[0]) for t in texts if t[1] < .45 and .45 < t[2] < .75)
        match = want in body
    return dict(title=title[0] if title else None, match=match,
                select=any(has_stem(w, 'ausw') and not has_stem(w, 'ausgew') for w in norm),
                selected=any(has_stem(w, 'ausgew') for w in norm),
                locked=any(has_stem(w, 'freischalten', 'in') for w in norm) and not any(has_stem(w, 'ausw') for w in norm))


def parse_detail_stats(texts):
    """Werte von der Detailseite: hp (TREFFERPUNKTE), damage (ANGRIFF; '2x 1200' -> 2400, Rohtext in attack_text), super (SUPERSKILL),
    power (Leistungsstufe), class (z. B. KONTROLLE), rarity (z. B. MYTHISCH). Nur gefundene Felder; Zahlen gelten für die angezeigte Stufe."""
    def below(label):
        for t in texts:
            w = _norm(t[0]).replace(' ', '')
            if t[1] > .6 and t[4] < .06 and (label in w or (len(w) >= 5 and difflib.SequenceMatcher(None, w, label).ratio() >= .75)):
                c = [u for u in texts if u is not t and abs(u[1] - t[1]) < .06 and 0 < u[2] - t[2] < .07]
                return min(c, key=lambda u: u[2] - t[2])[0].strip() if c else None
        return None

    out = {}
    hp = below('trefferpunkte')
    if hp and re.sub(r'\D', '', hp):
        out['hp'] = int(re.sub(r'\D', '', hp))
    att = below('angriff')
    if att:
        out['attack_text'] = att
        nums = [int(n) for n in re.findall(r'\d+', att.replace('.', ''))]
        if nums:
            m = re.match(r'\s*(\d+)\s*[x×]\s*(\d+)', att, re.I)                   # '2x 1200'
            out['damage'] = int(m.group(1)) * int(m.group(2)) if m else max(nums)
    sup = below('superskill')
    if sup:
        out['super'] = sup
    lab = next((t for t in texts if _norm(t[0]) == 'power' and t[1] > .6), None)
    if lab:
        num = next((u for u in texts if u[0].strip().isdigit() and abs(u[2] - lab[2]) < .03 and 0 < lab[1] - u[1] < .08), None)
        if num and 1 <= int(num[0]) <= 11:                       # Leistungsstufe 1-11 (OCR liest '11' manchmal als '17')
            out['power'] = int(num[0])
    if not out:                                                    # keine Detailseite (keine Werte-Tafel): auch keine Klasse/Seltenheit lesen
        return out
    for t in texts:
        if t[1] < .35 and t[4] < .06:
            w = re.sub(r'[^A-Za-zÄÖÜäöüß]', '', t[0]).lower()
            if .245 < t[2] < .3 and w and 'class' not in out and t[3] > .025 and w not in ('ultra',):
                out['class'] = w
            if .3 < t[2] < .36 and w and 'rarity' not in out and t[3] > .03:
                out['rarity'] = w
    return out


def sort_label(texts):
    """Aktuelle Sortierung der Brawler-Liste (Text im Sortier-Knopf oben, normalisiert, z. B. 'wenigste trophaen'); None, wenn nicht lesbar."""
    for t in texts:
        if t[2] < .08 and .33 < t[1] < .62 and has_stem(_norm(t[0]), 'troph', 'in'):
            return _norm(t[0])
    return None


def sort_option(texts, word):
    """Eintrag im geöffneten Sortier-Menü, dessen Text `word` enthält ('wenigste'); das Menü liegt in der Bildmitte unter dem Knopf."""
    for t in texts:
        if .12 < t[2] < .9 and .3 < t[1] < .7 and has_stem(_norm(t[0]), word, 'in'):
            return t
    return None


CARD_ROWS = (.34, .60, .87)             # Zeilen der Kartennamen in der Brawler-Liste
NOT_NAMES = {'NEU', 'MYTHISCH', 'LEGENDAR', 'LEGENDÄR', 'EPISCH', 'SELTEN', 'SUPERSELTEN', 'BRAWLER', 'SUCHEN'}


def visible_cards(texts, min_x=.15):
    """Karten der Brawler-Liste, deren Name sichtbar ist: [(name, x, y, w, h)] von links nach rechts, oben nach unten. Die links abgeschnittene
    Spalte (Name bei x < min_x) zählt nicht – sie war auf der vorigen Seite vollständig zu sehen."""
    out = []
    for t in texts:
        w = t[0].strip()
        if not re.fullmatch(r"[A-ZÄÖÜ][A-ZÄÖÜ .&'-]*[A-ZÄÖÜ.]|\d-[A-ZÄÖÜ]+|[A-ZÄÖÜ]", w) or w in NOT_NAMES or len(w) < 2 and w != 'R':
            continue
        if t[4] > .06 or not (min_x <= t[1] < .93) or min(abs(t[2] - r) for r in CARD_ROWS) > .05:
            continue
        out.append(t)
    return sorted(out, key=lambda t: (round(t[1] / .1), t[2]))


POPUP_BUTTONS = ('neu laden', 'erneut versuchen', 'wieder verbinden', 'wiederverbinden', 'verbinden')   # Knöpfe der Verbindungs-Hinweise
POPUP_WORDS = ('verbindung', 'inaktiv', 'getrennt', 'netzwerk', 'internet')


def find_popup(texts):
    """Hinweisfenster zur Verbindung ('Verbindungstrennung durch Inaktivität' -> Knopf 'Neu laden'): Knopf-Text oder None.
    Gilt nur, wenn Knopf UND ein Schlüsselwort (Verbindung/Inaktivität/getrennt …) im Bild stehen."""
    words = [_norm(t[0]) for t in texts]
    if not any(any(k in w for k in POPUP_WORDS) for w in words):
        return None
    best = None
    for t, w in zip(texts, words):
        if t[4] < .09 and any(w == b or w.startswith(b) for b in POPUP_BUTTONS) and t[2] > .3:
            if best is None or t[2] > best[2]:
                best = t
    return best


CONTINUE_BUTTONS = ('los gehts', 'weiter', 'ok', 'fortfahren', 'abholen', 'einsammeln', 'beanspruchen', 'einfordern', 'okay')   # grüne Bestätigungsknöpfe von Belohnungsbildern


def find_continue(texts):
    """Grüner Bestätigungsknopf unten auf einem Belohnungsbild (z. B. Trophäenstraße: 'LOS GEHT'S'): Text-Treffer oder None.
    Nur im unteren Bildviertel und nur eine Textzeile (Knopf), damit Menütexte nicht getroffen werden."""
    best = None
    for t in texts:
        w = _norm(t[0])
        if t[4] < .09 and t[2] > .72 and w and any(w == b or (len(b) > 3 and w.startswith(b)) for b in CONTINUE_BUTTONS):
            if best is None or t[2] > best[2]:
                best = t
    return best


def on_promo_page(texts):
    """Brawler-Bereich steht ganz links auf der Werbeseite ('Schalte einen zufälligen Brawler frei'), die Kartenliste liegt rechts davon."""
    return any(has_stem(_norm(t[0]), 'zufalligen', 'in') or has_stem(_norm(t[0]), 'brawler frei', 'in') for t in texts)


def first_card_name(texts):
    """Name der ersten Karte (oben links) in der Liste: der Text rechts unten auf der Karte; None, wenn nicht lesbar."""
    best = None
    for t in texts:
        w = re.sub(r'[^A-Za-zÄÖÜ .&-]', '', t[0]).strip()
        if len(w) < 2 or not w.isupper() or t[4] > .06 or not (.2 < t[2] < .4 and .2 < t[1] < .5) or 'brawler' in w.lower():
            continue
        if best is None or t[1] < best[1]:
            best = (w, t[1])
    return best[0] if best else None


def lobby_map(texts, mode=None):
    """Map name in the lobby's mode panel (above SPIELEN: 'BRAWLBALL' / 'Volltrefferpark') -> map key of data/game/maps.json or None."""
    import maploc
    best = None
    for t in texts:
        if not (.40 < t[1] < .78 and t[2] > .80) or len(t[0].strip()) < 4:
            continue
        key = maploc.find_map(t[0], mode)
        if key:
            best = key
            break
    return best


def frame_change(a, b):
    """Anteil der Bildpunkte (auf 181x83 verkleinert), die sich zwischen zwei Bildern deutlich unterscheiden (0..1). Billig (~1 ms);
    unterscheidet Bildschirmwechsel (> 10 %) von Hintergrundanimation (< 3 %). Kein Bild -> 0."""
    import cv2
    if a is None or b is None or getattr(a, 'shape', None) is None or getattr(b, 'shape', None) is None:
        return 0.0
    sa = cv2.resize(a, (181, 83), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, (181, 83), interpolation=cv2.INTER_AREA)
    return float((cv2.absdiff(sa, sb).max(axis=2) > 25).mean())


def ocr(img):
    """[(text, x, y, w, h)] in Bruchteilen (links oben = 0,0)."""
    import cv2
    import Vision
    from Foundation import NSData
    ok, buf = cv2.imencode('.png', img)
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setRecognitionLanguages_(['de-DE', 'en-US'])
    req.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    handler.performRequests_error_([req], None)
    out = []
    for o in req.results() or []:
        b = o.boundingBox()
        out.append((str(o.topCandidates_(1)[0].string()), b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height))
    return out


class Navigator:
    def __init__(self, app):
        self.app = app
        self.lock = threading.Lock()

    # ---- Bausteine ----------------------------------------------------------------------
    # Wartezeiten: `wait` ist nur noch die Obergrenze. Nach jeder Eingabe wird gewartet, bis sich das Bild gegenüber dem Zustand vor der
    # Eingabe deutlich verändert hat (Bildschirmwechsel) und danach ruhig ist – nicht stur die volle Zeit. (Gemessen am iPhone: Lobby und
    # Liste haben Hintergrundanimation mit 1-6 % Änderung je Bild und gelegentlich Ausreißern um 12 %; echte Wechsel liegen bei 35-95 %.)
    MOVED, CALM = .22, .06

    def settle(self, cap, quiet=.3, start=.6, until=None):
        """Wartet höchstens `cap` Sekunden: kehrt zurück, sobald das Bild vom Zustand vor der Eingabe abweicht (> MOVED) und danach
        `quiet` Sekunden ruhig war (Änderung zum Vorbild < CALM, nicht schwarz); tut sich innerhalb von `start` Sekunden nichts, kehrt es
        auch zurück (Eingabe ohne Wirkung – der Aufrufer prüft das Ergebnis). Rückgabe True, wenn ein Wechsel erkannt wurde.
        `until` (Funktion ohne Argumente): kehrt zurück, sobald sie wahr ist – für Bildschirme mit dauernd bewegtem Hintergrund
        (Brawler-Detailseite, Lobby), die nie 'ruhig' werden; wird etwa alle 0,12 s geprüft."""
        t0 = time.monotonic()
        base = prev = self.app.last_small
        if getattr(base, 'shape', None) is None:                    # kein Bild (Test/Start): feste kurze Pause
            time.sleep(min(cap, .2))
            return False
        saw, calm_since, last_check = False, None, 0.0
        while True:
            if time.monotonic() - t0 >= cap:
                return saw
            time.sleep(.03)
            if until is not None and time.monotonic() - last_check >= .12:
                if until():
                    return True
                last_check = time.monotonic()
            cur = self.app.last_small
            if cur is prev:
                continue
            now = time.monotonic()
            if not saw and frame_change(base, cur) > self.MOVED:
                saw = True
            step = frame_change(prev, cur)
            prev = cur
            if saw:
                if step < self.CALM and float(cur.mean()) > 12:      # ruhig und nicht schwarz (Ladebildschirm)
                    calm_since = calm_since or now
                    if now - calm_since >= quiet:
                        return True
                else:
                    calm_since = None
            elif now - t0 >= start:
                return False

    def _note(self, what, t0, **kw):
        """Zeitprotokoll der letzten Schritte (für Tempo-Messungen; Steuerbefehl 'steps')."""
        self.steps = (getattr(self, 'steps', []) + [dict(t=round(time.monotonic() - self.t_origin, 2), what=what, s=round(time.monotonic() - t0, 2), **kw)])[-200:]

    t_origin = time.monotonic()

    def tap(self, p, wait=1.2, until=None):
        t0 = time.monotonic()
        f = self.app.stream.tap(p[0], p[1])
        if f is None:
            raise RuntimeError('nicht mit dem iPhone verbunden')
        f.result(10)
        t1 = time.monotonic()
        saw = self.settle(wait, until=until)
        self._note(f'tap {p[0]:.2f},{p[1]:.2f}', t0, send=round(t1 - t0, 2), cap=wait, saw=saw)

    def drag(self, x1, y1, x2, y2, wait=1.0, duration=.5):
        f = self.app.stream.drag(x1, y1, x2, y2, duration)
        if f is None:
            raise RuntimeError('nicht mit dem iPhone verbunden')
        f.result(10)
        self.settle(wait)

    def _in_lobby(self):
        return self.screen() in ('lobby', 'lobby_testgame')

    def _on_list(self):
        return self.screen() == 'brawlers' or (self.screen() in ('unknown', None) and bool(sort_label(self.texts())))

    def _on_detail(self):
        st = detail_state(self.texts(), '')
        return st['select'] or st['selected']

    def in_test_lobby(self):
        """Wirklich in der Testspiel-Lobby? Der Bildschirm-Erkenner verwechselt sie manchmal mit der normalen Lobby: zusätzlich
        muss oben rechts TEAM VERLASSEN stehen."""
        return self.screen() == 'lobby_testgame' and bool(
            self.find('verlassen', region=(.7, 0, .97, .15)) or self.find('team verlassen', region=(.7, 0, .97, .15)))

    def reset_touch(self):
        f = self.app.stream.reset_hid()
        if f is not None:
            f.result(10)
        time.sleep(.3)

    def screen(self):
        return self.app.screen_key

    def texts(self):
        img = self.app.last_small
        if img is None:
            return []
        t0 = time.monotonic()
        r = ocr(img)
        self._note('ocr', t0)
        return r

    def find(self, name, region=None):
        """Bester Texttreffer (text,x,y,w,h) für name; region=(x0,y0,x1,y1) schränkt ein."""
        words = ALIASES.get(_norm(name), (name,))
        best = None
        for t in self.texts():
            cx, cy = t[1] + t[3] / 2, t[2] + t[4] / 2
            if region and not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]):
                continue
            if not any(similar(w, t[0]) for w in words):
                continue
            exact = any(_norm(w) == _norm(t[0]) for w in words)     # exakter Treffer vor Teilwort (SHOWDOWN vor MEGADUO-SHOWDOWN)
            key = (exact, t[4])
            if best is None or key > best[0]:
                best = (key, t)
        return best[1] if best else None
        return best

    def wait_screen(self, keys, timeout=8.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.screen() in keys:
                return True
            time.sleep(.08)
        return False

    # ---- Lobby --------------------------------------------------------------------------
    def dismiss_popup(self):
        """Verbindungs-Hinweis (z. B. 'Du wurdest wegen Inaktivität vom Spiel getrennt' mit Knopf 'Neu laden') wegtippen. True, wenn getippt."""
        hit = find_popup(self.texts())
        if not hit:
            return False
        print(f'[nav] Hinweis-Fenster: tippe {hit[0]!r}', flush=True)
        self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2), 3.0, until=lambda: find_popup(self.texts()) is None)
        return True

    def tap_continue(self):
        """Grünen Bestätigungsknopf eines Belohnungsbilds antippen. True, wenn getippt."""
        hit = find_continue(self.texts())
        if not hit:
            return False
        print(f'[nav] Belohnungsbild: tippe {hit[0]!r}', flush=True)
        self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2), 3.0, until=lambda: find_continue(self.texts()) is None)
        return True

    def lobby_by_text(self):
        """Hauptmenü per Text erkennen (SPIELEN unten rechts + BRAWLER links), falls der Bildschirm-Klassifikator 'unknown' meldet."""
        ts = self.texts()
        play = any(similar('spielen', t[0]) and _norm(t[0]) in ('spielen', 'play', 'battle') and t[1] > .7 and t[2] > .75 for t in ts)
        brawler = any(_norm(t[0]) == 'brawler' and t[1] < .2 and .3 < t[2] < .62 for t in ts)
        return play and brawler

    def go_lobby(self, timeout=30.0):
        end = time.monotonic() + timeout
        tries = 0
        first = True
        while time.monotonic() < end:
            if not first:
                time.sleep(.25)
            first = False
            s = self.screen()
            if s in ('lobby', 'lobby_testgame'):
                return True
            if s in ('unknown', None) and self.lobby_by_text():
                return True
            if self.dismiss_popup():                                # Verbindungs-Hinweis liegt vor dem Bildschirm
                tries += 1
                continue
            if s in ('unknown', None) and self.tap_continue():       # Belohnungsbild mit grünem Knopf (LOS GEHT'S / WEITER)
                tries = 0
                continue
            if s not in ('battle', 'match_intro', 'searching') and self.leave_result():   # Ergebnisbild (auch wenn der Klassifikator 'unbekannt' sagt)
                tries = 0
                continue
            if s in ('battle', 'match_intro', 'searching') and not (s == 'battle' and self.app.tracks is None):
                return False                                    # mitten im Spiel: nicht eingreifen (ohne Spiel-HUD ist 'battle' eine Fehlerkennung, z. B. Ereignisseite)
            if s in ('daily_reward', 'reward_drop', 'event_info', 'result_rewards'):
                self.tap(CLOSE_X if tries % 2 == 0 else BACK, until=self._in_lobby)
            elif s == 'result':
                self.tap(HOME if tries % 2 else (.5, .92), until=self._in_lobby)
            else:
                self.tap(BACK if tries % 3 != 2 else HOME, until=self._in_lobby)
            tries += 1
            if tries % 4 == 0:                                  # nichts bewegt sich: Touch-Verbindung neu aufbauen
                self.reset_touch()
        return self.screen() in ('lobby', 'lobby_testgame') or self.lobby_by_text()

    # ---- Spielmodus ---------------------------------------------------------------------
    def mode_panel_text(self):
        return ' '.join(t[0] for t in self.texts() if .44 < t[1] < .74 and t[2] > .84)

    def leave_testgame(self):
        """Testspiel-Lobby verlassen (Knopf TEAM VERLASSEN oben rechts) -> normale Lobby."""
        if not self.in_test_lobby():                              # schon in der normalen Lobby
            return self.screen() in ('lobby', 'lobby_testgame')
        hit = self.find('verlassen', region=(.7, 0, .97, .15)) or self.find('team verlassen', region=(.7, 0, .97, .15))
        self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2) if hit else (.883, .05), 2.5, until=lambda: self.screen() == 'lobby')
        if self.screen() == 'lobby_testgame':                    # evtl. Rückfrage
            ok = self.find('verlassen', region=(.2, .3, .9, .95)) or self.find('ja', region=(.2, .3, .9, .95))
            if ok:
                self.tap((ok[1] + ok[3] / 2, ok[2] + ok[4] / 2), 2.5, until=lambda: self.screen() == 'lobby')
        return bool(self.wait_screen(('lobby',), 5)) or not self.in_test_lobby()

    def select_mode(self, name, tab=None):
        """Im Testspiel: erst Testspiel verlassen, Modus wählen, dann wieder ins Testspiel (übernimmt Modus und Map)."""
        if self.in_test_lobby():
            if not self.leave_testgame():
                return dict(ok=False, error='Testspiel-Lobby nicht verlassen')
            r = self._select_mode(name, tab)
            if r.get('ok') or self.screen() == 'lobby':
                err = self.enter_testgame()
                if err:
                    return dict(r, ok=False, error='Modus gesetzt, aber ' + err['error'])
                r['testgame'] = True
            return r
        return self._select_mode(name, tab)

    def _select_mode(self, name, tab=None):
        words = _norm(name).split()
        variant = next((v for v in ('solo', 'duo', 'trio') if v in words), None)   # z. B. "Solo Showdown"
        if variant:
            name = ' '.join(w for w in words if w != variant) or 'showdown'
        if not self.go_lobby():
            return dict(ok=False, error=f'nicht in der Lobby (Bildschirm {self.screen()})')
        if self.mode_panel_text() and not variant and any(similar(w, self.mode_panel_text()) for w in ALIASES.get(_norm(name), (name,))) and tab is None:
            return dict(ok=True, mode=name, note='war schon eingestellt')
        self.tap(MODE_PANEL, 2.5, until=lambda: self.screen() in ('events', 'event_info'))
        if self.screen() not in ('events', 'event_info'):
            if not self.wait_screen(('events',), 4):
                return dict(ok=False, error=f'Modus-Übersicht nicht geöffnet (Bildschirm {self.screen()})')
        order = [_norm(tab)] if tab else list(TAB_ORDER)
        for tname in order:
            if tname not in TABS:
                return dict(ok=False, error=f'unbekannter Reiter {tab!r}')
            self.tap((TABS[tname], TAB_Y), 2.0)
            for _ in range(4):                                     # sichtbare Karten, dann nach rechts weiterschieben
                hit = self.find(name, region=(0, .1, 1, .9))
                if hit:
                    self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2 + .08), 2.0, until=None if variant else self._in_lobby)
                    if variant:                                     # Showdown fragt nach SOLO / DUO / TRIO
                        v = self.find(variant, region=(0, .1, 1, .9))
                        if not v:
                            self.go_lobby()
                            return dict(ok=False, error=f'Variante {variant!r} nicht gefunden')
                        self.tap((v[1] + v[3] / 2, v[2] + v[4] / 2), 3.0, until=self._in_lobby)
                    if not self.wait_screen(('lobby', 'lobby_testgame'), 6):
                        self.go_lobby()
                    ok = any(similar(w, self.mode_panel_text()) for w in ALIASES.get(_norm(name), (name,))) and (
                        not variant or similar(variant, self.mode_panel_text()))
                    return dict(ok=ok, mode=name, tab=tname, panel=self.mode_panel_text(),
                                **({} if ok else dict(error='Karte angetippt, aber das Feld zeigt den Modus nicht')))
                self.drag(.8, .5, .25, .5, 1.2)
            self.drag(.1, .5, .9, .5, .6)
            self.drag(.1, .5, .9, .5, .6)
        self.go_lobby()
        return dict(ok=False, error=f'Modus {name!r} nicht gefunden')

    # ---- Brawler ------------------------------------------------------------------------
    def _search(self, query):
        """Suchtext ins Suchfeld oben tippen und prüfen, dass er dort ankam. Die Tastaturbelegung des iPhones wechselt (QWERTZ/AZERTY):
        erst die an der Leertaste abgelesene, dann die zuletzt funktionierende, dann der Rest; falsch getippter Text wird gelöscht.
        Fällt der Fokus weg, wird das Suchfeld ein zweites Mal angetippt."""
        for attempt in range(2):
            self.tap(SEARCH_BTN, 1.2, until=lambda: keyboard_open(self.texts()))
            order = []
            for lay in (detect_layout(self.texts()), getattr(self, 'kb_layout', None), 'de', 'fr', 'us'):
                if lay and lay not in order:
                    order.append(lay)
            for layout in order:
                self.app.stream.type_text(query, layout=layout).result(30)
                shown = False
                for _ in range(8):                                   # Text erscheint nach ~0,2 s: nicht stur warten, sofort prüfen (max. ~1 s)
                    time.sleep(.12)
                    if search_shows(self.texts(), query):
                        shown = True
                        break
                if shown:
                    self.kb_layout = layout
                    return True
                print(f'[nav] Tastatur {layout}: {query!r} nicht im Suchfeld (Versuch {attempt + 1})', flush=True)
                self.app.stream.clear_text(len(query) + 8).result(10)
                time.sleep(.15)
        return False

    def _close_keyboard(self):
        self.app.stream.type_text('\n').result(10)                  # Eingabetaste: bestätigt die Suche, egal wo das Häkchen gerade liegt
        self.settle(1.2, until=lambda: not keyboard_open(self.texts()))
        for _ in range(2):                                           # Tastatur noch offen: blauen Haken drücken
            if not keyboard_open(self.texts()):
                break
            self.tap(KEYBOARD_OK_SOFT, 1.2)

    def _settled_texts(self, tries=3):
        """Texte der Liste, nachdem das Blättern ausgelaufen ist (zweimal hintereinander gleiche Kartennamen)."""
        sig = lambda ts: tuple(sorted(t[0] for t in ts if .14 < t[2] < .93))
        texts = self.texts()
        for _ in range(tries):
            time.sleep(.25)
            again = self.texts()
            if sig(again) == sig(texts):
                return again
            texts = again
        return texts

    def _find_card(self, name, pages):
        """Karte in der (gefilterten oder ganzen) Liste suchen, bei Bedarf bis zu `pages`-mal weiter nach rechts blättern."""
        seen = None
        for page in range(pages + 1):
            texts = self.texts() if page == 0 else self._settled_texts()   # erste Seite: sofort (die Detailseite prüft die Karte danach); nach dem Blättern erst ausrutschen lassen
            hit = pick_card(texts, name)
            if hit:
                return hit
            sig = tuple(sorted(t[0] for t in texts if .14 < t[2] < .93))
            if sig == seen:                                          # Seite hat sich nicht verändert: Ende der Liste
                return None
            seen = sig
            if page < pages:
                self.drag(.86, .5, .3, .5, .6, duration=1.2)         # Raster läuft seitwärts (Spalten zu je 3 Karten): ~3 Spalten nach links; langsam, damit nichts nachrutscht
        return None

    def _reach_grid(self):
        """Liste öffnet manchmal auf der Werbeseite ganz links (Klassifikator: 'unbekannt'): nach links wischen, bis der Sortier-Knopf
        der Kartenliste sichtbar ist."""
        for _ in range(3):
            texts = self.texts()
            if sort_label(texts):
                return True
            if not on_promo_page(texts) and self.screen() in ('lobby', 'lobby_testgame'):
                return False
            self.drag(.85, .5, .25, .5, .6, duration=1.2)
        return bool(sort_label(self.texts()))

    def _open_brawler_list(self):
        """Brawler-Liste öffnen (aus der Lobby). None bei Erfolg, sonst Fehler-Dict."""
        for attempt in range(3):                                     # der Tipp geht manchmal verloren oder ein Popup liegt davor
            self.tap(BRAWLER_BTN, 2.5, until=self._on_list)
            if self._on_list() or self._reach_grid():                # ('brawlers' meldet der Klassifikator nicht immer: Sortier-Knopf zählt auch)
                return None
            if attempt == 1:
                self.reset_touch()
            self.go_lobby()
        return dict(ok=False, error=f'Brawler-Liste nicht geöffnet (Bildschirm {self.screen()})')

    def _set_sort(self, word='wenigste'):
        """Sortierung der Liste umstellen (Knopf oben antippen, Eintrag wählen). True, wenn der Knopf danach `word` zeigt."""
        for _ in range(3):
            if word in (sort_label(self.texts()) or ''):
                return True
            self.tap(SORT_BTN, 1.5)
            opt = sort_option(self.texts(), word)
            if opt:
                self.tap((opt[1] + opt[3] / 2, opt[2] + opt[4] / 2), 2.0)
            else:
                self.tap(SORT_BTN, 1.0)                              # Menü nicht offen/gelesen: schließen, neu versuchen
        return word in (sort_label(self.texts()) or '')

    def select_lowest_brawler(self):
        """Brawler mit den wenigsten Trophäen wählen: Liste öffnen, Sortierung 'Wenigste Trophäen', erste Karte (oben links), AUSWÄHLEN.
        Rückgabe dict(ok, brawler=gelesener Name, ...). Die Sortierung bleibt im Spiel erhalten, wird aber jedes Mal geprüft."""
        if not self.go_lobby():
            return dict(ok=False, error=f'nicht in der Lobby (Bildschirm {self.screen()})')
        err = self._open_brawler_list()
        if err:
            return err
        name, state = None, None
        for attempt in range(3):
            if not self._set_sort('wenigste'):
                self.go_lobby()
                return dict(ok=False, error='Sortierung „Wenigste Trophäen“ nicht einstellbar')
            texts = self.texts()
            if 'wenigste' not in (sort_label(texts) or ''):          # Bild hinkt hinterher / Liste nicht mehr da: erneut prüfen
                continue
            name = first_card_name(texts)
            self.tap(FIRST_CARD, 2.5, until=self._on_detail)         # erste Karte = wenigste Trophäen (Spalten werden von oben nach unten gefüllt)
            state = detail_state(self.texts(), name or '')
            if self.screen() != 'brawlers' and (state['select'] or state['selected'] or state['locked']):
                break
            state = None                                             # Tipp ging daneben: Liste prüfen und nochmal
            if not sort_label(self.texts()):
                self.go_lobby()
                err = self._open_brawler_list()
                if err:
                    return err
        if state is None:
            self.go_lobby()
            return dict(ok=False, error='Detailseite der ersten Karte nicht erreicht', brawler=name)
        if state['locked']:
            self.go_lobby()
            return dict(ok=False, error='erste Karte ist gesperrt', brawler=name)
        stats = parse_detail_stats(self.texts())
        if state['select']:
            sel = self.find('auswahlen') or next((t for t in self.texts() if has_stem(_norm(t[0]), 'ausw')), None)
            if sel:
                self.tap((sel[1] + sel[3] / 2, sel[2] + sel[4] / 2), 3.0, until=self._in_lobby)
        back = self.go_lobby()
        return dict(ok=back, brawler=name, lowest=True, stats=stats, **({} if back else dict(error='Lobby nach dem Auswählen nicht erreicht')))

    def _has_stats(self):
        st = parse_detail_stats(self.texts())
        return 'hp' in st

    def harvest_stats(self, max_pages=16, log=None):
        """Alle Brawler durchgehen und von der Detailseite Leben/Schaden/Klasse/Seltenheit/Super lesen – ohne zu tippen oder zu wählen:
        Karte antippen, lesen, zurück (die Liste behält ihre Blätterposition), nach 3 Spalten weiterblättern. Rückgabe dict(ok, brawlers=[...]).
        Jeder Eintrag: name, hp, damage, attack_text, super, class, rarity, power, title (Titel der Seite, bei Skins abweichend)."""
        if not self.go_lobby():
            return dict(ok=False, error=f'nicht in der Lobby (Bildschirm {self.screen()})')
        err = self._open_brawler_list()
        if err:
            return err
        got, order, same = {}, [], 0
        # ganz nach links (Anfang der Liste): Karten stehen dort ab x ~ .3
        for _ in range(max_pages + 1):
            texts = self.texts()
            seen_sig = tuple(t[0] for t in visible_cards(texts))
            for card in visible_cards(texts):
                name = card[0]
                if name in got:
                    continue
                rec = None
                for attempt in range(2):
                    self.tap((card[1] + card[3] / 2 - .06, card[2] - .07), 1.6, until=self._has_stats)
                    texts2 = self.texts()
                    st = parse_detail_stats(texts2)
                    for _ in range(2):                               # Seite noch im Aufbau / Zeile nicht gelesen: nochmal lesen
                        if 'hp' not in st or ('damage' in st and 'super' in st and 'class' in st):
                            break
                        time.sleep(.15)
                        texts2 = self.texts()
                        st = parse_detail_stats(texts2)
                    if 'hp' in st:
                        title = detail_state(texts2, name)
                        rec = dict(name=name, title=title['title'], match=title['match'], locked=title['locked'], **st)
                        break
                    if sort_label(texts2):                           # Tipp landete nicht auf der Karte: Liste ist noch da, nochmal
                        continue
                    break
                self.tap(BACK, 1.6, until=self._on_list)
                if not self._on_list() and not self._reach_grid():
                    self.go_lobby()
                    return dict(ok=False, error=f'Liste nach {name!r} nicht wieder erreicht', brawlers=list(got.values()))
                got[name] = rec or dict(name=name, error='Detailseite nicht gelesen')
                order.append(name)
                if log:
                    log(got[name])
            self.drag(.86, .5, .3, .5, .6, duration=1.2)             # drei Spalten weiter
            sig = tuple(t[0] for t in visible_cards(self._settled_texts()))
            same = same + 1 if sig == seen_sig else 0
            if same >= 1:
                break
        self.go_lobby()
        return dict(ok=True, brawlers=[got[n] for n in order])

    def select_brawler(self, name):
        if not self.go_lobby():
            return dict(ok=False, error=f'nicht in der Lobby (Bildschirm {self.screen()})')
        err = self._open_brawler_list()
        if err:
            return err
        searched = self._search(brawler_query(name))
        if searched:
            self._close_keyboard()
        else:                                                        # Eingabe klappt nicht: Tastatur schließen, die ganze Liste durchblättern
            print(f'[nav] Suche für {name!r} fehlgeschlagen – blättere durch die Liste', flush=True)
            if keyboard_open(self.texts()):
                self._close_keyboard()
        card = self._find_card(name, pages=10 if searched else 20)
        if not card:
            self.go_lobby()
            return dict(ok=False, error=f'Brawler {name!r} nicht gefunden' + ('' if searched else ' (Suche nicht möglich, Liste durchblättert)'))
        if card[5]:                                                  # sieht gesperrt aus: trotzdem antippen – die Detailseite entscheidet (die Gruppenüberschrift wird mal falsch gelesen)
            print('[nav] Karte wirkt gesperrt, prüfe Detailseite:', card[:5], flush=True)
        self.tap((card[1] + card[3] / 2 - .06, card[2] - .07), 2.5, until=self._on_detail)  # Karte liegt links über ihrem Namen
        state = detail_state(self.texts(), name)
        if self.screen() == 'brawlers' or not (state['select'] or state['selected'] or state['locked']):   # Tipp ging daneben
            shown = state['title']
            self.go_lobby()
            return dict(ok=False, error=f'Detailseite von {name!r} nicht erreicht' + (f' (zeigt {shown!r})' if shown else ''))
        stats = parse_detail_stats(self.texts())
        if not state['match']:                                       # Karte wurde über ihren Namen gewählt; Titel passt nicht (z. B. Skin-Name): nur melden
            print(f'[nav] Detailseite zeigt {state["title"]!r} statt {name!r} – mache trotzdem weiter', flush=True)
        if state['locked']:
            self.go_lobby()
            return dict(ok=False, error=f'Brawler {name!r} ist nicht freigeschaltet')
        if state['select']:
            sel = self.find('auswahlen') or next((t for t in self.texts() if has_stem(_norm(t[0]), 'ausw')), None)
            if sel:
                self.tap((sel[1] + sel[3] / 2, sel[2] + sel[4] / 2), 3.0, until=self._in_lobby)
        elif not state['selected']:
            self.go_lobby()
            return dict(ok=False, error='kein AUSWÄHLEN-Knopf', screen=state['title'])
        back = self.go_lobby()
        return dict(ok=back, brawler=name, searched=searched, verified=state['match'], stats=stats, **({} if back else dict(error='Lobby nach dem Auswählen nicht erreicht')))

    # ---- Testspiel ----------------------------------------------------------------------
    def enter_testgame(self):
        """Menü oben rechts -> TESTSPIEL. Gibt None bei Erfolg zurück, sonst ein Fehler-Dict."""
        if self.in_test_lobby():
            return None
        hit = None
        for _ in range(3):                                        # Menü-Tipp geht manchmal verloren
            self.tap(MENU_BTN, 2.5, until=lambda: bool(self.find('testspiel', region=(.6, .1, 1, .95))))
            hit = self.find('testspiel', region=(.6, .1, 1, .95))
            if hit:
                break
            if self.screen() == 'lobby_menu':                       # Menü offen, Text aber nicht gelesen: nochmal lesen
                hit = self.find('testspiel', region=(.6, .1, 1, .95))
                if hit:
                    break
                self.tap(MENU_BTN, 1.5)                             # Menü schließen und neu öffnen
        if not hit:
            self.go_lobby()
            return dict(ok=False, error='TESTSPIEL im Menü nicht gefunden', screen=self.screen())
        self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2), 3.0, until=lambda: self.screen() == 'lobby_testgame')
        if not self.wait_screen(('lobby_testgame',), 6):
            return dict(ok=False, error=f'Testspiel-Lobby nicht erreicht (Bildschirm {self.screen()})')
        return None

    def start_testmatch(self, timeout=60.0):
        if not self.go_lobby():
            return dict(ok=False, error=f'nicht in der Lobby (Bildschirm {self.screen()})')
        err = self.enter_testgame()
        if err:
            return err
        if not (self.find('verlassen', region=(.7, 0, .97, .15)) or self.find('team verlassen', region=(.7, 0, .97, .15))):    # Sicherung: SPIELEN nur in der Testspiel-Lobby (TEAM VERLASSEN oben rechts)
            return dict(ok=False, error='keine Testspiel-Lobby – SPIELEN nicht gedrückt', screen=self.screen())
        self.tap(PLAY_BTN, 1.0)
        end = time.monotonic() + timeout
        while time.monotonic() < end:                             # Suche -> Vorspann -> Kampf
            if self.screen() in ('searching', 'match_intro', 'battle', 'loading'):
                return dict(ok=True, screen=self.screen())
            time.sleep(.15)
        return dict(ok=False, error=f'Kein Spielstart (Bildschirm {self.screen()})')

    def quit_match(self, timeout=40.0):
        """Kampf/Vorspann über den Knopf unten in der Mitte ("Verl.") verlassen, danach Ergebnis schließen."""
        end = time.monotonic() + timeout
        tapped = False
        while time.monotonic() < end:
            s = self.screen()
            if s in ('lobby', 'lobby_testgame'):
                return dict(ok=True, screen=s)
            if s in ('battle', 'match_intro') and not tapped:
                self.tap(LEAVE_BTN, 2.0, until=lambda: self.screen() not in ('battle', 'match_intro'))
                tapped = True
                continue
            if s in ('battle', 'match_intro') and time.monotonic() % 6 < .5:
                self.tap(LEAVE_BTN, 1.0)                        # erster Tipp ging verloren
            elif s == 'result':
                self.tap(RESULT_LEAVE, 2.0, until=lambda: self.screen() != 'result')
            time.sleep(.2)
        return dict(ok=False, error=f'Kampf nicht verlassen (Bildschirm {self.screen()})')

    def leave_test(self):
        if self.in_test_lobby():
            return dict(ok=self.leave_testgame(), screen=self.screen())
        return dict(ok=True, screen=self.screen(), note='nicht im Testspiel')

    # ---- Ende eines Kampfes (Sieg/Niederlage/Platz) -> automatisch verlassen ------------------
    END_TITLES = ('niederlage', 'sieg', 'unentschieden', 'platz', 'victory', 'defeat', 'draw')

    def end_screen(self, info=None):
        """VERLASSEN-Knopf, wenn gerade ein Ergebnisbild (Sieg/Niederlage/Platz n) zu sehen ist, sonst None."""
        texts = self.texts()
        title = next((t[0] for t in texts if t[2] < .3 and t[1] < .6 and _end_title(t[0], self.END_TITLES)), None)
        btn = next((t for t in texts if t[1] > .6 and t[2] > .78 and (similar('verlassen', t[0]) or similar('weiter', t[0]))), None)   # echte Spiele: WEITER
        if info is not None:
            info['title'] = title
        return btn if title and btn else None

    STATS_BTN = (.79, .04)               # Knopf STATS oben rechts im Ergebnisbild
    STATS_CLOSE = (.917, .06)            # rotes X der Statistik-Ansicht

    def capture_stats(self, title, texts):
        """Knopf STATS drücken (nur wenn er auf dem Ergebnisbild wirklich zu sehen ist), Tabelle auslesen, als Spielprotokoll
        ablegen und die Ansicht wieder schließen. Ohne STATS-Knopf (z. B. Belohnungsseite nach einem normalen Spiel) passiert nichts."""
        import gamelog
        find = lambda ts: next((t for t in ts if 'stats' in t[0].lower() and t[2] < .15 and t[1] > .5), None)
        btn = find(texts)
        for _ in range(3):                                   # Knopf blendet erst kurz nach dem Titel ein (live gesehen): kurz nachsehen
            if btn:
                break
            time.sleep(.6)
            btn = find(self.texts())
        if not btn:
            self._basic_log(title)
            return False
        p = (btn[1] + btn[3] / 2, btn[2] + btn[4] / 2)
        stats, img, opened = {}, None, False
        for _ in range(2):
            self.tap(p, 1.8, until=lambda: sum(1 for q in gamelog.parse_stats(self.texts(), None)['players'] if q.get('name')) >= 3)
            stats = gamelog.parse_stats(self.texts(), self.app.last_small)
            opened = sum(1 for q in stats['players'] if q.get('name')) >= 3
            if opened:
                break
        if not opened:                                            # Tabelle nicht erschienen: nichts weiter antippen
            self._basic_log(title)
            return False
        img = self.app.last_small.copy() if self.app.last_small is not None else None
        stats['title'] = canon_title(stats.get('title') or title)
        self.tap(self.STATS_CLOSE, 1.2)                           # zurück zum Ergebnisbild (Verlassen ist dort wieder erreichbar)
        bot = getattr(self.app, 'bot', None)
        trace = bot.take_trace() if bot else []
        info = bot.finish_game(stats['title']) if bot and hasattr(bot, 'finish_game') else None      # Zusammenfassung des Kampfs + Verweis auf die Aufzeichnungen
        cfg = bot.effective_cfg() if bot and hasattr(bot, 'effective_cfg') else getattr(bot, 'cfg', None)
        path = gamelog.write_game(stats, img, cfg, trace,
                                  dict(ergebnis=stats['title'], kämpfe_bisher=getattr(bot, "matches", None), kampf=info))
        print('Spielprotokoll:', path.name, flush=True)
        return True

    def _basic_log(self, title, texts=None):
        """Protokoll ohne Tabelle (kein STATS-Knopf): nur Ergebnis, Bot-Einstellungen und Entscheidungsverlauf – und nur, wenn es einen Verlauf gibt."""
        import gamelog
        bot = getattr(self.app, 'bot', None)
        trace = bot.take_trace() if bot else []
        info = bot.finish_game(title) if bot and hasattr(bot, 'finish_game') else None
        if trace:
            cfg = bot.effective_cfg() if hasattr(bot, 'effective_cfg') else getattr(bot, 'cfg', None)
            path = gamelog.write_game(dict(title=title, players=[], texte=[t[:3] for t in texts or []]), self.app.last_small, cfg, trace,
                                      dict(ergebnis=title, kämpfe_bisher=getattr(bot, "matches", None), kampf=info))
            print('Spielprotokoll (ohne Tabelle):', path.name, flush=True)

    def leave_result(self):
        """Ergebnisbild (Sieg/Niederlage/Platz) verlassen: Statistik lesen, dann WEITER/VERLASSEN tippen, bis es weg ist. True, wenn ein
        Ergebnisbild da war. Wird auch von go_lobby benutzt – sonst tippt go_lobby auf dem Ergebnisbild nur Zurück/Home ins Leere."""
        info = {}
        texts = self.texts()
        hit = self.end_screen(info)
        if not hit:
            return False
        title = canon_title(info.get('title'))
        print('Ergebnis:', title, flush=True)
        try:
            if QUICK_EXIT:                                        # sofort WEITER (Wartezeit nach dem Spiel); Ergebnisbild + Texte kommen ins Protokoll
                self._basic_log(title, texts)
            else:
                self.capture_stats(title, texts)
        except Exception as exc:                                  # Protokoll ist nur eine Zugabe: nie das Verlassen verhindern
            print(f'Statistik-Protokoll fehlgeschlagen: {type(exc).__name__}: {exc}', flush=True)
        for k in range(4):                                        # VERLASSEN tippen, bis das Ergebnisbild weg ist
            hit = self.end_screen()
            if not hit:
                break
            if k >= 1:                                            # Tipp kam nicht an: Touch-Verbindung neu aufbauen
                self.reset_touch()
            self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2), 2.5, until=lambda: not self.end_screen())
        return True

    def exit_result(self, to_main=True):
        self.leave_result()
        ok = self.go_lobby()
        if ok and to_main and self.in_test_lobby():
            ok = self.leave_testgame()
        return dict(ok=ok, screen=self.screen())

    def start_watch(self, interval=.5):
        self.auto_exit = True

        def loop():
            seen = 0
            while True:
                time.sleep(interval)
                try:
                    if not self.auto_exit or self.lock.locked() or self.screen() not in ('result', 'result_rewards', 'unknown', None):
                        seen = 0
                        continue
                    seen = seen + 1 if self.end_screen() else 0
                    if seen >= 2:                                  # zweimal hintereinander gesehen
                        seen = 0
                        self.run(self.exit_result)
                except Exception as exc:
                    print(f'Auto-Verlassen: {exc}', flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def run(self, fn, *a, **k):
        if not self.lock.acquire(blocking=False):
            return dict(ok=False, error='Navigation läuft schon')
        try:
            return fn(*a, **k)
        except Exception as exc:
            return dict(ok=False, error=f'{type(exc).__name__}: {exc}')
        finally:
            self.lock.release()
