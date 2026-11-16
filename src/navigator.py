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


def similar(a, b):
    a, b = _norm(a), _norm(b)
    return bool(a and b) and (a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= .8)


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
    def tap(self, p, wait=1.2):
        f = self.app.stream.tap(p[0], p[1])
        if f is None:
            raise RuntimeError('nicht mit dem iPhone verbunden')
        f.result(10)
        time.sleep(wait)

    def drag(self, x1, y1, x2, y2, wait=1.0):
        f = self.app.stream.drag(x1, y1, x2, y2, .5)
        if f is None:
            raise RuntimeError('nicht mit dem iPhone verbunden')
        f.result(10)
        time.sleep(wait)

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
        return ocr(img) if img is not None else []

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
            time.sleep(.25)
        return False

    # ---- Lobby --------------------------------------------------------------------------
    def lobby_by_text(self):
        """Hauptmenü per Text erkennen (SPIELEN unten rechts + BRAWLER links), falls der Bildschirm-Klassifikator 'unknown' meldet."""
        ts = self.texts()
        play = any(similar('spielen', t[0]) and _norm(t[0]) in ('spielen', 'play') and t[1] > .7 and t[2] > .75 for t in ts)
        brawler = any(_norm(t[0]) == 'brawler' and t[1] < .2 and .3 < t[2] < .62 for t in ts)
        return play and brawler

    def go_lobby(self, timeout=30.0):
        end = time.monotonic() + timeout
        tries = 0
        while time.monotonic() < end:
            time.sleep(.8)
            s = self.screen()
            if s in ('lobby', 'lobby_testgame'):
                return True
            if s in ('unknown', None) and self.lobby_by_text():
                return True
            if s in ('battle', 'match_intro', 'searching') and not (s == 'battle' and self.app.tracks is None):
                return False                                    # mitten im Spiel: nicht eingreifen (ohne Spiel-HUD ist 'battle' eine Fehlerkennung, z. B. Ereignisseite)
            if s in ('daily_reward', 'reward_drop', 'event_info', 'result_rewards'):
                self.tap(CLOSE_X if tries % 2 == 0 else BACK)
            elif s == 'result':
                self.tap(HOME if tries % 2 else (.5, .92))
            else:
                self.tap(BACK if tries % 3 != 2 else HOME)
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
        self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2) if hit else (.883, .05), 2.5)
        if self.screen() == 'lobby_testgame':                    # evtl. Rückfrage
            ok = self.find('verlassen', region=(.2, .3, .9, .95)) or self.find('ja', region=(.2, .3, .9, .95))
            if ok:
                self.tap((ok[1] + ok[3] / 2, ok[2] + ok[4] / 2), 2.5)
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
        self.tap(MODE_PANEL, 2.5)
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
                    self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2 + .08), 2.0)
                    if variant:                                     # Showdown fragt nach SOLO / DUO / TRIO
                        v = self.find(variant, region=(0, .1, 1, .9))
                        if not v:
                            self.go_lobby()
                            return dict(ok=False, error=f'Variante {variant!r} nicht gefunden')
                        self.tap((v[1] + v[3] / 2, v[2] + v[4] / 2), 3.0)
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
    def _typed_tokens(self):
        """Normalisierte Wörter im unteren Bildschirmteil (Eingabeleiste + Wortvorschlag der Tastatur); Tastenbeschriftungen fallen weg."""
        out = []
        for t in self.texts():
            if t[2] < .4:
                continue
            w = _norm(t[0]).replace(' ', '')
            if len(w) >= 2 and not w.isdigit() and w not in ('fren', 'en', 'fr', 'de'):
                out.append(w)
        return out

    def _type_checked(self, query):
        """Tippt query und prüft per Texterkennung, ob es im Suchfeld steht; bei falschem Text (das iPhone hat mal QWERTZ,
        mal AZERTY) Feld leeren und andere Tastaturbelegung versuchen. Merkt sich die passende Belegung."""
        want = _norm(query).replace(' ', '')
        first = getattr(self, 'kb_layout', 'fr')
        for layout in [first] + [l for l in ('fr', 'de', 'us') if l != first]:
            self.app.stream.type_text(query, layout=layout).result(30)
            time.sleep(.7)
            toks = self._typed_tokens()
            if want in toks:
                self.kb_layout = layout
                return True
            best = max(toks, key=lambda w: difflib.SequenceMatcher(None, w, want).ratio(), default='')
            print(f'[nav] Tastatur {layout}: {best!r} statt {want!r}', flush=True)
            self.app.stream.clear_text(len(query) + 8).result(10)
            time.sleep(.3)
        return False

    def select_brawler(self, name):
        if not self.go_lobby():
            return dict(ok=False, error=f'nicht in der Lobby (Bildschirm {self.screen()})')
        self.tap(BRAWLER_BTN, 2.5)
        if not self.wait_screen(('brawlers',), 5):
            self.go_lobby()
            return dict(ok=False, error='Brawler-Liste nicht geöffnet')
        self.tap(SEARCH_BTN, 1.2)
        words = re.findall(r'[A-Za-z]+', name)                       # Satzzeichen/Ziffern lassen sich je nach Tastaturbelegung nicht sicher tippen
        query = max(words, key=len) if words else name
        if not self._type_checked(query):
            self.go_lobby()
            return dict(ok=False, error=f'Eingabe {query!r} kam nicht richtig im Suchfeld an')
        time.sleep(.4)
        self.app.stream.type_text('\n').result(10)                  # Eingabetaste: bestätigt die Suche, egal wo das Häkchen gerade liegt
        time.sleep(1.2)
        for _ in range(2):                                           # Tastatur noch offen (Taste '123' sichtbar): blauen Haken drücken
            if not any(t[0].strip() == '123' for t in self.texts()):
                break
            self.tap(KEYBOARD_OK_SOFT, 1.2)
        self.tap(FIRST_CARD, 2.5)                                    # nach der Suche steht der Treffer als erste Karte oben links
        if self.screen() == 'brawlers':                              # Tipp ging daneben: Karte über ihren Namen suchen
            hit = self.find(name, region=(0, .15, 1, .62))
            if not hit:
                self.go_lobby()
                return dict(ok=False, error=f'Brawler {name!r} nicht gefunden')
            self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2 - .08), 2.5)  # Karte liegt über dem Namen
        want = _norm(name).replace(' ', '')
        shown = [_norm(t[0]).replace(' ', '') for t in self.texts()]
        if not any(w and (w == want or (len(want) > 2 and want in w) or (len(want) > 3 and difflib.SequenceMatcher(None, w, want).ratio() >= .8)) for w in shown):
            print(f'[nav] Karte {name!r} nicht eindeutig gelesen: {shown[:12]}', flush=True)
        sel = self.find('auswahlen')                                 # "AUSWÄHLEN"
        if not sel:
            sel = next((t for t in self.texts() if similar('auswahlen', t[0]) or _norm(t[0]).startswith('ausw')), None)
        if not sel:
            shown = ' '.join(t[0] for t in self.texts())[:120]
            self.go_lobby()
            return dict(ok=False, error='kein AUSWÄHLEN-Knopf (nicht freigeschaltet oder schon gewählt?)', screen=shown)
        self.tap((sel[1] + sel[3] / 2, sel[2] + sel[4] / 2), 3.0)
        back = self.go_lobby()
        return dict(ok=back, brawler=name, **({} if back else dict(error='Lobby nach dem Auswählen nicht erreicht')))

    # ---- Testspiel ----------------------------------------------------------------------
    def enter_testgame(self):
        """Menü oben rechts -> TESTSPIEL. Gibt None bei Erfolg zurück, sonst ein Fehler-Dict."""
        if self.in_test_lobby():
            return None
        hit = None
        for _ in range(3):                                        # Menü-Tipp geht manchmal verloren
            self.tap(MENU_BTN, 2.5)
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
        self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2), 3.0)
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
            time.sleep(.4)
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
                self.tap(LEAVE_BTN, 2.0)
                tapped = True
                continue
            if s in ('battle', 'match_intro') and time.monotonic() % 6 < .5:
                self.tap(LEAVE_BTN, 1.0)                        # erster Tipp ging verloren
            elif s == 'result':
                self.tap(RESULT_LEAVE, 2.0)
            time.sleep(.5)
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
        title = next((t[0] for t in texts if t[2] < .3 and t[1] < .6 and any(_norm(t[0]).startswith(w) for w in self.END_TITLES)), None)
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
        btn = next((t for t in texts if 'stats' in t[0].lower() and t[2] < .15 and t[1] > .5), None)
        if not btn:
            self._basic_log(title)
            return False
        p = (btn[1] + btn[3] / 2, btn[2] + btn[4] / 2)
        stats, img, opened = {}, None, False
        for _ in range(2):
            self.tap(p, 1.8)
            stats = gamelog.parse_stats(self.texts(), self.app.last_small)
            opened = sum(1 for q in stats['players'] if q.get('name')) >= 3
            if opened:
                break
        if not opened:                                            # Tabelle nicht erschienen: nichts weiter antippen
            self._basic_log(title)
            return False
        img = self.app.last_small.copy() if self.app.last_small is not None else None
        stats['title'] = stats.get('title') or title
        self.tap(self.STATS_CLOSE, 1.2)                           # zurück zum Ergebnisbild (Verlassen ist dort wieder erreichbar)
        bot = getattr(self.app, 'bot', None)
        trace = bot.take_trace() if bot else []
        path = gamelog.write_game(stats, img, getattr(bot, 'cfg', None), trace,
                                  dict(ergebnis=stats['title'], kämpfe_bisher=getattr(bot, 'matches', None)))
        print('Spielprotokoll:', path.name, flush=True)
        return True

    def _basic_log(self, title):
        """Protokoll ohne Tabelle (kein STATS-Knopf): nur Ergebnis, Bot-Einstellungen und Entscheidungsverlauf – und nur, wenn es einen Verlauf gibt."""
        import gamelog
        bot = getattr(self.app, 'bot', None)
        trace = bot.take_trace() if bot else []
        if trace:
            path = gamelog.write_game(dict(title=title, players=[]), self.app.last_small, getattr(bot, 'cfg', None), trace,
                                      dict(ergebnis=title, kämpfe_bisher=getattr(bot, 'matches', None)))
            print('Spielprotokoll (ohne Tabelle):', path.name, flush=True)

    def exit_result(self, to_main=True):
        info = {}
        texts = self.texts()
        hit = self.end_screen(info)
        if hit:
            print('Ergebnis:', info.get('title'), flush=True)
            try:
                self.capture_stats(info.get('title'), texts)
            except Exception as exc:                              # Protokoll ist nur eine Zugabe: nie das Verlassen verhindern
                print(f'Statistik-Protokoll fehlgeschlagen: {type(exc).__name__}: {exc}', flush=True)
            for k in range(4):                                    # VERLASSEN tippen, bis das Ergebnisbild weg ist
                hit = self.end_screen()
                if not hit:
                    break
                if k >= 1:                                        # Tipp kam nicht an: Touch-Verbindung neu aufbauen
                    self.reset_touch()
                self.tap((hit[1] + hit[3] / 2, hit[2] + hit[4] / 2), 2.5)
        ok = self.go_lobby()
        if ok and to_main and self.in_test_lobby():
            ok = self.leave_testgame()
        return dict(ok=ok, screen=self.screen())

    def start_watch(self, interval=1.5):
        self.auto_exit = True

        def loop():
            seen = 0
            while True:
                time.sleep(interval)
                try:
                    if not self.auto_exit or self.lock.locked() or self.screen() in ('battle', 'lobby', 'lobby_testgame', 'match_intro', 'searching'):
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
