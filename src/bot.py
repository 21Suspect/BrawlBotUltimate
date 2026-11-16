"""BrawlBot-Schleife (ohne KI): Einstellungen anwenden, Spiel starten, spielen, Ergebnis verlassen, wiederholen.

BotRunner(app).start(cfg) / .stop(); cfg = dict(test=bool, mode=str, brawler=str, trophies=str ('' = unbegrenzt)).
Spielen: einfache klassische Regeln aus den Tracker-Daten (Ich, Gegner, Ball) – laufen, schießen, Fähigkeiten drücken."""
import math
import re
import sys
import threading
import time
import traceback

import brawlers
import controls
import navigator
import recorder
import strategy

PLAY_BTN = navigator.PLAY_BTN
STUCK_S = 40.0                                   # so lange ohne Fortschritt (Bildschirm, Kampfzahl, Spielen) gilt der Bot als festgehangen
STUCK_WAIT_S = 120.0                             # auf Warte-Bildschirmen (Suche, Laden, Vorspann) darf es länger dauern
WAIT_SCREENS = ('searching', 'loading', 'match_intro')
CENTER = (.5, .5)
POPUP_CHECK_S = 1.5                              # so oft wird nach einem Verbindungs-Hinweis ('Neu laden') gesucht, solange der Bildschirm unbekannt ist
UNKNOWN_ESCAPE_S = 10.0                          # so lange ein unbekannter Bildschirm (z. B. Belohnungsbild) steht, bevor go_lobby (Zurück/Schließen) versucht wird
W, H = controls.W, controls.H


def _vec(a, b):                                   # Bildschirmvektor in Bildpunkten von a nach b (Bruchteile -> Pixel)
    return (b['x'] - a['x']) * W, (b['y'] - a['y']) * H


class BotRunner:
    def __init__(self, app):
        self.app = app
        self.cfg = {}
        self.on = False
        self.thread = None
        self.status = 'aus'
        self.matches = 0
        self.trophies = None
        self.applied = None
        self._wd_sig, self._wd_t, self._wd_taps = None, time.monotonic(), 0          # Wächter gegen Festhängen
        self._popup_t = 0.0
        self._unk_t = None                               # seit wann steht ein unbekannter Bildschirm
        self.stuck_taps = 0                              # wie oft der Wächter in die Mitte getippt hat (insgesamt)
        self.lowest_at = -1                              # Kampfzahl, bei der zuletzt der niedrigste Brawler gewählt wurde
        self.active_brawler = None                       # tatsächlich gewählter Brawler (im Modus 'niedrigster' aus der Karte gelesen)
        self._ctl = None
        self.last = dict(shoot=0.0, gadget=0.0, super=0.0, hyper=0.0, move=0.0)
        self.move_dir = None
        self.strat = strategy.Strategy()
        self.last_play = 0.0
        self.dbg = None
        self.trace = []                                  # Entscheidungsverlauf des laufenden Kampfs (1/s), geht ins Spielprotokoll
        self.rec = recorder.Recorder()                   # volle Aufzeichnung pro Takt (logs/replays) für tools/replay.py

    @property
    def ctl(self):                                   # erst beim ersten Gebrauch (der iPhone-Strom entsteht nach dem Bot)
        if self._ctl is None:
            self._ctl = controls.LiveControls(self.app.stream)
        return self._ctl

    # ---- Steuerung ----------------------------------------------------------------------
    def start(self, cfg):
        self.cfg = dict(cfg)
        if self.on:
            return
        self.on = True
        self.lowest_at = -1                                # beim Start einmal neu wählen
        self.status = 'startet …'
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self, why='aus'):
        self.on = False
        self.status = why
        try:
            self.ctl.release_all()
        except Exception:
            pass
        self.move_dir = None
        self.rec.close()

    def take_trace(self):
        t, self.trace = self.trace, []
        return t

    def set_config(self, cfg):
        self.cfg = dict(cfg)

    # ---- Hauptschleife ------------------------------------------------------------------
    def _run(self):
        nav = self.app.navigator
        unknown_n = 0
        try:
            while self.on:
                s = self.app.screen_key
                self._watchdog(s)
                if self._popup_check(s):
                    continue
                self._unknown_escape(s)
                if s == 'battle' and self.app.tracks is not None:
                    self.status = f'spielt (Kampf {self.matches + 1})'
                    self._play()
                    time.sleep(.07)
                    continue
                if self.move_dir is not None:
                    self.ctl.stop_nb()
                    self.move_dir = None
                if self.rec.active and time.monotonic() - self.last_play > 4.0:      # Kampf vorbei: Aufzeichnung abschließen
                    self.rec.close()
                if s in ('unknown', None) and not nav.lock.locked():
                    unknown_n += 1
                    if unknown_n >= 4 and unknown_n % 4 == 0 and nav.lobby_by_text():   # Klassifikator kennt das Hauptmenü nicht: per Text erkennen
                        self._lobby_step(nav)
                        continue
                else:
                    unknown_n = 0
                if nav.lock.locked() or s in ('battle', 'searching', 'match_intro', 'loading', 'result', 'result_rewards', 'unknown', None):
                    time.sleep(.15)
                    continue
                if s in ('lobby', 'lobby_testgame'):
                    self._lobby_step(nav)
                else:
                    time.sleep(.3)                                  # Menü/Popup: der Auto-Verlasser bzw. go_lobby kümmert sich
                    r = nav.run(nav.go_lobby)
        except Exception as exc:
            self.status = f'Fehler: {type(exc).__name__}: {exc}'
            print('BrawlBot:', self.status, flush=True)
            traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()
        finally:
            self.on = False
            self.rec.close()
            try:
                self.ctl.release_all()
            except Exception:
                pass

    def _popup_check(self, s, now=None):
        """Auf unbekanntem Bildschirm (und im Kampf ohne erkannte Figur) nach einem Verbindungs-Hinweis suchen und wegtippen
        (z. B. 'Verbindungstrennung durch Inaktivität' -> 'Neu laden'). True, wenn getippt wurde."""
        now = time.monotonic() if now is None else now
        nav = getattr(self.app, 'navigator', None)
        if nav is None or nav.lock.locked() or s not in ('unknown', None, 'battle') or now - self._popup_t < POPUP_CHECK_S:
            return False
        if s == 'battle' and self.app.tracks is not None and (self.app.tracks or {}).get('me'):
            return False                                    # Kampf läuft normal
        self._popup_t = now
        r = nav.run(nav.dismiss_popup)
        return r is True

    def _unknown_escape(self, s, now=None):
        """Unbekannter Bildschirm (nicht Menü, nicht Kampf) länger als UNKNOWN_ESCAPE_S: go_lobby (Schließen/Zurück antippen). True, wenn versucht."""
        now = time.monotonic() if now is None else now
        nav = getattr(self.app, 'navigator', None)
        if s not in ('unknown', None) or nav is None or nav.lock.locked():
            self._unk_t = None
            return False
        if self._unk_t is None:
            self._unk_t = now
            return False
        if now - self._unk_t < UNKNOWN_ESCAPE_S:
            return False
        self._unk_t = now
        print(f'BrawlBot: unbekannter Bildschirm seit {UNKNOWN_ESCAPE_S:.0f} s – versuche zurück ins Hauptmenü', flush=True)
        nav.run(nav.go_lobby)
        return True

    def _watchdog(self, s, now=None):
        """Sicherung gegen Festhängen: tut sich lange nichts (gleicher Bildschirm, keine neue Runde, kein Spielen, keine laufende Navigation),
        wird in die Mitte des Bildschirms getippt (schließt Popups, Ergebnisbilder, Hinweise). Nach 2 erfolglosen Tipps in Folge wird zusätzlich die
        Touch-Verbindung neu aufgebaut. Rückgabe True, wenn getippt wurde."""
        now = time.monotonic() if now is None else now
        nav = getattr(self.app, 'navigator', None)
        sig = (s, self.matches, self.lowest_at, self.app.tracks is not None)
        busy = nav is not None and nav.lock.locked()
        if sig != self._wd_sig or busy or (s == 'battle' and self.app.tracks is not None):
            self._wd_sig, self._wd_t, self._wd_taps = sig, now, 0
            return False
        limit = STUCK_WAIT_S if s in WAIT_SCREENS else STUCK_S
        if now - self._wd_t < limit:
            return False
        self._wd_taps += 1
        self.stuck_taps += 1
        self._wd_t = now                                                    # nächster Versuch nach erneut `limit` Sekunden
        print(f'BrawlBot: seit {limit:.0f} s kein Fortschritt (Bildschirm {s!r}) – tippe in die Mitte ({self._wd_taps}. Versuch)', flush=True)
        self.status = f'festgehangen? tippt in die Mitte ({self._wd_taps})'
        try:
            if self._wd_taps >= 3 and nav is not None:
                nav.reset_touch()
            f = self.app.stream.tap(CENTER[0], CENTER[1])
            if f is not None:
                f.result(5)
        except Exception as exc:
            print('BrawlBot: Wächter-Tipp fehlgeschlagen:', exc, flush=True)
        return True

    def _key(self):
        c = self.cfg
        return (bool(c.get('test')), c.get('mode', ''), '' if c.get('lowest') else c.get('brawler', ''), bool(c.get('lowest')))

    def _lobby_step(self, nav):
        c = self.cfg
        if self._key() != self.applied:
            self.status = 'stellt Brawler/Modus ein …'
            if c.get('brawler') and not c.get('lowest'):
                r = nav.run(nav.select_brawler, c['brawler'])
                if not r.get('ok'):                                  # Berührungen kommen evtl. nicht an: Touch neu aufbauen, nochmal
                    nav.run(nav.reset_touch)
                    r = nav.run(nav.select_brawler, c['brawler'])
                print('Brawler wählen:', c['brawler'], '->', r, flush=True)
                if not r.get('ok'):
                    return self.stop(f'Brawler: {r.get("error")}')
            if c.get('mode'):
                r = nav.run(nav.select_mode, c['mode'])
                if not r.get('ok'):
                    nav.run(nav.reset_touch)
                    r = nav.run(nav.select_mode, c['mode'])
                if not r.get('ok'):
                    return self.stop(f'Modus: {r.get("error")}')
            self.applied = self._key()
            return
        if c.get('lowest') and self.lowest_at != self.matches:        # nach jedem Kampf: den Brawler mit den wenigsten Trophäen wählen
            self.status = 'wählt niedrigsten Brawler …'
            r = nav.run(nav.select_lowest_brawler)
            if not r.get('ok'):
                nav.run(nav.reset_touch)
                r = nav.run(nav.select_lowest_brawler)
            print('Niedrigster Brawler:', r, flush=True)
            if not r.get('ok'):
                return self.stop(f'Niedrigster Brawler: {r.get("error")}')
            self.lowest_at = self.matches
            self.active_brawler = brawlers.find(r.get('brawler')) and brawlers.get(brawlers.find(r.get('brawler')))['name']
            return
        if not c.get('test'):                                        # Trophäen-Ziel (nur im normalen Spiel)
            t = self._read_trophies(nav)
            if t is not None:
                self.trophies = t
            goal = str(c.get('trophies', '')).strip()
            if goal.isdigit() and self.trophies is not None and self.trophies >= int(goal):
                return self.stop(f'Ziel erreicht: {self.trophies} Trophäen')
        self.status = 'startet Kampf …'
        if c.get('test'):
            r = nav.run(nav.start_testmatch)
        else:
            r = nav.run(self._start_normal, nav)
        if r and r.get('ok'):
            self.matches += 1
        else:
            time.sleep(1.0)

    def _start_normal(self, nav):
        if nav.screen() == 'lobby_testgame':
            nav.leave_testgame()
        nav.tap(PLAY_BTN, 1.0)
        end = time.monotonic() + 90
        while time.monotonic() < end and self.on:
            if nav.screen() in ('searching', 'match_intro', 'battle', 'loading'):
                return dict(ok=True)
            time.sleep(.15)
        return dict(ok=False)

    def _read_trophies(self, nav):
        for t in nav.texts():                                        # Zahl neben dem Pokal über dem Brawler
            if .40 < t[1] < .58 and .10 < t[2] < .22 and re.fullmatch(r'\d{1,5}', t[0].strip()):
                return int(t[0])
        return None

    # ---- Kampf --------------------------------------------------------------------------
    def _play(self):
        tr = self.app.tracks
        now = time.monotonic()
        if now - self.last_play > 25.0:                              # lange nicht im Kampf gewesen (Lobby, Ergebnis): neuer Kampf
            self.strat.reset()
            self.trace = []
        if not self.rec.active:                                      # jeder Kampf bekommt seine eigene Aufzeichnung
            self.rec.start(dict(brawler=self.active_brawler if self.cfg.get('lowest') and self.active_brawler else self.cfg.get('brawler'), mode=self.cfg.get('mode'), test=bool(self.cfg.get('test')),
                                autoaim=self.cfg.get('autoaim', True), attack=self.cfg.get('attack')), now)
        self.last_play = now
        if not tr or not tr.get('me'):                               # tot/Wiedereinstieg: Verlauf bleibt erhalten
            return
        terrain = self.app.terrain
        cfg = dict(self.cfg, brawler=self.active_brawler) if self.cfg.get('lowest') and self.active_brawler else self.cfg   # Reichweite/Wandflug des echten Brawlers
        d = self.strat.decide(tr, terrain, cfg, now, self.app.safety_v)
        self.dbg = d
        self.rec.add(now, tr, terrain, d, self.app.safety_v)
        if now - self.last.get('log', 0) > 1.0:
            self.last['log'] = now
            me = tr['me']
            self.trace.append(dict(t=round(now - self.strat.t0, 1) if self.strat.t0 else 0, hp=tr.get('hp') and round(tr['hp'], 2),
                                   sicher=self.app.safety_v and round(self.app.safety_v), gegner=len(tr.get('enemies') or []),
                                   team=len(tr.get('mates') or []), ich=[round(me['x'], 2), round(me['y'], 2)], ball=bool(tr.get('ball')),
                                   aktion=d['why'], nah=round(d['near_d'], 1), schuss=d['shoot'] is not None))
            del self.trace[:-400]
            print('play hp=%s s=%s en=%d mates=%d me=(%.2f,%.2f) %s move=%s near=%.1f ball=%s shoot=%s' % (tr.get('hp') and round(tr['hp'], 2), self.app.safety_v and round(self.app.safety_v), len(tr.get('enemies') or []), len(tr.get('mates') or []), me['x'], me['y'], d['why'], None if d['move'] is None else tuple(round(v, 2) for v in d['move']), d['near_d'], bool(tr.get('ball')), d['shoot'] is not None), flush=True)
        mv = d['move']
        if mv is not None:
            ang = math.atan2(mv[1], mv[0])
            if self.move_dir is None or abs(math.remainder(ang - self.move_dir, math.tau)) > .2 or now - self.last['move'] > .4:
                self.ctl.move_nb(mv[0], mv[1])
                self.move_dir, self.last['move'] = ang, now
        elif self.move_dir is not None:
            self.ctl.stop_nb()
            self.move_dir = None
        sh = d['shoot']
        if sh is not None and now - self.last['shoot'] > .45:
            if self.cfg.get('autoaim', True) and d['near_d'] < 99 and not d['carry'] and not d.get('passing'):   # Pass/Ball: immer manuell zielen
                sent = self.ctl.autoaim_shot_nb()                    # Standard: nur tippen, das Spiel zielt selbst
            else:
                sent = self.ctl.shoot_nb(sh[0], sh[1] * strategy.VY)  # Ball/manuell: Bildschirmrichtung
            if sent:                                                 # Spur belegt -> nächster Takt versucht es erneut
                self.last['shoot'] = now
        if d['ability']:
            order = (('gadget', 8.0), ('super', 6.0), ('hyper', 11.0)) if d.get('hurt') else (('super', 6.0), ('gadget', 8.0), ('hyper', 11.0))
            for name, every in order:
                if now - self.last[name] > every:
                    if self.ctl.press_nb(name):
                        self.last[name] = now
                    break
