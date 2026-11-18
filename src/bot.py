"""BrawlBot-Schleife (ohne KI): Einstellungen anwenden, Spiel starten, spielen, Ergebnis verlassen, wiederholen.

BotRunner(app).start(cfg) / .stop(); cfg = dict(test=bool, mode=str, brawler=str, trophies=str ('' = unbegrenzt)).
Spielen: einfache klassische Regeln aus den Tracker-Daten (Ich, Gegner, Ball) – laufen, schießen, Fähigkeiten drücken."""
import math
import collections
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import abilities
import brawlers
import controls
import motion
import navigator
import recorder
import score
import strategy

PLAY_BTN = navigator.PLAY_BTN
STUCK_S = 40.0                                   # so lange ohne Fortschritt (Bildschirm, Kampfzahl, Spielen) gilt der Bot als festgehangen
STUCK_WAIT_S = 120.0                             # auf Warte-Bildschirmen (Suche, Laden, Vorspann) darf es länger dauern
WAIT_SCREENS = ('searching', 'loading', 'match_intro')
CENTER = (.5, .5)
INPUT_FAIL_LIMIT = 6                             # so viele Eingaben in Folge fehlgeschlagen -> Touch-Verbindung neu aufbauen
STUCK_MOVE_S = 2.5                               # so lange Bewegungsbefehl ohne Weltbewegung ...
FALSE_BATTLE_S = 18.0                            # so lange steht die eigene Figur auf dem Bild still ...
FALSE_BATTLE_SPREAD = .03                        # ... (Bewegung unter diesem Anteil der Bildbreite) und die Festhänge-Erkennung schlägt immer wieder an: kein echter Kampf
FALSE_BATTLE_EVENTS = 3
STUCK_CONSISTENT = .6                            # nur wenn der Bewegungsbefehl in der Zeit überwiegend in dieselbe Richtung zeigte (0..1)
STUCK_MOVE_TILES = 1.0                           # ... bei weniger als so vielen Kacheln gilt als festgehangen (Brawler laufen 3-5 Kacheln/s)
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
        self.score, self._score_t = (None, None), 0.0
        self._me_hist = collections.deque(maxlen=400)     # (Zeit, x, y) der eigenen Figur für die Erkennung 'kein echter Kampf'
        self._stuck_times = []
        self._fb_until = 0.0
        self.false_battles = 0
        self._wp = collections.deque(maxlen=64)         # (Zeit, Weltposition in Kacheln, Messzähler) für die Festhänge-Erkennung
        self._cmd_since = None
        self._pass = None
        self._me_lost_t = None
        self._death_seen, self._death_chk = False, 0.0
        self._recoveries = []
        self.ready = None
        self.game = dict(id='-', start='', files=[], presses=collections.Counter(), passes=dict(tried=0, ok=0, lost=0), stuck=0, deaths=0, score=[None, None], brawler=None)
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
        if r is not True and s in ('unknown', None) and hasattr(nav, 'tap_continue'):
            r = nav.run(nav.tap_continue)                   # Belohnungsbild (z. B. Trophäenstraße) mit grünem Knopf 'LOS GEHT'S'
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

    # ---- Hilfen für den Kampf -------------------------------------------------------------
    def effective_cfg(self):
        """Einstellungen mit dem tatsächlich gespielten Brawler (im Modus 'niedrigster' steht in cfg['brawler'] der Wert aus dem Fenster)."""
        if self.cfg.get('lowest') and self.active_brawler:
            return dict(self.cfg, brawler=self.active_brawler)
        return self.cfg

    def _new_game(self, now):
        self.game = dict(id=time.strftime('%Y%m%d-%H%M%S'), start=time.strftime('%Y-%m-%d %H:%M:%S'), files=[], presses=collections.Counter(),
                         passes=dict(tried=0, ok=0, lost=0), stuck=0, deaths=0, score=[None, None], brawler=self.effective_cfg().get('brawler'))
        self._pass = None
        self._wp.clear()
        self._me_lost_t = None
        self._death_seen = False
        self.rec.close()

    def game_summary(self):
        g = dict(self.game)
        g['presses'] = dict(g['presses'])
        names = []
        for f in g['files']:                                         # beim Start steht noch .jsonl da; geschlossene Aufzeichnungen sind .jsonl.gz
            p = Path(f)
            if not p.exists() and Path(str(p) + '.gz').exists():
                p = Path(str(p) + '.gz')
            names.append(p.name)
        g['replays'] = names
        g.pop('files', None)
        return g

    def finish_game(self, result=None):
        """Wird nach dem Ergebnisbild aufgerufen (navigator): Zusammenfassung des Kampfs als logs/replays/<id>.json neben die Aufzeichnungen legen."""
        self.rec.close()
        g = self.game_summary()
        g['result'] = result
        try:
            recorder.REPLAYS.mkdir(parents=True, exist_ok=True)
            (recorder.REPLAYS / f"{g['id']}.json").write_text(json.dumps(g, ensure_ascii=False, indent=1))
        except OSError:
            pass
        return g

    def _input_health(self, now):
        """Kommen die Eingaben nicht mehr an (viele Fehler in Folge), Touch-Verbindung neu aufbauen; hilft das nicht, den Bot anhalten (statt still zu stehen)."""
        ctl = self._ctl
        if ctl is None or ctl.fail_streak < INPUT_FAIL_LIMIT:
            return False
        self._recoveries = [t for t in self._recoveries if now - t < 120.0] + [now]
        print(f'BrawlBot: {ctl.fail_streak} Eingaben in Folge fehlgeschlagen – baue die Touch-Verbindung neu auf ({len(self._recoveries)}. Versuch)', flush=True)
        ctl.fail_streak = 0
        ctl._moving = False
        self.move_dir = None
        try:
            f = self.app.stream.reset_hid()
            if f is not None:
                f.result(10)
        except Exception as exc:
            print('BrawlBot: Neuaufbau fehlgeschlagen:', exc, flush=True)
        if len(self._recoveries) >= 3:
            self.stop('Eingabe fällt aus (Touch dreimal neu aufgebaut)')
        return True

    def _count_death(self, now):
        """Tod = Einblendung 'Zurück in: n' (Respawn). Nur dann gezählt, nicht schon, wenn die Figur kurz nicht erkannt wird (Texterkennung höchstens 1x/s)."""
        nav = getattr(self.app, 'navigator', None)
        if self._death_seen or nav is None or now - self._death_chk < 1.0 or self._me_lost_t is None or now - self._me_lost_t < .8:
            return
        self._death_chk = now
        try:
            texts = nav.texts()
        except Exception:
            return
        if any('zuruck in' in navigator._norm(t[0]) for t in texts):
            self.game['deaths'] += 1
            self._death_seen = True

    def _update_score(self, now):
        img = getattr(self.app, 'last_small', None)
        if now - self._score_t < 2.0 or getattr(img, 'shape', None) is None:
            return
        self._score_t = now
        try:
            mine, theirs = score.read_score(img)
        except Exception:
            return
        if mine is not None:
            self.score = (mine, self.score[1])
        if theirs is not None:
            self.score = (self.score[0], theirs)
        self.game['score'] = list(self.score)

    def _lead(self):
        a, b = self.score
        return None if a is None or b is None else a - b

    def _check_stuck(self, now, tr, mv, d):
        """Läuft der Bot (Befehl liegt an), bewegt sich aber nicht in der Welt (Hintergrundverschiebung + Figur auf dem Bild), versucht er
        ein Ausweichmanöver. Rückgabe True, wenn eines gestartet wurde."""
        m = getattr(self.app, 'motion', None)
        me = tr.get('me')
        if m is None or me is None or mv is None or d.get('why') == 'befreien':
            self._wp.clear()
            self._cmd_since = None
            return False
        if self._cmd_since is None:
            self._cmd_since = now
        wx, wy = motion.world_position(m.total, me)
        tx, ty = motion.to_tiles(wx, wy)
        n = math.hypot(*mv) or 1.0
        self._wp.append((now, tx, ty, m.n_ok, m.n_total, mv[0] / n, mv[1] / n))
        if now - self._cmd_since < STUCK_MOVE_S or len(self._wp) < 8:
            return False
        win = [p for p in self._wp if now - p[0] <= STUCK_MOVE_S]
        if len(win) < 8 or win[0][0] > now - STUCK_MOVE_S + .8:
            return False
        ok, tot = win[-1][3] - win[0][3], win[-1][4] - win[0][4]
        if tot < 6 or ok < .6 * tot:                                       # Hintergrundmessung unsicher: nicht urteilen
            return False
        moved = math.hypot(win[-1][1] - win[0][1], win[-1][2] - win[0][2])
        if moved >= STUCK_MOVE_TILES:
            return False
        r = math.hypot(sum(p[5] for p in win) / len(win), sum(p[6] for p in win) / len(win))
        if r < STUCK_CONSISTENT:                                           # Richtung wechselte dauernd (Tauziehen zwischen Aktionen): kein Hindernis, sondern Unentschlossenheit
            self._cmd_since = now - STUCK_MOVE_S / 2
            return False
        self.game['stuck'] += 1
        self._stuck_times = [t for t in self._stuck_times if now - t < FALSE_BATTLE_S] + [now]
        self.strat.start_escape(now, mv, self.strat._walls(self.app.terrain), me)
        print(f'BrawlBot: bewegt sich nicht ({moved:.1f} Kacheln in {STUCK_MOVE_S:.1f} s trotz Befehl, Aktion {d.get("why")!r}) – weiche aus', flush=True)
        self._cmd_since = None
        self._wp.clear()
        return True

    def _false_battle(self, now, tr):
        """Die 'eigene Figur' steht ewig am selben Fleck und der Bot hängt immer wieder: der Tracker hält ein Menü-/Ergebnis-/Belohnungsbild für einen Kampf
        (grüne Schrift + orangefarbene Balken). Dann Tracker zurücksetzen, ein Bild zur Auswertung sichern, in die Mitte tippen und zurück ins Hauptmenü."""
        me = tr.get('me')
        if me is None:
            return False
        self._me_hist.append((now, me['x'], me['y']))
        while self._me_hist and now - self._me_hist[0][0] > FALSE_BATTLE_S + 2:
            self._me_hist.popleft()
        if now < self._fb_until or len(self._me_hist) < 40 or now - self._me_hist[0][0] < FALSE_BATTLE_S - 1:
            return False
        xs, ys = [h[1] for h in self._me_hist], [h[2] for h in self._me_hist]
        if max(max(xs) - min(xs), max(ys) - min(ys)) > FALSE_BATTLE_SPREAD or len(self._stuck_times) < FALSE_BATTLE_EVENTS:
            return False
        self.false_battles += 1
        self._fb_until = now + 20.0
        self._me_hist.clear()
        self._stuck_times = []
        print(f'BrawlBot: Figur steht {FALSE_BATTLE_S:.0f} s still und der Bot hängt – kein echter Kampf? ({self.false_battles}.) Setze Erkennung zurück, tippe in die Mitte.', flush=True)
        img = getattr(self.app, 'last_small', None)
        if getattr(img, 'shape', None) is not None:
            try:
                import cv2
                p = Path(__file__).resolve().parent.parent / 'logs' / 'shots' / time.strftime('falsebattle-%H%M%S.jpg')
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), img)
            except Exception:
                pass
        tk = getattr(self.app, 'tracker', None)
        if tk is not None:
            tk.reset()
        self.app.tracks = None
        self.ctl.stop_nb()
        self.move_dir = None
        try:
            f = self.app.stream.tap(CENTER[0], CENTER[1])
            if f is not None:
                f.result(5)
        except Exception:
            pass
        nav = getattr(self.app, 'navigator', None)
        if nav is not None:
            nav.run(nav.leave_result)
            nav.run(nav.go_lobby)
        return True

    def _use_abilities(self, now, d):
        """Super/Gadget nur, wenn der Knopf bereit ist (Farbe); Hypercharge nach Zeitabstand. Rückgabe: Namen der gedrückten Knöpfe."""
        if not d['ability']:
            return []
        img = getattr(self.app, 'last_small', None)
        ready = abilities.ready_map(img) if getattr(img, 'shape', None) is not None else dict(super=None, gadget=None, hyper=None)
        self.ready = ready
        order = (('gadget', 8.0), ('super', 6.0), ('hyper', 11.0)) if d.get('hurt') else (('super', 6.0), ('gadget', 8.0), ('hyper', 11.0))
        for name, every in order:
            r = ready.get(name)
            gap = 1.5 if r else every                      # Knopf als bereit erkannt: nur kurz warten (Bild hinkt), sonst Zeitabstand wie früher
            if r is False or now - self.last[name] <= gap:
                continue
            if self.ctl.press_nb(name):
                self.last[name] = now
                self.game['presses'][name] += 1
                return [name]
            break
        return []

    def _track_pass(self, now, tr, d, sent):
        """Pässe zählen: abgeschickt, angekommen (Ball nahe beim Mitspieler) oder verloren (nach 3 s nicht angekommen / Ball wieder bei mir)."""
        if sent and d.get('passing'):
            self._pass = dict(t=now, to=d.get('pass_to'))
            self.game['passes']['tried'] += 1
            return
        p = self._pass
        ball, me = tr.get('ball'), tr.get('me')
        if not p or not ball:
            if p and now - p['t'] > 3.0:
                self.game['passes']['lost'] += 1
                self._pass = None
            return
        if now - p['t'] < .5:
            return
        near_mate = min((math.hypot(*strategy.tile_vec(ball, m)) for m in tr.get('mates') or []), default=99.0)
        back_at_me = me is not None and math.hypot(*strategy.tile_vec(me, ball)) < 1.7
        if near_mate < 2.0 and not back_at_me:
            self.game['passes']['ok'] += 1
            self._pass = None
        elif back_at_me or now - p['t'] > 3.0:
            self.game['passes']['lost'] += 1
            self._pass = None

    # ---- Kampf --------------------------------------------------------------------------
    def _play(self):
        tr = self.app.tracks
        now = time.monotonic()
        if now - self.last_play > 25.0:                              # lange nicht im Kampf gewesen (Lobby, Ergebnis): neuer Kampf
            self.strat.reset()
            self.trace = []
            self.score = (None, None)
            self._new_game(now)
        if not self.rec.active:                                      # Aufzeichnung (ein Leben = eine Datei, alle mit derselben game_id)
            cfg0 = self.effective_cfg()
            path = self.rec.start(dict(brawler=cfg0.get('brawler'), mode=cfg0.get('mode'), test=bool(cfg0.get('test')), game_id=self.game['id'],
                                       autoaim=cfg0.get('autoaim', True), attack=cfg0.get('attack')), now)
            if path:
                self.game['files'].append(str(path))
        self.last_play = now
        self._input_health(now)
        if not tr or not tr.get('me'):                               # tot/Wiedereinstieg: Verlauf bleibt erhalten
            if self._me_lost_t is None:
                self._me_lost_t = now
            self._count_death(now)
            return
        self._me_lost_t = None
        self._death_seen = False
        if now < self._fb_until:                                     # gerade als 'kein Kampf' erkannt: nichts steuern, bis sich die Erkennung beruhigt hat
            return
        if self._false_battle(now, tr):
            return
        self._update_score(now)
        terrain = self.app.terrain
        cfg = self.effective_cfg()                                   # Reichweite/Wandflug/Leben des echten Brawlers
        d = self.strat.decide(tr, terrain, cfg, now, self.app.safety_v, dict(lead=self._lead()))
        self.dbg = d
        mv = d['move']
        stuck = self._check_stuck(now, tr, mv, d)
        if stuck:                                                    # sofort neu entscheiden: Ausweichrichtung gilt ab jetzt
            d = self.strat.decide(tr, terrain, cfg, now, self.app.safety_v, dict(lead=self._lead()))
            self.dbg, mv = d, d['move']
        if now - self.last.get('log', 0) > 1.0:
            self.last['log'] = now
            me = tr['me']
            self.trace.append(dict(t=round(now - self.strat.t0, 1) if self.strat.t0 else 0, hp=tr.get('hp') and round(tr['hp'], 2),
                                   sicher=self.app.safety_v and round(self.app.safety_v), gegner=len(tr.get('enemies') or []),
                                   team=len(tr.get('mates') or []), ich=[round(me['x'], 2), round(me['y'], 2)], ball=bool(tr.get('ball')),
                                   aktion=d['why'], nah=round(d['near_d'], 1), schuss=d['shoot'] is not None, stand=list(self.score)))
            del self.trace[:-400]
            if now - self.last.get('print', 0) > 5.0:                # Konsole/app.log: nur alle 5 s (Verlauf steht im Spielprotokoll und in der Aufzeichnung)
                self.last['print'] = now
                print('play hp=%s s=%s en=%d mates=%d me=(%.2f,%.2f) %s move=%s near=%.1f ball=%s shoot=%s stand=%s' % (
                    tr.get('hp') and round(tr['hp'], 2), self.app.safety_v and round(self.app.safety_v), len(tr.get('enemies') or []),
                    len(tr.get('mates') or []), me['x'], me['y'], d['why'], None if mv is None else tuple(round(float(v), 2) for v in mv),
                    d['near_d'], bool(tr.get('ball')), d['shoot'] is not None, self.score), flush=True)
        if mv is not None:
            ang = math.atan2(mv[1], mv[0])
            if self.move_dir is None or abs(math.remainder(ang - self.move_dir, math.tau)) > .2 or now - self.last['move'] > .4:
                self.ctl.move_nb(mv[0], mv[1])
                self.move_dir, self.last['move'] = ang, now
        elif self.move_dir is not None:
            self.ctl.stop_nb()
            self.move_dir = None
        sh = d['shoot']
        sent = False
        if sh is not None and now - self.last['shoot'] > .45:
            if self.cfg.get('autoaim', True) and d['near_d'] < 99 and not d['carry'] and not d.get('passing'):   # Pass/Ball: immer manuell zielen
                sent = self.ctl.autoaim_shot_nb()                    # Standard: nur tippen, das Spiel zielt selbst
            else:
                sent = self.ctl.shoot_nb(sh[0], sh[1] * strategy.VY)  # Ball/manuell: Bildschirmrichtung
            if sent:                                                 # Spur belegt -> nächster Takt versucht es erneut
                self.last['shoot'] = now
        pressed = self._use_abilities(now, d)
        self._track_pass(now, tr, d, bool(sent))
        self.rec.add(now, tr, terrain, d, self.app.safety_v, extra=dict(score=list(self.score), pressed=pressed or None, stuck=stuck or None,
                                                                         ready=getattr(self, 'ready', None), pass_to=d.get('pass_to')))
