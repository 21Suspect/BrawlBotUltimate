"""BrawlBotUltimate – iPhone screen viewer (full resolution, native frame rate).

Run:  .venv/bin/python viewer.py            (window)
      .venv/bin/python viewer.py --selftest (10 s, saves selftest.png, prints stats, exits)
"""
import collections, ctypes, json, math, sys, threading, time, traceback
from ctypes import c_void_p
from pathlib import Path

import objc
from AppKit import (NSButton, NSApplication, NSApplicationActivationPolicyRegular, NSBackingStoreBuffered, NSColor, NSMenu,
                    NSMenuItem, NSScreen, NSView, NSWindow, NSWindowCollectionBehaviorFullScreenPrimary,
                    NSWindowStyleMaskClosable, NSWindowStyleMaskMiniaturizable, NSWindowStyleMaskResizable,
                    NSWindowStyleMaskTitled)
from Foundation import (NSActivityUserInitiatedAllowingIdleSystemSleep, NSMakePoint, NSMakeRect, NSMakeSize, NSObject,
                        NSProcessInfo, NSTimer)

from iphone_stream import PhoneStream, cf, cv
from tracker import figures
import perception
import overlay
import gamedata
import planner as planner_mod
import hardcases
import scene
import motion
import ranges
import pathing
import screens
import control
import navigator
import controls
import bot
import botui
from Quartz import (CGPathCreateWithEllipseInRect, CGRectMake, CGPathCreateMutable, CGPathMoveToPoint,
                    CGPathAddLineToPoint, CGPathCloseSubpath, CGPathAddEllipseInRect)

FIGURE_RGB = {'me': (0, 255, 0), 'mates': (0, 160, 255), 'enemies': (255, 40, 40)}
FIGURE_LABEL = {'me': 'Ich', 'mates': 'Team', 'enemies': 'Gegner'}

SELFTEST = '--selftest' in sys.argv
ROTATE_TEST = '--rotate-test' in sys.argv
RESTORE = '--restore-portrait' in sys.argv
HERE = Path(__file__).resolve().parent            # src/
ROOT = HERE.parent                                # Projektordner
LOGS = ROOT / 'logs'                              # app.log, games/ (Spielprotokolle), shots/
LOGS.mkdir(exist_ok=True)
CATransaction = objc.lookUpClass('CATransaction')
CALayer = objc.lookUpClass('CALayer')
SETTINGS = ROOT / 'settings.json'


class Slot:
    """Ein Fach, das nur den neuesten Wert hält (ältere werden überschrieben) – verhindert Staus zwischen den Threads."""

    def __init__(self):
        self.cond, self.value = threading.Condition(), None

    def put(self, value):
        with self.cond:
            old, self.value = self.value, value
            self.cond.notify()
        return old

    def get(self):
        with self.cond:
            while self.value is None:
                self.cond.wait()
            value, self.value = self.value, None
        return value


class Delegate(NSObject):
    def applicationDidFinishLaunching_(self, _):
        self.lock = threading.Lock()
        self.latest = None
        self.pending = False
        self.keep = collections.deque()          # recently shown buffers stay alive (the GPU may still read them)
        self.shown = self.no_surface = 0
        self.dims = None
        self.zoom = 1.0
        self.settings = self.load_settings()
        self.view_turns = self.settings.get('view_turns')      # None = decide from the first frame
        self.decode_ms = 0.0
        self.stat_t, self.stat_n, self.fps = time.monotonic(), 0, 0.0
        self.started = time.monotonic()
        self.activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            NSActivityUserInitiatedAllowingIdleSystemSleep, 'iPhone-Bildschirm anzeigen')

        style = (NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
                 | NSWindowStyleMaskResizable)
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 1000, 460), style, NSBackingStoreBuffered, False)
        self.window.setTitle_('BrawlBotUltimate')
        self.window.setCollectionBehavior_(NSWindowCollectionBehaviorFullScreenPrimary)
        self.window.setBackgroundColor_(NSColor.blackColor())
        self.window.setDelegate_(self)
        self.view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 1000, 460))
        self.view.setWantsLayer_(True)
        self.layer = CALayer.layer()                 # content layer: rotated so the game appears upright
        self.layer.setContentsGravity_('resizeAspect')
        self.view.layer().addSublayer_(self.layer)
        self.window.setContentView_(self.view)
        self.window.center()
        self.window.makeKeyAndOrderFront_(None)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        self.build_menu()

        # Overlay für die Entscheidungen des Modells (Boxen + Text), über dem Bild, nicht mitgedreht
        self.overlay = CALayer.layer()
        self.overlay.setMasksToBounds_(True)
        self.view.layer().addSublayer_(self.overlay)
        self.tracks = None                             # Spieler/Team/Gegner aus den Balkenfarben (tracker.py), nur im Kampf
        self.tracks_event = threading.Event()          # wird nach jeder Auswertung gesetzt: der Bot entscheidet sofort mit dem neuen Bild
        self.track_ms = 0.0
        self.ball_cur = None
        self.ov_pending = False
        self.job_slot, self.chars_slot, self.path_slot = Slot(), Slot(), Slot()
        self.paths_last = None
        try:
            self.screen_clf = screens.ScreenClassifier()
        except Exception as exc:                                   # ohne Referenzen läuft alles andere weiter
            self.screen_clf = None
            print(f'Bildschirm-Erkennung nicht geladen: {exc}', flush=True)
        # Wahrnehmung in EINEM Schritt je Bild (perception.py): Eigenbewegung, Figuren in Weltkoordinaten, Gelände, Büsche, Ball, Leben
        det = None
        if self.settings.get('vision', 'model') != 'classic':
            try:                                       # YOLO26 on the Neural Engine (models/brawl_det.mlpackage), classic evidence on top
                import detector
                det = detector.Detector()
                print('Erkennungsmodell geladen (Neural Engine)', flush=True)
            except Exception as exc:
                print(f'Erkennungsmodell nicht geladen, klassische Erkennung: {exc}', flush=True)
        self.perception = perception.Perception(self.screen_clf, detector=det)
        self.hardcases = hardcases.HardCases()          # unsichere Stellen -> logs/dataset/<Datum>/ (Bild + Daten) für Markierung/Training
        self.trainset = hardcases.TrainSet()            # alle 0,4 s im Kampf: Bild + Auto-Markierung -> logs/trainset/<Datum>/ (Erkennungsmodell)
        self.tracker = self.perception.tracker
        self.motion = self.perception.motion           # Eigenbewegung aus dem Bild (Festhängen erkennen, Tempo messen)
        self.terrain_mem = self.perception.terrain_mem
        self.last_small = None
        self.last_t = None                             # Aufnahmezeit des zuletzt ausgewerteten Bildes
        self.screen_key = None
        self.an_hz, self.an_n, self.an_t0, self.draw_ms = 0.0, 0, time.perf_counter(), 0.0
        for loop in (self.analysis_loop, self.chars_loop, self.path_loop):
            threading.Thread(target=loop, daemon=True).start()
        try:
            self.navigator = navigator.Navigator(self)
            self.controls = None
            self.navigator.start_watch()
            self.bot = bot.BotRunner(self)
            self.bot_panel = botui.BotPanel.alloc().initWithApp_(self)
            self.bot_btn = NSButton.alloc().initWithFrame_(NSMakeRect(0, 0, 36, 36))   # Knopf im schwarzen Kamera-Ausschnitt
            from Foundation import NSAttributedString as _AS
            self.bot_btn.setAttributedTitle_(_AS.alloc().initWithString_attributes_('⚙︎', {'NSColor': NSColor.whiteColor()}))
            self.bot_btn.setBordered_(False)
            self.bot_btn.setWantsLayer_(True)
            self.bot_btn.layer().setCornerRadius_(8)
            self.bot_btn.layer().setBorderWidth_(3)
            self.bot_btn.layer().setBorderColor_(NSColor.systemRedColor().CGColor())
            self.bot_btn.layer().setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.1, 0.85).CGColor())
            self.bot_btn.setToolTip_('BrawlBot-Steuerung')
            self.bot_btn.setTarget_(self.bot_panel)
            self.bot_btn.setAction_('openFromButton:')
            self.view.addSubview_(self.bot_btn)
            self.control = control.ControlServer(self.handle_control).start()
        except OSError as exc:
            print(f'Steuerport belegt: {exc}', flush=True)
        self.score = (None, None)                      # Spielstand (eigene, gegnerische Tore), vom Bot-Wächter gelesen
        self.terrain, self.safety_v = None, None   # Mauern/Tonnen (scene.py), Zähler, geglätteter Sicherheitsfaktor
        self.show_overlay = self.settings.get('overlay', self.settings.get('decision_overlay', True))
        self.refresh_menu_marks()

        self.stream = PhoneStream(self.on_frame)
        self.stream.start()
        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            .5, self, 'tick:', None, True)

    # ---- menu -------------------------------------------------------------------------
    def build_menu(self):
        bar = NSMenu.alloc().init()
        for title, items in (
            ('BrawlBotUltimate', [('Beenden', 'terminate:', 'q', None)]),
            ('Ansicht', [('iPhone nach links drehen', 'rotateLeft:', '[', self),
                         ('iPhone nach rechts drehen', 'rotateRight:', ']', self),
                         ('iPhone: Hochformat', 'toPortrait:', '0', self),
                         ('Bild um 90° drehen', 'turnView:', 'r', self),
                         ('Bild um 180° drehen (steht auf dem Kopf)', 'flipView:', 't', self),
                         ('Screenshot speichern', 'shot:', 's', self),
                         ('Vollbild', 'toggleFullScreen:', 'f', None)]),
            ('Overlay', [('Overlay (Boxen, Text) anzeigen', 'toggleOverlay:', 'o', self)]),
        ):
            top = NSMenuItem.alloc().init()
            bar.addItem_(top)
            sub = NSMenu.alloc().initWithTitle_(title)
            for label, action, key, target in items:
                item = sub.addItemWithTitle_action_keyEquivalent_(label, action, key)
                if target is not None:
                    item.setTarget_(target)
            top.setSubmenu_(sub)
        NSApplication.sharedApplication().setMainMenu_(bar)

    # ---- settings + overlay menu -------------------------------------------------------
    @staticmethod
    def load_settings():
        try:
            return json.loads(SETTINGS.read_text())
        except (OSError, ValueError):
            return {}

    def save_setting(self, key, value):
        self.settings[key] = value
        try:
            SETTINGS.write_text(json.dumps(self.settings))
        except OSError:
            pass

    def refresh_menu_marks(self):
        menu = NSApplication.sharedApplication().mainMenu()
        if menu is None or menu.numberOfItems() < 3:
            return
        menu.itemAtIndex_(2).submenu().itemAtIndex_(0).setState_(1 if self.show_overlay else 0)

    def toggleOverlay_(self, _):
        self.show_overlay = not self.show_overlay
        self.save_setting('overlay', self.show_overlay)
        self.draw_overlay()
        self.refresh_menu_marks()

    def rotateLeft_(self, _):
        self.stream.rotate('left')

    def rotateRight_(self, _):
        self.stream.rotate('right')

    def toPortrait_(self, _):
        self.stream.set_orientation('portrait')

    def turnView_(self, _):
        self.turn_by(1)

    def flipView_(self, _):
        self.turn_by(2)

    def turn_by(self, quarter_turns):
        self.view_turns = ((self.view_turns or 0) + quarter_turns) % 4
        self.save_setting('view_turns', self.view_turns)
        if self.dims:
            self.fit_window(*self.dims)
            self.relayout()

    def relayout(self):
        """Rotate the content layer by view_turns*90° (counter-clockwise) and keep it filling the window."""
        if self.view_turns is None:
            return
        size = self.view.bounds().size
        w, h = (size.height, size.width) if self.view_turns % 2 else (size.width, size.height)
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        scale = self.window.backingScaleFactor()
        self.layer.setContentsScale_(scale)
        if self.dims:                                  # frame fits the window in pixels -> show it unscaled (1:1)
            fw, fh = self.dims
            self.zoom = min(w * scale / fw, h * scale / fh)
            self.layer.setContentsGravity_('center' if self.zoom >= 1 else 'resizeAspect')
            if self.zoom >= 1:
                self.zoom = 1.0
        self.layer.setBounds_(NSMakeRect(0, 0, w, h))
        self.layer.setPosition_(NSMakePoint(size.width / 2, size.height / 2))
        self.layer.setValue_forKeyPath_(self.view_turns * math.pi / 2, 'transform.rotation.z')
        CATransaction.commit()
        self.draw_overlay()

    # ---- Bildaufbereitung für die Analyse ------------------------------------------------
    def upright_small(self, buf, w, h, width=1448, turns=None):
        """Aktuelles Bild aufrecht (wie auf dem Bildschirm), verkleinert, BGR – für den Tracker."""
        import numpy as np, cv2
        cv.CVPixelBufferLockBaseAddress(buf, 1)
        try:
            bpr = cv.CVPixelBufferGetBytesPerRow(buf)
            raw = (ctypes.c_uint8 * (bpr * h)).from_address(cv.CVPixelBufferGetBaseAddress(buf))
            img = np.frombuffer(raw, np.uint8).reshape(h, bpr // 4, 4)[:, :w, :3]
            k = width / max(w, h)
            small = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)      # kopiert
        finally:
            cv.CVPixelBufferUnlockBaseAddress(buf, 1)
        return np.ascontiguousarray(np.rot90(small, (self.view_turns or 0) % 4 if turns is None else turns))

    def update_tracks(self, buf, w, h, t_cap=None):
        """Bild an den Analyse-Thread geben (tracker.py + scene.py, ohne KI). Der Haupt-Thread rechnet nichts."""
        if not self.show_overlay:
            if self.tracks is not None:
                self.tracks = None
                self.draw_overlay()
            return
        if not self.tracker.battle and self.shown % 9 != 0:       # im Menü nur ab und zu nach dem eigenen Namen suchen
            return
        cf.CFRetain(buf)                                          # der Thread gibt den Puffer wieder frei
        old = self.job_slot.put((buf, w, h, (self.view_turns or 0) % 4, t_cap if t_cap is not None else time.monotonic()))
        if old:
            cf.CFRelease(old[0])                                  # veraltet, nie bearbeitet

    def analysis_loop(self):                                      # Stufe 1: Bild verkleinern und an beide Auswerter geben
        while True:
            buf, w, h, turns, t_cap = self.job_slot.get()
            try:
                small = self.upright_small(buf, w, h, turns=turns)
            except Exception as exc:
                print(f'Analyse-Bild fehlgeschlagen: {exc}', flush=True)
                continue
            finally:
                cf.CFRelease(buf)
            self.last_small = small                                # für Steuerbefehl 'shot'
            self.chars_slot.put((small, t_cap))

    def chars_loop(self):                                         # Stufe 2: alles aus einem Bild (perception.py)
        while True:
            small, t_cap = self.chars_slot.get()
            try:
                self.run_analysis(small, t_cap)
            except Exception as exc:
                print(f'Analyse fehlgeschlagen: {exc}', flush=True)
                traceback.print_exc(file=sys.stdout)

    def path_loop(self):                                          # Stufe 3: A*-Wege um Mauern/Tonnen (eigener Thread, nur das Neueste)
        while True:
            res, terrain, w, h = self.path_slot.get()
            try:
                self.paths_last = pathing.plan(terrain, res, w, h)
            except Exception as exc:
                self.paths_last = None
                print(f'Wegsuche fehlgeschlagen: {exc}', flush=True)
                continue
            self.request_redraw()

    def match_paths(self, res):                                   # letzte Wege den aktuellen Figuren zuordnen (Abstand ≤ 0,04 Breite)
        pl = self.paths_last
        out = {}
        for kind in ('mates', 'enemies'):
            lst = []
            for f in res[kind]:
                best = min(((math.hypot(p['x'] - f['x'], (p['y'] - f['y']) * .46), p) for p in (pl or {}).get(kind, [])),
                           key=lambda t: t[0], default=None)
                lst.append(best[1] if best and best[0] < .04 else None)
            out[kind] = lst
        return out

    def live_snapshot(self):
        tr = self.tracks or {}
        figs = lambda lst: [hardcases._fig(f) for f in lst or []]
        bt, tk = self.perception.ball, self.perception.tracker
        d = getattr(self.bot, 'dbg', None) or {}
        dec = {k: d.get(k) for k in ('why', 'move', 'shoot', 'carry', 'passing', 'near_d', 'ctx', 'aim_p', 'aim_thr')} if d else None
        return dict(ok=True, t=time.monotonic(), frame_t=self.last_t, screen=self.screen_key, battle=self.tracks is not None,
                    me=tr.get('me') and hardcases._fig(tr['me']), mates=figs(tr.get('mates')), enemies=figs(tr.get('enemies')),
                    spawns=figs((tr.get('spawns') or {}).get('mates')), ball=tr.get('ball') and hardcases._fig(tr['ball']),
                    ball_look=bt.look and [round(v, 1) for v in bt.look], ball_look_n=bt.look_n, ball_switches=bt.switches,
                    ball_cands=getattr(bt, 'last_cands', None), hp=tr.get('hp'), safety=self.safety_v, cam=tr.get('cam'),
                    map=(self.terrain or {}).get('map'), dropped=dict(tk.dropped), analysis_hz=round(self.an_hz, 1), analysis_ms=round(self.track_ms, 1),
                    nav_busy=self.navigator.lock.locked(),               # Navigation läuft (Brawler-Suche, Modus …): jetzt nicht neu starten
                    bot=dict(on=self.bot.on, status=self.bot.status, decision=dec, presses=dict(self.bot.game.get('presses') or {}),
                             stuck=self.bot.game.get('stuck'), deaths=self.bot.game.get('deaths'), score=list(self.bot.score),
                             planner=self.bot.cfg.get('planner'), brawler=self.bot.effective_cfg().get('brawler'), game_id=self.bot.game.get('id'),
                             aim=(self.bot.strat.aim_stats() if hasattr(self.bot.strat, 'aim_stats') else None),
                             aim_p=(d.get('aim_p') if d else None)),
                    maploc=(tr.get('map') or {}).get('key') if isinstance(tr.get('map'), dict) else None,
                    me_hint_age=(None if getattr(self.perception, 'me_hint_t', None) is None else round(time.monotonic() - self.perception.me_hint_t, 1)),
                    hardcases=dict(saved=self.hardcases.n, counts=self.hardcases.counts), trainset=self.trainset.n,
                    stream=dict(message=getattr(self.stream, 'message', None), transport=getattr(self.stream, 'transport', None),
                                udid=self.stream.udid() if hasattr(self.stream, 'udid') else None))

    def handle_control(self, msg):                                 # Steuerbefehle (control.py), läuft im Server-Thread
        cmd = msg.get('cmd')
        if cmd == 'reload_refs':                                      # neue Bildschirm-Referenzen (tools/add_screen_ref.py) ohne Neustart laden
            self.screen_clf = self.perception.screen_clf = screens.ScreenClassifier()
            return dict(ok=True, refs=len(self.screen_clf.y))
        if cmd == 'live':                                             # Live-Daten für tools/live.py: alles, was Wahrnehmung und Bot gerade denken
            return self.live_snapshot()
        if cmd == 'state':
            return dict(ok=True, screen=self.screen_key, name=screens.NAMES.get(self.screen_key, self.screen_key),
                        battle=self.tracks is not None, orientation=self.stream.orientation,
                        hp=(self.tracks or {}).get('hp'), safety=self.safety_v)
        if cmd in ('tap', 'drag'):
            if cmd == 'tap':
                f = self.stream.tap(float(msg['x']), float(msg['y']))
            else:
                f = self.stream.drag(float(msg['x']), float(msg['y']), float(msg['x2']), float(msg['y2']),
                                     float(msg.get('duration', .5)))
            if f is None:
                return dict(ok=False, error='nicht mit dem iPhone verbunden')
            f.result(10)
            return dict(ok=True)
        if cmd == 'type':
            f = self.stream.type_text(str(msg['text']))
            if f is None:
                return dict(ok=False, error='nicht mit dem iPhone verbunden')
            f.result(30)
            return dict(ok=True)
        if cmd in ('lobby', 'mode', 'brawler', 'lowest', 'harvest', 'ocr', 'testmatch', 'quit', 'leavetest', 'autoexit', 'bot', 'panel', 'panelshot'):
            nav = self.navigator
            if cmd == 'lobby':
                r = nav.run(lambda: dict(ok=nav.go_lobby(), screen=self.screen_key))
            elif cmd == 'mode':
                r = nav.run(nav.select_mode, str(msg['name']), msg.get('tab'))
            elif cmd == 'testmatch':
                r = nav.run(nav.start_testmatch)
            elif cmd == 'panel':
                self.performSelectorOnMainThread_withObject_waitUntilDone_('openPanel:', None, True)
                r = dict(ok=True, window=int(self.bot_panel.win.windowNumber()), button_window=int(self.window.windowNumber()))
            elif cmd == 'panelshot':
                self.bot_panel.performSelectorOnMainThread_withObject_waitUntilDone_('snapshotTo:', str(msg['path']), True)
                r = dict(ok=True)
            elif cmd == 'bot':
                if msg.get('on', True):
                    self.bot.applied = None
                    self.bot.start(msg.get('cfg') or self.bot_panel.config())
                else:
                    self.bot.stop()
                r = dict(ok=True, on=self.bot.on, status=self.bot.status)
            elif cmd == 'autoexit':
                nav.auto_exit = bool(msg.get('on', True))
                r = dict(ok=True, auto_exit=nav.auto_exit)
            elif cmd == 'leavetest':
                r = nav.run(nav.leave_test)
            elif cmd == 'quit':
                r = nav.run(nav.quit_match)
            elif cmd == 'brawler':
                r = nav.run(nav.select_brawler, str(msg['name']))
            elif cmd == 'lowest':
                r = nav.run(nav.select_lowest_brawler)
            elif cmd == 'harvest':
                r = nav.run(nav.harvest_stats, 16, lambda rec: print('[harvest]', rec, flush=True))
            else:
                r = dict(ok=True, texts=[(t[0], round(t[1], 3), round(t[2], 3)) for t in nav.texts()])
            return r
        if cmd in ('move', 'stop', 'shoot', 'tapshot', 'aim', 'aimoff', 'gadget', 'super', 'hyper', 'release'):
            if self.controls is None:
                self.controls = controls.Controls(self.stream)
            c = self.controls
            dx, dy = float(msg.get('dx', 0)), float(msg.get('dy', 0))
            if cmd == 'move': c.move(dx, dy)
            elif cmd == 'stop': c.stop()
            elif cmd == 'shoot': c.shoot(dx, dy, float(msg.get('hold', .12)))
            elif cmd == 'tapshot': c.autoaim_shot()
            elif cmd == 'aim': c.aim_hold(dx, dy)
            elif cmd == 'aimoff': c.aim_release()
            elif cmd == 'gadget': c.gadget()
            elif cmd == 'super': c.super_()
            elif cmd == 'hyper': c.hyper()
            else: c.release_all()
            return dict(ok=True)
        if cmd == 'world':                                            # Entwicklungshilfe/Tempomessung: Hintergrundverschiebung, Figur auf dem Bild, Zeit
            me = (self.tracks or {}).get('me')
            return dict(ok=True, total=list(self.motion.total), me=me and [me['x'], me['y']], t=time.monotonic(), battle=self.tracks is not None)
        if cmd == 'steps':                                            # Entwicklungshilfe: Zeitprotokoll der letzten Navigations-Schritte
            return dict(ok=True, steps=getattr(self.navigator, 'steps', []))
        if cmd == 'burst':                                            # Entwicklungshilfe: jedes neue Analysebild (so schnell wie die App es sieht) als JPEG sichern -> Tracking offline prüfen
            import cv2
            folder = Path(msg.get('dir') or (LOGS / 'burst' / time.strftime('%H%M%S')))
            folder.mkdir(parents=True, exist_ok=True)
            n, k, t0, prev, secs, every = 0, 0, time.monotonic(), None, float(msg.get('secs', 10)), max(1, int(msg.get('every', 1)))
            while time.monotonic() - t0 < secs and n < int(msg.get('max', 400)):
                cur = self.last_small
                if cur is not None and cur is not prev:
                    prev, k = cur, k + 1
                    if k % every == 0:                                       # every=3: jedes dritte neue Bild (längere Zeitspanne bei gleicher Bildzahl)
                        cv2.imwrite(str(folder / f'{n:04d}_{int((time.monotonic() - t0) * 1000):06d}.jpg'), cur, [cv2.IMWRITE_JPEG_QUALITY, 88])
                        n += 1
                time.sleep(.005)
            return dict(ok=True, dir=str(folder), frames=n)
        if cmd == 'motion':                                           # Entwicklungshilfe: Bildveränderung je Bild über `secs` Sekunden (für die Wartezeiten des Navigators)
            import navigator
            t0, prev, out = time.monotonic(), self.last_small, []
            while time.monotonic() - t0 < float(msg.get('secs', 5)):
                time.sleep(.02)
                cur = self.last_small
                if cur is not prev:
                    out.append((round(time.monotonic() - t0, 2), round(navigator.frame_change(prev, cur), 3)))
                    prev = cur
            return dict(ok=True, samples=out)
        if cmd == 'shot':
            import cv2
            img = self.last_small
            if img is None:
                return dict(ok=False, error='noch kein Bild')
            path = msg.get('path') or str(LOGS / 'shots' / f'{time.strftime("%H%M%S")}.jpg')
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return dict(ok=True, path=path)
        return dict(ok=False, error=f'unbekannter Befehl {cmd!r}')

    def request_redraw(self):                                     # aus jedem Thread; mehrere Anfragen werden zusammengefasst
        if not self.ov_pending:
            self.ov_pending = True
            self.performSelectorOnMainThread_withObject_waitUntilDone_('overlayArrived:', None, False)

    def classify_screen(self, small, res):                         # welcher Bildschirm? (Abstimmung in perception.screen_gate)
        if self.screen_clf is None:
            key = 'battle' if res['battle'] else self.screen_key
        else:
            v = list(self.perception.screen_votes)
            if res['battle']:
                key = 'battle'
            else:
                key = v[-1] if len(v) >= 3 and v[-1] == v[-2] == v[-3] else self.screen_key
        if key != self.screen_key:
            self.screen_key = key
            print(f'Bildschirm: {screens.NAMES.get(key, key)}', flush=True)
            self.request_redraw()

    def run_analysis(self, small, t_cap=None):
        t = time.perf_counter()
        res = self.perception.process(small, t_cap if t_cap is not None else time.monotonic())
        self.classify_screen(small, res)
        self.hardcases.check(small, res, self.perception, res.get('t') or time.monotonic())
        self.trainset.add(small, res, self.perception, res.get('t') or time.monotonic())
        if res['battle']:                                          # Brawl Ball: Ball, Mauern, Tonnen, Büsche, Abstände, Sicherheit
            sh_, sw_ = small.shape[:2]
            self.terrain, self.ball_cur = res['terrain'], res['ball']
            res['paths'] = self.match_paths(res) if res['me'] else None
            if res['paths']:                                       # Wegstrecke statt Luftlinie
                for kind in ('mates', 'enemies'):
                    res['dist'][kind] = [p['dist'] if p else d for p, d in zip(res['paths'][kind], res['dist'][kind])]
            if res['me'] and self.terrain:
                self.path_slot.put((res, self.terrain, sw_, sh_))
            self.safety_v = res['safety']
        else:
            self.terrain, self.safety_v, self.ball_cur = None, None, None
        now = time.perf_counter()
        self.track_ms = .9 * self.track_ms + .1 * (now - t) * 1000
        self.an_n += 1
        if now - self.an_t0 >= 1.0:                                # Analysen pro Sekunde
            self.an_hz, self.an_n, self.an_t0 = self.an_n / (now - self.an_t0), 0, now
        self.last_t = res.get('t')
        was, self.tracks = self.tracks, (res if res['battle'] else None)
        self.tracks_event.set()
        if self.tracks is not None or was is not None:
            self.request_redraw()

    def overlayArrived_(self, _):
        self.ov_pending = False
        self.draw_overlay()

    def picture_rect(self):
        """Wo das aufrechte Bild im Fenster liegt (Punkte, Ursprung unten links)."""
        if not self.dims:
            return None
        fw, fh = self.dims
        uw, uh = (fh, fw) if (self.view_turns or 0) % 2 else (fw, fh)
        scale = self.window.backingScaleFactor()
        pw, ph = uw * self.zoom / scale, uh * self.zoom / scale
        size = self.view.bounds().size
        return (size.width - pw) / 2, (size.height - ph) / 2, pw, ph

    def openPanel_(self, _):
        self.bot_panel.present()

    def place_bot_button(self):                                   # mittig im schwarzen Ausschnitt der Kamera (rechts, ~97 % Breite)
        rect = self.picture_rect()
        if rect is None or getattr(self, 'bot_btn', None) is None:
            return
        x0, y0, pw, ph = rect
        self.bot_btn.setFrame_(NSMakeRect(x0 + .967 * pw - 18, y0 + .5 * ph - 18, 36, 36))

    def draw_overlay(self):
        self.place_bot_button()
        t_draw = time.perf_counter()
        size = self.view.bounds().size
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        self.overlay.setFrame_(NSMakeRect(0, 0, size.width, size.height))
        self.overlay.setSublayers_(None)
        tr, rect = self.tracks, self.picture_rect()
        if tr and rect and self.show_overlay:
            x0, y0, pw, ph = rect
            CATextLayer = objc.lookUpClass('CATextLayer')
            CAShapeLayer = objc.lookUpClass('CAShapeLayer')
            scale = self.window.backingScaleFactor()

            def rgba(c, a=1.0):
                return NSColor.colorWithCalibratedRed_green_blue_alpha_(c[0] / 255, c[1] / 255, c[2] / 255, a).CGColor()

            def shape(path, col, fill_a, width, fill=True):
                lay = CAShapeLayer.layer()
                lay.setFrame_(NSMakeRect(0, 0, size.width, size.height))
                lay.setPath_(path)
                lay.setFillColor_(rgba(col, fill_a) if fill else None)
                lay.setStrokeColor_(rgba(col))
                lay.setLineWidth_(width)
                self.overlay.addSublayer_(lay)

            def pt(fx, fy):
                return x0 + fx * pw, y0 + (1 - fy) * ph

            def small_tag(text, cx, cy, wdt, fg, bg, fs=9):
                tg = CATextLayer.layer()
                tg.setString_(text)
                tg.setFontSize_(fs)
                tg.setContentsScale_(scale)
                tg.setAlignmentMode_('center')
                tg.setForegroundColor_(fg)
                tg.setBackgroundColor_(bg)
                tg.setFrame_(NSMakeRect(cx - wdt / 2, cy - 6, wdt, fs + 3))
                self.overlay.addSublayer_(tg)

            terrain = self.terrain
            if terrain:
                path = CGPathCreateMutable()                         # alle Mauern in einem Pfad (gelb)
                for poly in terrain['walls']:
                    pts = [pt(px, py) for px, py in poly]
                    CGPathMoveToPoint(path, None, *pts[0])
                    for q in pts[1:]:
                        CGPathAddLineToPoint(path, None, *q)
                    CGPathCloseSubpath(path)
                shape(path, (255, 255, 255), .16, 2)
                path = CGPathCreateMutable()                         # Tonnen (blau)
                for d in terrain['drums']:
                    ex, ey = pt(d['x'], d['y'])
                    rx_, ry_ = max(d['rx'] * pw, 4), max(d['ry'] * ph, 3)
                    CGPathAddEllipseInRect(path, None, CGRectMake(ex - rx_, ey - ry_, 2 * rx_, 2 * ry_))
                shape(path, (190, 90, 255), .25, 2)
            me_f = tr.get('me')
            if me_f and tr.get('dist'):                              # dünne Linien Spieler -> Mitspieler/Gegner mit Abstand
                mx, my = pt(me_f['x'], me_f['y'])
                for kind in ('mates', 'enemies'):
                    pk = (tr.get('paths') or {}).get(kind) or [None] * len(tr[kind])
                    for f, dd, pp in zip(tr[kind], tr['dist'][kind], pk):
                        fx, fy = pt(f['x'], f['y'])
                        pts = [pt(a, b) for a, b in pp['pts'][1:-1]] if pp and not pp['direct'] else []
                        pts = [(mx, my)] + pts + [(fx, fy)]            # Weg um Hindernisse, Enden an den aktuellen Figuren
                        path = CGPathCreateMutable()
                        CGPathMoveToPoint(path, None, *pts[0])
                        for q in pts[1:]:
                            CGPathAddLineToPoint(path, None, *q)
                        shape(path, FIGURE_RGB[kind], 0, 1, fill=False)
                        tx, ty = pts[len(pts) // 2] if len(pts) % 2 else ((pts[len(pts) // 2 - 1][0] + pts[len(pts) // 2][0]) / 2,
                                                                         (pts[len(pts) // 2 - 1][1] + pts[len(pts) // 2][1]) / 2)
                        small_tag(f'{dd:.1f}', tx, ty, 26, NSColor.whiteColor().CGColor(),
                                  NSColor.colorWithCalibratedWhite_alpha_(0, .65).CGColor())
            # ---- new debug overlay (overlay.py): figures with id/HP/conf/tags, ball state, perspective range rings, plan, move/aim, obstacles
            try:
                bot_ = self.bot
                cfg_ = bot_.effective_cfg() if hasattr(bot_, 'effective_cfg') else (bot_.cfg or {})
                name_ = cfg_.get('brawler')
                gd_ = gamedata.brawler(name_) if name_ else {}
                rng_ = gd_.get('range') or ranges.attack_range(name_)
                strat_ = getattr(bot_, 'strat', None)
                info_ = dict(range=rng_, super_range=gd_.get('super_range'), bumps=getattr(strat_, 'bumps', None), cam=tr.get('cam'),
                             vision='model' if getattr(self.perception, 'detector', None) else 'classic',
                             planner=getattr(planner_mod, 'VERSION', None) if cfg_.get('planner', 'v2') != 'v1' else 'v1',
                             hz=self.an_hz, ms=self.track_ms)
                prims_ = overlay.build(tr, getattr(bot_, 'dbg', None) if bot_.on else None, info_)
            except Exception as exc:
                prims_ = []
                print('overlay:', exc, flush=True)
            for pr in prims_:
                col = pr['color']
                if pr['kind'] == 'ellipse':
                    ex, ey = pt(*pr['c'])
                    rx_, ry_ = max(pr['r'][0] * pw, 3), max(pr['r'][1] * ph, 3)
                    path = CGPathCreateMutable()
                    CGPathAddEllipseInRect(path, None, CGRectMake(ex - rx_, ey - ry_, 2 * rx_, 2 * ry_))
                    shape(path, col, pr.get('fill', 0), pr.get('width', 1), fill=bool(pr.get('fill')))
                elif pr['kind'] in ('line', 'poly'):
                    pts = [pt(*q) for q in pr['pts']]
                    path = CGPathCreateMutable()
                    CGPathMoveToPoint(path, None, *pts[0])
                    for q in pts[1:]:
                        CGPathAddLineToPoint(path, None, *q)
                    if pr.get('closed'):
                        CGPathCloseSubpath(path)
                    if pr.get('arrow') and len(pts) == 2:                # small arrow head
                        (ax_, ay_), (bx_, by_) = pts
                        ang_ = math.atan2(by_ - ay_, bx_ - ax_)
                        for da in (2.6, -2.6):
                            CGPathMoveToPoint(path, None, bx_, by_)
                            CGPathAddLineToPoint(path, None, bx_ + 10 * math.cos(ang_ + da), by_ + 10 * math.sin(ang_ + da))
                    shape(path, col, 0, pr.get('width', 1), fill=False)
                elif pr['kind'] == 'text':
                    tx_, ty_ = pt(*pr['at'])
                    fs_ = pr.get('size', 9)
                    wdt_ = max(30, len(pr['text']) * fs_ * .62)
                    bg_ = NSColor.colorWithCalibratedWhite_alpha_(0, .65 if pr.get('bg') else .45).CGColor()
                    small_tag(pr['text'], tx_, ty_, wdt_, rgba(col), bg_, fs=fs_)
            sf = self.safety_v                                       # Sicherheitsfaktor unten mittig
            if sf is None:
                txt, col = 'Sicherheit  –', (200, 200, 200)
            else:
                hp_ = tr.get('hp')
                txt = f'Sicherheit  {sf:.0f} %' + (f'  ·  Leben {hp_ * 100:.0f} %' if hp_ is not None else '')
                col = (235, 70, 60) if sf < 35 else (255, 190, 40) if sf < 65 else (70, 220, 110)
            small_tag(txt, x0 + pw / 2, y0 + 14, 120 if tr.get('hp') is None else 190, NSColor.blackColor().CGColor(), rgba(col, .92), fs=12)
            label = CATextLayer.layer()
            label.setString_(f'Kampf  ·  Gegner {len(tr["enemies"])}  ·  Team {len(tr["mates"])}  ·  Kacheln  ·  Analyse {self.an_hz:.0f} Hz {self.track_ms:.0f} ms  ·  Zeichnen {self.draw_ms:.1f} ms')
            label.setFontSize_(13)
            label.setContentsScale_(scale)
            label.setForegroundColor_(NSColor.whiteColor().CGColor())
            label.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0, .55).CGColor())
            label.setFrame_(NSMakeRect(x0 + 8, y0 + ph - 26, min(pw - 16, 640), 20))
            self.overlay.addSublayer_(label)
        elif rect and self.show_overlay and self.screen_key:        # außerhalb des Kampfs: nur der erkannte Bildschirm
            x0, y0, pw, ph = rect
            CATextLayer = objc.lookUpClass('CATextLayer')
            lab = CATextLayer.layer()
            lab.setString_(f'Bildschirm: {screens.NAMES.get(self.screen_key, self.screen_key)}')
            lab.setFontSize_(13)
            lab.setContentsScale_(self.window.backingScaleFactor())
            lab.setForegroundColor_(NSColor.whiteColor().CGColor())
            lab.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0, .55).CGColor())
            lab.setFrame_(NSMakeRect(x0 + 8, y0 + ph - 26, min(pw - 16, 360), 20))
            self.overlay.addSublayer_(lab)
        CATransaction.commit()
        self.draw_ms = .9 * self.draw_ms + .1 * (time.perf_counter() - t_draw) * 1000

    def windowDidResize_(self, _):
        self.relayout()

    def shot_(self, _):
        self.save_png(LOGS / f'screenshot-{time.strftime("%H%M%S")}.png')

    # ---- frames -----------------------------------------------------------------------
    def on_frame(self, buf, w, h, decode_s):        # decoder thread; we own buf
        with self.lock:
            old = self.latest
            self.latest = (buf, w, h, decode_s, time.monotonic())          # Aufnahme-/Ankunftszeit des Bildes
            need = not self.pending
            self.pending = True
        if old:
            cf.CFRelease(old[0])                     # superseded before it was shown
        if need:
            self.performSelectorOnMainThread_withObject_waitUntilDone_('present:', None, False)

    def present_(self, _):
        with self.lock:
            item, self.latest, self.pending = self.latest, None, False
        if not item:
            return
        buf, w, h, decode_s, t_cap = item
        surface = cv.CVPixelBufferGetIOSurface(buf)
        if not surface:
            self.no_surface += 1
            cf.CFRelease(buf)
            return
        if self.dims != (w, h):
            old_dims, self.dims = self.dims, (w, h)
            if self.view_turns is None:            # landscape games arrive as sideways portrait frames
                self.view_turns = 3 if h > w else 0
            if old_dims is None or abs(old_dims[0] / old_dims[1] - w / h) > .01:
                self.fit_window(w, h)              # only when the aspect changes, not on resolution steps
            self.relayout()
        CATransaction.begin()
        CATransaction.setDisableActions_(True)
        self.layer.setContents_(objc.objc_object(c_void_p=surface))
        CATransaction.commit()
        self.update_tracks(buf, w, h, t_cap)           # Analyse mit jedem Bild (nicht in Menüs: dort selten); Thread nimmt immer das neueste
        self.keep.append((buf, w, h))
        while len(self.keep) > 4:
            cf.CFRelease(self.keep.popleft()[0])
        self.shown += 1
        self.stat_n += 1
        self.decode_ms = .9 * self.decode_ms + .1 * decode_s * 1000

    def fit_window(self, w, h):
        """Window shows the frame 1:1 in pixels when it fits the screen, else scaled down; aspect is locked."""
        if (self.view_turns or 0) % 2:
            w, h = h, w
        screen = NSScreen.mainScreen()
        scale = screen.backingScaleFactor()
        vis = screen.visibleFrame().size
        cw, ch = w / scale, h / scale                 # frame size in points: 1 frame pixel = 1 screen pixel
        chrome = self.window.frame().size.height - self.window.contentRectForFrameRect_(self.window.frame()).size.height
        fit = min(1.0, vis.width / cw, (vis.height - chrome) / ch)
        self.window.setContentAspectRatio_(NSMakeSize(w, h))
        self.window.setContentSize_(NSMakeSize(cw * fit, ch * fit))   # exactly 1:1 when it fits (it does here)
        self.window.center()
        f = self.window.frame()
        self.window.setFrameOrigin_(NSMakePoint(round(f.origin.x), round(f.origin.y)))   # pixel-aligned

    def tick_(self, _):
        now = time.monotonic()
        self.fps = self.stat_n / (now - self.stat_t)
        self.stat_t, self.stat_n = now, 0
        s = self.stream
        self.tick_n = getattr(self, 'tick_n', 0) + 1
        if self.tick_n % 2 == 0:                       # once per second: log what arrives vs. what is shown
            st = s.stats()
            self.last_stats = st
        if self.dims and self.fps > 0:
            landscape = (self.dims[0] > self.dims[1]) != bool((self.view_turns or 0) % 2)
            orient = 'Quer' if landscape else 'Hoch'
            self.window.setTitle_(f'iPhone · {s.transport} · {self.dims[0]}×{self.dims[1]} (Ansicht {orient}) · '
                                  f'{self.fps:.0f} fps · {self.decode_ms:.1f} ms Decode · '
                                  + ('1:1' if abs(self.zoom - 1) < .005 else f'{self.zoom * 100:.0f} %'))
        else:
            self.window.setTitle_(f'BrawlBotUltimate · {s.message}')
        if RESTORE:
            t = now - self.started
            if 5 < t < 6 and not getattr(self, 'rest', False):
                self.rest = True
                s.set_orientation('portrait')
            if t > 11:
                print(f'orientation={s.orientation}', flush=True)
                NSApplication.sharedApplication().terminate_(None)
            return
        if ROTATE_TEST:
            t = now - self.started
            if 6 < t < 7 and not getattr(self, 'rot1', False):
                self.rot1 = True
                s.rotate('left')
            if t > 12 and not getattr(self, 'rot2', False):
                self.rot2 = True
                self.save_png(LOGS / 'selftest-landscape.png')
                print(f'after rotate: orientation={s.orientation} dims={self.dims} fps={self.fps:.0f}', flush=True)
                s.rotate('right')
            if t > 16:
                print(f'back: orientation={s.orientation} dims={self.dims}', flush=True)
                NSApplication.sharedApplication().terminate_(None)
            return
        if SELFTEST and now - self.started > 10:
            self.save_png(LOGS / 'selftest.png')
            print(f'transport={s.transport} dims={self.dims} shown={self.shown} last_fps={self.fps:.1f} '
                  f'decode_ms={self.decode_ms:.1f} no_iosurface={self.no_surface}', flush=True)
            cs = self.view.frame().size
            print(f'window content {cs.width:.0f}x{cs.height:.0f} pt = {cs.width * self.window.backingScaleFactor():.0f}x{cs.height * self.window.backingScaleFactor():.0f} px, turns={self.view_turns}, zoom={self.zoom:.3f}', flush=True)
            NSApplication.sharedApplication().terminate_(None)

    # ---- screenshot -------------------------------------------------------------------
    def save_png(self, path):
        import numpy as np, cv2
        if not self.keep:
            return
        buf, w, h = self.keep[-1]
        cv.CVPixelBufferLockBaseAddress(buf, 1)
        try:
            bpr = cv.CVPixelBufferGetBytesPerRow(buf)
            raw = ctypes.string_at(cv.CVPixelBufferGetBaseAddress(buf), bpr * h)
        finally:
            cv.CVPixelBufferUnlockBaseAddress(buf, 1)
        img = np.frombuffer(raw, np.uint8).reshape(h, bpr // 4, 4)[:, :w, :3]
        img = np.ascontiguousarray(np.rot90(img, (self.view_turns or 0) % 4))   # same view as on screen
        cv2.imwrite(str(path), img)

    # ---- teardown ---------------------------------------------------------------------
    def windowShouldClose_(self, _):
        NSApplication.sharedApplication().terminate_(None)
        return True

    def applicationWillTerminate_(self, _):
        self.bot.stop()
        self.timer.invalidate()
        self.stream.close()
        NSProcessInfo.processInfo().endActivity_(self.activity)


if __name__ == '__main__':
    if len(sys.argv) == 1:                                     # normaler Start (nicht --selftest u. ä.): Protokoll mit Zeitstempel und Rotation
        import logsetup
        logsetup.install(LOGS / 'app.log')
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    delegate = Delegate.alloc().init()
    app.setDelegate_(delegate)
    app.run()
