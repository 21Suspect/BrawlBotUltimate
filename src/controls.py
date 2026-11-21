"""Spielsteuerung per Touch (ohne KI): Bewegen, Zielen/Schießen, Gadget, Super, Hypercharge.

Bildkoordinaten sind Bruchteile (0..1, links oben = 0,0) des aufrecht gedrehten Bildes (1448x664).
Finger-IDs: 0 = Bewegungs-Joystick (links), 1 = Ziel-Joystick (rechts), 2 = Knöpfe.
Richtungen sind Bildschirmvektoren (dx nach rechts, dy nach unten); die Länge wird auf den Joystick-Radius normiert."""
import math
import queue
import sys
import threading
import time
import traceback

W, H = 1448.0, 664.0
MOVE_CENTER = (.147, .783)             # Bewegungs-Joystick links unten
AIM_CENTER = (.854, .657)              # Angriffs-Joystick rechts
STICK_R = 62.0                         # Ausschlag in Bildpunkten
MIN_DRAG = .22                         # kürzer gezogen zählt wie Antippen (das Spiel zielt dann selbst)
BUTTONS = {'gadget': (.811, .889), 'super': (.738, .753), 'hyper': (.678, .886)}
F_MOVE, F_AIM, F_BTN = 0, 1, 2


def _offset(center, dx, dy, r=STICK_R):
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return center
    return center[0] + dx / n * r / W, center[1] + dy / n * r / H


class Controls:
    def __init__(self, stream):
        self.s = stream

    def _wait(self, f, t=10):
        if f is None:
            raise RuntimeError('nicht mit dem iPhone verbunden')
        f.result(t)

    def move(self, dx, dy):
        """Dauerhaft in Richtung (dx, dy) laufen (Finger bleibt liegen, bis stop() oder eine neue Richtung kommt)."""
        if self.s_down(F_MOVE):
            self._wait(self.s.touches({F_MOVE: _offset(MOVE_CENTER, dx, dy)}))
        else:
            self._wait(self.s.touches({F_MOVE: MOVE_CENTER}))
            self._wait(self.s.touches({F_MOVE: _offset(MOVE_CENTER, dx, dy)}))

    def stop(self):
        self._wait(self.s.touches({F_MOVE: None}))

    def s_down(self, ident):
        return ident in getattr(self.s, '_down', {})

    def aim_hold(self, dx, dy, frac=1.0):
        """Zielen ohne zu schießen (Finger bleibt liegen); aim_release() feuert. frac = Ziehweite (0..1 des Joystick-Radius):
        Wurfangriffe (Werfer) landen dort, wohin der Joystick zeigt – die Ziehweite ist die Wurfweite."""
        if not self.s_down(F_AIM):
            self._wait(self.s.touches({F_AIM: AIM_CENTER}))
        self._wait(self.s.touches({F_AIM: _offset(AIM_CENTER, dx, dy, STICK_R * max(MIN_DRAG, min(1.0, frac)))}))

    def aim_release(self):
        self._wait(self.s.touches({F_AIM: None}))

    def shoot(self, dx, dy, hold=.12, frac=1.0):
        """Vom Joystick-Zentrum in Richtung ziehen und loslassen = ein Schuss. Werfer: frac = Zielentfernung / Reichweite, länger halten,
        damit das Spiel die Zielanzeige übernimmt (live: Werfer warfen immer auf volle Weite)."""
        if frac < 1.0:
            self.aim_hold(dx, dy, frac * .6)                   # erst kurz, dann auf die Zielweite: wie ein Mensch, der das Ziel 'einstellt'
            time.sleep(hold * .4)
        self.aim_hold(dx, dy, frac)
        time.sleep(hold)
        self.aim_release()

    def autoaim_shot(self, hold=.06):
        """Autoaim: nur den Angriffsknopf antippen (ohne zu ziehen) – das Spiel zielt selbst."""
        self._wait(self.s.touches({F_AIM: AIM_CENTER}))
        time.sleep(hold)
        self._wait(self.s.touches({F_AIM: None}))

    def press(self, name, hold=.08):
        p = BUTTONS[name]
        self._wait(self.s.touches({F_BTN: p}))
        time.sleep(hold)
        self._wait(self.s.touches({F_BTN: None}))

    def aim_button(self, name, dx, dy, hold=.14, frac=.9):
        """Gezielte Fähigkeit: Finger auf den Knopf, in Richtung (dx, dy) ziehen, loslassen (z. B. gezielter Super). frac = Ziehweite:
        bei geworfenen Supers / Sprüngen die Entfernung (Ziel / Reichweite)."""
        p = BUTTONS[name]
        self._wait(self.s.touches({F_BTN: p}))
        self._wait(self.s.touches({F_BTN: _offset(p, dx, dy, STICK_R * max(MIN_DRAG, min(1.0, frac)))}))
        time.sleep(hold)
        self._wait(self.s.touches({F_BTN: None}))

    def gadget(self): self.press('gadget')
    def super_(self): self.press('super')
    def hyper(self): self.press('hyper')

    def release_all(self):
        self._wait(self.s.release_all())


class _Lane:
    """Ein Hintergrundfaden für Eingaben mit Wartezeiten (Schuss halten, Knopf drücken). Ist die Spur belegt,
    wird der neue Auftrag verworfen: ein verspäteter Schuss ist schlechter als keiner."""

    def __init__(self, name, on_ok=None, on_error=None):
        self.q = queue.Queue(maxsize=1)
        self.busy = False
        self.on_ok, self.on_error = on_ok, on_error
        threading.Thread(target=self._run, name=f'lane-{name}', daemon=True).start()

    def submit(self, fn, *args):
        if self.busy:
            return False
        self.busy = True
        try:
            self.q.put_nowait((fn, args))
        except queue.Full:
            self.busy = False
            return False
        return True

    def _run(self):
        while True:
            fn, args = self.q.get()
            try:
                fn(*args)
                if self.on_ok:
                    self.on_ok()
            except Exception:                                  # Fehler zeigen, Spur bleibt benutzbar
                traceback.print_exc(file=sys.stdout)
                sys.stdout.flush()
                if self.on_error:
                    self.on_error()
            finally:
                self.busy = False


class LiveControls(Controls):
    """Nicht blockierende Steuerung für die Kampfschleife: Bewegung wird nur abgeschickt (Reihenfolge bleibt durch die Sperre
    im Stream erhalten), Schüsse und Knöpfe laufen in eigenen Spuren. Die Entscheidungsschleife wartet nie auf das iPhone."""

    def __init__(self, stream):
        super().__init__(stream)
        self._moving = False
        self._move_t = 0.0
        self.fail_streak = 0                                   # Eingaben in Folge, die nicht ankamen (Bot prüft das und baut die Touch-Verbindung neu auf)
        self.fail_total = 0
        self._aim = _Lane('aim', self._ok, self._fail)
        self._btn = _Lane('btn', self._ok, self._fail)

    def _ok(self):
        self.fail_streak = 0

    def _fail(self):
        self.fail_streak += 1
        self.fail_total += 1

    def _send(self, fingers):
        f = self.s.touches(fingers)
        if f is None:                                          # nicht mit dem iPhone verbunden
            self._fail()
            return None
        f.add_done_callback(self._report)
        return f

    def _report(self, f):
        if f.cancelled():
            return
        exc = f.exception()
        if exc is not None:
            if self.fail_streak % 20 == 0:                     # nicht jede Zeile einzeln (früher: 650 Zeilen)
                print('Eingabe-Fehler:', type(exc).__name__, exc, f'(seit {self.fail_streak + 1} Eingaben)', flush=True)
            self._fail()
        else:
            self.fail_streak = 0

    def move_nb(self, dx, dy):
        now = time.monotonic()
        lost = self._moving and not self.s_down(F_MOVE) and now - self._move_t > .3     # Verbindung neu aufgebaut: Finger weg
        if not self._moving or lost:
            self._send({F_MOVE: MOVE_CENTER})
        self._send({F_MOVE: _offset(MOVE_CENTER, dx, dy)})
        self._moving, self._move_t = True, now

    def stop_nb(self):
        if self._moving:
            self._send({F_MOVE: None})
        self._moving = False

    def autoaim_shot_nb(self):
        return self._aim.submit(self.autoaim_shot)

    def shoot_nb(self, dx, dy, hold=.12, frac=1.0):
        return self._aim.submit(self.shoot, dx, dy, hold, frac)

    def press_nb(self, name, hold=.08):
        return self._btn.submit(self.press, name, hold)

    def aim_button_nb(self, name, dx, dy, frac=.9, hold=.14):
        return self._btn.submit(self.aim_button, name, dx, dy, hold, frac)

    def release_all(self):
        self._moving = False
        super().release_all()
