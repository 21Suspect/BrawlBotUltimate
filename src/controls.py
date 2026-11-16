"""Spielsteuerung per Touch (ohne KI): Bewegen, Zielen/Schießen, Gadget, Super, Hypercharge.

Bildkoordinaten sind Bruchteile (0..1, links oben = 0,0) des aufrecht gedrehten Bildes (1448x664).
Finger-IDs: 0 = Bewegungs-Joystick (links), 1 = Ziel-Joystick (rechts), 2 = Knöpfe.
Richtungen sind Bildschirmvektoren (dx nach rechts, dy nach unten); die Länge wird auf den Joystick-Radius normiert."""
import math
import time

W, H = 1448.0, 664.0
MOVE_CENTER = (.147, .783)             # Bewegungs-Joystick links unten
AIM_CENTER = (.854, .657)              # Angriffs-Joystick rechts
STICK_R = 62.0                         # Ausschlag in Bildpunkten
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

    def aim_hold(self, dx, dy):
        """Zielen ohne zu schießen (Finger bleibt liegen); aim_release() feuert."""
        if not self.s_down(F_AIM):
            self._wait(self.s.touches({F_AIM: AIM_CENTER}))
        self._wait(self.s.touches({F_AIM: _offset(AIM_CENTER, dx, dy)}))

    def aim_release(self):
        self._wait(self.s.touches({F_AIM: None}))

    def shoot(self, dx, dy, hold=.12):
        """Vom Joystick-Zentrum in Richtung ziehen und loslassen = ein Schuss."""
        self.aim_hold(dx, dy)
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

    def gadget(self): self.press('gadget')
    def super_(self): self.press('super')
    def hyper(self): self.press('hyper')

    def release_all(self):
        self._wait(self.s.release_all())
