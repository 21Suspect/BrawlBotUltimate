"""Erkennt, welcher Bildschirm gerade zu sehen ist (Hauptmenü, Shop, Kampf, Ergebnis, ...), ohne KI-Modell.

Verfahren: Das Bild wird auf 48x22 Pixel verkleinert und leicht geglättet; die nächsten Nachbarn in einer kleinen
Sammlung beschrifteter Referenzbilder (screen_refs.npz, gebaut von build_screen_refs.py) stimmen ab. Dauert ~0,3 ms.
"""
from pathlib import Path

import cv2
import numpy as np

SIZE = (48, 22)
K = 3
MAX_DIST = 6.0                    # weiter als das von jeder Referenz weg -> 'unbekannt'
REFS = Path(__file__).with_name('screen_refs.npz')

NAMES = {
    'lobby': 'Hauptmenü', 'lobby_testgame': 'Testspiel-Lobby', 'lobby_menu': 'Menü (Seitenleiste)',
    'events': 'Spielmodi / Events', 'event_info': 'Ereignisinfos', 'brawlers': 'Brawler', 'profile': 'Profil',
    'shop': 'Shop', 'buffies': 'Buffies', 'ranked': 'Rangliste', 'trophy_road': 'Trophäenpfad',
    'brawl_pass': 'Brawl Pass', 'club': 'Club', 'community': 'Community', 'news': 'News', 'creator': 'Creator',
    'daily_reward': 'Tagesserie', 'reward_drop': 'Belohnung', 'searching': 'Spielersuche',
    'match_intro': 'Match beginnt', 'battle': 'Kampf', 'result': 'Ergebnis', 'result_rewards': 'Belohnungen nach Kampf',
    'loading': 'Laden', 'other_app': 'Außerhalb des Spiels', 'black': 'Schwarz', 'unknown': 'Unbekannt',
}


def feature(img):
    """Vektor aus dem verkleinerten, geglätteten Bild (Werte 0..1)."""
    return cv2.GaussianBlur(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32).ravel() / 255


class ScreenClassifier:
    def __init__(self, path=REFS):
        d = np.load(path, allow_pickle=False)
        self.X = d['X'].astype(np.float32)
        self.classes = [str(c) for c in d['classes']]
        self.y = d['y'].astype(np.int32)
        self.sq = (self.X ** 2).sum(1)

    def classify(self, img):
        """-> (Schlüssel, Sicherheit 0..1). Sehr dunkles Bild = 'black'."""
        f = feature(img)
        if float(f.mean()) < .03:
            return 'black', 1.0
        d2 = self.sq - 2 * (self.X @ f) + float(f @ f)
        idx = np.argpartition(d2, K)[:K]
        idx = idx[np.argsort(d2[idx])]
        d = np.sqrt(np.maximum(d2[idx], 0))
        if d[0] > MAX_DIST:
            return 'unknown', 0.0
        votes = {}
        for i, di in zip(idx, d):
            votes[self.classes[self.y[i]]] = votes.get(self.classes[self.y[i]], 0.0) + 1.0 / (di + .3)
        best = max(votes, key=votes.get)
        conf = votes[best] / sum(votes.values())
        return best, float(conf * (1 - d[0] / MAX_DIST))
