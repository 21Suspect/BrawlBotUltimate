"""Maximale Angriffsreichweite (ohne Super) je Brawler in Kacheln (1 Kachel = TILE_W Bildbreiten, siehe scene.py).
Die Daten stehen in der Brawler-Datenbank (brawlers.json, siehe brawlers.py); dieses Modul bleibt als kurze Schnittstelle."""
import brawlers

DEFAULT = brawlers.DEFAULT_RANGE
RANGES = {k: brawlers.get(k)['range'] for k in brawlers.all_keys()}


def attack_range(name):
    """Reichweite in Kacheln für einen Brawler-Namen (Groß-/Kleinschreibung egal); unbekannt -> DEFAULT."""
    return brawlers.attack_range(name)


def brawler_names():
    """Alle bekannten Brawler in Anzeigeschreibweise, alphabetisch. Quelle für die Auswahlliste im Bot-Fenster."""
    return brawlers.names()
