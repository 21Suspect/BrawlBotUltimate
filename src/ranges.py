"""Maximale Angriffsreichweite (ohne Super) je Brawler in Kacheln (1 Kachel = TILE_W Bildbreiten, siehe scene.py).
Quelle: Liste vom 15.11.2026; bei mehreren Werten (Formen/Phasen) steht der Wert des normalen Hauptangriffs."""

RANGES = {
    '8-bit': 10, 'alli': 5, 'amber': 8.33, 'angelo': 10, 'ash': 4.67, 'barley': 7.33, 'bea': 10, 'belle': 10, 'berry': 6.33,
    'bibi': 3.67, 'bo': 8.67, 'bolt': 4, 'bonnie': 9, 'brock': 9, 'bull': 5.33, 'buster': 5.33, 'buzz': 2.67, 'byron': 10,
    'carl': 8.33, 'charlie': 9, 'chester': 8.33, 'chuck': 6, 'clancy': 7.67, 'colette': 8.67, 'colt': 9, 'cordelius': 5.33,
    'cosmo': 9, 'crow': 8.67, 'damian': 2.67, 'darryl': 6, 'doug': 3.33, 'draco': 4, 'dynamike': 7.33, 'edgar': 2,
    'el primo': 3, 'emz': 6.67, 'eve': 9.33, 'fang': 9.33, 'finx': 8.33, 'frank': 6, 'gale': 8.33, 'gene': 5.67, 'gigi': 3.33,
    'glowy': 7.34, 'gray': 9, 'griff': 8.33, 'grom': 7.67, 'gus': 9.33, 'hank': 4.67, 'jacky': 3.33, 'jae-yong': 8.33,
    'janet': 8.33, 'jessie': 9, 'juju': 6.33, 'kaze': 6.67, 'kenji': 3.67, 'kit': 3.67, 'larry & lawrie': 8, 'leon': 9.67,
    'lily': 2, 'lola': 9, 'lou': 9.33, 'lumi': 8, 'maisie': 8.67, 'mandy': 9, 'max': 8.33, 'meeple': 7.67, 'meg': 9,
    'melodie': 8, 'mico': 4, 'mina': 8, 'moe': 7.67, 'mortis': 2.67, 'mr. p': 7, 'najia': 5.33, 'nani': 8.67, 'nita': 6,
    'nori': 8.33, 'ollie': 6.33, 'otis': 9, 'pam': 9, 'pearl': 9, 'penny': 8.67, 'pierce': 10, 'piper': 10, 'poco': 7,
    'r-t': 10, 'rey': 10, 'rico': 9.67, 'rosa': 3.67, 'ruby': 9.67, 'ruffs': 9, 'sam': 3, 'sandy': 6, 'shade': 3.67,
    'shelly': 7.67, 'sirius': 7.33, 'spike': 7.67, 'sprout': 5, 'squeak': 7.67, 'starr nova': 5.67, 'stu': 7.67, 'surge': 6.67,
    'tara': 8, 'thunder frogs': 8.67, 'tick': 8.67, 'trunk': 3.33, 'vince': 8.33, 'wendy': 8, 'willow': 7.33, 'ziggy': 7.33,
}
DEFAULT = 7.0


def attack_range(name):
    """Reichweite in Kacheln für einen Brawler-Namen (Groß-/Kleinschreibung egal); unbekannt -> DEFAULT."""
    return RANGES.get(str(name or '').strip().lower(), DEFAULT)


def brawler_names():
    """Alle bekannten Brawler in Anzeigeschreibweise, alphabetisch ('el primo' -> 'El Primo', 'r-t' -> 'R-T'). Quelle für die Auswahlliste im Bot-Fenster."""
    return sorted((k.title() for k in RANGES), key=str.lower)
