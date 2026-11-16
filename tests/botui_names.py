"""Liefert die Brawler-Namen der Auswahlliste des Bot-Fensters, ohne Cocoa zu laden (botui braucht AppKit)."""
import re
from pathlib import Path

import ranges

SRC = (Path(__file__).resolve().parent.parent / 'src' / 'botui.py').read_text()


def names():
    assert re.search(r'^BRAWLERS = ranges\.brawler_names\(\)', SRC, re.M), 'botui.BRAWLERS muss aus ranges kommen'
    return ranges.brawler_names()
