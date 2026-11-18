"""Protokoll der App: stdout/stderr werden mit Zeitstempel in logs/app.log geschrieben, die Datei rotiert (app.log.1 … .3).

install() ersetzt sys.stdout und sys.stderr; Zeilen, die vorher über die Umleitung des Starters (BrawlBot.app) kamen, bleiben unverändert."""
import logging
import logging.handlers
import sys
import threading
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / 'logs' / 'app.log'


class _Stream:
    """Dateiähnlicher Schreiber: sammelt Zeilen und gibt jede einzeln (mit Zeitstempel) an den Logger."""

    encoding = 'utf-8'

    def __init__(self, logger, level):
        self.logger, self.level, self.buf, self.lock = logger, level, '', threading.Lock()

    def write(self, text):
        if not text:
            return 0
        with self.lock:
            self.buf += text
            while '\n' in self.buf:
                line, self.buf = self.buf.split('\n', 1)
                if line.strip():
                    self.logger.log(self.level, line.rstrip())
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False

    def fileno(self):
        raise OSError('kein Dateideskriptor')


def install(path=DEFAULT, max_bytes=2_000_000, backups=3, stream=True):
    """Rotierendes Protokoll einrichten. Rückgabe: der Logger. stream=False ersetzt stdout/stderr nicht (Tests)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('brawlbot')
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backups, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s', '%Y-%m-%d %H:%M:%S'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if stream:
        sys.stdout = _Stream(logger, logging.INFO)
        sys.stderr = _Stream(logger, logging.WARNING)
    return logger
