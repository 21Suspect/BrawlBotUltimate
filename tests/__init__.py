"""Tests schreiben Aufzeichnungen/Schlüsselbilder in einen Temp-Ordner statt nach logs/replays (sonst verfälschen sie tools/replay_metrics.py)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import recorder  # noqa: E402

recorder.REPLAYS = Path(tempfile.mkdtemp(prefix='brawlbot-test-replays-'))
