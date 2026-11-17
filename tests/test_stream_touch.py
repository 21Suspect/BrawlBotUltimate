import asyncio
import types
import unittest

from tests.helpers import ROOT  # noqa: F401
import iphone_stream


class Touches(unittest.TestCase):
    """Regression: nach reset_hid() (setzt nur _down) fehlte _tlock -> jede Eingabe schlug mit AttributeError fehl, der Bot stand still und flog wegen Inaktivität raus."""

    def fake(self):
        sent = []

        async def ensure():
            pass

        async def send(contacts):
            sent.append([(c.identifier if hasattr(c, 'identifier') else None) for c in contacts])
        obj = types.SimpleNamespace(server=types.SimpleNamespace(_ensure_hid=ensure, _uhs=types.SimpleNamespace(send_multitouch=send)), sent=sent)
        return obj

    def test_touch_works_after_reset_hid_state(self):
        obj = self.fake()
        obj._down = {}                                      # so sieht der Zustand nach reset_hid() aus
        asyncio.run(iphone_stream.PhoneStream._touches(obj, {0: (10, 20)}))
        self.assertEqual(len(obj.sent), 1)
        self.assertIn(0, obj._down)

    def test_touch_works_on_fresh_object(self):
        obj = self.fake()
        asyncio.run(iphone_stream.PhoneStream._touches(obj, {1: (5, 5)}))
        asyncio.run(iphone_stream.PhoneStream._touches(obj, {1: None}))
        self.assertEqual(len(obj.sent), 2)
        self.assertNotIn(1, obj._down)


if __name__ == '__main__':
    unittest.main()
