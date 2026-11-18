"""Brawler-Auswahl: (1) reine Auswertung echter Texterkennungs-Ergebnisse (tests/fixtures, aus Live-Aufnahmen), (2) der ganze Ablauf
gegen ein simuliertes iPhone (Liste, Suchfeld, Tastatur mit wechselnder Belegung, Detailseite, gesperrte Brawler)."""
import json
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

from tests.helpers import ROOT  # noqa: F401
from tests import botui_names
import navigator
import ranges

FIX = Path(__file__).resolve().parent / 'fixtures'


def fx(name):
    return [tuple(t) for t in json.loads((FIX / f'ocr_{name}.json').read_text())]


class Pure(unittest.TestCase):
    def test_layout_and_keyboard(self):
        self.assertEqual(navigator.detect_layout(fx('search_open')), 'de')
        self.assertTrue(navigator.keyboard_open(fx('search_open')))
        self.assertFalse(navigator.keyboard_open(fx('search_result')))
        self.assertIsNone(navigator.detect_layout(fx('search_result')))
        self.assertEqual(navigator.detect_layout([('FR EN', .69, .91, .03, .03)]), 'fr')

    def test_search_shows_only_typed_text(self):
        self.assertTrue(navigator.search_shows(fx('search_typed'), 'Sirius'))
        self.assertTrue(navigator.search_shows(fx('search_result'), 'Sirius'))     # Suchfeld oben ('OSirius')
        self.assertFalse(navigator.search_shows(fx('search_open'), 'Sirius'))
        self.assertFalse(navigator.search_shows(fx('search_open'), 'Shelly'), 'Kartennamen dürfen nicht als Eingabe zählen')
        self.assertFalse(navigator.search_shows(fx('search_open'), 'Q'))             # Tastenbeschriftung

    def test_pick_card(self):
        c = navigator.pick_card(fx('search_result'), 'Sirius')
        self.assertIsNotNone(c)
        self.assertFalse(c[5])
        self.assertIsNone(navigator.pick_card(fx('search_result'), 'Shelly'))
        self.assertEqual(navigator.pick_card(fx('search_open'), 'El Primo')[0], 'EL PRIMO')
        self.assertEqual(navigator.pick_card(fx('search_open'), 'Mortis')[0], 'MORTIS')

    def test_pick_card_locked_group(self):
        for n in ('Najia', 'Starr Nova', 'Nori'):
            c = navigator.pick_card(fx('locked_list'), n)
            self.assertIsNotNone(c, n)
            self.assertTrue(c[5], f'{n} steht unter BRAWLER ZUM FREISCHALTEN')

    def test_detail_state(self):
        st = navigator.detail_state(fx('detail_sirius'), 'Sirius')
        self.assertTrue(st['match'])
        self.assertTrue(st['select'])
        self.assertFalse(st['selected'])
        self.assertFalse(navigator.detail_state(fx('detail_sirius'), 'Shelly')['match'])

    def test_detail_with_skin_title(self):
        # Titel zeigt den getragenen Skin ('MR. FLY'), die Beschreibung nennt den Brawler ('Mr. P kommt ...')
        st = navigator.detail_state(fx('detail_mrp_skin'), 'Mr. P')
        self.assertEqual(st['title'], 'MR. FLY')
        self.assertTrue(st['match'])
        self.assertTrue(st['select'])
        self.assertFalse(navigator.detail_state(fx('detail_mrp_skin'), 'Shelly')['match'])

    def test_detail_stats(self):
        st = navigator.parse_detail_stats(fx('detail_sirius'))
        self.assertEqual((st['hp'], st['damage'], st['power'], st['class'], st['rarity']), (6800, 2400, 11, 'kontrolle', 'ultra'))
        self.assertEqual(st['attack_text'], '2x 1200')
        self.assertEqual(st['super'], 'SCHATTENBESCHWÖRUNG')
        st = navigator.parse_detail_stats(fx('detail_mrp_skin'))
        self.assertEqual((st['hp'], st['damage'], st['rarity']), (7400, 1520, 'mythisch'))
        self.assertEqual(navigator.parse_detail_stats(fx('search_open')), {})

    def test_promo_page_detected(self):
        self.assertTrue(navigator.on_promo_page(fx('promo_page')))
        self.assertFalse(navigator.on_promo_page(fx('search_open')))
        self.assertFalse(navigator.on_promo_page(fx('sorted_lowest')))

    def test_sort_helpers(self):
        self.assertEqual(navigator.sort_label(fx('sorted_lowest')), 'wenigste trophaen')
        self.assertEqual(navigator.sort_label(fx('search_open')), 'meiste trophaen')
        opt = navigator.sort_option(fx('sort_menu'), 'wenigste')
        self.assertEqual(opt[0], 'Wenigste Trophäen')
        self.assertIsNone(navigator.sort_option(fx('search_open'), 'wenigste'))
        self.assertEqual(navigator.first_card_name(fx('sorted_lowest')), 'BOLT')

    def test_popup_inactivity(self):
        hit = navigator.find_popup(fx('popup_inactivity'))
        self.assertEqual(hit[0], 'Neu laden')
        self.assertAlmostEqual(hit[1] + hit[3] / 2, .505, delta=.02)
        self.assertAlmostEqual(hit[2] + hit[4] / 2, .725, delta=.03)
        self.assertIsNone(navigator.find_popup(fx('search_open')))
        self.assertIsNone(navigator.find_popup(fx('sorted_lowest')))
        self.assertIsNone(navigator.find_popup([('Neu laden', .45, .7, .11, .05)]))      # Knopftext allein ohne Verbindungs-Hinweis zählt nicht

    def test_query_and_key(self):
        self.assertEqual(navigator.brawler_query('Mr. P'), 'Mr')
        self.assertEqual(navigator.brawler_query('El Primo'), 'Primo')
        self.assertEqual(navigator.brawler_query('8-Bit'), 'Bit')
        self.assertEqual(navigator.brawler_query('Larry & Lawrie'), 'Lawrie')
        self.assertEqual([navigator.brawler_key(n) for n in ('Mr. P', 'R-T', 'El Primo', 'Jae-Yong')], ['mrp', 'rt', 'elprimo', 'jaeyong'])


class Names(unittest.TestCase):
    def test_ui_list_is_complete_and_unique(self):
        names = botui_names.names()
        self.assertEqual(len(names), len(set(names)), 'doppelte Einträge')
        import brawlers
        self.assertEqual({n.lower() for n in names}, {k for k in ranges.RANGES if brawlers.get(k).get('in_game') is not False})
        for must in ('Sirius', 'Ollie', 'Shade', 'Ziggy', 'Mr. P', 'R-T', 'Larry & Lawrie', 'Jae-Yong', 'Starr Nova', 'Kaze', 'Juju'):
            self.assertIn(must, names)

    def test_every_name_has_a_range(self):
        for n in botui_names.names():
            self.assertIn(n.lower(), ranges.RANGES)


# ---- simuliertes iPhone ---------------------------------------------------------------------------------------------
ALL = ranges.brawler_names()
SLOT_X, SLOT_Y = (.33, .47, .61, .75), (.34, .62, .88)


def done():
    f = Future()
    f.set_result(None)
    return f


class Phone:
    """Minimale Brawler-Oberfläche: Lobby -> Liste (4 Spalten x 3 Karten sichtbar, Blättern um 3 Spalten, Suche filtert) -> Detailseite -> AUSWÄHLEN -> Lobby."""

    def __init__(self, kb_layout='de', label=None, search_works=True, locked=(), names=ALL, drop_taps=0, sort_works=True, opens_promo=False):
        self.state, self.kb, self.typed, self.page, self.selected = 'lobby', False, '', 0, None
        self.kb_layout, self.search_works, self.locked = kb_layout, search_works, set(locked)
        self.label = {'de': 'DE EN', 'fr': 'FR EN', 'us': 'EN'}[kb_layout] if label is None else label
        self.names = [n for n in names if n not in self.locked] + [n for n in names if n in self.locked]
        self.log = []
        self.detail = None
        self.sort, self.sort_works, self.sort_taps = 'meiste', sort_works, 0
        self.opens_promo, self.promo = opens_promo, False       # Liste öffnet auf der Werbeseite links
        self.drop_taps = drop_taps                                # so viele Tipps auf BRAWLER gehen verloren

    # --- Anzeige
    def shown(self):
        names = self.names[::-1] if self.sort == 'wenigste' else self.names           # 'Wenigste Trophäen': andere Reihenfolge, erste Karte = Ziggy
        pool = [n for n in names if self.typed.lower() in n.lower()] if self.typed and self.search_works else names
        return pool[self.page * 9:self.page * 9 + 12]

    def slots(self):
        return [(n, SLOT_X[i % 4], SLOT_Y[i // 4]) for i, n in enumerate(self.shown())]

    def screen_key(self):
        if self.state == 'list' and self.promo:
            return 'unknown'
        return {'lobby': 'lobby', 'list': 'brawlers', 'sortmenu': 'brawlers', 'detail': 'unknown'}[self.state]

    def texts(self):
        if self.state == 'lobby':
            return []
        if self.state == 'list' and self.promo:
            return fx('promo_page')
        if self.state == 'sortmenu':
            return [('Seltenheitsgrad', .40, .12, .12, .04), ('Meiste Trophäen', .41, .30, .10, .03), ('Wenigste Trophäen', .40, .38, .12, .04),
                    ('Name', .47, .52, .04, .03), ('Meiste Trophäen', .41, .03, .10, .03)]
        if self.state == 'detail':
            n = self.detail
            t = [(n.upper(), .13, .20, .10, .06)]
            t += [('JETZT FREISCHALTEN', .05, .88, .2, .04)] if n in self.locked else [('AUSWÄHLEN', .11, .87, .11, .06)]
            return t
        t = [('BRAWLER (102/108)', .20, .11, .15, .05),
             ('Wenigste Trophäen' if self.sort == 'wenigste' else 'Meiste Trophäen', .41, .03, .10, .03)]
        if self.locked:
            t.append(('BRAWLER ZUM FREISCHALTEN', .70, .11, .21, .04))
        for n, x, y in self.slots():
            t.append((n.upper(), x, y, .05, .03))
        if self.kb:
            t += [('123', .15, .89, .03, .03), (self.label, .69, .91, .03, .03), ('Q', .16, .62, .01, .03)]
            if self.typed:
                t += [(self.typed, .08, .42, .03, .04), ('O' + self.typed, .70, .02, .07, .05)]
        elif self.typed:
            t.append(('O' + self.typed, .70, .02, .07, .05))
        return t

    # --- Eingaben (wie IPhoneStream)
    def tap(self, x, y, hold=.06):
        self.log.append(('tap', round(x, 3), round(y, 3)))
        if (x, y) == navigator.BRAWLER_BTN and self.state == 'lobby' and self.drop_taps > 0:
            self.drop_taps -= 1
        elif (x, y) == navigator.BRAWLER_BTN and self.state == 'lobby':
            self.state, self.page, self.typed, self.promo = 'list', 0, '', self.opens_promo
        elif (x, y) == navigator.SEARCH_BTN and self.state == 'list':
            self.kb = True
        elif (x, y) == navigator.SORT_BTN and self.state == 'list':
            self.state = 'sortmenu'
        elif self.state == 'sortmenu':
            if abs(x - .46) < .06 and abs(y - .40) < .02 and self.sort_works:
                self.sort = 'wenigste'
            self.state = 'list'
        elif (x, y) in (navigator.BACK, navigator.HOME):
            self.state, self.kb, self.typed = 'lobby', False, ''
        elif self.state == 'list':
            for n, sx, sy in self.slots():
                if abs(x - (sx + .025 - .06)) < .03 and abs(y - (sy - .07)) < .04:
                    self.state, self.detail, self.kb = 'detail', n, False
        elif self.state == 'detail' and abs(x - .165) < .08 and abs(y - .9) < .06 and self.detail not in self.locked:
            self.selected, self.state = self.detail, 'lobby'
        return done()

    def drag(self, *a):
        self.log.append(('drag',))
        if self.state == 'list' and a[2] < a[0]:                  # nach links wischen = nächste Spalten
            if self.promo:
                self.promo = False
            else:
                self.page += 1
        return done()

    def type_text(self, text, char_delay=0, inter_delay=0, layout='de'):
        self.log.append(('type', text, layout))
        if text == '\n':
            self.kb = False
        elif self.kb and self.search_works:
            self.typed += text if layout == self.kb_layout else 'x' * len(text)
        return done()

    def clear_text(self, n=24):
        self.typed = ''
        return done()

    def reset_hid(self):
        return done()


class App:
    def __init__(self, phone):
        self.phone, self.stream = phone, phone
        self.tracks = None

    @property
    def screen_key(self):
        return self.phone.screen_key()

    @property
    def last_small(self):
        return object()


def make_nav(phone):
    nav = navigator.Navigator(App(phone))
    nav.texts = phone.texts
    nav.wait_screen = lambda keys, timeout=8.0: nav.screen() in keys          # keine echten Wartezeiten im Test
    return nav


class Flow(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(navigator.time, 'sleep', lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def run_select(self, name, **kw):
        ph = Phone(**kw)
        nav = make_nav(ph)
        return ph, nav.select_brawler(name)

    def test_search_path_selects(self):
        ph, r = self.run_select('Sirius')
        self.assertTrue(r['ok'], r)
        self.assertTrue(r['searched'])
        self.assertEqual(ph.selected, 'Sirius')

    def test_exact_card_among_several_search_hits(self):
        ph, r = self.run_select('Bo')                         # Suche 'Bo' findet Bo, Bolt, Bonnie ...
        self.assertTrue(r['ok'], r)
        self.assertEqual(ph.selected, 'Bo')

    def test_names_with_punctuation(self):
        for n in ('Mr. P', 'El Primo', '8-Bit', 'Larry & Lawrie', 'R-T', 'Jae-Yong'):
            ph, r = self.run_select(n)
            self.assertTrue(r['ok'], (n, r))
            self.assertEqual(ph.selected, n)

    def test_every_brawler_can_be_selected(self):
        bad = []
        for n in ALL:
            ph, r = self.run_select(n)
            if not (r['ok'] and ph.selected == n):
                bad.append((n, r))
        self.assertEqual(bad, [])

    def test_keyboard_layouts(self):
        for lay in ('de', 'fr', 'us'):
            ph, r = self.run_select('Ziggy', kb_layout=lay)
            self.assertTrue(r['ok'], (lay, r))
            self.assertEqual(ph.selected, 'Ziggy')

    def test_unreadable_layout_label_tries_all_layouts(self):
        ph, r = self.run_select('Shade', kb_layout='fr', label='??')
        self.assertTrue(r['ok'], r)
        self.assertEqual(ph.selected, 'Shade')

    def test_wrong_text_is_cleared_between_layouts(self):
        ph = Phone(kb_layout='fr', label='DE EN')               # Anzeige lügt: erst 'de' (falsch, gelöscht), dann klappt 'fr'
        r = make_nav(ph).select_brawler('Tara')
        self.assertTrue(r['ok'], r)
        self.assertEqual(ph.selected, 'Tara')
        tried = [e[2] for e in ph.log if e[0] == 'type' and e[1] == 'Tara']
        self.assertEqual(tried[0], 'de')
        self.assertIn('fr', tried)

    def test_fallback_scrolls_list_when_typing_never_works(self):
        ph, r = self.run_select('Ziggy', search_works=False)
        self.assertTrue(r['ok'], r)
        self.assertFalse(r['searched'])
        self.assertEqual(ph.selected, 'Ziggy')
        self.assertGreater(sum(1 for e in ph.log if e[0] == 'drag'), 5)

    def test_locked_brawler_gives_clear_error(self):
        ph, r = self.run_select('Najia', locked=('Najia', 'Cosmo'))
        self.assertFalse(r['ok'])
        self.assertIn('nicht freigeschaltet', r['error'])
        self.assertIsNone(ph.selected)
        self.assertEqual(ph.state, 'lobby')

    def test_lost_first_taps_on_brawler_button(self):
        ph, r = self.run_select('Tara', drop_taps=2)
        self.assertTrue(r['ok'], r)
        ph, r = self.run_select('Tara', drop_taps=3)
        self.assertFalse(r['ok'])
        self.assertIn('nicht geöffnet', r['error'])

    def test_lowest_sets_sort_and_takes_first_card(self):
        ph = Phone()
        r = make_nav(ph).select_lowest_brawler()
        self.assertTrue(r['ok'], r)
        self.assertEqual(ph.sort, 'wenigste')
        self.assertEqual(ph.selected, ALL[-1])                 # in dieser Simulation steht bei 'Wenigste' der letzte Name zuerst
        self.assertEqual(r['brawler'], ALL[-1].upper())
        self.assertEqual(ph.state, 'lobby')

    def test_lowest_keeps_existing_sort_without_reopening_menu(self):
        ph = Phone()
        ph.sort = 'wenigste'
        r = make_nav(ph).select_lowest_brawler()
        self.assertTrue(r['ok'], r)
        self.assertNotIn(('tap', *navigator.SORT_BTN), ph.log)

    def test_lowest_fails_clearly_when_sort_cannot_be_set(self):
        ph = Phone(sort_works=False)
        r = make_nav(ph).select_lowest_brawler()
        self.assertFalse(r['ok'])
        self.assertIn('Sortierung', r['error'])
        self.assertIsNone(ph.selected)
        self.assertEqual(ph.state, 'lobby')

    def test_lowest_recovers_from_lost_list_tap(self):
        ph = Phone(drop_taps=1)
        self.assertTrue(make_nav(ph).select_lowest_brawler()['ok'])

    def test_list_opening_on_promo_page(self):
        ph, r = self.run_select('Tara', opens_promo=True)
        self.assertTrue(r['ok'], r)
        self.assertEqual(ph.selected, 'Tara')
        ph = Phone(opens_promo=True)
        r = make_nav(ph).select_lowest_brawler()
        self.assertTrue(r['ok'], r)
        self.assertEqual(ph.selected, ALL[-1])

    def test_unknown_brawler(self):
        ph, r = self.run_select('Fantasiegestalt')
        self.assertFalse(r['ok'])
        self.assertIn('nicht gefunden', r['error'])
        self.assertEqual(ph.state, 'lobby')


class BotLowest(unittest.TestCase):
    """Bot-Modus 'immer niedrigsten Brawler': vor jedem Kampf neu wählen, den echten Namen für die Taktik merken."""

    def setUp(self):
        p = mock.patch.object(navigator.time, 'sleep', lambda s: None)
        p.start()
        self.addCleanup(p.stop)
        import bot
        self.ph = Phone()
        self.nav = make_nav(self.ph)
        app = App(self.ph)
        app.navigator = self.nav
        self.b = bot.BotRunner(app)
        self.b.cfg = dict(test=False, mode='Brawlball', brawler='Bull', lowest=True, trophies='')
        self.b.on = True
        self.b.applied = self.b._key()

    def test_selects_before_each_match_and_remembers_name(self):
        self.b._lobby_step(self.nav)
        self.assertEqual(self.ph.selected, ALL[-1])
        self.assertEqual(self.b.active_brawler, ALL[-1])
        self.assertEqual(self.b.lowest_at, 0)
        self.ph.selected = None
        self.b.matches = 1                                    # ein Kampf gespielt -> wieder wählen
        self.b._lobby_step(self.nav)
        self.assertEqual(self.ph.selected, ALL[-1])
        self.assertEqual(self.b.lowest_at, 1)

    def test_fixed_brawler_not_touched_in_lowest_mode(self):
        self.b._lobby_step(self.nav)
        self.assertNotEqual(self.ph.selected, 'Bull')

    def test_key_changes_with_flag(self):
        k = self.b._key()
        self.b.cfg['lowest'] = False
        self.assertNotEqual(k, self.b._key())


class PopupFlow(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(navigator.time, 'sleep', lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def nav_with_popup(self):
        ph = Phone()
        state = dict(popup=True, taps=[])
        orig_tap = ph.tap

        def tap(x, y, hold=.06):
            state['taps'].append((round(x, 2), round(y, 2)))
            if state['popup'] and abs(x - .505) < .06 and abs(y - .725) < .04:
                state['popup'] = False                      # 'Neu laden' getroffen
            return orig_tap(x, y, hold)
        ph.tap = tap
        nav = make_nav(ph)
        nav.texts = lambda: fx('popup_inactivity') if state['popup'] else ph.texts()
        return nav, ph, state

    def test_dismiss_taps_reload_button(self):
        nav, ph, st = self.nav_with_popup()
        self.assertTrue(nav.dismiss_popup())
        self.assertFalse(st['popup'])
        self.assertEqual(len(st['taps']), 1)
        self.assertFalse(nav.dismiss_popup())               # nichts mehr zu tun

    def test_go_lobby_dismisses_popup_first(self):
        nav, ph, st = self.nav_with_popup()
        ph.state = 'list'                                   # nicht in der Lobby
        self.assertTrue(nav.go_lobby())
        self.assertFalse(st['popup'])
        self.assertNotEqual(st['taps'][0], tuple(round(v, 2) for v in navigator.BACK))      # erster Tipp = Knopf, nicht 'Zurück'
        self.assertAlmostEqual(st['taps'][0][1], .725, delta=.03)


class ResultScreen(unittest.TestCase):
    """Echtes Ergebnisbild (NIEDERLAGE, Noch ein Spiel / Weiter), das der Klassifikator als 'unbekannt' meldet: go_lobby muss WEITER tippen,
    nicht ins Leere Zurück/Home (dort blieb der Bot hängen)."""

    def setUp(self):
        p = mock.patch.object(navigator.time, 'sleep', lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def make(self):
        ph = Phone()
        st = dict(result=True, taps=[])
        orig = ph.tap

        def tap(x, y, hold=.06):
            st['taps'].append((round(x, 2), round(y, 2)))
            if st['result'] and abs(x - .86) < .05 and abs(y - .91) < .04:
                st['result'] = False                       # WEITER getroffen
            return orig(x, y, hold)
        ph.tap = tap
        nav = make_nav(ph)
        nav.texts = lambda: fx('result_real_game') if st['result'] else ph.texts()
        nav.capture_stats = lambda title, texts: False     # Statistik hier nicht Thema
        ph.screen_key = lambda: 'unknown' if st['result'] else 'lobby'
        return nav, st

    def test_end_screen_found_on_real_page(self):
        nav, st = self.make()
        self.assertIsNotNone(nav.end_screen())

    def test_go_lobby_taps_weiter_first(self):
        nav, st = self.make()
        self.assertTrue(nav.go_lobby())
        self.assertFalse(st['result'])
        self.assertAlmostEqual(st['taps'][0][0], .86, delta=.05)
        self.assertNotIn(tuple(round(v, 2) for v in navigator.BACK), st['taps'])


class ContinueButton(unittest.TestCase):
    def test_trophy_road_reward_finds_los_gehts(self):
        hit = navigator.find_continue(fx('reward_trophy_road'))
        self.assertIsNotNone(hit)
        self.assertIn('GEHT', hit[0])
        self.assertGreater(hit[1] + hit[3] / 2, .8)               # unten rechts

    def test_menus_do_not_match(self):
        for name in ('search_open', 'sorted_lowest', 'promo_page', 'popup_inactivity'):
            self.assertIsNone(navigator.find_continue(fx(name)), name)

    def test_bot_taps_continue_on_unknown(self):
        import threading
        import bot
        calls = []
        nav = type('Nav', (), dict(lock=threading.Lock(), dismiss_popup=lambda s_: False, tap_continue=lambda s_: calls.append(1) or True,
                                   run=lambda s_, fn, *a: fn()))()
        app = App(Phone())
        app.navigator = nav
        b = bot.BotRunner(app)
        self.assertTrue(b._popup_check('unknown', now=10.0))
        self.assertEqual(calls, [1])


class BotPopup(unittest.TestCase):
    def test_bot_checks_unknown_screen_and_rate_limits(self):
        import threading
        import bot
        calls = []

        def dismiss(s_):
            return True
        nav = type('Nav', (), dict(lock=threading.Lock(), dismiss_popup=dismiss, run=lambda s_, fn, *a: (calls.append(1), fn())[1]))()
        app = App(Phone())
        app.navigator = nav
        b = bot.BotRunner(app)
        self.assertTrue(b._popup_check('unknown', now=10.0))
        self.assertFalse(b._popup_check('unknown', now=10.5))      # zu früh
        self.assertTrue(b._popup_check('unknown', now=12.0))
        self.assertFalse(b._popup_check('lobby', now=20.0))         # Menü: nicht suchen
        self.assertEqual(len(calls), 2)

    def test_no_check_during_normal_fight(self):
        import threading
        import bot
        nav = type('Nav', (), dict(lock=threading.Lock(), dismiss_popup=lambda s_: True, run=lambda s_, fn, *a: fn()))()
        app = App(Phone())
        app.navigator = nav
        app.tracks = dict(me=dict(x=.5, y=.5), enemies=[], mates=[])
        b = bot.BotRunner(app)
        self.assertFalse(b._popup_check('battle', now=10.0))


if __name__ == '__main__':
    unittest.main()
