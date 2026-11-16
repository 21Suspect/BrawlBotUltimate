"""Bot-Fenster: Modus (normal/Testspiel), Brawler, Trophäenziel und der große AN/AUS-Schalter."""
import objc
from AppKit import (NSApplication, NSTextAlignmentCenter, NSBackingStoreBuffered, NSButton, NSColor, NSComboBox, NSFont, NSSegmentedControl, NSTextField,
                    NSWindow, NSWindowStyleMaskClosable, NSWindowStyleMaskTitled, NSMutableParagraphStyle, NSAttributedString,
                    NSFontAttributeName, NSForegroundColorAttributeName, NSParagraphStyleAttributeName)
from Foundation import NSMakeRect, NSObject, NSTimer

import ranges

MODES = ['Brawlball', 'Juwelenjagd', 'Solo Showdown', 'Duo Showdown', 'Trio Showdown', 'Kopfgeldjagd', 'Tresorraub']
BRAWLERS = ranges.brawler_names()                  # alle Brawler (Quelle: ranges.RANGES); eigene Namen lassen sich im Feld trotzdem eintippen


def make_combo(panel, items, value, y):
    c = NSComboBox.alloc().initWithFrame_(NSMakeRect(20, y, 340, 26))
    c.addItemsWithObjectValues_(items)
    c.setStringValue_(value)
    c.setCompletes_(True)
    c.setTarget_(panel)
    c.setAction_('onChange:')
    panel.win.contentView().addSubview_(c)
    return c


class BotPanel(NSObject):
    def initWithApp_(self, app):
        self = objc.super(BotPanel, self).init()
        if self is None:
            return None
        self.app = app
        cfg = dict(test=False, mode='Brawlball', brawler='Bull', trophies='', autoaim=True, lowest=False)
        cfg.update(app.settings.get('bot', {}))
        style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
        self.win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(NSMakeRect(0, 0, 380, 472), style,
                                                                                NSBackingStoreBuffered, False)
        self.win.setTitle_('BrawlBot')
        self.win.setReleasedWhenClosed_(False)
        v = self.win.contentView()

        def label(text, y):
            t = NSTextField.labelWithString_(text)
            t.setFrame_(NSMakeRect(20, y, 340, 18))
            t.setFont_(NSFont.boldSystemFontOfSize_(12))
            v.addSubview_(t)

        label('Spielart', 428)
        self.kind = NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            ['Normal', 'Testspiel'], 0, self, 'onChange:')
        self.kind.setFrame_(NSMakeRect(20, 396, 340, 28))
        self.kind.setSelectedSegment_(1 if cfg['test'] else 0)
        v.addSubview_(self.kind)

        label('Modus', 368)
        self.mode = make_combo(self, MODES, cfg['mode'], 338)
        label('Brawler', 308)
        self.brawler = make_combo(self, BRAWLERS, cfg['brawler'], 278)
        self.lowest = NSButton.alloc().initWithFrame_(NSMakeRect(20, 250, 340, 22))      # nach jedem Kampf den Brawler mit den wenigsten Trophäen wählen
        self.lowest.setButtonType_(3)                                                     # Schalter (Checkbox)
        self.lowest.setTitle_('Immer niedrigsten Brawler spielen')
        self.lowest.setState_(1 if cfg['lowest'] else 0)
        self.lowest.setTarget_(self)
        self.lowest.setAction_('onChange:')
        v.addSubview_(self.lowest)
        self.brawler.setEnabled_(not cfg['lowest'])
        label('Zielen', 216)
        self.aim = NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            ['Autoaim (nur tippen)', 'Manuell zielen'], 0, self, 'onChange:')
        self.aim.setFrame_(NSMakeRect(20, 184, 340, 28))
        self.aim.setSelectedSegment_(0 if cfg['autoaim'] else 1)
        v.addSubview_(self.aim)
        label('Trophäen-Ziel (leer = unbegrenzt)', 156)
        self.troph = NSTextField.alloc().initWithFrame_(NSMakeRect(20, 126, 340, 26))
        self.troph.setStringValue_(str(cfg['trophies']))
        self.troph.setPlaceholderString_('∞')
        self.troph.setTarget_(self)
        self.troph.setAction_('onChange:')
        v.addSubview_(self.troph)

        self.big = NSButton.alloc().initWithFrame_(NSMakeRect(20, 24, 340, 76))
        self.big.setBordered_(False)                           # eigene Fläche (Ebene), Schrift mittig
        self.big.setWantsLayer_(True)
        self.big.layer().setCornerRadius_(14)
        self.big.setTarget_(self)
        self.big.setAction_('onToggle:')
        v.addSubview_(self.big)
        self.state = NSTextField.labelWithString_('')           # Status nur, solange der Bot läuft (oder ein Grund für das Stoppen)
        self.state.setFrame_(NSMakeRect(20, 2, 340, 18))
        self.state.setAlignment_(1)
        self.state.setFont_(NSFont.systemFontOfSize_(11))
        self.state.setTextColor_(NSColor.secondaryLabelColor())
        v.addSubview_(self.state)
        self.refreshStatus_(None)
        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(1.0, self, 'refreshStatus:', None, True)
        return self

    def config(self):
        self.brawler.setEnabled_(self.lowest.state() != 1)                  # im Modus 'niedrigster' gilt das Feld nicht
        return dict(lowest=self.lowest.state() == 1, test=self.kind.selectedSegment() == 1, mode=str(self.mode.stringValue()).strip(),
                    brawler=str(self.brawler.stringValue()).strip(), trophies=str(self.troph.stringValue()).strip(),
                    autoaim=self.aim.selectedSegment() == 0)

    def present(self):
        self.win.center() if not self.win.isVisible() else None
        self.win.makeKeyAndOrderFront_(None)
        NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    def openFromButton_(self, _):
        self.present()

    def onChange_(self, _):
        cfg = self.config()
        self.app.save_setting('bot', cfg)
        self.app.bot.set_config(cfg)

    def onToggle_(self, _):
        bot = self.app.bot
        cfg = self.config()
        self.app.save_setting('bot', cfg)
        if bot.on:
            bot.stop('aus')
        else:
            bot.applied = None                      # Einstellungen beim Start neu anwenden
            bot.start(cfg)
        self.refreshStatus_(None)

    def refreshStatus_(self, _):
        bot = self.app.bot
        on = bot.on
        goal = str(bot.cfg.get('trophies', '')).strip().isdigit()
        green, red, yellow = NSColor.systemGreenColor(), NSColor.systemRedColor(), NSColor.systemYellowColor()
        col = (yellow if goal else green) if on else red
        para = NSMutableParagraphStyle.alloc().init()
        para.setAlignment_(NSTextAlignmentCenter)
        self.big.setAttributedTitle_(NSAttributedString.alloc().initWithString_attributes_(
            'BrawlBot  AN' if on else 'BrawlBot  AUS',
            {NSFontAttributeName: NSFont.boldSystemFontOfSize_(24), NSForegroundColorAttributeName: NSColor.whiteColor(),
             NSParagraphStyleAttributeName: para}))
        self.big.layer().setBackgroundColor_(col.CGColor())
        extra = f' · Kämpfe: {bot.matches}' + (f' · Trophäen: {bot.trophies}' if bot.trophies is not None else '')
        self.state.setStringValue_(bot.status + extra if on else ('' if bot.status == 'aus' else bot.status))
        btn = getattr(self.app, 'bot_btn', None)                 # Rahmen des ⚙︎-Knopfs: rot = aus, grün = an, gelb = an mit Trophäen-Ziel
        if btn is not None:
            btn.layer().setBorderColor_(col.CGColor())

    def snapshotTo_(self, path):                                  # Fenster ohne Bildschirmaufnahme als PNG (nur für Tests)
        from AppKit import NSBitmapImageRep, NSPNGFileType
        v = self.win.contentView()
        rep = v.bitmapImageRepForCachingDisplayInRect_(v.bounds())
        v.cacheDisplayInRect_toBitmapImageRep_(v.bounds(), rep)
        rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(str(path), True)
