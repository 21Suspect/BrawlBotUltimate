"""iPhone screen stream: USB, Wi-Fi (Bonjour) or direct IP -> HEVC -> VideoToolbox.

Frames arrive as retained CVPixelBuffers (BGRA, IOSurface-backed) so the UI can put
them on screen without copying pixels through Python. The receiver of on_frame owns
the buffer and must CFRelease it.
"""
import asyncio, contextlib, ctypes, logging, os, queue, threading, time
from ctypes import byref, c_size_t, c_uint32, c_void_p
from pathlib import Path

from pymobiledevice3 import usbmux
from pymobiledevice3.exceptions import AlreadyMountedError
from pymobiledevice3.remote import tunnel_service, userspace_tunnel
from pymobiledevice3.remote.core_device import vt_jpeg as vtj
from pymobiledevice3.remote.core_device.display_service import DisplayService
from pymobiledevice3.remote.core_device.orientation_service import OrientationService
from pymobiledevice3.remote.core_device.screen_stream import ScreenStreamServer, _SubState
from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
from pymobiledevice3.services.mobile_image_mounter import auto_mount

UDID = os.environ.get('IPHONE_UDID') or None      # None: das angeschlossene/gefundene iPhone nehmen (früher fest das Gerät des Entwicklers)
LAST_UDID = Path(__file__).with_name('iphone_udid.txt')   # zuletzt benutzt (für WLAN ohne Kabel)
REMOTEPAIRING_PORT = 49152
HOTSPOT_HOST = '172.20.10.1'      # iPhone hotspot: the phone is the Mac's gateway
HERE = Path(__file__).resolve().parent

cf, cv, cm, vt = vtj.cf, vtj.cv, vtj.cm, vtj.vt

cv.CVPixelBufferGetIOSurface.restype = c_void_p
cv.CVPixelBufferGetIOSurface.argtypes = [c_void_p]


def limit_bitrate(mbps):
    """Offer the phone only bitrate tiers up to `mbps` (default offer goes up to 100 Mbit/s)."""
    import functools
    from pymobiledevice3.remote.core_device import media_stream_offer as mso
    tiers = tuple(t for t in mso._DEFAULT_VIDEO_BITRATE_TIERS if t[0] != 0 or t[1] <= mbps * 1_000_000)
    mso.build_media_blob_video = functools.partial(mso.build_media_blob_video, bitrate_tiers=tiers)


if os.environ.get('STREAM_MAX_MBPS'):               # experiment: STREAM_MAX_MBPS=20
    limit_bitrate(float(os.environ['STREAM_MAX_MBPS']))


class _StallCounter(logging.Handler):
    """Counts the library's 'no AU progress ... restarting stream' warnings (= visible freezes)."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        if 'no AU progress' in record.getMessage():
            self.count += 1


class TcpTunnel(UserspaceRsdTunnel):
    """Userspace tunnel straight to an IP (Wi-Fi/hotspot) via the RemotePairing record.

    One-time setup over USB:  python -m pymobiledevice3 lockdown remotepairing --pair
    """

    def __init__(self, host, serial):
        super().__init__(serial=serial)
        self.host = host

    async def aopen(self):
        host, serial = self.host, self.serial

        async def provider(_serial, _autopair, _fallback=True):
            service = await tunnel_service.create_core_device_tunnel_service_using_remotepairing(
                serial, host, REMOTEPAIRING_PORT)
            return service, None

        original = userspace_tunnel._create_no_root_tunnel_provider
        userspace_tunnel._create_no_root_tunnel_provider = provider
        try:
            return await super().aopen()
        finally:
            userspace_tunnel._create_no_root_tunnel_provider = original


class Decoder:
    """VideoToolbox HEVC decoder on its own thread; calls on_frame(buf, w, h, decode_seconds)."""

    def __init__(self, vps, sps, pps, on_frame):
        self.dec = vtj.HEVCDecoder(vps, sps, pps, bgra_output=True)
        self.width, self.height = self.dec.width, self.dec.height
        self.on_frame = on_frame
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name='hevc-decode')
        self.thread.start()

    def feed(self, avcc, t):
        self.q.put((avcc, t))

    def submit(self, avcc):
        bb = c_void_p(0)
        st = cm.CMBlockBufferCreateWithMemoryBlock(None, None, len(avcc), None, None, 0, len(avcc), 0, byref(bb))
        if st:
            raise RuntimeError(f'CMBlockBuffer {st}')
        cm.CMBlockBufferReplaceDataBytes(ctypes.create_string_buffer(avcc, len(avcc)), bb, 0, len(avcc))
        sizes = (c_size_t * 1)(len(avcc))
        sb = c_void_p(0)
        st = cm.CMSampleBufferCreateReady(None, bb, self.dec._fmt, 1, 0, None, 1, sizes, byref(sb))
        if st:
            cf.CFRelease(bb)
            raise RuntimeError(f'CMSampleBuffer {st}')
        info = c_uint32(0)
        flags = vtj.kVTDecodeFrame_EnableAsynchronousDecompression | vtj.kVTDecodeFrame_1xRealTimePlayback
        vt.VTDecompressionSessionDecodeFrame(self.dec._session, sb, flags, None, byref(info))
        cf.CFRelease(sb)
        cf.CFRelease(bb)

    def run(self):
        while not self.stop.is_set():
            try:
                item = self.q.get(timeout=.1)
            except queue.Empty:
                continue
            if item is None:
                break
            avcc, t = item
            try:
                self.submit(avcc)
            except Exception:
                continue
            vt.VTDecompressionSessionWaitForAsynchronousFrames(self.dec._session)
            for status, buf in self.dec.drain():
                if status != 0 or not buf:
                    continue
                self.on_frame(buf, self.width, self.height, time.monotonic() - t)

    def close(self):
        self.stop.set()
        self.q.put(None)
        self.thread.join(timeout=2)
        for _, buf in self.dec.drain():
            if buf:
                cf.CFRelease(buf)
        self.dec.close()


class SwitchTransport(Exception):
    """Cable plugged in (WLAN -> USB) or pulled out (USB -> WLAN): reconnect right away on the better path."""


class PhoneStream:
    def __init__(self, on_frame):
        self.on_frame = on_frame
        self.loop = self.task = self.server = self.decoder = self.rsd = self.thread = None
        self.closed = False
        self.transport = None
        self.orientation = None
        self.message = 'Verbinde mit dem iPhone …'
        self.stalls = _StallCounter()
        logging.getLogger('pymobiledevice3.remote.core_device.screen_stream').addHandler(self.stalls)
        self._m = dict(frames=0, bytes=0, last=None, max_gap=0.0, slow=0, t0=time.monotonic())

    def stats(self):
        """Arrival statistics since the last call: frames/s, Mbit/s, longest gap, gaps > 33 ms, stall restarts."""
        m, now = self._m, time.monotonic()
        self._m = dict(frames=0, bytes=0, last=m['last'], max_gap=0.0, slow=0, t0=now)
        dt = max(now - m['t0'], 1e-6)
        return dict(rx_fps=m['frames'] / dt, mbps=m['bytes'] * 8 / dt / 1e6, max_gap_ms=m['max_gap'] * 1000,
                    slow=m['slow'], stalls=self.stalls.count)

    # ---- lifecycle --------------------------------------------------------------------
    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name='phone-stream')
        self.thread.start()

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.task = self.loop.create_task(self._reconnect())
        try:
            self.loop.run_until_complete(self.task)
        except asyncio.CancelledError:
            pass
        finally:
            tasks = asyncio.all_tasks(self.loop)
            for t in tasks:
                t.cancel()
            self.loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            self.loop.close()

    def close(self):
        self.closed = True
        if self.loop and self.task and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.task.cancel)
        if self.thread:
            self.thread.join(timeout=8)

    async def _reconnect(self):
        while not self.closed:
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except SwitchTransport as exc:                 # no pause: switch to the other connection immediately
                self.transport = None
                self.message = str(exc)
                await asyncio.sleep(.5)
            except Exception as exc:
                self.transport = None
                self.message = f'Verbindung wird erneut versucht: {exc}'
                await asyncio.sleep(3)

    # ---- finding the phone ------------------------------------------------------------
    def hosts(self):
        hosts = []
        try:
            text = (HERE / 'wifi_host.txt').read_text().strip()
            if text:
                hosts.append(text)
        except OSError:
            pass
        if HOTSPOT_HOST not in hosts:
            hosts.append(HOTSPOT_HOST)
        return hosts

    async def _reachable(self, host):
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection(host, REMOTEPAIRING_PORT), 1.5)
            w.close()
            return True
        except (OSError, asyncio.TimeoutError):
            return False

    def udid(self):
        """Gerätekennung: IPHONE_UDID, sonst das zuletzt gefundene Gerät dieser Sitzung, sonst iphone_udid.txt (WLAN), sonst None (= irgendeins)."""
        if UDID:
            return UDID
        if getattr(self, '_udid', None):
            return self._udid
        try:
            return LAST_UDID.read_text().strip() or None
        except OSError:
            return None

    async def _usb_present(self):
        """True/False: is the iPhone attached by cable right now? None if usbmuxd could not be asked."""
        try:
            device = await asyncio.wait_for(usbmux.select_device(self.udid(), connection_type='USB'), 2)
        except Exception:
            return None
        return device is not None

    async def _find_transport(self):
        device = await usbmux.select_device(self.udid())   # USB preferred, then Bonjour Wi-Fi
        if device is not None:
            self._udid = device.serial
            try:
                LAST_UDID.write_text(device.serial)
            except OSError:
                pass
            return ('USB' if device.is_usb else 'WLAN'), None
        for host in self.hosts():
            if await self._reachable(host):
                return 'WLAN direkt', host
        return None, None

    # ---- one connection ---------------------------------------------------------------
    async def _session(self):
        kind, host = await self._find_transport()
        if kind is None:
            self.message = 'iPhone nicht gefunden – USB anschließen oder gleiches WLAN/Hotspot nutzen'
            raise RuntimeError('iPhone nicht gefunden')
        self.message = f'{kind}-Verbindung wird aufgebaut …'
        tunnel = TcpTunnel(host, self.udid()) if host else UserspaceRsdTunnel(serial=self.udid())
        rsd = await tunnel.aopen()
        server = ScreenStreamServer(rsd, audio_default_on=False)
        self.server, self.rsd = server, rsd
        queue_ = asyncio.Queue(maxsize=12)
        server._subscribers[queue_] = _SubState()
        tasks = []
        try:
            with contextlib.suppress(AlreadyMountedError):
                await auto_mount(rsd)
            await server._eager_stream_start()
            tasks = [asyncio.create_task(f()) for f in
                     (server._stall_watchdog, server._decoder_refresh_loop, server._keep_awake_loop)]
            await server._send_rtcp_pli()
            self.transport = kind
            self.message = f'{kind} verbunden'
            last_rx = last_check = time.monotonic()
            self._m['last'] = None                          # no bogus gap from the previous connection
            usb_missing = 0
            while not self.closed:
                try:
                    msg = await asyncio.wait_for(queue_.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    msg = None
                now = time.monotonic()
                if now - last_check >= 1.5:                 # cable plugged in / pulled out -> switch automatically
                    last_check = now
                    usb = await self._usb_present()
                    if kind != 'USB' and usb:
                        raise SwitchTransport('USB-Kabel erkannt – wechsle auf USB …')
                    usb_missing = usb_missing + 1 if (kind == 'USB' and usb is False) else 0
                    if usb_missing >= 2:
                        raise SwitchTransport('USB-Kabel abgezogen – wechsle auf WLAN …')
                if msg is None:
                    if now - last_rx > 12:
                        raise asyncio.TimeoutError
                    continue
                last_rx = now
                t = now
                if len(msg) < 6:
                    continue
                m = self._m
                m['frames'] += 1
                m['bytes'] += len(msg)
                if m['last'] is not None:
                    gap = t - m['last']
                    m['max_gap'] = max(m['max_gap'], gap)
                    m['slow'] += gap > .033
                m['last'] = t
                kind_byte, payload, nals, pos = msg[4], msg[5:], [], 0
                while pos + 4 <= len(payload):
                    n = int.from_bytes(payload[pos:pos + 4], 'big')
                    pos += 4
                    if n <= 0 or pos + n > len(payload):
                        raise ValueError('Ungültiges Videopaket')
                    nals.append(payload[pos:pos + n])
                    pos += n
                if self.decoder is None or kind_byte == 2:
                    if self.decoder:
                        self.decoder.close()
                        self.decoder = None
                    if not all((server._vps_nal, server._sps_nal, server._pps_nal)):
                        continue
                    self.decoder = Decoder(server._vps_nal, server._sps_nal, server._pps_nal, self.on_frame)
                self.decoder.feed(b''.join(len(n).to_bytes(4, 'big') + n for n in nals), t)
        finally:
            self.server = self.rsd = None
            self._kb_id = None
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for f in (server._stop_hid, server._stop_active_stream, server._stop_audio_stream):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(f(), 3)
            if server._hid_worker_task:
                server._hid_worker_task.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(DisplayService.stop_all_streams(rsd), 3)
            with contextlib.suppress(Exception):
                await tunnel.aclose()
            if self.decoder:
                self.decoder.close()
                self.decoder = None

    # ---- touch ------------------------------------------------------------------------
    # Der laufende Bildstrom hält die Touch-Freigabe des iPhones schon offen: wir senden Touch über dieselbe
    # Verbindung (keine zweite Stream-Sitzung, die beim Beenden alle Ströme abbrechen würde).
    @staticmethod
    def to_hid(fx, fy):
        """Bruchteile des aufrechten Querformat-Bildes (Dynamic Island rechts) -> HID 0..65535 (Handy-Hochformat)."""
        return int(min(1.0, max(0.0, fy)) * 65535), int((1 - min(1.0, max(0.0, fx))) * 65535)

    def _submit(self, coro):
        if not (self.loop and self.server):
            coro.close()
            return None
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def tap(self, fx, fy, hold=0.06):
        """Tippen an (fx, fy). Gibt ein Future zurück (None, wenn nicht verbunden)."""
        return self._submit(self._tap(*self.to_hid(fx, fy), hold))

    async def _tap(self, x, y, hold):
        from pymobiledevice3.remote.core_device.hid_service import TOUCHSCREEN_STATE_CONTACT, TOUCHSCREEN_STATE_RELEASE
        await self.server._ensure_hid()
        u = self.server._uhs
        await u.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, x, y)
        await asyncio.sleep(hold)
        await u.send_touchscreen(TOUCHSCREEN_STATE_RELEASE, x, y)

    # ---- Mehrfinger-Berührung (Joysticks gleichzeitig halten) ---------------------------------
    def touches(self, fingers):
        """Setzt die Finger: {id: (fx, fy) oder None=loslassen}. Nicht genannte Finger bleiben liegen. id 0..4."""
        return self._submit(self._touches({i: (None if p is None else self.to_hid(*p)) for i, p in fingers.items()}))

    async def _touches(self, fingers):
        from pymobiledevice3.remote.core_device.hid_service import TouchscreenContact
        await self.server._ensure_hid()
        if not hasattr(self, '_down'):
            self._down = {}
        if not hasattr(self, '_tlock'):                              # reset_hid() legt _down an, bevor je ein Touch lief: Sperre unabhängig davon anlegen
            self._tlock = asyncio.Lock()
        async with self._tlock:
            lifted = []
            for i, p in fingers.items():
                if p is None:
                    if i in self._down:
                        x, y = self._down.pop(i)
                        lifted.append(TouchscreenContact(i, x, y, False))
                else:
                    self._down[i] = p
            contacts = [TouchscreenContact(i, x, y, True) for i, (x, y) in sorted(self._down.items())] + lifted
            if contacts:
                await self.server._uhs.send_multitouch(contacts)

    def reset_hid(self):
        """Touch-Verbindung zum iPhone neu aufbauen (wenn Berührungen nicht mehr ankommen, der Bildstrom aber läuft)."""
        async def go():
            if self.server is not None:
                await self.server._stop_hid()
            self._down = {}
            self._kb_id = None
        return self._submit(go())

    def release_all(self):
        return self.touches({i: None for i in range(5)})

    # Tastaturbelegung des iPhones (Hardware-Tastatur): ASCII-Zeichen -> US-Taste, die dieses Zeichen dort erzeugt
    _LAYOUTS = {'us': str.maketrans('', ''),
                'de': str.maketrans('yzYZ', 'zyZY'),                        # QWERTZ
                'fr': str.maketrans('aqzwmAQZWM', 'qawz;QAWZ:')}    # AZERTY: a<->q, z<->w, m liegt auf ';'

    def type_text(self, text, char_delay=0.04, inter_delay=0.03, layout='de'):
        """Text über die virtuelle Tastatur tippen (ASCII; '\n' = Return)."""
        return self._submit(self._type(text, char_delay, inter_delay, layout))

    async def _type(self, text, char_delay, inter_delay, layout='de'):
        from pymobiledevice3.remote.core_device import hid_service as hs
        await self.server._ensure_hid()
        u = self.server._uhs
        kb = getattr(self, '_kb_id', None)
        if kb is None:
            # Das eingebaute CoreDevice-Keyboard des iPhones (Dienst 512) nehmen: ein selbst angelegtes virtuelles
            # Keyboard wird vom Spiel ignoriert. Nur wenn es fehlt, ein virtuelles anlegen.
            try:
                svc = (await u.list_connected_services()).get('connectedServices', [])
                kb = next((int(x['_ServiceID']) for x in svc if x.get('DeviceTypeHint') == 'Keyboard'
                           and 'CoreDevice' in str(x.get('Product'))), None)
            except Exception:
                kb = None
            if kb is None:
                kb = await u.create_keyboard_service()
            self._kb_id = kb
        for ch in text:
            ch = ch.translate(self._LAYOUTS.get(layout, self._LAYOUTS['us']))
            mapping = hs.ASCII_TO_HID.get(ch)
            if mapping is None:
                continue
            usage, shift = mapping
            if shift:
                await u.send_keyboard(kb, (hs.KEY_LEFT_SHIFT,))
                await asyncio.sleep(char_delay)
            await u.send_keyboard(kb, (hs.KEY_LEFT_SHIFT, usage) if shift else (usage,))
            await asyncio.sleep(char_delay)
            await u.send_keyboard(kb, ())
            await asyncio.sleep(inter_delay)

    def clear_text(self, n=24):
        """Eingabefeld leeren (n x Rückschritt)."""
        return self._submit(self._clear(n))

    async def _clear(self, n):
        from pymobiledevice3.remote.core_device import hid_service as hs
        await self._type('', 0, 0)                                   # stellt sicher, dass die Tastatur bereit ist
        u, kb = self.server._uhs, self._kb_id
        for _ in range(n):
            await u.send_keyboard(kb, (hs.KEY_BACKSPACE,))
            await asyncio.sleep(.04)
            await u.send_keyboard(kb, ())
            await asyncio.sleep(.03)

    def drag(self, fx1, fy1, fx2, fy2, duration=0.5, steps=20):
        """Wischen von (fx1, fy1) nach (fx2, fy2)."""
        return self._submit(self._drag(*self.to_hid(fx1, fy1), *self.to_hid(fx2, fy2), duration, steps))

    async def _drag(self, x1, y1, x2, y2, duration, steps):
        from pymobiledevice3.remote.core_device.hid_service import TOUCHSCREEN_STATE_CONTACT, TOUCHSCREEN_STATE_RELEASE
        await self.server._ensure_hid()
        u = self.server._uhs
        for i in range(steps):
            t = i / steps
            await u.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, round(x1 + (x2 - x1) * t), round(y1 + (y2 - y1) * t))
            await asyncio.sleep(duration / steps)
        await u.send_touchscreen(TOUCHSCREEN_STATE_CONTACT, x2, y2)
        await u.send_touchscreen(TOUCHSCREEN_STATE_RELEASE, x2, y2)

    # ---- device control ---------------------------------------------------------------
    def rotate(self, direction):
        """Rotate the phone 90° ('left' = counter-clockwise, 'right' = clockwise)."""
        if self.loop and self.rsd:
            asyncio.run_coroutine_threadsafe(self._rotate(direction), self.loop)

    async def _rotate(self, direction):
        async with OrientationService(self.rsd) as svc:
            state = await svc.rotate(direction)
            self.orientation = state.get('currentDeviceOrientation')

    def set_orientation(self, target):
        """Rotate until the phone reports `target` ('portrait', 'landscapeLeft', 'landscapeRight', ...)."""
        if self.loop and self.rsd:
            asyncio.run_coroutine_threadsafe(self._set_orientation(target), self.loop)

    async def _set_orientation(self, target):
        async with OrientationService(self.rsd) as svc:
            for _ in range(4):
                state = await svc.rotate('left')
                self.orientation = state.get('currentDeviceOrientation')
                if self.orientation == target:
                    break
