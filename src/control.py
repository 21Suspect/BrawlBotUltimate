"""Kleine Steuerschnittstelle der laufenden App: ein Befehl pro Zeile (JSON) über 127.0.0.1:47321.

Server (in BrawlBot.app): ControlServer(handler).start(); handler(dict) -> dict.
Client (Skripte, später der Bot): control.send({'cmd': 'tap', 'x': .5, 'y': .5}) -> Antwort-Dict.
Nur lokal erreichbar (Loopback)."""
import json
import socket
import socketserver
import threading

HOST, PORT = '127.0.0.1', 47321


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            line = line.strip()
            if not line:
                continue
            try:
                out = self.server.app_handler(json.loads(line))
            except Exception as exc:                                  # Fehler an den Aufrufer, nie die App beenden
                out = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
            self.wfile.write((json.dumps(out, default=_plain) + '\n').encode())


class ControlServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, handler):
        super().__init__((HOST, PORT), _Handler)
        self.app_handler = handler

    def start(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self



def _plain(o):
    """numpy numbers / arrays and other odd values in snapshots -> plain JSON (the detector's numbers are float32)."""
    if hasattr(o, 'item') and callable(o.item):
        try:
            return o.item()
        except (ValueError, TypeError):
            pass
    if hasattr(o, 'tolist'):
        return o.tolist()
    return str(o)

def send(msg, timeout=120.0):
    with socket.create_connection((HOST, PORT), timeout=5) as s:
        s.settimeout(timeout)
        s.sendall((json.dumps(msg) + '\n').encode())
        return json.loads(s.makefile().readline())


if __name__ == '__main__':                                            # python control.py '{"cmd": "state"}'
    import sys
    print(json.dumps(send(json.loads(sys.argv[1])), ensure_ascii=False, indent=1))
