"""Headless invitation trust, including real TLS pin rejection."""

import base64
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import urlencode

from ygaraty.backends.webgpu.contributor_tls import invitation_pin
from ygaraty.backends.webgpu.lan import certificate_pin, lan_certificate
from ygaraty.backends.webgpu.launch import connection_details

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "ygaraty/backends/webgpu/contributors/headless.sh"
PIN = base64.b64encode(bytes(range(32))).decode()


class InvitationTests(unittest.TestCase):
    def test_public_domains_never_infer_trust(self):
        for host in ("192.168.attacker.example", "10.attacker.example", "localhost.attacker.example",
                     "192.168.1.1", "127.0.0.1", "[::1]"):
            self.assertEqual(invitation_pin(f"https://{host}/#key=test"), "")

    def test_pin_round_trip_and_validation(self):
        url = "https://192.168.1.1/#" + urlencode({"key": "test", "tls-spki": PIN})
        self.assertEqual(invitation_pin(url), PIN)
        for value in (url.replace("https:", "http:"), url + "&tls-spki=", url + "&key=other",
                      "https://user@192.168.1.1/#key=test", "https://host/#key=%0d%0aevil",
                      "https://host/#key=test&tls-spki=", "https://host/#key=test&tls-spki=bad",
                      "https://host:invalid/#key=test"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                invitation_pin(value)

    def test_launcher_defaults_and_pinned_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            browser = root / "browser"
            browser.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$FLAGS"\nexit 0\n')
            browser.chmod(0o755)
            curl = root / "curl"
            curl.write_text("#!/bin/sh\nexit 0\n")
            curl.chmod(0o755)
            for pin in (None, PIN):
                url = "https://192.168.attacker.example/#" + urlencode(
                    {"key": "test", **({"tls-spki": pin} if pin else {})})
                env = dict(os.environ, CHROMIUM=str(browser), PROFILE_ROOT=str(root / 'profiles'),
                           FLAGS=str(root / 'flags'), YGARATY_BROWSER_DISPLAY='headless',
                           PATH=str(root) + os.pathsep + os.environ['PATH'])
                result = subprocess.run(['bash', str(LAUNCHER), url], env=env,
                                        capture_output=True, text=True, timeout=15)
                if os.geteuid() == 0:
                    self.assertIn('unprivileged', result.stderr)
                    self.assertFalse((root / 'flags').exists())
                    continue
                flags = (root / 'flags').read_text().splitlines()
                self.assertNotIn('--no-sandbox', flags)
                self.assertNotIn('--ignore-certificate-errors', flags)
                expected = '--ignore-certificate-errors-spki-list=' + PIN
                self.assertEqual(expected in flags, bool(pin))


@unittest.skipUnless(shutil.which('openssl') and shutil.which('curl'), 'openssl/curl required')
class PinnedTlsTests(unittest.TestCase):
    def test_generated_link_and_real_tls_connection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cert, key = lan_certificate(root / 'tls', '192.168.1.1')
            (root / 'contributor.key').write_text('test')
            (root / 'owner.key').write_text('owner')
            args = SimpleNamespace(public_url='https://192.168.1.1:8765', host='0.0.0.0',
                                   port=8765, keys=root, tls=(cert, key))
            pin = invitation_pin(connection_details(args)['contribute'])
            self.assertEqual(pin, certificate_pin(cert))
            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    body = b'pinned coordinator'
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def log_message(self, *args):
                    pass
            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'https://127.0.0.1:{server.server_port}/'
                for supplied, success in ((pin, True), (PIN, False), (None, False)):
                    options = ['--insecure', '--pinnedpubkey', 'sha256//' + supplied] if supplied else []
                    result = subprocess.run(['curl', '--noproxy', '*', '-fsS', '--max-time', '5', *options, url],
                                            capture_output=True)
                    self.assertEqual(result.returncode == 0, success, result.stderr)
                    if success:
                        self.assertEqual(result.stdout, b'pinned coordinator')
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
