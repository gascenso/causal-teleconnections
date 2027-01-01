import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from teleconn import download as dl

CONTENT = bytes(range(256)) * 400


class RangeHandler(SimpleHTTPRequestHandler):
    """Serve files and honour `Range: bytes=N-`, as the real archives do."""

    def do_GET(self):
        body = CONTENT
        start = int((self.headers.get("Range") or "bytes=0-").split("=")[1].rstrip("-"))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, *args):
        pass


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "ATTEMPTS", 2)
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def write(sha256):
        url = f"http://127.0.0.1:{server.server_port}/a.nc"
        row = f"runs,a.nc,{url},{len(CONTENT)},{sha256}"
        (tmp_path / "manifest.csv").write_text(f"group,file,url,bytes,sha256\n{row}\n")
        return tmp_path

    yield write
    server.shutdown()


def test_resumes_a_partial_file_and_verifies_it(data):
    root = data(hashlib.sha256(CONTENT).hexdigest())
    (root / "raw" / "runs").mkdir(parents=True)
    (root / "raw" / "runs" / "a.nc.part").write_bytes(CONTENT[:1000])
    dl.download(root)
    assert (root / "raw" / "runs" / "a.nc").read_bytes() == CONTENT


def test_never_keeps_a_corrupt_file(data):
    root = data("0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        dl.download(root)
    assert not list((root / "raw" / "runs").iterdir())


def test_rejects_an_unknown_group(data):
    with pytest.raises(ValueError, match="Unknown groups"):
        dl.read_manifest(data(""), ["typo"])
