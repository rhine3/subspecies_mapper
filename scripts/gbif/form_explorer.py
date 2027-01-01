"""Browse species whose legends have forms or intergrades, and take notes on them.

Run form_cases.py first, then this, and open http://localhost:8769. Notes are saved to
gbif_data/form_explorer/notes.json.
"""
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "gbif_data" / "form_explorer"
NOTES = OUT / "notes.json"
UPDATES = OUT / "updates.json" # {species: what changed since it was reviewed}
MAPS = {"maps": ROOT / "gbif_data" / "maps", "live": ROOT / "preview_maps" / "maps"}
PAGE = Path(__file__).with_suffix(".html")
PORT = 8769


class Handler(SimpleHTTPRequestHandler):
    def reply(self, body, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(PAGE.read_bytes(), "text/html")
        elif path == "/data.json":
            self.reply((OUT / "data.json").read_bytes())
        elif path == "/notes.json":
            self.reply(NOTES.read_bytes() if NOTES.exists() else b"{}")
        elif path == "/updates.json":
            self.reply(UPDATES.read_bytes() if UPDATES.exists() else b"{}")
        elif path.startswith(("/maps/", "/live/")):
            self.directory = str(MAPS[path[1:5]])
            self.path = path[5:]
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        # Asking for JSON keeps other websites from posting here
        if self.path != "/notes.json" or self.headers.get("Content-Type") != "application/json":
            self.send_error(400)
            return
        notes = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        saving = NOTES.with_suffix(".tmp")
        saving.write_text(json.dumps(notes, indent=1, ensure_ascii=False))
        saving.replace(NOTES)
        self.reply(b"{}")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
