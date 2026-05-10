from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
import argparse
import mimetypes
import socket


ROOT = Path(__file__).resolve().parent
DASHBOARD_DIR = ROOT / "dashboard"
RESULTS_DIR = ROOT / "results"

ALLOWED_RESULTS = {
    "evaluation_balanced.csv",
    "evaluation_baseline.csv",
    "evaluation_fair_postprocessed.csv",
    "evaluation_improved.csv",
    "fairness_gaps_baseline.csv",
    "fairness_metrics_baseline.csv",
    "final_comparison.csv",
}


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._handle_request(send_body=True)

    def do_HEAD(self):
        self._handle_request(send_body=False)

    def _handle_request(self, send_body):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path in {"", "/", "/dashboard"}:
            self.send_response(302)
            self.send_header("Location", "/dashboard/")
            self.end_headers()
            return

        if path == "/dashboard/":
            self._send_file(DASHBOARD_DIR / "index.html", send_body=send_body)
            return

        if path.startswith("/dashboard/"):
            relative = path.removeprefix("/dashboard/")
            target = (DASHBOARD_DIR / relative).resolve()
            if DASHBOARD_DIR in target.parents and target.is_file():
                self._send_file(target, send_body=send_body)
                return
            self.send_error(404)
            return

        if path.startswith("/results/"):
            name = Path(path).name
            target = (RESULTS_DIR / name).resolve()
            if name in ALLOWED_RESULTS and target.is_file():
                self._send_file(target, cache=False, send_body=send_body)
                return
            self.send_error(403)
            return

        self.send_error(404)

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}")

    def _send_file(self, path, cache=True, send_body=True):
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if not cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if send_body:
            self.wfile.write(data)


def find_port(start):
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except PermissionError:
                raise
            except OSError:
                continue
    raise RuntimeError(f"No free local port found from {start} to {start + 19}")


def main():
    parser = argparse.ArgumentParser(description="Serve the clinical fairness dashboard locally.")
    parser.add_argument("--port", type=int, default=8501, help="Preferred local port.")
    args = parser.parse_args()

    port = find_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Dashboard running at http://127.0.0.1:{port}/dashboard/")
    print("Serving only dashboard files and non-prediction evaluation CSVs.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
