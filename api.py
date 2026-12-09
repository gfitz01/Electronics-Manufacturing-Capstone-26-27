"""Serve the frontend and the latest exported inspection report.

    python api.py
    python api.py --report results/inspection.json --port 8000
    python api.py --live            # newest scanner session, picked per request

--live (the same as --report scans) serves whichever scans/<stamp>/session.json
multi_inspect.py wrote most recently, so a running scanner shows up as soon as
you press c, with no restart and no path to copy.
"""

import argparse
import json
import socket
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


API_PATH = "/api/inspection-report"
SCHEMA = "casting-inspection/1"
SCAN_FILE = "session.json"
DEFAULT_SCANS_DIR = Path("scans")
DEFAULT_FRONTEND_DIR = (
    Path(__file__).resolve().parent.parent / "AI-Manufacturing-UI---Frontend"
)


def newest_scan(scans_dir):
    """The most recently written <scans_dir>/<stamp>/session.json, or None.

    multi_inspect.py rewrites session.json each time c is pressed, so the
    newest file is the session currently being recorded. --selftest runs are
    skipped: they are fake frames, not parts.
    """
    found = []
    for path in Path(scans_dir).glob(f"*/{SCAN_FILE}"):
        if path.parent.name.startswith("selftest-"):
            continue
        try:
            found.append((path.stat().st_mtime, str(path), path))
        except OSError:          # removed between glob and stat
            continue
    return max(found)[2] if found else None


class Server(ThreadingHTTPServer):
    """On Windows, SO_REUSEADDR lets a second server bind a port that is
    already in use, and the OLD one keeps answering. Claim the port
    exclusively instead, so a forgotten api.py makes this one fail loudly."""

    if sys.platform == "win32":
        allow_reuse_address = False

        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()


def make_handler(report_path, frontend_dir):
    """report_path is a report file, or a scans folder (serve its newest session)."""
    report_path = Path(report_path)
    announced = {"path": None}
    lock = threading.Lock()

    def announce(path):
        with lock:
            if announced["path"] != path:
                announced["path"] = path
                print(f"Serving {path}", flush=True)

    class InspectionReportHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(frontend_dir), **kwargs)

        def do_GET(self):
            if urlsplit(self.path).path != API_PATH:
                super().do_GET()
                return

            if report_path.is_dir():
                path = newest_scan(report_path)
                if path is None:
                    self._send_json(
                        404,
                        {"error": f"No recorded scans in {report_path} yet. "
                                  "Press c in multi_inspect.py to record parts."},
                    )
                    return
                announce(path)
            else:
                path = report_path

            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                self._send_json(
                    404,
                    {"error": "Inspection report not found. Run export_results.py first."},
                )
                return
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                self.log_error("Unable to read %s: %s", path, error)
                self._send_json(
                    503,
                    {"error": "Inspection report is unavailable or invalid. Regenerate it."},
                )
                return

            if not isinstance(report, dict) or report.get("schema") != SCHEMA:
                self._send_json(
                    503,
                    {"error": f"Inspection report must use schema {SCHEMA}."},
                )
                return

            self._send_json(200, report)

        def _send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

    return InspectionReportHandler


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 lets other computers on the network connect")
    parser.add_argument("--port", type=int, default=8000)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--report", type=Path, default=Path("results/inspection.json"),
                        help="a report file, or a scans folder to serve its newest session")
    source.add_argument("--live", action="store_true",
                        help=f"same as --report {DEFAULT_SCANS_DIR}")
    parser.add_argument("--frontend-dir", type=Path, default=DEFAULT_FRONTEND_DIR)
    args = parser.parse_args()

    if args.live:
        args.report = DEFAULT_SCANS_DIR
        args.report.mkdir(exist_ok=True)
    if not args.frontend_dir.is_dir():
        parser.error(f"Frontend directory does not exist: {args.frontend_dir}")

    try:
        server = Server(
            (args.host, args.port),
            make_handler(args.report, args.frontend_dir),
        )
    except OSError as error:
        raise SystemExit(
            f"Port {args.port} is already in use ({error}).\n"
            "Another api.py is probably still running: press Ctrl+C in its "
            f"terminal, or close that terminal, or use --port {args.port + 1}."
        )
    print(f"Frontend: http://{args.host}:{server.server_port}/")
    print(f"Report API: http://{args.host}:{server.server_port}{API_PATH}")
    if args.report.is_dir():
        print(f"Report: newest {SCAN_FILE} under {args.report} (checked on every request)")
    else:
        print(f"Report: {args.report}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
