import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from api import API_PATH, make_handler


class InspectionReportApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)
        self.report_path = self.directory / "inspection.json"
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(self.report_path, self.directory),
        )
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.url = f"http://127.0.0.1:{self.server.server_port}{API_PATH}"

    def _stop_server(self):
        self.server.shutdown()
        self.thread.join()

    def test_serves_valid_report_as_uncached_json(self):
        report = {"schema": "casting-inspection/1", "castings": []}
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

        with urlopen(self.url) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(
                response.headers.get_content_type(),
                "application/json",
            )
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(json.load(response), report)

    def test_missing_report_returns_clear_error(self):
        with self.assertRaises(HTTPError) as raised:
            urlopen(self.url)

        self.assertEqual(raised.exception.code, 404)
        self.assertIn("Run export_results.py first", json.load(raised.exception)["error"])

    def test_rejects_report_with_wrong_schema(self):
        self.report_path.write_text(json.dumps({"schema": "unknown"}), encoding="utf-8")

        with self.assertRaises(HTTPError) as raised:
            urlopen(self.url)

        self.assertEqual(raised.exception.code, 503)
        self.assertIn("casting-inspection/1", json.load(raised.exception)["error"])

    def test_serves_frontend_from_same_origin(self):
        (self.directory / "index.html").write_text("<h1>Dashboard</h1>", encoding="utf-8")

        with urlopen(f"http://127.0.0.1:{self.server.server_port}/") as response:
            self.assertEqual(response.status, 200)
            self.assertIn(b"Dashboard", response.read())


class LiveScanFolderTests(unittest.TestCase):
    """--live / --report scans: serve the newest scans/<stamp>/session.json."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.scans = Path(self.temp_dir.name)
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(self.scans, self.scans),
        )
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.url = f"http://127.0.0.1:{self.server.server_port}{API_PATH}"

    def _stop_server(self):
        self.server.shutdown()
        self.thread.join()

    def _session(self, stamp, mtime):
        folder = self.scans / stamp
        folder.mkdir()
        path = folder / "session.json"
        path.write_text(json.dumps({"schema": "casting-inspection/1",
                                    "source": {"session": stamp}}), encoding="utf-8")
        os.utime(path, (mtime, mtime))
        return path

    def _served(self):
        with urlopen(self.url) as response:
            return json.load(response)["source"]["session"]

    def test_no_recorded_scans_says_to_press_c(self):
        (self.scans / "20261111-140615").mkdir()      # scanner open, nothing recorded
        with self.assertRaises(HTTPError) as raised:
            urlopen(self.url)
        self.assertEqual(raised.exception.code, 404)
        self.assertIn("Press c", json.load(raised.exception)["error"])

    def test_serves_most_recently_written_session(self):
        self._session("20261111-140017", 1000)
        self._session("20261111-140506", 3000)
        self._session("20261111-140615", 2000)
        self.assertEqual(self._served(), "20261111-140506")

    def test_follows_a_new_recording_without_restart(self):
        self._session("20261111-140017", 1000)
        self.assertEqual(self._served(), "20261111-140017")
        self._session("20261111-141148", 5000)
        self.assertEqual(self._served(), "20261111-141148")

    def test_ignores_selftest_sessions(self):
        self._session("20261111-140017", 1000)
        self._session("selftest-20261111-150000", 9000)
        self.assertEqual(self._served(), "20261111-140017")


if __name__ == "__main__":
    unittest.main()
