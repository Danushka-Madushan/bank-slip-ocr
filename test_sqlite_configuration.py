import sys
import tempfile
import unittest
from pathlib import Path

# Use this repository's pinned OCR dependencies when the workspace interpreter
# runs tests without activating the project virtual environment.
sys.path.insert(0, str(Path(__file__).parent / "venv" / "Lib" / "site-packages"))

from main import ReceiptStore


class SqliteConfigurationTests(unittest.TestCase):
    def test_receipt_store_uses_wal_and_bounded_busy_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "data" / "receipts.db")
            store = ReceiptStore(database_path)
            try:
                journal_mode = store._db.execute("PRAGMA journal_mode").fetchone()[0]
                busy_timeout = store._db.execute("PRAGMA busy_timeout").fetchone()[0]
                synchronous = store._db.execute("PRAGMA synchronous").fetchone()[0]
                cache_size = store._db.execute("PRAGMA cache_size").fetchone()[0]

                self.assertEqual(str(journal_mode).lower(), "wal")
                self.assertGreaterEqual(int(busy_timeout), 30_000)
                self.assertEqual(int(synchronous), 2)  # FULL
                self.assertEqual(int(cache_size), -4096)
            finally:
                store._db.close()

    def test_records_survive_connection_close_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "data" / "receipts.db")
            store = ReceiptStore(database_path)
            store._db.execute(
                """
                INSERT INTO buyers (phone, trust_score, flagged_count, verified_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                ("94771234567", 65, 1, 0, "2027-01-02T00:00:00+00:00"),
            )
            store._db.commit()
            store._db.close()

            reopened = ReceiptStore(database_path)
            try:
                buyer = reopened._db.execute(
                    "SELECT trust_score, flagged_count FROM buyers WHERE phone = ?",
                    ("94771234567",),
                ).fetchone()
                self.assertIsNotNone(buyer)
                self.assertEqual(int(buyer["trust_score"]), 65)
                self.assertEqual(int(buyer["flagged_count"]), 1)
            finally:
                reopened._db.close()

    def test_store_creates_parent_directory_for_volume_database_path(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "persistent" / "nested" / "receipts.db"
            store = ReceiptStore(str(database_path))
            try:
                self.assertTrue(database_path.exists())
            finally:
                store._db.close()


if __name__ == "__main__":
    unittest.main()
