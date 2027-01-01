import sys
import tempfile
import unittest
from pathlib import Path

# Use this repository's pinned OCR dependencies when the workspace interpreter
# runs tests without activating the project virtual environment.
sys.path.insert(0, str(Path(__file__).parent / "venv" / "Lib" / "site-packages"))

from fastapi import HTTPException
from main import ReceiptStore


class ReceiptVerdictIdempotencyTests(unittest.TestCase):
    def _store_with_receipt(self, directory: str, receipt_id: str, phone: str) -> ReceiptStore:
        store = ReceiptStore(str(Path(directory) / "receipts.db"))
        store._db.execute(
            """
            INSERT INTO receipts (id, created_at, buyer_phone, sha256, phash, verdict)
            VALUES (?, '2027-01-01T00:00:00+00:00', ?, ?, ?, 'pending')
            """,
            (receipt_id, phone, f"sha-{receipt_id}", "a" * 16),
        )
        store._db.commit()
        return store

    def test_replayed_fraud_verdict_does_not_apply_a_second_penalty(self):
        with tempfile.TemporaryDirectory() as directory:
            phone = "+94771234567"
            store = self._store_with_receipt(directory, "receipt-fraud", phone)
            try:
                first = store.record_verdict("receipt-fraud", "rejected_fraud", phone)
                self.assertFalse(first["already_applied"])
                self.assertEqual(first["buyer_trust"]["trust_score"], 65)
                self.assertEqual(first["buyer_trust"]["flagged_count"], 1)

                replay = store.record_verdict("receipt-fraud", "rejected_fraud", phone)
                self.assertTrue(replay["already_applied"])
                self.assertEqual(replay["buyer_trust"]["trust_score"], 65)
                self.assertEqual(replay["buyer_trust"]["flagged_count"], 1)
            finally:
                store.close()

    def test_conflicting_verdict_is_rejected_without_changing_trust(self):
        with tempfile.TemporaryDirectory() as directory:
            phone = "+94771234567"
            store = self._store_with_receipt(directory, "receipt-conflict", phone)
            try:
                store.record_verdict("receipt-conflict", "rejected_fraud", phone)
                with self.assertRaises(HTTPException) as raised:
                    store.record_verdict("receipt-conflict", "approved", phone)
                self.assertEqual(raised.exception.status_code, 409)

                trust = store.get_buyer_trust(phone)
                self.assertEqual(trust["trust_score"], 65)
                self.assertEqual(trust["flagged_count"], 1)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
