"""Exercise the actual FastAPI routes without live service credentials."""
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient


class CloudSmokeTest(unittest.TestCase):
    def test_routes_and_offline_validation(self):
        with patch.dict("os.environ", {
            "SUPABASE_URL": "https://example.invalid",
            "SUPABASE_KEY": "offline-placeholder",
            "GOOGLE_API_KEY_1": "offline-placeholder",
        }, clear=True), patch("dotenv.load_dotenv"), patch("supabase.create_client") as db:
            from backend.main import app
            with TestClient(app) as client:
                paths = client.get("/openapi.json").json()["paths"]
                for endpoint in ("/upload", "/chat", "/analyze", "/history/{session_id}"):
                    self.assertIn(endpoint, paths)
                self.assertEqual(client.post("/upload").status_code, 422)
                self.assertEqual(client.post("/chat", json={}).status_code, 422)
                db.return_value.table.assert_not_called()
                db.return_value.rpc.assert_not_called()
