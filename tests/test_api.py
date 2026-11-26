import unittest

from backend.app import app


class AgriVisionAPITests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def setUp(self):
        self.valid_payload = {
            "state": "KARNATAKA",
            "district": "DHARWAD",
            "crop": "Dry chillies",
            "season": "Summer",
            "year_start": 2012,
            "area": 2.5
        }

    def test_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "success")

    def test_options_endpoint(self):
        response = self.client.get("/api/options")
        self.assertEqual(response.status_code, 200)
        self.assertIn("KARNATAKA", response.json["states"])
        self.assertIn("Dry chillies", response.json["crops"])

    def test_valid_prediction(self):
        response = self.client.post(
            "/api/predict",
            json=self.valid_payload
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "success")
        self.assertGreater(
            response.json["prediction"]["predicted_yield_tonnes_per_hectare"],
            0
        )

    def test_negative_area_rejected(self):
        payload = self.valid_payload.copy()
        payload["area"] = -5

        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["status"], "error")

    def test_missing_field_rejected(self):
        payload = self.valid_payload.copy()
        del payload["crop"]

        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 400)

    def test_invalid_state_rejected(self):
        payload = self.valid_payload.copy()
        payload["state"] = "INVALID STATE"

        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 400)

    def test_invalid_year_rejected(self):
        payload = self.valid_payload.copy()
        payload["year_start"] = 2026

        response = self.client.post("/api/predict", json=payload)

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
