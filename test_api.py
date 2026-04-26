import os
import json
import logging
from fastapi.testclient import TestClient

# Enable mock mode before importing the app
os.environ["MOCK_MODE"] = "1"
from api import app

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger("TestRunner")

def run_tests():
    with TestClient(app) as client:
        logger.info("=== Starting FastAPI Backend Tests ===")
    
        # 0. Test Swagger UI
        logger.info("Test 0: Checking Swagger UI (/docs)")
        resp = client.get("/docs")
        assert resp.status_code == 200
        logger.info("PASS: Swagger UI is accessible.\n")

        # 1. Valid document + question
        logger.info("Test 1: Valid document + question (/ask)")
        payload = {
            "document": "The Eiffel Tower is located in Paris, France.",
            "question": "Where is the Eiffel Tower?"
        }
        resp = client.post("/ask", json=payload)
        assert resp.status_code == 200
        logger.info(f"Response: {resp.json()}")
        logger.info("PASS: Valid document and question handled correctly.\n")

        # 2. Question not in document (Simulated by mock model output or explicit test in the logic if we could inject it. But the logic says if 'not mentioned' is in the answer, it returns 'Not mentioned in the document'. Our mock returns 'Mock generated response', so we just ensure it doesn't crash)
        logger.info("Test 2: Model output fallback check (/ask)")
        logger.info("Since we are using MOCK_MODE, we will verify it returns the standard mock string without crashing.")
        payload = {
            "document": "I like apples.",
            "question": "What about oranges?"
        }
        resp = client.post("/ask", json=payload)
        assert resp.status_code == 200
        logger.info(f"Response: {resp.json()}")
        logger.info("PASS: Endpoint processed question not in doc gracefully.\n")

        # 3. Empty document
        logger.info("Test 3: Empty document (/ask)")
        payload = {
            "document": "",
            "question": "What is it?"
        }
        resp = client.post("/ask", json=payload)
        assert resp.status_code == 422 # Pydantic validation error due to min_length=1
        logger.info(f"Response: {resp.json()}")
        logger.info("PASS: Empty document correctly rejected with HTTP 422.\n")

        # 4. Valid toxic comment
        logger.info("Test 4: Valid toxic comment (/predict)")
        payload = {
            "comment": "You are absolutely terrible and I hate you."
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        logger.info(f"Response: {resp.json()}")
        logger.info("PASS: Valid toxic comment processed properly.\n")

        # 5. Safe comment
        logger.info("Test 5: Safe comment (/predict)")
        payload = {
            "comment": "I hope you have a wonderful day!"
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        logger.info(f"Response: {resp.json()}")
        logger.info("PASS: Safe comment processed properly.\n")

        # 6. Empty comment
        logger.info("Test 6: Empty comment (/predict)")
        payload = {
            "comment": "   "
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        # Expected: safe, No text to analyse
        data = resp.json()
        assert data["label"] == "safe"
        assert "No text" in data["explanation"]
        logger.info(f"Response: {data}")
        logger.info("PASS: Empty comment instantly routed to safe correctly.\n")

        # 7. Non-English input
        logger.info("Test 7: Non-English input (/predict)")
        payload = {
            "comment": "Bonjour, comment allez-vous aujourd'hui?"
        }
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["label"] == "unknown"
        assert "Unsupported" in data["explanation"]
        logger.info(f"Response: {data}")
        logger.info("PASS: Non-English comment instantly routed to unknown correctly.\n")

        # 8. Batch predict
        logger.info("Test 8: Batch predict (/batch_predict)")
        payload = {
            "comments": [
                "You are absolutely terrible and I hate you.",
                "I hope you have a wonderful day!",
                "Bonjour",
                "   "
            ]
        }
        resp = client.post("/batch_predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 4
        # We know mock returns 'unknown' for valid strings because 'mock generated response' doesn't contain priority labels
        # but empty strings and non-english are short-circuited
        assert data["results"][2]["label"] == "unknown"  # Bonjour
        assert data["results"][3]["label"] == "safe"     # Empty
        logger.info(f"Response: {data}")
        logger.info("PASS: Batch predict processed multiple comments correctly.\n")

        logger.info("=== All Tests Completed Successfully! ===")
    
if __name__ == "__main__":
    run_tests()
