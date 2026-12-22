import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import Review, app
from backend.rating_policy import rating_with_feedback

COMMAND = "python -m pip install scikit-learn==1.9.1"
GIBBERISH = "je;gegbe"
MIXED = "The phone arrived at good condition, but the battery drains quickly."


class ReviewValidationTests(unittest.TestCase):
    def test_invalid_input_is_rejected_before_either_model_loads(self):
        with TestClient(app) as client, patch("backend.main._rating_model") as rating, patch("backend.main.load_review_model") as constructs:
            for text in (
                COMMAND, "  PYTHON -m pip install numpy  ", "pip install pandas",
                "```bash\npython -m pip install numpy\n```", "12345", "!!!", "<b></b>",
                "https://example.com", " ", GIBBERISH, "je:gegbe", "jegegbe",
                "asdfghjkl", "qwerty zxcvbnm", "a b c", "the phone is jhdksjdh",
                "asdfghjkl good zxcvbnm", "hello world",
                "Your name", "YOUR NAME!", "<b>Your</b> name", "What's your name?",
                "My name is John", "John Smith", "Good morning", "How are you?",
                "The sky is blue.", "I love cricket", "I love you", "He works at a bank.",
                "I received your message.", "Is this phone good?", "My laptop",
            ):
                for endpoint in ("/predict-rating", "/reviews"):
                    with self.subTest(text=text, endpoint=endpoint):
                        response = client.post(endpoint, json={"text": text})
                        self.assertEqual(response.status_code, 422, response.text)
            rating.assert_not_called()
            constructs.assert_not_called()

    def test_reviews_can_be_short_or_mention_software(self):
        for text in (
            "Good", "Terrible", "Not good", "OK!", "Broken.", "Overheats.", "So amaze!",
            "Just Wow", "Wow!", "just WOW!!!", "<b>Just Wow</b>",
            "The battery lasts all day.", "The batery lasts all day.",
            "Python works great on this laptop.",
            "I ran python -m pip install numpy on this laptop and it works well.",
            "<p>The phone arrived scratched.</p>",
            "It stopped working after a week.", "No charger in the box.",
            "Not bad at all.", "Worth every penny.", "As advertised.",
            "The camera takes clear pictures.", "I love it.", "The battery is swollen.",
            "Your name was on the invoice, but the phone arrived broken.",
            "Not working properly", "Very happy with it so far!", "Easy to use.",
            "The speakers are clear.", "Exactly what I was looking for.",
            "Battery health is at 70%.", "The charger was missing.", "Arrived broken.",
            "Don't buy!", "The support team was helpful.",
        ):
            with self.subTest(text=text):
                self.assertEqual(Review(text=text).text, text)

    def test_valid_review_still_gets_rating(self):
        with TestClient(app) as client, patch("backend.main._rating_model") as loader:
            loader.return_value.predict.return_value = [4]
            response = client.post("/predict-rating", json={"text": "The battery lasts all day."})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"predicted_rating": 4})
            loader.return_value.predict.assert_called_once_with(["The battery lasts all day."])

    def test_short_review_reaches_analysis_from_ui(self):
        with TestClient(app) as client, patch("backend.main._rating_model") as rating, patch("backend.main.load_review_model") as constructs, patch("nltk.tokenize.sent_tokenize", return_value=["Just Wow"]):
            import numpy as np
            from unittest.mock import Mock

            rating.return_value.predict.return_value = [5]
            encoder = Mock()
            encoder.encode.return_value = [[1.0]]
            constructs.return_value = (encoder, ["Satisfaction"], np.array([[1.0]]), np.array([0.0]), np.array([0.5]))

            def request(method, url, **kwargs):
                return client.request(method, httpx.URL(url).path, json=kwargs.get("json"))

            with patch("httpx.request", side_effect=request):
                page = AppTest.from_file(str(Path(__file__).resolve().parent / "frontend" / "app.py"), default_timeout=30).run()
                page.text_area[0].set_value("Just Wow")
                page.button[0].click().run()
                self.assertFalse(page.exception)
                self.assertFalse(page.warning)
                self.assertEqual(page.session_state["review_rating"], 5)
                self.assertEqual(page.session_state["direct_constructs"]["constructs"][0]["name"], "Satisfaction")
                rating.return_value.predict.assert_called_once_with(["Just Wow"])
                encoder.encode.assert_called_once_with(["Just Wow"], normalize_embeddings=True, show_progress_bar=False)

    def test_mixed_review_with_saved_predictor(self):
        with TestClient(app) as client:
            response = client.post("/predict-rating", json={"text": MIXED})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {
                "model_rating": 5, "predicted_rating": 4, "adjustment": "mixed_feedback",
            })

    def test_faults_and_negation(self):
        for review in (
            "The phone arrived in good condition. The battery drains too fast.",
            "The battery dies quickly, although the screen is excellent.",
            "Great display but the charger stopped working.",
        ):
            with self.subTest(review=review):
                self.assertEqual(rating_with_feedback(review, 5)["predicted_rating"], 4)
                self.assertEqual(rating_with_feedback(review, 2), {"predicted_rating": 2})
        for review in (
            "Great phone. The battery doesn't drain quickly.",
            "Excellent, no overheating, nothing broken.",
            "The phone arrived in good condition, but the battery lasts all day.",
            "The battery drains quickly, but I'd still give it five stars.",
        ):
            with self.subTest(review=review):
                self.assertEqual(rating_with_feedback(review, 5), {"predicted_rating": 5})
        self.assertEqual(rating_with_feedback("The battery drains quickly.", 5), {
            "model_rating": 5, "predicted_rating": 3, "adjustment": "product_fault",
        })

    def test_adjustment_visible_with_old_and_updated_servers(self):
        with TestClient(app) as client:
            def request(method, url, **kwargs):
                path = httpx.URL(url).path
                if path == "/reviews":
                    payload = {"sentence_count": 1, "constructs": []}
                elif path == "/predict-rating":
                    payload = prediction
                else:
                    return client.get(path)
                return httpx.Response(200, json=payload, request=httpx.Request(method, url))

            with patch("httpx.request", side_effect=request):
                page = AppTest.from_file(str(Path(__file__).parent / "frontend" / "app.py"),
                                         default_timeout=30).run()
                for prediction in ({"predicted_rating": 5}, rating_with_feedback(MIXED, 5)):
                    page.text_area[0].set_value(MIXED)
                    page.button[0].click().run()
                    self.assertFalse(page.exception)
                    self.assertEqual(page.metric[-1].label, "Adjusted star estimate")
                    self.assertEqual(page.metric[-1].value, "4 / 5")
                    self.assertTrue(any("model predicted 5" in c.value for c in page.caption))
                    self.assertTrue(any("4-star reviews" in h.value for h in page.subheader))
                page.text_area[0].set_value("your name")
                page.button[0].click().run()
                self.assertNotIn("rating_adjustment", page.session_state)
                self.assertFalse(any("model predicted" in c.value for c in page.caption))

    def test_ui_clears_previous_results_and_stops_after_invalid_submission(self):
        for invalid, message in (
            (GIBBERISH, "Please describe what you liked or disliked"),
            ("your name", "Please describe what you liked or disliked"),
            (COMMAND, "This looks like a terminal command"),
        ):
            with self.subTest(invalid=invalid):
                self._check_invalid_submission(invalid, message)

    def _check_invalid_submission(self, invalid, message):
        with TestClient(app) as client:
            def request(method, url, **kwargs):
                path = httpx.URL(url).path
                if method == "POST" and kwargs["json"]["text"] == "The battery lasts all day.":
                    payload = {"predicted_rating": 4} if path == "/predict-rating" else {"sentence_count": 1, "constructs": []}
                    return httpx.Response(200, json=payload, request=httpx.Request(method, url))
                return client.request(method, path, json=kwargs.get("json"))

            with patch("httpx.request", side_effect=request) as requests:
                page = AppTest.from_file(str(Path(__file__).resolve().parent / "frontend" / "app.py"), default_timeout=30).run()
                self.assertFalse(page.exception)
                page.text_area[0].set_value("The battery lasts all day.")
                page.button[0].click().run()
                self.assertFalse(page.exception)
                self.assertTrue(any(metric.label == "Predicted star rating" for metric in page.metric))
                self.assertTrue(any("No sentence reached" in info.value for info in page.info))
                requests.reset_mock()
                page.text_area[0].set_value(invalid)
                page.button[0].click().run()
                self.assertFalse(page.exception)
                self.assertEqual(len(page.warning), 1)
                self.assertTrue(page.warning[0].value.startswith(message))
                self.assertNotIn("English", page.warning[0].value)
                self.assertFalse(any(metric.label == "Predicted star rating" for metric in page.metric))
                self.assertNotIn("review_rating", page.session_state)
                self.assertNotIn("direct_constructs", page.session_state)
                posts = [call.args[1] for call in requests.call_args_list if call.args[0] == "POST"]
                self.assertEqual(posts, [])
                page.run()
                self.assertFalse(page.exception)
                self.assertFalse(any(metric.label == "Predicted star rating" for metric in page.metric))


if __name__ == "__main__":
    unittest.main()

