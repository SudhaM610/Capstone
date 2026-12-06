import unittest
from unittest.mock import patch

import pandas as pd
import requests

from llm_client import (
    LLMAPIError,
    LLMConfig,
    LLMConfigurationError,
    call_llm,
)
from llm_workflows import (
    TicketExtraction,
    FALLBACK_ANSWER,
    answer_policy_question,
    chunk_text,
    extract_ticket,
    parse_ticket_extraction,
    policy_query_is_in_scope,
)


class FakeResponse:
    def __init__(self, status_code, body=None, headers=None):
        self.status_code = status_code
        self.body = body or {}
        self.headers = headers or {}
        self.text = str(self.body)

    def json(self):
        return self.body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        self.config = LLMConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            model="test-model",
            max_retries=2,
            retry_backoff_seconds=0,
        )
        self.success = FakeResponse(
            200,
            {"choices": [{"message": {"content": "ok"}}]},
        )

    @patch("llm_client.time.sleep")
    def test_posts_openai_compatible_headers_and_payload(self, _sleep):
        session = FakeSession([self.success])
        content = call_llm(
            [{"role": "user", "content": "hello"}],
            config=self.config,
            json_mode=True,
            session=session,
        )
        self.assertEqual(content, "ok")
        args, kwargs = session.calls[0]
        self.assertEqual(args[0], "https://example.test/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], "test-model")
        self.assertEqual(kwargs["json"]["response_format"], {"type": "json_object"})

    @patch("llm_client.time.sleep")
    def test_retries_429_then_succeeds(self, sleep):
        rate_limited = FakeResponse(429, {"error": {"message": "slow down"}})
        session = FakeSession([rate_limited, self.success])
        self.assertEqual(
            call_llm([{"role": "user", "content": "hello"}], config=self.config, session=session),
            "ok",
        )
        self.assertEqual(len(session.calls), 2)
        sleep.assert_called_once_with(0)

    @patch("llm_client.time.sleep")
    def test_400_401_404_fail_without_retry(self, _sleep):
        messages = {
            400: "400",
            401: "401",
            404: "404",
        }
        for status, expected in messages.items():
            with self.subTest(status=status):
                session = FakeSession([FakeResponse(status, {"error": {"message": "bad"}})])
                with self.assertRaisesRegex(LLMAPIError, expected):
                    call_llm(
                        [{"role": "user", "content": "hello"}],
                        config=self.config,
                        session=session,
                    )
                self.assertEqual(len(session.calls), 1)

    @patch("llm_client.time.sleep")
    def test_other_status_is_not_retried(self, _sleep):
        session = FakeSession([FakeResponse(500, {"error": "server"})])
        with self.assertRaisesRegex(LLMAPIError, "HTTP 500"):
            call_llm(
                [{"role": "user", "content": "hello"}],
                config=self.config,
                session=session,
            )
        self.assertEqual(len(session.calls), 1)

    def test_transport_error_is_explicit(self):
        session = FakeSession([requests.ConnectionError("offline")])
        with self.assertRaisesRegex(RuntimeError, "before an HTTP response"):
            call_llm(
                [{"role": "user", "content": "hello"}],
                config=self.config,
                session=session,
            )

    @patch.dict("os.environ", {}, clear=True)
    def test_missing_api_key_is_explicit(self):
        with self.assertRaises(LLMConfigurationError):
            LLMConfig.from_env()


class ExtractionTests(unittest.TestCase):
    VALID_JSON = (
        '{"category":"billing","subscriber_id":"TP01234","urgency":"high",'
        '"issue_summary":"Recharge payment was deducted but service did not update.",'
        '"requested_action":"Check recharge status and restore service.",'
        '"confidence":0.92}'
    )

    def test_parser_accepts_json_fence_and_validates_fields(self):
        parsed = parse_ticket_extraction(f"```json\n{self.VALID_JSON}\n```")
        self.assertIsInstance(parsed, TicketExtraction)
        self.assertEqual(parsed.subscriber_id, "TP01234")

    def test_parser_rejects_invalid_subscriber_id(self):
        with self.assertRaises(ValueError):
            parse_ticket_extraction(self.VALID_JSON.replace("TP01234", "wrong"))

    @patch("llm_workflows.call_llm")
    def test_retries_invalid_json_and_returns_validated_extraction(self, mocked_call):
        mocked_call.side_effect = ["not json", "still not json", self.VALID_JSON]
        ticket = pd.Series(
            {
                "ticket_id": "T0001",
                "subscriber_id": "TP01234",
                "text": "Money charged but recharge failed.",
            }
        )
        result = extract_ticket(ticket, LLMConfig(api_key="test"))
        self.assertFalse(result["manual_review"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(mocked_call.call_count, 3)

    @patch("llm_workflows.call_llm")
    def test_marks_manual_review_after_two_retries(self, mocked_call):
        mocked_call.return_value = "invalid"
        ticket = pd.Series(
            {
                "ticket_id": "T0001",
                "subscriber_id": "TP01234",
                "text": "Money charged but recharge failed.",
            }
        )
        result = extract_ticket(ticket, LLMConfig(api_key="test"))
        self.assertTrue(result["manual_review"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(mocked_call.call_count, 3)

    def test_chunker_keeps_all_content(self):
        source = "alpha beta gamma delta epsilon zeta eta theta"
        chunks = chunk_text(source, chunk_size=18, overlap=5)
        joined = " ".join(chunks)
        for token in source.split():
            self.assertIn(token, joined)

    def test_policy_scope_guard_routes_out_of_scope_topics_to_fallback(self):
        self.assertFalse(policy_query_is_in_scope("Does the company offer a student discount?"))
        self.assertFalse(policy_query_is_in_scope("Is international roaming available on the mobile app?"))
        self.assertTrue(
            policy_query_is_in_scope(
                "My top-up money was deducted but the recharge did not go through. "
                "When will I get it back?"
            )
        )
        self.assertTrue(policy_query_is_in_scope("How soon does an engineer visit a Premium customer's home?"))

    def test_empty_policy_store_returns_fixed_fallback(self):
        class EmptyCollection:
            @staticmethod
            def count():
                return 0

        result = answer_policy_question(
            "Who won the cricket world cup final?",
            EmptyCollection(),
            LLMConfig(api_key="test"),
        )
        self.assertTrue(result["fallback"])
        self.assertEqual(result["answer"], FALLBACK_ANSWER)


if __name__ == "__main__":
    unittest.main()
