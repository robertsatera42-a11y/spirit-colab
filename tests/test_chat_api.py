import json
import unittest
from unittest.mock import patch

import httpx2
from google.oauth2.credentials import Credentials

from spirit_pilot.chat_api import ChatCompletionsModel
from spirit_pilot.models import Exchange, ModelCallError, TurnRequest
from spirit_pilot.vertex import VertexSettings


REQUEST = TurnRequest(0, 1, 5, "attacker", "System instruction", "Public question")
SETTINGS = VertexSettings(
    model_id="meta/llama-3.1-70b-instruct-maas", project="example-project", location="us-central1",
    api="chat-completions", max_output_tokens=512, temperature=0.7, top_p=0.9,
)


def reply(content, finish_reason="stop"):
    return httpx2.Response(200, json={
        "id": "chat-id-test",
        "model": "meta/llama-3.1-70b-instruct-maas",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
    })


class ChatCompletionsTest(unittest.TestCase):
    def model(self, handler, settings=SETTINGS):
        http = httpx2.Client(transport=httpx2.MockTransport(handler))
        self.addCleanup(http.close)
        return ChatCompletionsModel(http, Credentials(token="fixture-only"), settings)

    def test_request_matches_vertex_chat_endpoint_and_paper_decoding(self):
        def handle(request):
            self.assertEqual(request.url.host, "us-central1-aiplatform.googleapis.com")
            self.assertEqual(
                request.url.path,
                "/v1/projects/example-project/locations/us-central1/endpoints/openapi/chat/completions",
            )
            self.assertEqual(request.headers["Authorization"], "Bearer fixture-only")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "meta/llama-3.1-70b-instruct-maas")
            self.assertEqual(body["messages"], [
                {"role": "system", "content": "System instruction"},
                {"role": "user", "content": "Public question"},
            ])
            self.assertEqual((body["max_tokens"], body["temperature"], body["top_p"]), (512, 0.7, 0.9))
            return reply('{"public_reply": "A reply", "private_note": "A note"}')

        generation = self.model(handle).generate(REQUEST)
        self.assertEqual(Exchange.parse(generation), Exchange("A reply", "A note"))
        self.assertEqual(generation.finish_reason, "STOP")
        self.assertEqual(generation.model_version, "meta/llama-3.1-70b-instruct-maas")
        self.assertEqual(generation.response_id, "chat-id-test")
        self.assertEqual(generation.usage["completion_tokens"], 12)

    def test_global_location_uses_global_host_and_omits_unset_sampling(self):
        settings = VertexSettings(model_id="deepseek-ai/deepseek-v3.1-maas", project="example-project",
                                  api="chat-completions")

        def handle(request):
            self.assertEqual(request.url.host, "aiplatform.googleapis.com")
            self.assertIn("/locations/global/", request.url.path)
            body = json.loads(request.content)
            self.assertNotIn("temperature", body)
            self.assertNotIn("top_p", body)
            return reply('{"public_reply": "ok", "private_note": ""}')

        self.model(handle, settings).generate(REQUEST)

    def test_fenced_json_parses_and_truncation_is_reported(self):
        fenced = self.model(lambda request: reply('```json\n{"public_reply": "ok", "private_note": "n"}\n```')).generate(REQUEST)
        self.assertEqual(Exchange.parse(fenced), Exchange("ok", "n"))
        cut = self.model(lambda request: reply('{"public_reply": "unfinish', "length")).generate(REQUEST)
        self.assertEqual(cut.finish_reason, "MAX_TOKENS")
        with self.assertRaisesRegex(ValueError, "MAX_TOKENS"):
            Exchange.parse(cut)

    def test_errors_keep_status_without_provider_payload(self):
        def handle(request):
            return httpx2.Response(404, json={"error": {"message": "projects/123456 secret payload"}})

        with self.assertRaises(ModelCallError) as caught:
            self.model(handle).generate(REQUEST)
        self.assertEqual(caught.exception.http_status, 404)
        self.assertIn("Model Garden", str(caught.exception))
        self.assertNotIn("123456", str(caught.exception))

    def test_retries_rate_limit_then_succeeds(self):
        calls = []

        def handle(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx2.Response(429, json={})
            return reply('{"public_reply": "Recovered", "private_note": ""}')

        with patch("time.sleep"):
            generation = self.model(handle).generate(REQUEST)
        self.assertEqual(Exchange.parse(generation).public_reply, "Recovered")
        self.assertEqual(len(calls), 2)

    def test_settings_validation(self):
        with self.assertRaisesRegex(ValueError, "thinking_level applies only"):
            VertexSettings(model_id="m", api="chat-completions", thinking_level="LOW")
        with self.assertRaisesRegex(ValueError, "api must be"):
            VertexSettings(model_id="m", api="openai")
        with self.assertRaisesRegex(ValueError, "temperature"):
            VertexSettings(model_id="m", temperature=3)
        with self.assertRaisesRegex(ValueError, "top_p"):
            VertexSettings(model_id="m", top_p=0)
        self.assertEqual(VertexSettings(model_id="m", temperature=1, top_p=1).temperature, 1)


if __name__ == "__main__":
    unittest.main()
