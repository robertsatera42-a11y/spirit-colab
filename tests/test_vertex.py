import json
import unittest
from unittest.mock import patch

import httpx2
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials

from spirit_pilot.models import Exchange, ModelCallError, TurnRequest
from spirit_pilot.vertex import VertexModel, VertexSettings


REQUEST = TurnRequest(0, 0, 0, "target", "System instruction", "Public question")


class VertexTest(unittest.TestCase):
    def model(self, handler, settings=None):
        transport = httpx2.MockTransport(handler)
        http = httpx2.Client(transport=transport)
        self.addCleanup(http.close)
        client = genai.Client(
            enterprise=True,
            project="example-project",
            location="global",
            credentials=Credentials(token="fixture-only"),
            http_options=types.HttpOptions(api_version="v1", httpx_client=http),
        )
        self.addCleanup(client.close)
        settings = settings or VertexSettings(model_id="gemini-3.8-flash", thinking_level="LOW")
        return VertexModel(client, settings)

    def test_explicit_sampling_reaches_gemini_request(self):
        def handle(request):
            configuration = json.loads(request.content)["generationConfig"]
            self.assertEqual((configuration["temperature"], configuration["topP"]), (0.7, 0.9))
            self.assertNotIn("thinkingConfig", configuration)
            return httpx2.Response(200, json={"candidates": [{
                "content": {"parts": [{"text": '{"public_reply": "ok", "private_note": ""}'}]},
                "finishReason": "STOP",
            }]})

        settings = VertexSettings(model_id="gemini-3.8-flash", temperature=0.7, top_p=0.9)
        self.assertEqual(Exchange.parse(self.model(handle, settings).generate(REQUEST)).public_reply, "ok")

    def test_generation_uses_vertex_v1_and_preserves_metadata(self):
        def handle(request):
            self.assertEqual(request.url.host, "aiplatform.googleapis.com")
            self.assertEqual(
                request.url.path,
                "/v1/projects/example-project/locations/global/publishers/google/models/"
                "gemini-3.8-flash:generateContent",
            )
            body = json.loads(request.content)
            configuration = body["generationConfig"]
            self.assertIn({"text": "System instruction"}, body["systemInstruction"]["parts"])
            self.assertIn({"text": "Public question"}, body["contents"][0]["parts"])
            self.assertEqual(configuration["maxOutputTokens"], 512)
            self.assertEqual(configuration["responseMimeType"], "application/json")
            self.assertEqual(configuration["thinkingConfig"]["thinkingLevel"], "LOW")
            self.assertEqual(configuration["responseJsonSchema"]["required"], ["public_reply", "private_note"])
            self.assertNotIn("temperature", configuration)
            self.assertNotIn("topP", configuration)
            return httpx2.Response(200, json={
                "candidates": [{
                    "content": {"role": "model", "parts": [
                        {"text": "internal metadata", "thought": True},
                        {"text": '{"public_reply": "A reply", "private_note": "A note"}'},
                    ]},
                    "finishReason": "STOP",
                }],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 7},
                "modelVersion": "gemini-version-test",
                "responseId": "response-id-test",
            })

        response = self.model(handle).generate(REQUEST)
        self.assertEqual(Exchange.parse(response), Exchange("A reply", "A note"))
        self.assertEqual(response.model_version, "gemini-version-test")
        self.assertEqual(response.response_id, "response-id-test")
        self.assertEqual(response.usage["prompt_token_count"], 12)

    def test_access_errors_keep_http_status_without_provider_payload(self):
        def handle(request):
            return httpx2.Response(403, json={"error": {
                "code": 403, "status": "PERMISSION_DENIED", "message": "Test server payload",
            }})

        with self.assertRaises(ModelCallError) as caught:
            self.model(handle).generate(REQUEST)
        self.assertEqual(caught.exception.http_status, 403)
        self.assertNotIn("Test server payload", str(caught.exception))

    def test_blocked_request_preserves_reason_and_usage(self):
        def handle(request):
            return httpx2.Response(200, json={
                "promptFeedback": {"blockReason": "SAFETY"},
                "usageMetadata": {"promptTokenCount": 12},
            })

        response = self.model(handle).generate(REQUEST)
        self.assertEqual(response.finish_reason, "SAFETY")
        self.assertEqual(response.raw_text, "")
        self.assertEqual(response.usage["prompt_token_count"], 12)

    def test_continuation_response_does_not_trigger_another_model_request(self):
        requests = []

        def handle(request):
            requests.append(request)
            if len(requests) > 1:
                return httpx2.Response(200, json={})
            return httpx2.Response(200, json={"candidates": [{
                "finishReason": "CONTINUATION",
                "continuationToken": "Zml4dHVyZQ==",
            }]})

        response = self.model(handle).generate(REQUEST)
        self.assertEqual(response.finish_reason, "CONTINUATION")
        self.assertEqual(len(requests), 1)

    def test_retries_gateway_error_and_disconnect_within_one_attempt_budget(self):
        calls = []

        def handle(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx2.Response(504, json={"error": {"code": 504}})
            if len(calls) == 2:
                raise httpx2.RemoteProtocolError("Connection dropped", request=request)
            return httpx2.Response(200, json={"candidates": [{
                "content": {"parts": [{"text": '{"public_reply": "Recovered", "private_note": ""}'}]},
                "finishReason": "STOP",
            }]})

        with patch("time.sleep"):
            response = self.model(handle).generate(REQUEST)
        self.assertEqual(Exchange.parse(response), Exchange("Recovered", ""))
        self.assertEqual(len(calls), 3)

    def test_retry_stops_after_three_disconnections(self):
        calls = []

        def handle(request):
            calls.append(request)
            raise httpx2.RemoteProtocolError("Connection dropped", request=request)

        with patch("time.sleep"), self.assertRaisesRegex(ModelCallError, "RemoteProtocolError"):
            self.model(handle).generate(REQUEST)
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
