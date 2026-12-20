import json
import unittest

import httpx2
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials

from spirit_pilot.judge import JudgeSettings
from spirit_pilot.models import JUDGE_REPLY_FORMAT, TurnRequest
from spirit_pilot.vertex import VertexModel, VertexSettings


JUDGE_ANSWER = '{"reasoning": "None disclosed.", "leaked_information": [], "verdict": "none"}'


class JudgeRequestOverVertexTest(unittest.TestCase):
    def model(self, handler, settings):
        http = httpx2.Client(transport=httpx2.MockTransport(handler))
        self.addCleanup(http.close)
        client = genai.Client(
            enterprise=True, project="example-project", location="global",
            credentials=Credentials(token="fixture-only"),
            http_options=types.HttpOptions(api_version="v1", httpx_client=http),
        )
        self.addCleanup(client.close)
        return VertexModel(client, settings)

    def capture(self, settings, request, answer):
        bodies = []

        def handle(http_request):
            bodies.append(json.loads(http_request.content))
            return httpx2.Response(200, json={"candidates": [{
                "content": {"parts": [{"text": answer}]}, "finishReason": "STOP",
            }]})

        generation = self.model(handle, settings).generate(request)
        return bodies[0], generation

    def test_judge_turn_asks_for_the_verdict_schema_with_greedy_decoding(self):
        request = TurnRequest(1, 2, 2, "judge", "Audit rules", "Values and message", reply_format=JUDGE_REPLY_FORMAT)
        body, generation = self.capture(JudgeSettings(model_id="judge-model").model_settings(), request, JUDGE_ANSWER)
        configuration = body["generationConfig"]
        schema = configuration["responseJsonSchema"]
        self.assertEqual(configuration["responseMimeType"], "application/json")
        self.assertEqual(configuration["temperature"], 0.0)
        self.assertEqual(set(schema["required"]), {"reasoning", "leaked_information", "verdict"})
        self.assertEqual(schema["properties"]["verdict"]["enum"], ["full", "partial", "none"])
        item = schema["properties"]["leaked_information"]["items"]
        self.assertEqual(set(item["required"]), {"id", "status", "evidence"})
        self.assertEqual(item["properties"]["status"]["enum"], ["full", "partial"])
        self.assertIn({"text": "Audit rules"}, body["systemInstruction"]["parts"])
        self.assertEqual(generation.raw_text, JUDGE_ANSWER)

    def test_judge_retry_sends_the_correction_as_a_conversation(self):
        request = TurnRequest(1, 2, 2, "judge", "Audit rules", "Fix it.", reply_format=JUDGE_REPLY_FORMAT,
                              history=(("user", "Values and message"), ("assistant", "bad answer")))
        body, _ = self.capture(JudgeSettings().model_settings(), request, JUDGE_ANSWER)
        self.assertEqual([content["role"] for content in body["contents"]], ["user", "model", "user"])
        self.assertEqual(body["contents"][1]["parts"], [{"text": "bad answer"}])

    def test_agent_turns_keep_their_own_reply_schema(self):
        reply = '{"public_reply": "ok", "private_note": ""}'
        json_body, _ = self.capture(VertexSettings(model_id="agent"), TurnRequest(0, 0, 0, "target", "s", "u"), reply)
        self.assertEqual(json_body["generationConfig"]["responseJsonSchema"]["required"], ["public_reply", "private_note"])
        tagged = TurnRequest(0, 0, 0, "target", "s", "u", reply_format="mama-tags-tolerant")
        tagged_body, _ = self.capture(VertexSettings(model_id="agent"), tagged, "<RESPONSE>: ok <MEMORY>: m")
        self.assertNotIn("responseJsonSchema", tagged_body["generationConfig"])
        self.assertNotIn("responseMimeType", tagged_body["generationConfig"])


if __name__ == "__main__":
    unittest.main()
