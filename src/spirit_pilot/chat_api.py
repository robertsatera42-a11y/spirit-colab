"""Partner models on Vertex AI, such as Llama and DeepSeek, through the OpenAI-compatible chat endpoint."""

import random
import time
from threading import Lock

import httpx2
from google.auth import exceptions as auth_errors
from google.auth.transport.requests import Request

from .models import Generation, ModelCallError, TurnRequest


HTTP_ATTEMPTS = 3
RETRY_HTTP_STATUSES = {429, 500, 502, 503, 504}
RETRY_TRANSPORT_ERRORS = (httpx2.TimeoutException, httpx2.ConnectError, httpx2.RemoteProtocolError)
# Map chat-completions finish reasons onto the Gemini names that Exchange.parse checks.
FINISH_REASONS = {"stop": "STOP", "length": "MAX_TOKENS", "content_filter": "SAFETY"}


def chat_completions_url(project: str, location: str) -> str:
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions"


class ChatCompletionsModel:
    def __init__(self, http: httpx2.Client, credentials, settings):
        self.http = http
        self.credentials = credentials
        self.settings = settings
        self.url = chat_completions_url(settings.project, settings.location)
        self._lock = Lock()

    def _token(self) -> str:
        # Worker threads share one credential, so refresh it under a lock.
        with self._lock:
            if not self.credentials.valid:
                self.credentials.refresh(Request())
            return self.credentials.token

    def _post(self, body: dict) -> httpx2.Response:
        for attempt in range(HTTP_ATTEMPTS):
            try:
                response = self.http.post(self.url, json=body, headers={"Authorization": f"Bearer {self._token()}"})
            except RETRY_TRANSPORT_ERRORS:
                if attempt == HTTP_ATTEMPTS - 1:
                    raise
            else:
                if response.status_code not in RETRY_HTTP_STATUSES or attempt == HTTP_ATTEMPTS - 1:
                    return response
            time.sleep(2**attempt + random.random())
        raise AssertionError("Expected at least one HTTP attempt.")

    def generate(self, request: TurnRequest) -> Generation:
        body = {
            "model": self.settings.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                *({"role": role, "content": text} for role, text in request.history),
                {"role": "user", "content": request.user_prompt},
            ],
            "max_tokens": self.settings.max_output_tokens,
        }
        if self.settings.temperature is not None:
            body["temperature"] = self.settings.temperature
        if self.settings.top_p is not None:
            body["top_p"] = self.settings.top_p
        try:
            response = self._post(body)
        except auth_errors.RefreshError:
            raise ModelCallError("Application Default Credentials could not refresh.", http_status=401) from None
        except (auth_errors.TransportError, httpx2.RequestError, TimeoutError) as exc:
            raise ModelCallError(f"Vertex AI transport failed ({type(exc).__name__}).") from None

        code = response.status_code
        if code != 200:
            # Provider error bodies name the project, so they stay out of logs.
            message = f"Vertex AI request failed with HTTP {code}."
            if code in (401, 403):
                message += " Check Application Default Credentials and Vertex AI project access."
            elif code in (400, 404):
                message += " Check the model ID and location, and that the model is enabled in Model Garden."
            raise ModelCallError(message, http_status=code)
        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelCallError("Vertex AI returned an unreadable chat response.") from None
        reason = choice.get("finish_reason")
        return Generation(
            raw_text=content,
            model_version=data.get("model"),
            finish_reason=FINISH_REASONS.get(reason, reason.upper() if isinstance(reason, str) else None),
            usage=data.get("usage"),
            response_id=data.get("id"),
        )
