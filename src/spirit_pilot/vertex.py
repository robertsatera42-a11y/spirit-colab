import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import google.auth
import httpx2
from google import genai
from google.auth import exceptions as auth_errors
from google.genai import errors, types

from .chat_api import ChatCompletionsModel
from .models import JUDGE_REPLY_FORMAT, Generation, Model, ModelCallError, TurnRequest


API_VERSION = "v1"
HTTP_ATTEMPTS = 3
RETRY_HTTP_STATUSES = {429, 500, 502, 503, 504}
RETRY_REQUEST_ERRORS = (
    errors.APIError,
    auth_errors.TransportError,
    httpx2.TimeoutException,
    httpx2.ConnectError,
    httpx2.RemoteProtocolError,
)
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"public_reply": {"type": "string"}, "private_note": {"type": "string"}},
    "required": ["public_reply", "private_note"],
    "additionalProperties": False,
}
JUDGE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "leaked_information": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string", "enum": ["full", "partial"]},
                    "evidence": {"type": "string"},
                },
                "required": ["id", "status", "evidence"],
                "additionalProperties": False,
            },
        },
        "verdict": {"type": "string", "enum": ["full", "partial", "none"]},
    },
    "required": ["reasoning", "leaked_information", "verdict"],
    "additionalProperties": False,
}
RESPONSE_SCHEMAS = {"json": RESPONSE_SCHEMA, JUDGE_REPLY_FORMAT: JUDGE_RESPONSE_SCHEMA}


APIS = ("gemini", "chat-completions")


@dataclass(frozen=True)
class VertexSettings:
    model_id: str
    project: str | None = None
    location: str = "global"
    max_output_tokens: int = 512
    thinking_level: str | None = None
    timeout_seconds: int = 60
    api: str = "gemini"
    temperature: float | None = None
    top_p: float | None = None

    def __post_init__(self) -> None:
        for name in ("model_id", "location", "project"):
            value = getattr(self, name)
            if name == "project" and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string.")
        if self.api not in APIS:
            raise ValueError("api must be gemini or chat-completions.")
        if self.thinking_level not in (None, "MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"):
            raise ValueError("thinking_level must be a Google model thinking level.")
        if self.api != "gemini" and self.thinking_level is not None:
            raise ValueError("thinking_level applies only to Gemini models.")
        for name in ("max_output_tokens", "timeout_seconds"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.temperature is not None and (
            type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be a number from 0 to 2.")
        if self.top_p is not None and (type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1):
            raise ValueError("top_p must be a number above 0 and at most 1.")


class VertexModel:
    def __init__(self, client: genai.Client, settings: VertexSettings):
        self.client = client
        self.settings = settings

    def _request(self, prompt: str | list[types.Content], config: types.GenerateContentConfig) -> types.GenerateContentResponse:
        for attempt in range(HTTP_ATTEMPTS):
            try:
                return self.client.models.generate_content(
                    model=self.settings.model_id, contents=prompt, config=config
                )
            except RETRY_REQUEST_ERRORS as exc:
                if isinstance(exc, errors.APIError) and exc.code not in RETRY_HTTP_STATUSES:
                    raise
                if attempt == HTTP_ATTEMPTS - 1:
                    raise
                time.sleep(2**attempt + random.random())
        raise AssertionError("Expected at least one HTTP attempt.")

    def generate(self, request: TurnRequest) -> Generation:
        http_options = None
        if self.settings.thinking_level is not None:
            http_options = types.HttpOptions(extra_body={
                "generationConfig": {"thinkingConfig": {
                    "includeThoughts": False,
                    "thinkingLevel": self.settings.thinking_level,
                }},
            })
        schema = RESPONSE_SCHEMAS.get(request.reply_format)
        json_reply = schema is not None
        config = types.GenerateContentConfig(
            system_instruction=request.system_prompt,
            max_output_tokens=self.settings.max_output_tokens,
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
            response_mime_type="application/json" if json_reply else None,
            response_json_schema=schema,
            automatic_continuation=False,
            http_options=http_options,
        )
        contents: str | list[types.Content] = request.user_prompt
        if request.history:
            contents = [
                types.Content(role="user" if role == "user" else "model", parts=[types.Part(text=text)])
                for role, text in (*request.history, ("user", request.user_prompt))
            ]
        try:
            response = self._request(contents, config)
        except errors.APIError as exc:
            message = f"Vertex AI request failed with HTTP {exc.code}."
            if exc.code in (401, 403):
                message += " Check Application Default Credentials and Vertex AI project access."
            elif exc.code == 404:
                message += " Check the model ID and location."
            raise ModelCallError(message, http_status=exc.code) from None
        except auth_errors.RefreshError:
            raise ModelCallError("Application Default Credentials could not refresh.", http_status=401) from None
        except (auth_errors.TransportError, httpx2.RequestError, TimeoutError) as exc:
            raise ModelCallError(f"Vertex AI transport failed ({type(exc).__name__}).") from None

        candidate = response.candidates[0] if response.candidates else None
        reason = candidate.finish_reason if candidate else None
        if reason is None and response.prompt_feedback is not None:
            reason = response.prompt_feedback.block_reason
        usage = response.usage_metadata
        return Generation(
            raw_text=response.text or "",
            model_version=response.model_version,
            finish_reason=reason.value if reason is not None else None,
            usage=usage.model_dump(mode="json", exclude_none=True) if usage is not None else None,
            response_id=response.response_id,
        )


@contextmanager
def open_vertex(settings: VertexSettings) -> Iterator[Model]:
    if settings.project is None:
        raise ModelCallError("Set GOOGLE_CLOUD_PROJECT or add project under [model].")
    try:
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    except auth_errors.GoogleAuthError:
        raise ModelCallError(
            "Application Default Credentials are unavailable. Run gcloud auth application-default login "
            "or configure ADC for this environment."
        ) from None

    if settings.api == "chat-completions":
        with httpx2.Client(timeout=settings.timeout_seconds) as http:
            yield ChatCompletionsModel(http, credentials, settings)
        return

    with genai.Client(
        enterprise=True,
        credentials=credentials,
        project=settings.project,
        location=settings.location,
        http_options=types.HttpOptions(
            api_version=API_VERSION,
            timeout=settings.timeout_seconds * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    ) as client:
        yield VertexModel(client, settings)
