"""Shim dependencies for the ported MiBuddy `outlook_agent`.

MiBuddy's `outlook_agent.py` imports:
  - AgentState (LangGraph TypedDict)
  - AzureAIFoundryLLM (MiBuddy's Azure OpenAI wrapper with `.complete(prompt).text`)
  - get_message_content / get_message_role (LangChain-style helpers)

agentcore doesn't have those directly, so we provide drop-in shims here
so the outlook_agent.py source can be copied VERBATIM with just its
imports redirected at the top of the file.
"""
from __future__ import annotations

import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """Matches the MiBuddy LangGraph state dict."""

    messages: list
    user_id: str
    final_response: str
    is_canvas_enabled: bool
    intent: str


def get_message_content(msg: Any) -> str:
    if msg is None:
        return ""
    if isinstance(msg, str):
        return msg
    if isinstance(msg, dict):
        return str(msg.get("content") or "")
    return str(getattr(msg, "content", msg) or "")


def get_message_role(msg: Any) -> str:
    if msg is None:
        return ""
    if isinstance(msg, dict):
        return str(
            msg.get("role")
            or ("assistant" if msg.get("sender") == "agent" else msg.get("sender"))
            or "",
        )
    return str(getattr(msg, "role", None) or getattr(msg, "type", None) or "")


class _LLMResult:
    """Mimics MiBuddy's LLM response object; exposes `.text`."""

    def __init__(self, text: str) -> None:
        self.text = text


class AzureAIFoundryLLM:
    """Drop-in replacement for MiBuddy's LLM wrapper.

    Uses agentcore's existing MicroserviceChatModel under the hood so we
    don't need a second Azure OpenAI client. Exposes just `.complete(prompt).text`
    since that's the only method outlook_agent.py calls.
    """

    def __init__(self, _model_name: str = "gpt-5.2") -> None:
        # Model name is ignored — we always use the backend's intent-classifier
        # / smart-router model (same LLM MiBuddy uses for its agent flows).
        self._chat = None

    def _get_chat(self):
        """Build the Azure chat client exactly the same way
        `IntentClassifier._get_model` does — same settings, same class.
        This guarantees the outlook_agent uses the same LLM configuration
        already working in production for intent classification.
        """
        if self._chat is not None:
            return self._chat
        from agentcore.services.deps import get_settings_service
        from langchain_openai import AzureChatOpenAI

        settings = get_settings_service().settings
        model_name = settings.intent_classifier_model_name
        endpoint = settings.mibuddy_endpoint
        api_key = settings.mibuddy_api_key
        api_version = settings.mibuddy_api_version

        if not model_name:
            raise ValueError("Set INTENT_CLASSIFIER_MODEL_NAME in .env")
        if not endpoint or not api_key:
            raise ValueError("Set MIBUDDY_ENDPOINT and MIBUDDY_API_KEY in .env")

        self._chat = AzureChatOpenAI(
            azure_endpoint=endpoint,
            azure_deployment=model_name,
            api_version=api_version,
            api_key=api_key,
            temperature=0.0,
            max_tokens=1500,  # enough for reply/compose drafts
        )
        return self._chat

    def complete(self, prompt: str) -> _LLMResult:
        """Synchronous completion — MiBuddy's contract."""
        from langchain_core.messages import HumanMessage
        try:
            chat = self._get_chat()
            # MicroserviceChatModel is a langchain chat model — use .invoke
            response = chat.invoke([HumanMessage(content=prompt)])
            text = getattr(response, "content", None) or str(response)
            return _LLMResult(str(text).strip())
        except Exception as e:
            logger.error(f"[AzureAIFoundryLLM] complete failed: {e}", exc_info=True)
            return _LLMResult("")
