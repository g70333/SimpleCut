"""Les modèles de l'assistant : Claude, par Internet, ou un modèle local servi par Ollama."""

from __future__ import annotations

import importlib.util
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..core.model import ProjectError
from .tools import TOOLS

PACKAGES = ("anthropic>=2.25,<3", "keyring>=25,<26")
OLLAMA = "http://127.0.0.1:11434"
LOCAL = "qwen3.5:9b"  # tient dans 12 Go de mémoire graphique, avec la place du montage
_CONTEXT = 32_768  # Ollama s'en tient sinon à quelques milliers de mots, et oublie la consigne


@dataclass(frozen=True, slots=True)
class Offer:
    label: str
    prices: tuple[float, float, float, float]  # dollars par million : lu, écrit, cache lu, mis


# Prix publics de décembre 2026. Ils ne servent qu'à afficher un ordre de grandeur.
CLAUDE = {
    "claude-opus-5-6": Offer("Opus 5.6, le plus capable", (4, 20, 0.2, 5)),
    "claude-sonnet-5-6": Offer("Sonnet 5.6, moitié moins cher", (2, 10, 0.1, 2.5)),
}


@dataclass(slots=True)
class Call:
    name: str
    values: Any
    id: str = ""


@dataclass(slots=True)
class Turn:
    """Une réponse du modèle. `messages` : ce qu'il faut ajouter à l'historique."""

    calls: list[Call]
    message: dict
    cost: float = 0.0
    again: bool = False  # réponse en pause, à relancer telle quelle


@dataclass(slots=True)
class Claude:
    model: str
    key: str
    system: str
    client: Any = field(default=None)

    def _connect(self):
        if self.client is None:
            import anthropic

            self.client = anthropic.Anthropic(api_key=self.key or None)
        return self.client

    def user(self, context: str, text: str) -> dict:
        parts = [{"type": "text", "text": part} for part in (context, text)]
        return {"role": "user", "content": parts}

    def results(self, answers: list[tuple[Call, str, bool]]) -> list[dict]:
        blocks = [
            {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": not good}
            for call, text, good in answers
        ]
        return [{"role": "user", "content": blocks}]

    def ask(self, messages: list[dict], say: Callable[[str], None]) -> Turn:
        import anthropic

        tools = [
            {
                "name": tool.name,
                "description": tool.help,
                "input_schema": tool.schema,
                "eager_input_streaming": True,
            }
            for tool in TOOLS.values()
        ]
        try:
            with self._connect().beta.messages.stream(
                model=self.model,
                max_tokens=64_000,
                system=self.system,
                tools=tools,
                messages=messages,
                cache_control={"type": "ephemeral"},
                output_config={"effort": "medium"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                for event in stream:
                    if event.type == "text":
                        say(event.text)
                answer = stream.get_final_message()
        except ValueError as error:
            raise ProjectError("Réponse illisible du modèle. Relancer la demande.") from error
        except anthropic.AuthenticationError as error:
            raise ProjectError("Clé API refusée. La vérifier dans les réglages.") from error
        except anthropic.PermissionDeniedError as error:
            raise ProjectError("Cette clé API n'a pas accès à ce modèle.") from error
        except anthropic.RateLimitError as error:
            raise ProjectError("Limite d'utilisation atteinte. Réessayer plus tard.") from error
        except anthropic.APIStatusError as error:
            raise ProjectError(f"Le service a répondu : {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise ProjectError("Connexion à Claude impossible.") from error
        if answer.stop_reason == "refusal":
            raise ProjectError("Le modèle a refusé cette demande.")
        if answer.stop_reason == "max_tokens":
            raise ProjectError("Réponse trop longue. Découper la demande.")
        if answer.stop_reason not in ("end_turn", "tool_use", "pause_turn", "stop_sequence"):
            raise ProjectError(f"Réponse interrompue : {answer.stop_reason}")
        calls = [Call(b.name, b.input, b.id) for b in answer.content if b.type == "tool_use"]
        # L'historique est renvoyé tel quel : les réflexions du modèle ne valent qu'inchangées.
        message = {"role": "assistant", "content": answer.to_dict(mode="json")["content"]}
        return Turn(
            calls if answer.stop_reason == "tool_use" else [],
            message,
            self._cost(answer.usage),
            answer.stop_reason == "pause_turn",
        )

    def _cost(self, usage) -> float:
        amounts = (
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_input_tokens or 0,
            usage.cache_creation_input_tokens or 0,
        )
        prices = CLAUDE[self.model].prices
        return sum(a * p for a, p in zip(amounts, prices, strict=True)) / 1e6


# Pas de proxy : le serveur est sur cette machine.
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _lines(path: str, body: dict | None = None, timeout: float = 600) -> Iterator[dict]:
    """Messages JSON d'Ollama, un par ligne."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        OLLAMA + path, data, {"Content-Type": "application/json"} if data else {}
    )
    try:
        with _open(request, timeout=timeout) as answer:
            for line in answer:
                if line.strip():
                    message = json.loads(line)
                    if "error" in message:
                        raise ProjectError(f"Ollama : {message['error']}")
                    yield message
    except urllib.error.HTTPError as error:
        try:
            text = json.loads(error.read())["error"]
        except (ValueError, KeyError, TypeError):
            text = str(error)
        raise ProjectError(f"Ollama : {text}") from error
    except ProjectError:
        raise
    except (OSError, ValueError) as error:
        raise ProjectError(
            "Ollama ne répond pas. Vérifier qu'il est installé et ouvert."
        ) from error


def local_models() -> list[str]:
    """Modèles déjà téléchargés dans Ollama."""
    return [m["name"] for part in _lines("/api/tags", timeout=3) for m in part.get("models", [])]


def pull(model: str, progress: Callable[[int, int], None]) -> None:
    """Télécharge un modèle par Ollama, qui reprend là où il s'était arrêté."""
    for part in _lines("/api/pull", {"model": model}):
        if part.get("total"):
            progress(part.get("completed", 0), part["total"])


@dataclass(slots=True)
class Local:
    model: str
    system: str

    def user(self, context: str, text: str) -> dict:
        return {"role": "user", "content": f"{context}\n\n{text}"}

    def results(self, answers: list[tuple[Call, str, bool]]) -> list[dict]:
        return [
            {
                "role": "tool",
                "tool_name": call.name,
                "content": text if good else f"Erreur : {text}",
            }
            for call, text, good in answers
        ]

    def ask(self, messages: list[dict], say: Callable[[str], None]) -> Turn:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.help,
                    "parameters": tool.schema,
                },
            }
            for tool in TOOLS.values()
        ]
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system}, *messages],
            "tools": tools,
            "options": {"num_ctx": _CONTEXT},
        }
        text, thought, found, last = [], [], [], {}
        for part in _lines("/api/chat", body):
            last, message = part, part.get("message", {})
            if message.get("content"):
                text.append(message["content"])
                say(message["content"])
            thought.append(message.get("thinking") or "")
            found += message.get("tool_calls") or []
        if last.get("done_reason") == "length":
            raise ProjectError("Le modèle local a manqué de place. Commencer une autre discussion.")
        answer = {"role": "assistant", "content": "".join(text)}
        if any(thought):
            answer["thinking"] = "".join(thought)
        if found:
            answer["tool_calls"] = found
        return Turn(
            [Call(c["function"]["name"], c["function"].get("arguments") or {}) for c in found],
            answer,
        )


def installed() -> bool:
    return all(importlib.util.find_spec(name) for name in ("anthropic", "keyring"))
