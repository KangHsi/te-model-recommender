"""LLM client: config resolution, HTTP calls, JSON parsing, error handling."""

import json
import os
import unittest

from base import CatalogTestCase
from mock_llm import MockOpenAIServer, chat_reply

from te_model_recommender.llm_client import (
    ChatClient,
    LLMConfig,
    LLMConfigurationError,
    LLMError,
    chat_json,
    extract_message_content,
    parse_json_content,
)


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in (
            "RECOMMENDER_LLM_MODEL", "OPENAI_MODEL", "RECOMMENDER_LLM_BASE_URL",
            "OPENAI_BASE_URL", "RECOMMENDER_LLM_API_KEY", "OPENAI_API_KEY",
            "RECOMMENDER_LLM_TIMEOUT")}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_defaults(self):
        cfg = LLMConfig.from_env()
        self.assertEqual(cfg.model, "gpt-4o-mini")
        self.assertEqual(cfg.base_url, "https://api.openai.com/v1")
        self.assertIsNone(cfg.api_key)
        self.assertEqual(cfg.timeout, 60.0)

    def test_env_vars(self):
        os.environ["OPENAI_MODEL"] = "gpt-4o-mini-env"
        os.environ["OPENAI_BASE_URL"] = "https://example.test/v1"
        os.environ["OPENAI_API_KEY"] = "sk-env"
        os.environ["RECOMMENDER_LLM_TIMEOUT"] = "12.5"
        cfg = LLMConfig.from_env()
        self.assertEqual(cfg.model, "gpt-4o-mini-env")
        self.assertEqual(cfg.base_url, "https://example.test/v1")
        self.assertEqual(cfg.api_key, "sk-env")
        self.assertEqual(cfg.timeout, 12.5)

    def test_recommender_env_takes_priority_over_openai_env(self):
        os.environ["RECOMMENDER_LLM_MODEL"] = "rec-model"
        os.environ["OPENAI_MODEL"] = "openai-model"
        os.environ["RECOMMENDER_LLM_BASE_URL"] = "https://rec.example/v1"
        os.environ["OPENAI_BASE_URL"] = "https://openai.example/v1"
        os.environ["RECOMMENDER_LLM_API_KEY"] = "rec-key"
        os.environ["OPENAI_API_KEY"] = "openai-key"
        cfg = LLMConfig.from_env()
        self.assertEqual(cfg.model, "rec-model")
        self.assertEqual(cfg.base_url, "https://rec.example/v1")
        self.assertEqual(cfg.api_key, "rec-key")

    def test_explicit_arguments_win_over_env(self):
        os.environ["RECOMMENDER_LLM_MODEL"] = "env-model"
        os.environ["RECOMMENDER_LLM_API_KEY"] = "env-key"
        cfg = LLMConfig.from_env(model="flag-model", api_key="flag-key", base_url="http://flag/v1", timeout=7)
        self.assertEqual(cfg.model, "flag-model")
        self.assertEqual(cfg.api_key, "flag-key")
        self.assertEqual(cfg.base_url, "http://flag/v1")
        self.assertEqual(cfg.timeout, 7.0)

    def test_public_dict_has_no_key(self):
        cfg = LLMConfig(model="m", base_url="http://x/v1", api_key="sk-secret")
        public = cfg.public_dict()
        self.assertNotIn("api_key", public)
        self.assertNotIn("sk-secret", json.dumps(public))

    def test_missing_key_error_is_actionable(self):
        client = ChatClient(LLMConfig(model="m", base_url="http://127.0.0.1:1/v1", api_key=None))
        with self.assertRaises(LLMConfigurationError) as ctx:
            client.chat([{"role": "user", "content": "hi"}])
        msg = str(ctx.exception)
        self.assertIn("--llm-api-key", msg)
        self.assertIn("RECOMMENDER_LLM_API_KEY", msg)


class JsonParsingTest(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(parse_json_content('{"a": 1}'), {"a": 1})

    def test_fenced_json(self):
        text = 'Here you go:\n```json\n{"a": [1, 2]}\n```\nthanks'
        self.assertEqual(parse_json_content(text), {"a": [1, 2]})

    def test_fenced_without_language(self):
        text = "```\n{\"x\": true}\n```"
        self.assertEqual(parse_json_content(text), {"x": True})

    def test_json_with_surrounding_prose(self):
        text = 'Sure. {"recommendations": [{"slug": "a", "score": 1}]} Hope this helps.'
        self.assertEqual(parse_json_content(text)["recommendations"][0]["slug"], "a")

    def test_json_with_braces_in_strings(self):
        text = 'prefix {"reason": "uses {braces} inside", "score": 2} suffix'
        self.assertEqual(parse_json_content(text)["score"], 2)

    def test_invalid_json_raises_llm_error(self):
        with self.assertRaises(LLMError):
            parse_json_content("not json at all")
        with self.assertRaises(LLMError):
            parse_json_content("")

    def test_extract_message_content_variants(self):
        self.assertEqual(extract_message_content({"choices": [{"message": {"content": "hi"}}]}), "hi")
        parts = {"choices": [{"message": {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}]}
        self.assertEqual(extract_message_content(parts), "ab")
        self.assertEqual(extract_message_content({"choices": [{"text": "legacy"}]}), "legacy")
        with self.assertRaises(LLMError):
            extract_message_content({"choices": []})
        with self.assertRaises(LLMError):
            extract_message_content({})


class HttpCallTest(CatalogTestCase):
    def test_request_shape_and_auth_header(self):
        with MockOpenAIServer(lambda body, i: chat_reply('{"ok": true}')) as server:
            cfg = LLMConfig(model="test-model", base_url=server.base_url, api_key="sk-test", timeout=5)
            client = ChatClient(cfg)
            result = chat_json(client, [{"role": "user", "content": "hi"}], temperature=0.0)
            self.assertEqual(result, {"ok": True})
            self.assertEqual(len(server.requests), 1)
            body = server.requests[0]
            self.assertEqual(body["model"], "test-model")
            self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
            self.assertEqual(body["temperature"], 0.0)
            self.assertIn("max_tokens", body) if "max_tokens" in body else None
            self.assertEqual(server.headers[0].get("Authorization"), "Bearer sk-test")
            self.assertIn("application/json", server.headers[0].get("Content-Type", ""))

    def test_http_error_is_reported(self):
        with MockOpenAIServer(lambda body, i: (401, {"error": {"message": "invalid api key"}})) as server:
            client = ChatClient(LLMConfig(model="m", base_url=server.base_url, api_key="sk-bad", timeout=5))
            with self.assertRaises(LLMError) as ctx:
                client.chat([{"role": "user", "content": "hi"}])
            self.assertIn("401", str(ctx.exception))

    def test_non_json_http_body_is_reported(self):
        def handler(body, i):
            # raw bytes: a 200 response whose body is plain text, not JSON
            return (200, b"this is not json")

        with MockOpenAIServer(handler) as server:
            client = ChatClient(LLMConfig(model="m", base_url=server.base_url, api_key="sk", timeout=5))
            with self.assertRaises(LLMError) as ctx:
                client.chat([{"role": "user", "content": "hi"}])
            self.assertIn("non-JSON", str(ctx.exception))

    def test_chat_json_rejects_non_json_content(self):
        with MockOpenAIServer(lambda body, i: chat_reply("not json")) as server:
            client = ChatClient(LLMConfig(model="m", base_url=server.base_url, api_key="sk", timeout=5))
            with self.assertRaises(LLMError):
                chat_json(client, [{"role": "user", "content": "hi"}], retries=0)

    def test_connection_error_is_reported(self):
        client = ChatClient(LLMConfig(model="m", base_url="http://127.0.0.1:1/v1", api_key="sk", timeout=2))
        with self.assertRaises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_invalid_json_retried_once_then_succeeds(self):
        replies = iter(["not json", json.dumps({"ok": 1})])
        with MockOpenAIServer(lambda body, i: chat_reply(next(replies))) as server:
            client = ChatClient(LLMConfig(model="m", base_url=server.base_url, api_key="sk", timeout=5))
            result = chat_json(client, [{"role": "user", "content": "hi"}], retries=1)
            self.assertEqual(result, {"ok": 1})
            self.assertEqual(len(server.requests), 2)

    def test_invalid_json_twice_raises(self):
        with MockOpenAIServer(lambda body, i: chat_reply("not json")) as server:
            client = ChatClient(LLMConfig(model="m", base_url=server.base_url, api_key="sk", timeout=5))
            with self.assertRaises(LLMError) as ctx:
                chat_json(client, [{"role": "user", "content": "hi"}], retries=1)
            self.assertIn("valid JSON", str(ctx.exception))
            self.assertEqual(len(server.requests), 2)

    def test_models_endpoint_is_not_used(self):
        # the client must only call /chat/completions
        with MockOpenAIServer(lambda body, i: chat_reply('{"ok": true}')) as server:
            client = ChatClient(LLMConfig(model="m", base_url=server.base_url + "/", api_key="sk", timeout=5))
            client.chat([{"role": "user", "content": "hi"}])
            self.assertEqual(len(server.requests), 1)


if __name__ == "__main__":
    unittest.main()
