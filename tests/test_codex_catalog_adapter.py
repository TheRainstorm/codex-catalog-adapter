from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import codex_catalog_adapter as adapter


def source_spec(
    *,
    url: str = "http://127.0.0.1:9/models",
    source_format: str = "openai",
    provider_filter: str | None = None,
) -> adapter.SourceSpec:
    return adapter.SourceSpec(
        source_type="http",
        source_format=source_format,
        url=url,
        command=None,
        cwd=None,
        auth={"type": "none"},
        headers={},
        headers_env={},
        query={},
        forward_client_version=True,
        timeout_seconds=2,
        provider_id_filter=provider_filter,
        max_bytes=1024 * 1024,
    )


def provider_spec(
    *,
    source: adapter.SourceSpec | None = None,
    cache_ttl: float = 60,
    stale: float = 300,
    require_tools: bool = False,
    include_types: set[str] | None = None,
    defaults: dict | None = None,
    overrides: dict | None = None,
    metadata_catalog_file: str | None = None,
    metadata_catalog_required: bool = False,
    prefix: str = "",
    strip_prefix: str = "",
    rename: dict | None = None,
    sort_by: str = "source",
) -> adapter.ProviderSpec:
    return adapter.ProviderSpec(
        provider_id="test",
        source=source or source_spec(),
        cache_ttl_seconds=cache_ttl,
        stale_if_error_seconds=stale,
        failure_backoff_seconds=0,
        model_prefix=prefix,
        strip_model_prefix=strip_prefix,
        rename_models=rename or {},
        include_models=frozenset(),
        exclude_models=frozenset(),
        include_regexes=(),
        exclude_regexes=(),
        include_statuses=None,
        include_types=frozenset(include_types) if include_types else None,
        require_tools=require_tools,
        min_context_window=None,
        sort_by=sort_by,
        priority_start=1,
        defaults=defaults
        or {
            "context_window": 272000,
            "reasoning_levels": ["low", "medium", "high"],
            "default_reasoning_level": "high",
            "effective_context_window_percent": 100,
            "auto_compact_ratio": 0.9,
        },
        model_overrides=overrides or {},
        metadata_catalog_file=metadata_catalog_file,
        metadata_catalog_required=metadata_catalog_required,
    )


class UpstreamHandler(BaseHTTPRequestHandler):
    payload = {"object": "list", "data": []}
    status = 200
    calls = 0
    last_auth: str | None = None

    def do_GET(self) -> None:
        type(self).calls += 1
        type(self).last_auth = self.headers.get("Authorization")
        body = json.dumps(type(self).payload).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        pass


class CatalogTransformTests(unittest.TestCase):
    def test_openai_rich_metadata_and_agent_filter(self) -> None:
        spec = provider_spec(require_tools=True, include_types={"chat"})
        payload = {
            "object": "list",
            "data": [
                {
                    "id": "agent-model",
                    "name": "Agent Model",
                    "type": "chat",
                    "description": "test",
                    "capabilities": {
                        "tools": {"supported": True},
                        "reasoning": {"supported": True, "effort": ["low", "high", "max"]},
                    },
                    "modalities": {"input": ["text", "image/png", "audio/wav", "video/mp4"]},
                    "limit": {"context": 1000000, "output": 100000},
                },
                {
                    "id": "embedding-model",
                    "type": "embedding",
                    "capabilities": {"tools": {"supported": False}},
                    "limit": {"context": 8192},
                },
                {
                    "id": "text-only",
                    "type": "chat",
                    "capabilities": {"tools": {"supported": False}},
                    "limit": {"context": 100000},
                },
            ],
        }
        catalog = adapter.transform_catalog(payload, spec)
        self.assertEqual(1, len(catalog["models"]))
        model = catalog["models"][0]
        self.assertEqual("agent-model", model["slug"])
        self.assertEqual(1000000, model["context_window"])
        self.assertEqual(["text", "image", "audio"], model["input_modalities"])
        self.assertEqual(["low", "high", "max"], [x["effort"] for x in model["supported_reasoning_levels"]])
        self.assertEqual("high", model["default_reasoning_level"])
        self.assertTrue(model["supports_parallel_tool_calls"])

    def test_opencode_v2_variants_and_provider_filter(self) -> None:
        spec = provider_spec(
            source=source_spec(source_format="opencode-v2", provider_filter="opencode-go"),
            require_tools=True,
            include_types={"chat"},
        )
        payload = {
            "location": {"directory": "/tmp"},
            "data": [
                {
                    "modelID": "wanted",
                    "providerID": "opencode-go",
                    "name": "Wanted",
                    "type": "chat",
                    "status": "beta",
                    "capabilities": {"tools": True, "input": ["text", "image"]},
                    "variants": [{"id": "none"}, {"id": "high"}],
                    "limit": {"context": 1048576, "output": 65536},
                },
                {
                    "modelID": "other-provider",
                    "providerID": "other",
                    "type": "chat",
                    "capabilities": {"tools": True},
                    "limit": {"context": 1000},
                },
            ],
        }
        catalog = adapter.transform_catalog(payload, spec)
        self.assertEqual(["wanted"], [m["slug"] for m in catalog["models"]])
        model = catalog["models"][0]
        self.assertEqual(["none", "high"], [x["effort"] for x in model["supported_reasoning_levels"]])
        self.assertEqual("high", model["default_reasoning_level"])
        self.assertEqual(["text", "image"], model["input_modalities"])

    def test_template_catalog_fills_sparse_source_metadata(self) -> None:
        spec = provider_spec()
        payload = {"data": [{"id": "m1"}, {"id": "new-model"}]}
        template = {
            "m1": {
                "slug": "m1",
                "display_name": "Template Name",
                "description": "template description",
                "supported_reasoning_levels": [
                    {"effort": "low", "description": "l"},
                    {"effort": "high", "description": "h"},
                ],
                "default_reasoning_level": "high",
                "context_window": 131072,
                "max_context_window": 131072,
                "auto_compact_token_limit": 100000,
                "model_messages": {"instructions_template": "template instructions"},
                "shell_type": "unified_exec",
            }
        }
        catalog = adapter.transform_catalog(payload, spec, template)
        models = {model["slug"]: model for model in catalog["models"]}
        self.assertEqual("Template Name", models["m1"]["display_name"])
        self.assertEqual(131072, models["m1"]["context_window"])
        self.assertEqual(100000, models["m1"]["auto_compact_token_limit"])
        self.assertEqual("unified_exec", models["m1"]["shell_type"])
        self.assertEqual("template instructions", models["m1"]["model_messages"]["instructions_template"])
        self.assertEqual(272000, models["new-model"]["context_window"])

    def test_live_metadata_wins_over_template_metadata(self) -> None:
        spec = provider_spec()
        payload = {
            "data": [
                {
                    "id": "m1",
                    "name": "Live Name",
                    "description": "live description",
                    "capabilities": {
                        "tools": {"supported": True},
                        "reasoning": {"supported": True, "effort": ["high", "max"]},
                    },
                    "modalities": {"input": ["text", "image/png"]},
                    "limit": {"context": 1000000},
                }
            ]
        }
        template = {
            "m1": {
                "slug": "m1",
                "display_name": "Template Name",
                "context_window": 1000,
                "max_context_window": 1000,
                "supported_reasoning_levels": [{"effort": "low", "description": "l"}],
                "default_reasoning_level": "low",
                "model_messages": {"instructions_template": "template instructions"},
            }
        }
        model = adapter.transform_catalog(payload, spec, template)["models"][0]
        self.assertEqual("Live Name", model["display_name"])
        self.assertEqual("live description", model["description"])
        self.assertEqual(1000000, model["context_window"])
        self.assertEqual(["high", "max"], [x["effort"] for x in model["supported_reasoning_levels"]])
        self.assertEqual(["text", "image"], model["input_modalities"])
        self.assertEqual("template instructions", model["model_messages"]["instructions_template"])

    def test_codex_passthrough_override_and_renumber_priority(self) -> None:
        spec = provider_spec(
            source=source_spec(source_format="codex"),
            prefix="p/",
            strip_prefix="upstream/",
            rename={"renamed": "final"},
            overrides={"p/final": {"display_name": "Override", "context_window": 123456}},
        )
        payload = {
            "models": [
                {
                    "slug": "upstream/renamed",
                    "display_name": "Source",
                    "description": "source desc",
                    "supported_reasoning_levels": [{"effort": "high", "description": "h"}],
                    "default_reasoning_level": "high",
                    "priority": 99,
                    "model_messages": {"instructions_template": "source instructions"},
                    "context_window": 1000,
                    "max_context_window": 1000,
                }
            ]
        }
        catalog = adapter.transform_catalog(payload, spec)
        model = catalog["models"][0]
        self.assertEqual("p/final", model["slug"])
        self.assertEqual("Override", model["display_name"])
        self.assertEqual(123456, model["context_window"])
        self.assertEqual(123456, model["max_context_window"])
        self.assertEqual(1, model["priority"])
        self.assertEqual("source instructions", model["model_messages"]["instructions_template"])

    def test_auto_detects_codex_catalog(self) -> None:
        spec = provider_spec(source=source_spec(source_format="auto"))
        payload = {
            "models": [
                {
                    "slug": "already-codex",
                    "display_name": "Already Codex",
                    "supported_reasoning_levels": [{"effort": "high", "description": "h"}],
                    "default_reasoning_level": "high",
                    "context_window": 4096,
                    "max_context_window": 4096,
                }
            ]
        }
        catalog = adapter.transform_catalog(payload, spec)
        self.assertEqual(["already-codex"], [m["slug"] for m in catalog["models"]])
        self.assertEqual("Already Codex", catalog["models"][0]["display_name"])

    def test_duplicate_transformed_ids_rejected(self) -> None:
        spec = provider_spec(rename={"a": "same", "b": "same"})
        payload = {"data": [{"id": "a"}, {"id": "b"}]}
        with self.assertRaises(adapter.SourceError):
            adapter.transform_catalog(payload, spec)

    def test_unknown_reasoning_toggle_uses_none_and_high(self) -> None:
        spec = provider_spec()
        payload = {
            "data": [
                {
                    "id": "toggle-model",
                    "capabilities": {
                        "tools": {"supported": True},
                        "reasoning": {"supported": True, "toggle": True},
                    },
                    "limit": {"context": 1000},
                }
            ]
        }
        model = adapter.transform_catalog(payload, spec)["models"][0]
        self.assertEqual(["none", "high"], [x["effort"] for x in model["supported_reasoning_levels"]])


class CacheAndHTTPTests(unittest.TestCase):
    def setUp(self) -> None:
        UpstreamHandler.payload = {"data": [{"id": "m1", "limit": {"context": 1000}}]}
        UpstreamHandler.status = 200
        UpstreamHandler.calls = 0
        UpstreamHandler.last_auth = None
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()

    def tearDown(self) -> None:
        self.upstream.shutdown()
        self.upstream.server_close()
        self.upstream_thread.join(timeout=2)

    def test_ttl_cache_and_stale_fallback(self) -> None:
        host, port = self.upstream.server_address[:2]
        spec = provider_spec(
            source=source_spec(url=f"http://{host}:{port}/models"),
            cache_ttl=0,
            stale=300,
        )
        runtime = adapter.ProviderRuntime(spec)
        first, metadata = runtime.get("0.1")
        self.assertEqual(1, len(first["models"]))
        self.assertFalse(metadata["stale"])
        self.assertEqual(1, UpstreamHandler.calls)

        UpstreamHandler.status = 500
        second, metadata = runtime.get("0.1")
        self.assertEqual(1, len(second["models"]))
        self.assertTrue(metadata["stale"])
        self.assertIn("HTTP 500", metadata["last_error"])

    def test_stale_fallback_can_be_disabled(self) -> None:
        host, port = self.upstream.server_address[:2]
        spec = provider_spec(
            source=source_spec(url=f"http://{host}:{port}/models"),
            cache_ttl=0,
            stale=0,
        )
        runtime = adapter.ProviderRuntime(spec)
        runtime.get("0.1")
        UpstreamHandler.status = 500
        with self.assertRaises(adapter.SourceError):
            runtime.get("0.1")

    def test_cold_failure_is_an_error(self) -> None:
        host, port = self.upstream.server_address[:2]
        UpstreamHandler.status = 500
        spec = provider_spec(source=source_spec(url=f"http://{host}:{port}/models"))
        runtime = adapter.ProviderRuntime(spec)
        with self.assertRaises(adapter.SourceError):
            runtime.get("0.1")

    def test_bearer_auth_from_env(self) -> None:
        with mock.patch.dict("os.environ", {"TEST_CATALOG_TOKEN": "secret-value"}):
            headers = adapter.build_source_headers(
                {
                    "auth": {"type": "bearer", "token_env": "TEST_CATALOG_TOKEN"},
                    "headers": {},
                    "headers_env": {},
                }
            )
        self.assertEqual("Bearer secret-value", headers["Authorization"])

    def test_command_source(self) -> None:
        script = "import json; print(json.dumps({\"data\": [{\"id\": \"cmd-model\", \"limit\": {\"context\": 2048}}]}))"
        source = adapter.SourceSpec(
            source_type="command",
            source_format="openai",
            url=None,
            command=(sys.executable, "-c", script),
            cwd=None,
            auth={"type": "none"},
            headers={},
            headers_env={},
            query={},
            forward_client_version=True,
            timeout_seconds=5,
            provider_id_filter=None,
            max_bytes=1024 * 1024,
        )
        payload = adapter.fetch_payload(provider_spec(source=source), "0.177.3")
        catalog = adapter.transform_catalog(payload, provider_spec(source=source))
        self.assertEqual(["cmd-model"], [m["slug"] for m in catalog["models"]])

    def test_adapter_http_routes(self) -> None:
        host, port = self.upstream.server_address[:2]
        spec = provider_spec(source=source_spec(url=f"http://{host}:{port}/models"))
        config = adapter.AdapterConfig(
            host="127.0.0.1",
            port=0,
            providers={"test": spec},
            max_source_bytes=1024 * 1024,
        )
        service = adapter.CatalogService(config)
        server = adapter.AdapterHTTPServer(("127.0.0.1", 0), adapter.RequestHandler)
        server.catalog_service = service
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            adapter_host, adapter_port = server.server_address[:2]
            base = f"http://{adapter_host}:{adapter_port}"
            with urllib.request.urlopen(f"{base}/healthz", timeout=3) as response:
                health = json.load(response)
            self.assertEqual("ok", health["status"])
            with urllib.request.urlopen(
                f"{base}/v1/test/codex/models?client_version=0.177.3", timeout=3
            ) as response:
                catalog = json.load(response)
                stale_header = response.headers["X-Codex-Catalog-Stale"]
            self.assertEqual(["m1"], [m["slug"] for m in catalog["models"]])
            self.assertEqual("false", stale_header)
            with urllib.request.urlopen(f"{base}/healthz", timeout=3) as response:
                health = json.load(response)
            self.assertEqual("ok", health["status"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_parse_config(self) -> None:
        config = {
            "listen_host": "127.0.0.1",
            "listen_port": 3490,
            "providers": {
                "demo": {
                    "source": {
                        "type": "http",
                        "url": "http://127.0.0.1:1/models",
                        "format": "auto",
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            parsed = adapter.parse_config(path)
        self.assertEqual(3490, parsed.port)
        self.assertIn("demo", parsed.providers)

    def test_export_single_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            out_path = Path(temp_dir) / "out" / "catalog.json"
            config_path.write_text(
                json.dumps(
                    {
                        "listen_host": "127.0.0.1",
                        "listen_port": 3490,
                        "providers": {
                            "demo": {
                                "source": {
                                    "type": "command",
                                    "command": [
                                        sys.executable,
                                        "-c",
                                        "import json; print(json.dumps({'data': [{'id': 'export-model'}]}))",
                                    ],
                                    "format": "openai",
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            code = adapter.main(
                ["--config", str(config_path), "--export", "demo", "--export-path", str(out_path)]
            )
            self.assertEqual(0, code)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(["export-model"], [m["slug"] for m in written["models"]])

    def test_export_all(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            out_path = Path(temp_dir) / "all.json"
            script = "import json; print(json.dumps({'data': [{'id': 'all-model'}]}))"
            config_path.write_text(
                json.dumps(
                    {
                        "listen_host": "127.0.0.1",
                        "listen_port": 3490,
                        "providers": {
                            "demo-a": {
                                "source": {"type": "command", "command": [sys.executable, "-c", script], "format": "openai"}
                            },
                            "demo-b": {
                                "source": {"type": "command", "command": [sys.executable, "-c", script], "format": "openai"}
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            code = adapter.main(
                ["--config", str(config_path), "--export", "all", "--export-path", str(out_path)]
            )
            self.assertEqual(0, code)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual({"demo-a", "demo-b"}, set(written))
            self.assertEqual(["all-model"], [m["slug"] for m in written["demo-a"]["models"]])

    def test_export_unknown_provider_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            script = "import json; print(json.dumps({'data': [{'id': 'm'}]}))"
            config_path.write_text(
                json.dumps(
                    {
                        "listen_host": "127.0.0.1",
                        "listen_port": 3490,
                        "providers": {
                            "demo-a": {
                                "source": {"type": "command", "command": [sys.executable, "-c", script], "format": "openai"}
                            },
                            "demo-b": {
                                "source": {"type": "command", "command": [sys.executable, "-c", script], "format": "openai"}
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            code = adapter.main(["--config", str(config_path), "--export", "nope"])
            self.assertEqual(2, code)

    def test_minimal_provider_shorthand_uses_defaults(self) -> None:
        config = {
            "providers": {
                "opencode-go": {
                    "url": "http://127.0.0.1:9/models",
                    "token_env": "TEST_TOKEN",
                }
            }
        }
        parsed = adapter.parse_config_dict(config)
        spec = parsed.providers["opencode-go"]
        self.assertEqual("http://127.0.0.1:9/models", spec.source.url)
        self.assertEqual("auto", spec.source.source_format)
        self.assertEqual({"type": "bearer", "token_env": "TEST_TOKEN"}, spec.source.auth)
        self.assertEqual(frozenset({"chat"}), spec.include_types)
        self.assertEqual(frozenset({"active", "beta"}), spec.include_statuses)
        self.assertFalse(spec.require_tools)
        self.assertEqual("source", spec.sort_by)

    def test_minimal_top_level_config(self) -> None:
        parsed = adapter.parse_config_dict(
            {"url": "http://127.0.0.1:9/models", "token": "secret"}
        )
        spec = parsed.providers["default"]
        self.assertEqual("http://127.0.0.1:9/models", spec.source.url)
        self.assertEqual({"type": "bearer", "token": "secret"}, spec.source.auth)

    def test_minimal_config_applies_builtin_metadata_and_filters(self) -> None:
        parsed = adapter.parse_config_dict({"url": "http://127.0.0.1:9/models"})
        spec = parsed.providers["default"]
        payload = {
            "data": [
                {"id": "chat-model", "type": "chat"},
                {"id": "embed-model", "type": "embedding"},
            ]
        }
        catalog = adapter.transform_catalog(payload, spec)
        self.assertEqual(["chat-model"], [m["slug"] for m in catalog["models"]])
        model = catalog["models"][0]
        self.assertEqual(272000, model["context_window"])
        self.assertEqual(100, model["effective_context_window_percent"])
        self.assertEqual(int(272000 * 0.9), model["auto_compact_token_limit"])
        self.assertEqual(
            ["low", "medium", "high"],
            [entry["effort"] for entry in model["supported_reasoning_levels"]],
        )
        self.assertEqual("high", model["default_reasoning_level"])

    def test_cli_url_token_export_without_config(self) -> None:
        host, port = self.upstream.server_address[:2]
        UpstreamHandler.payload = {
            "data": [
                {
                    "id": "chat-model",
                    "type": "chat",
                    "capabilities": {"tools": {"supported": True}},
                },
                {"id": "embed-model", "type": "embedding"},
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            out_path = Path(temp_dir) / "out.json"
            with mock.patch.dict("os.environ", {"TEST_CATALOG_TOKEN": "secret-value"}):
                code = adapter.main(
                    [
                        "--url",
                        f"http://{host}:{port}/v1/models",
                        "--token-env",
                        "TEST_CATALOG_TOKEN",
                        "--export",
                        str(out_path),
                    ]
                )
            self.assertEqual(0, code)
            written = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(["chat-model"], [m["slug"] for m in written["models"]])
        self.assertEqual("Bearer secret-value", UpstreamHandler.last_auth)

    def test_cli_url_and_config_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps({"url": "http://127.0.0.1:9/models"}), encoding="utf-8"
            )
            code = adapter.main(
                [
                    "--config",
                    str(config_path),
                    "--url",
                    "http://127.0.0.1:9/models",
                ]
            )
        self.assertEqual(2, code)

    def test_inline_options_require_url(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps({"url": "http://127.0.0.1:9/models"}), encoding="utf-8"
            )
            code = adapter.main(["--config", str(config_path), "--token", "secret"])
        self.assertEqual(2, code)

    def test_export_output_path_with_single_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            script = "import json; print(json.dumps({'data': [{'id': 'path-model'}]}))"
            config_path = Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "providers": {
                            "demo": {
                                "command": [sys.executable, "-c", script],
                                "format": "openai",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            out_path = Path(temp_dir) / "nested" / "out.json"
            code = adapter.main(["--config", str(config_path), "--export", str(out_path)])
            self.assertEqual(0, code)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(["path-model"], [m["slug"] for m in written["models"]])

    def test_export_provider_default_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.json"
            cwd = Path(temp_dir) / "cwd"
            cwd.mkdir()
            config_path.write_text(
                json.dumps(
                    {
                        "listen_host": "127.0.0.1",
                        "listen_port": 3490,
                        "providers": {
                            "demo": {
                                "source": {
                                    "type": "command",
                                    "command": [
                                        sys.executable,
                                        "-c",
                                        "import json; print(json.dumps({'data': [{'id': 'default-path-model'}]}))",
                                    ],
                                    "format": "openai",
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            old_cwd = Path.cwd()
            try:
                import os

                os.chdir(cwd)
                code = adapter.main(["--config", str(config_path), "--export", "demo"])
            finally:
                os.chdir(old_cwd)
            self.assertEqual(0, code)
            written = json.loads((cwd / "codex-catalog-demo.json").read_text(encoding="utf-8"))
            self.assertEqual(["default-path-model"], [m["slug"] for m in written["models"]])


if __name__ == "__main__":
    unittest.main()
