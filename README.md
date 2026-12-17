# Codex 模型目录适配器

把模型列表接口（OpenAI 兼容 `/v1/models`、OpenCode V2、已有 Codex catalog）转换成 Codex 的 `model_catalog_url` 目录格式。只依赖 Python 3.10+ 标准库。

## 快速使用

### 一次性导出（无需配置文件）

```bash
# token 从环境变量读取（推荐）
python3 codex_catalog_adapter.py \
  --url https://opencode.ai/inference/go/openai/v1/models \
  --token-env OPENCODE_GO_API_KEY \
  --export ~/.codex/opencode-go-catalog.json

# 或直接传 token
python3 codex_catalog_adapter.py \
  --url https://opencode.ai/inference/go/openai/v1/models \
  --token '<token>' \
  --export ~/.codex/opencode-go-catalog.json
```

`--export all` 导出全部 provider；默认 provider ID 为 `default`，可用 `--provider-id opencode-go` 指定。

导出文件可以直接作为 Codex 的静态模型目录：在 profile 顶层把 `model_catalog_json` 指向该文件（替换掉原来的 `model_catalog_url` 或旧 catalog 路径），不需要运行服务：

```toml
model_catalog_json = "~/.codex/opencode-go-catalog.json"
```

如果 profile 里已有 `model_catalog_url`，需删除，二者二选一。

### 配置文件（服务模式）

最小配置只需 URL 和 token 环境变量，写入 `~/.config/codex-catalog-adapter/config.json`：

```json
{
  "providers": {
    "opencode-go": {
      "url": "https://opencode.ai/inference/go/openai/v1/models",
      "token_env": "OPENCODE_GO_API_KEY"
    }
  }
}
```

- token 也可以用 `token`（直接写值）或 `token_file`（文件路径）。
- 监听地址默认 `127.0.0.1:3490`，可在顶层加 `listen_host` / `listen_port`，或用 `--host` / `--port` 覆盖。
- 默认过滤 `chat` 类型、`active`/`beta` 状态；上游声明了上下文、reasoning 等元数据则以上游为准，缺失时用内置默认值（上下文 272000，reasoning `low`/`medium`/`high`）。高级配置（`source`、过滤、ID 变换、`defaults`、`model_overrides`）通常不需要。

### 接入 Codex

在 Codex profile（如 `~/.codex/opencode.config.toml`）中：

```toml
[model_providers.opencode]
name = "OpenCode Go"
model_catalog_url = "http://127.0.0.1:3490/v1/opencode-go/codex/models"
```

## 安装为 systemd 用户服务

```bash
# 1. 配置和 token
mkdir -p ~/.config/codex-catalog-adapter
install -m 600 config.example.json ~/.config/codex-catalog-adapter/config.json

# 写入 ~/.config/codex-catalog-adapter/env：
# OPENCODE_GO_API_KEY=...
chmod 600 ~/.config/codex-catalog-adapter/env

# 2. 安装并启动（unit 默认指向 ~/Repo/codex-catalog-adapter）
install -m 644 codex-catalog-adapter.service ~/.config/systemd/user/codex-catalog-adapter.service
systemctl --user daemon-reload
systemctl --user enable --now codex-catalog-adapter.service

# 3. 检查
curl -fsS http://127.0.0.1:3490/healthz
journalctl --user -u codex-catalog-adapter.service -f
```

仓库不在 `~/Repo/codex-catalog-adapter` 时，修改 unit 中的 `ExecStart` 和 `Documentation` 路径。修改代码或配置后执行 `systemctl --user restart codex-catalog-adapter.service`。

## 接口

| 接口 | 说明 |
| --- | --- |
| `GET /healthz` | 健康检查 |
| `GET /v1/providers` | provider 列表 |
| `GET /v1/<provider>/codex/models` | Codex 模型目录 |
| `POST /v1/<provider>/refresh` | 强制刷新缓存 |

其他命令行选项：`--check`、`--print-provider <id>`、`--export [<provider|all|path>]`、`--export-path <path>`、`--host`、`--port`、`--verbose`。

## 测试

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

## 安全提示

服务本身不做认证，仅适合本机或可信局域网。监听 LAN 地址或 `0.0.0.0` 后同网段可无认证访问，不要暴露到公网。不要把 token 或 `~/.config/codex-catalog-adapter/env` 提交到仓库。
