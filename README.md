# Ollama→DeepSeek Proxy (FastAPI)

A drop-in proxy that mimics **Ollama's HTTP API** while routing inference to **DeepSeek Cloud**. It supports streaming and non-streaming for `/api/generate` and `/api/chat`, plus `/api/tags`, `/api/show`, `/api/embeddings`, and simulated `/api/pull`, `/api/push`, `/api/create` endpoints with Ollama-style newline-delimited JSON progress.

> Status: alpha. Covers the common request/response fields used by Open WebUI and curl. Extend model details as needed.

## Quick start

Install dependencies first.

**Linux/macOS**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DEEPSEEK_API_KEY=sk_yourkey
python app.py  # listens on :11434
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk_yourkey"
python app.py  # listens on :11434
```

Docker:

```bash
docker build -t ollama-deepseek-proxy .
docker run -e DEEPSEEK_API_KEY=$DEEPSEEK_API_KEY -p 11434:11434 ollama-deepseek-proxy
```



## Endpoints

- `GET /api/version` – returns `{ "version": "<string>" }`
- `POST /api/generate` – body `{model, prompt, system?, stream?}`
- `POST /api/chat` – body `{model, messages:[{role,content}], stream?}`
- `GET /api/tags` – virtual local model list
- `POST /api/show` – body `{name}`
- `POST /api/embeddings` – body `{model, prompt|input}` (calls `DEEPSEEK_EMBED_PATH`); returns 501 if upstream lacks embeddings
- `POST /api/pull` – NDJSON progress; registers the tag locally
- `POST /api/push` – NDJSON progress (simulated)
- `POST /api/create` – NDJSON progress; creates a local alias that proxies to a DeepSeek upstream model

### Streaming

Responses use **newline-delimited JSON (NDJSON)** just like Ollama. Example:

```bash
curl -s -N http://localhost:11434/api/generate \
  -H 'content-type: application/json' \
  -d '{"model":"llama3","prompt":"Hello","stream":true}' | jq -c .
```

### Compatibility notes

- `num_predict` maps to `max_tokens`
- `temperature`, `top_p`, and `stop` pass through
- `format: "json"` maps to OpenAI-style `response_format: {type: "json_object"}`
- Unknown paths return Ollama-style `{error, code}`

## Tests

Install dev deps and run tests:

```bash
python -m venv .venv && . .venv/bin/activate
pip install fastapi httpx uvicorn pytest pytest-asyncio respx
pytest -q
```

## Troubleshooting

- `401 Missing DEEPSEEK_API_KEY` – set your API key in the environment
- `404 Model 'name' not found` – add a mapping in `MODEL_MAP` or create an alias via `/api/create`
- Embeddings return 501 – set `DEEPSEEK_EMBED_PATH` to a valid upstream or skip embeddings

## Performance

This proxy is async and uses `httpx` streaming. It adds minimal overhead. Use a local runtime or co-locate near DeepSeek for the best latency.

```Powershell
[System.Environment]::SetEnvironmentVariable('DEEPSEEK_API_KEY', 'sk-d79bfab8eef64b1d9697cae54cfbadd0', 'Machine')
python app.py