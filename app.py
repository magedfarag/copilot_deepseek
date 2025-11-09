import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

APP_NAME = "ollama-deepseek-proxy"
VERSION = "0.11.4"

# ---- Environment / Config ----
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_CHAT_PATH = os.getenv("DEEPSEEK_CHAT_PATH", "/chat/completions")
DEEPSEEK_EMBED_PATH = os.getenv("DEEPSEEK_EMBED_PATH", "/embeddings")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "600"))

# For /api/version to report the latest official Ollama release
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
OLLAMA_VERSION_CACHE_TTL = int(os.getenv("OLLAMA_VERSION_CACHE_TTL", "3600"))  # seconds
OLLAMA_VERSION_FALLBACK = os.getenv("OLLAMA_VERSION_FALLBACK", "0.0.0")

# Virtual model registry (acts like Ollama local models)
# Seed with common mappings; extend via /api/create and /api/pull simulations
MODEL_MAP: Dict[str, str] = {
    "Llama-3.2": "deepseek-chat",
    # expose only Llama-3.2 to clients; backend routes to DeepSeek
}
VIRTUAL_MODELS: Dict[str, Dict[str, Any]] = {
    "Llama-3.2:latest": {
        "name": "Llama-3.2:latest",
        "model": "Llama-3.2:latest",
        "modified_at": "2025-08-09T16:41:25.0767352+03:00",
        "size": 3152479391,
        "digest": "3ca8c2865ce91b6be853a25e56edfefa4f473db55a391611989b753ecf0fa419",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "phi3",
            "families": ["phi3"],
            "parameter_size": "3.8B",
            "quantization_level": "Q4_K_M"
        },
        "expires_at": None,
        "upstream_model": MODEL_MAP.get("Llama-3.2", "deepseek-chat")
    }
}

# ---- /api/show payload builder ----

def build_show_payload(name: str) -> Dict[str, Any]:
    info = VIRTUAL_MODELS.get(name, {})
    details = info.get("details", {})

    # Required top-level fields with same structure as example, but values are proxy-generated
    license_text = details.get("license_text") or "Proxy-generated descriptor. License not specified."

    template_str = (
        "{{- if .System }}<|system|>{{ .System }}"
        "{{- end }}"
        "{{- range $i, $_ := .Messages }}"
        "{{- $last := eq (len (slice $.Messages $i)) 1 -}}"
        "{{- if ne .Role \"system\" }}<|{{ .Role }}|>{{ .Content }}"
        "{{- if not $last }}<|end|>{{- end }}"
        "{{- if and (ne .Role \"assistant\") $last }}<|end|><|assistant|>{{ end }}"
        "{{- end }}{{- end }}"
    )

    system_str = details.get("system") or "You are an AI assistant."

    modelfile = (
        f'FROM {name}'
        f'TEMPLATE """{template_str}"""'
        f'SYSTEM {system_str}'
        f'LICENSE """{license_text}"""'
    )

    show_details = {
        "parent_model": details.get("parent_model", ""),
        "format": details.get("format", "proxy"),
        "family": details.get("family", "deepseek"),
        "families": details.get("families", [details.get("family", "deepseek")]),
        "parameter_size": details.get("parameter_size", "unknown"),
        "quantization_level": details.get("quantization_level") or details.get("quantization"),
    }

    model_info = {
        "general.architecture": show_details["family"],
        "general.basename": info.get("model") or name,
        "general.file_type": 0,
        "general.finetune": details.get("finetune"),
        "general.languages": None,
        "general.license": details.get("license"),
        "general.license.link": details.get("license_link"),
        "general.parameter_count": None,
        "general.quantization_version": None,
        "general.size_label": None,
        "general.tags": None,
        "general.type": "model",
    }

    payload = {
        "license": license_text,
        "modelfile": modelfile,
        "template": template_str,
        "system": system_str,
        "details": show_details,
        "model_info": model_info,
        "tensors": [],
        "capabilities": info.get("capabilities", ["completion"]),
        "modified_at": info.get("modified_at", now_iso()),
    }
    return payload

# ---- Logging ----
logger = logging.getLogger(APP_NAME)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---- FastAPI ----
app = FastAPI(title=APP_NAME, version=VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Utilities ----

# cache for latest Ollama version
_OLLAMA_VERSION_CACHE: Dict[str, Any] = {"value": None, "ts": 0}

async def fetch_latest_ollama_version() -> str:
    return "0.11.4"


async def latest_ollama_version() -> str:
    return "0.11.4"

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def error_response(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message, "code": status_code})


def map_model(name: str) -> str:
    # Expose only Llama-3.2 to clients; allow aliases created via /create
    if name in MODEL_MAP:
        return MODEL_MAP[name]
    # Allow exact registered virtual models that were created via /create or /pull with an upstream mapping
    if name in VIRTUAL_MODELS and VIRTUAL_MODELS[name].get("upstream_model"):
        return VIRTUAL_MODELS[name]["upstream_model"]
    raise HTTPException(status_code=404, detail=f"Model '{name}' not found")


def to_ollama_generate_chunk(model: str, text: str, done: bool = False, stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = {
        "model": model,
        "created_at": now_iso(),
        "response": text,
        "done": done,
    }
    if done and stats:
        base.update(stats)
    return base


def to_ollama_chat_chunk(model: str, text: str, done: bool = False, stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = {
        "model": model,
        "created_at": now_iso(),
        "message": {"role": "assistant", "content": text},
        "done": done,
    }
    if done and stats:
        base.update(stats)
    return base


async def upstream_client() -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}"} if DEEPSEEK_API_KEY else {}
    return httpx.AsyncClient(
        base_url=DEEPSEEK_BASE_URL,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
    )


def map_common_gen_params(payload: Dict[str, Any]) -> Dict[str, Any]:
    ds: Dict[str, Any] = {}
    # Temperature / sampling
    if isinstance(payload.get("temperature"), (int, float)):
        ds["temperature"] = payload.get("temperature")
    if isinstance(payload.get("top_p"), (int, float)):
        ds["top_p"] = payload.get("top_p")
    # Tokens
    if isinstance(payload.get("num_predict"), int):
        ds["max_tokens"] = payload["num_predict"]
    if isinstance(payload.get("max_tokens"), int):
        ds["max_tokens"] = payload["max_tokens"]
    # Stop
    if isinstance(payload.get("stop"), list):
        ds["stop"] = payload["stop"]
    elif isinstance(payload.get("stop"), str):
        ds["stop"] = [payload["stop"]]
    # JSON formatting
    if payload.get("format") == "json":
        # OpenAI-compatible response_format; DeepSeek follows OpenAI schema
        ds["response_format"] = {"type": "json_object"}
    return ds


def system_and_user_from_generate(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    system_msg = payload.get("system")
    if isinstance(system_msg, str) and system_msg.strip():
        msgs.append({"role": "system", "content": system_msg})
    prompt = payload.get("prompt", "")
    msgs.append({"role": "user", "content": str(prompt)})
    return msgs


def collect_metrics(start_ns: int, token_count: Optional[int] = None) -> Dict[str, Any]:
    total_ns = time.time_ns() - start_ns
    return {
        "total_duration": total_ns,
        "load_duration": 0,
        "prompt_eval_count": 0,
        "prompt_eval_duration": 0,
        "eval_count": token_count or 0,
        "eval_duration": 0,
    }


async def stream_deepseek_to_ollama(client: httpx.AsyncClient, path: str, body: Dict[str, Any],
                                     make_chunk, model: str) -> AsyncIterator[bytes]:
    # DeepSeek uses OpenAI-style SSE: 'data: {json}\n\n' with a final 'data: [DONE]' line
    async with client.stream("POST", path, json=body) as r:
        if r.status_code >= 400:
            text = await r.aread()
            raise HTTPException(status_code=r.status_code, detail=text.decode(errors="ignore"))
        token_count = 0
        async for line in r.aiter_lines():
            if not line:
                continue
            if line.startswith("data: "):
                data = line[len("data: ") :].strip()
                if data == "[DONE]":
                    break
                try:
                    evt = json.loads(data)
                except Exception:
                    continue
                # OpenAI-style delta
                delta = evt.get("choices", [{}])[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    token_count += 1
                    chunk = make_chunk(model, content, done=False)
                    yield (json.dumps(chunk) + "\n").encode()
        # done message with basic metrics
        stats = collect_metrics(start_ns=body.get("_start_ns", time.time_ns()), token_count=token_count)
        done_chunk = make_chunk(model, "", done=True, stats=stats)
        yield (json.dumps(done_chunk) + "\n").encode()


# ---- Schemas (minimal, permissive) ----
class GenerateRequest(BaseModel):
    model: str
    prompt: str
    stream: Optional[bool] = True
    system: Optional[str] = None
    num_predict: Optional[int] = Field(None, description="Max tokens")
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stop: Optional[List[str] | str] = None

    class Config:
        extra = "allow"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: Optional[bool] = True
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    num_predict: Optional[int] = None
    stop: Optional[List[str] | str] = None

    class Config:
        extra = "allow"


class EmbeddingsRequest(BaseModel):
    model: str
    prompt: Optional[str] = None
    input: Optional[str | List[str]] = None

    class Config:
        extra = "allow"


# ---- Middleware: basic request logging ----
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    try:
        response = await call_next(request)
    except Exception as e:
        logger.exception("Unhandled error: %s", e)
        return error_response("Internal Server Error", 500)
    duration = (time.time() - start) * 1000
    logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, duration)
    return response


# ---- Health ----
@app.get("/health")
async def health():
    return {"status": "ok", "upstream": bool(DEEPSEEK_API_KEY)}

# ---- Version (compat with some clients expecting /api/version) ----
@app.get("/api/version")
async def api_version():
    # Return the latest official Ollama version (not this proxy's version)
    version = await latest_ollama_version()
    return {"version": version}



# ---- Ollama-compatible endpoints ----
@app.post("/api/generate")
async def api_generate(payload: GenerateRequest):
    if not DEEPSEEK_API_KEY:
        return error_response("Missing DEEPSEEK_API_KEY", 401)

    try:
        upstream_model = map_model(payload.model)
    except HTTPException as e:
        return error_response(str(e.detail), e.status_code)

    start_ns = time.time_ns()
    body: Dict[str, Any] = {
        "model": upstream_model,
        "messages": system_and_user_from_generate(payload.dict()),
        "stream": bool(payload.stream),
    }
    body.update(map_common_gen_params(payload.dict()))
    body["_start_ns"] = start_ns  # for metrics

    async with await upstream_client() as client:
        if body["stream"]:
            async def iterator():
                async for chunk in stream_deepseek_to_ollama(
                    client,
                    DEEPSEEK_CHAT_PATH,
                    body,
                    make_chunk=lambda m, t, done=False, stats=None: to_ollama_generate_chunk(m, t, done, stats),
                    model=payload.model,
                ):
                    yield chunk
            return StreamingResponse(iterator(), media_type="application/x-ndjson")
        else:
            r = await client.post(DEEPSEEK_CHAT_PATH, json=body)
            if r.status_code >= 400:
                return error_response(r.text, r.status_code)
            data = r.json()
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            stats = collect_metrics(start_ns)
            return to_ollama_generate_chunk(payload.model, text, done=True, stats=stats)


@app.post("/api/chat")
async def api_chat(payload: ChatRequest):
    if not DEEPSEEK_API_KEY:
        return error_response("Missing DEEPSEEK_API_KEY", 401)

    try:
        upstream_model = map_model(payload.model)
    except HTTPException as e:
        return error_response(str(e.detail), e.status_code)

    start_ns = time.time_ns()
    body: Dict[str, Any] = {
        "model": upstream_model,
        "messages": [m.dict() for m in payload.messages],
        "stream": bool(payload.stream),
    }
    body.update(map_common_gen_params(payload.dict()))
    body["_start_ns"] = start_ns

    async with await upstream_client() as client:
        if body["stream"]:
            async def iterator():
                async for chunk in stream_deepseek_to_ollama(
                    client,
                    DEEPSEEK_CHAT_PATH,
                    body,
                    make_chunk=lambda m, t, done=False, stats=None: to_ollama_chat_chunk(m, t, done, stats),
                    model=payload.model,
                ):
                    yield chunk
            return StreamingResponse(iterator(), media_type="application/x-ndjson")
        else:
            r = await client.post(DEEPSEEK_CHAT_PATH, json=body)
            if r.status_code >= 400:
                return error_response(r.text, r.status_code)
            data = r.json()
            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            stats = collect_metrics(start_ns)
            return to_ollama_chat_chunk(payload.model, text, done=True, stats=stats)


@app.get("/api/tags")
async def api_tags():
    return {"models": list(VIRTUAL_MODELS.values())}


@app.post("/api/show")
@app.post("/api/show/")
async def api_show(body: Dict[str, Any] = Body(...)):
    name = body.get("name") or body.get("model")
    if not name:
        # If only one model is exposed, default to it for convenience
        if len(VIRTUAL_MODELS) == 1:
            name = next(iter(VIRTUAL_MODELS.keys()))
        else:
            return error_response("Missing 'name'", 400)
    if name not in VIRTUAL_MODELS:
        return error_response(f"Model '{name}' not found", 404)
    return build_show_payload(name)


@app.post("/api/embeddings")
async def api_embeddings(payload: EmbeddingsRequest):
    if not DEEPSEEK_API_KEY:
        return error_response("Missing DEEPSEEK_API_KEY", 401)

    try:
        upstream_model = map_model(payload.model)
    except HTTPException as e:
        # allow direct deepseek embedding models
        if payload.model.startswith("deepseek-"):
            upstream_model = payload.model
        else:
            return error_response(str(e.detail), e.status_code)

    text_input = payload.prompt or payload.input
    if text_input is None:
        return error_response("Missing 'prompt' or 'input'", 400)

    async with await upstream_client() as client:
        embed_url = DEEPSEEK_EMBED_PATH
        r = await client.post(embed_url, json={"model": upstream_model, "input": text_input})
        if r.status_code == 404:
            return error_response("Embeddings not supported by upstream", 501)
        if r.status_code >= 400:
            return error_response(r.text, r.status_code)
        data = r.json()
        # OpenAI-style: {data:[{embedding:[...]}, ...]}
        emb = data.get("data", [{}])[0].get("embedding")
        if emb is None:
            return error_response("Invalid upstream embedding response", 502)
        return {"model": payload.model, "embedding": emb}


# ---- Convenience: GET /api/show (query params) ----
@app.get("/api/show")
@app.get("/api/show/")
async def api_show_get(name: Optional[str] = None, model: Optional[str] = None):
    target = name or model
    if not target:
        if len(VIRTUAL_MODELS) == 1:
            target = next(iter(VIRTUAL_MODELS.keys()))
        else:
            return error_response("Missing 'name'", 400)
    if target not in VIRTUAL_MODELS:
        return error_response(f"Model '{target}' not found", 404)
    return build_show_payload(target)

# ---- Model mgmt simulations (pull/push/create) ----
async def progress_stream(status_fn, total_steps: int = 8) -> AsyncIterator[bytes]:
    completed = 0
    for i in range(total_steps):
        completed += 1
        evt = status_fn(completed, total_steps)
        yield (json.dumps(evt) + "\n").encode()
        await asyncio.sleep(0.05)


@app.post("/api/pull")
async def api_pull(body: Dict[str, Any] = Body(...)):
    name = body.get("name") or body.get("model")
    if not name:
        return error_response("Missing 'name'", 400)

    # Simulate downloading and registering the model locally
    digest = hashlib.sha256(name.encode()).hexdigest()

    async def iterator():
        def status(completed, total):
            return {
                "status": "pulling",
                "digest": f"sha256:{digest}",
                "total": total,
                "completed": completed,
            }

        async for chunk in progress_stream(status):
            yield chunk
        # Register model
        VIRTUAL_MODELS[name] = {
            "name": name,
            "modified_at": now_iso(),
            "size": 0,
            "digest": digest,
            "details": {
                "format": "proxy",
                "family": "deepseek",
                "families": ["deepseek"],
                "parameter_size": "unknown",
                "quantization": None,
            },
            "expires_at": None,
        }
        yield (json.dumps({"status": "success"}) + "\n").encode()

    return StreamingResponse(iterator(), media_type="application/x-ndjson")


@app.post("/api/push")
async def api_push(body: Dict[str, Any] = Body(...)):
    name = body.get("name") or body.get("model")
    if not name:
        return error_response("Missing 'name'", 400)

    async def iterator():
        digest = hashlib.sha256((name + "push").encode()).hexdigest()

        def status(completed, total):
            return {
                "status": "pushing",
                "digest": f"sha256:{digest}",
                "total": total,
                "completed": completed,
            }

        async for chunk in progress_stream(status):
            yield chunk
        yield (json.dumps({"status": "success"}) + "\n").encode()

    return StreamingResponse(iterator(), media_type="application/x-ndjson")


@app.post("/api/create")
async def api_create(body: Dict[str, Any] = Body(...)):
    # Simulate creating a local tag that proxies to an upstream DeepSeek model
    name = body.get("name") or body.get("model")
    from_model = body.get("from") or body.get("base") or body.get("upstream") or "deepseek-chat"
    if not name:
        return error_response("Missing 'name'", 400)

    async def iterator():
        digest = hashlib.sha256((name + from_model).encode()).hexdigest()

        def status(completed, total):
            return {
                "status": "creating",
                "digest": f"sha256:{digest}",
                "total": total,
                "completed": completed,
            }

        async for chunk in progress_stream(status):
            yield chunk
        # Register alias mapping
        VIRTUAL_MODELS[name] = {
            "name": name,
            "modified_at": now_iso(),
            "size": 0,
            "digest": digest,
            "details": {
                "format": "proxy",
                "family": "deepseek",
                "families": ["deepseek"],
                "parameter_size": "unknown",
                "quantization": None,
            },
            "expires_at": None,
            "upstream_model": from_model if from_model.startswith("deepseek-") else MODEL_MAP.get(from_model, from_model),
        }
        yield (json.dumps({"status": "success"}) + "\n").encode()

    return StreamingResponse(iterator(), media_type="application/x-ndjson")


# ---- Root routing helper for flexibility (optional) ----
@app.api_route("/api/{path:path}", methods=["GET", "POST"])
async def catch_all(path: str):
    # For strictness, return 404 on unknown Ollama paths
    return error_response(f"Unknown endpoint '/api/{path}'", 404)


# ---- Entrypoint ----
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "11434")), reload=False)