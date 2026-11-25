"""
LLMOps Pipeline - Submódulo 02: High-Concurrency LLM Deployment & Serving
===========================================================================
API Gateway / Proxy Envolvente de Producción en FastAPI:
  - Validación de esquemas y sanitización con Pydantic.
  - Inyección encapsulada de System Prompt corporativo y guardarraíles.
  - Conexión interna asíncrona hacia el motor de cómputo (vLLM / Ollama).
  - Retransmisión de streaming en tiempo real vía Server-Sent Events (SSE).
"""

import json
import logging
from typing import AsyncGenerator, Optional
import httpx
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Configuración de Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LLMOps-Gateway")

# Configuración del Backend de Inferencia (Red Interna)
# Compatible con la API de OpenAI expuesta por vLLM, TGI u Ollama
INFERENCE_ENGINE_URL = "http://localhost:11434/v1/chat/completions"
DEFAULT_MODEL = "qwen2.5-coder:1.5b"
DEFAULT_SYSTEM_PROMPT = (
    "Eres un asistente de ingeniería LLMOps especializado. "
    "Responde de forma técnica, precisa, concisa y profesional."
)

app = FastAPI(
    title="LLMOps Production API Gateway",
    description="Capa de aplicación desacoplada para servicio de LLMs con validación Pydantic y SSE",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# 1. Esquemas de Datos (Pydantic DTOs)
# ------------------------------------------------------------------------------
class ChatRequest(BaseModel):
    """
    Contrato estricto de entrada.
    Rechaza peticiones con prompts vacíos o excesivamente largos antes de tocar el cómputo.
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Pregunta o consulta del usuario final."
    )
    user_id: str = Field(
        default="anonymous_user",
        description="Identificador del usuario para auditoría, telemetría y cuotas."
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Parámetro de temperatura acotado para evitar comportamientos aberrantes."
    )
    max_tokens: int = Field(
        default=256,
        ge=1,
        le=1024,
        description="Límite máximo de tokens generados en la respuesta."
    )
    model: Optional[str] = Field(
        default=DEFAULT_MODEL,
        description="Identificador del modelo a invocar en el motor de inferencia."
    )


class HealthResponse(BaseModel):
    status: str
    backend_engine: str
    backend_status: str


# ------------------------------------------------------------------------------
# 2. Generador Asíncrono de Streaming SSE (Server-Sent Events)
# ------------------------------------------------------------------------------
async def sse_token_stream(payload: dict) -> AsyncGenerator[str, None]:
    """
    Consume el streaming NDJSON del motor de inferencia interno (vLLM / Ollama)
    y lo retransmite en formato estándar Server-Sent Events (SSE).
    """
    timeout = httpx.Timeout(connect=5.0, read=60.0, write=5.0, pool=5.0)
    
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            async with client.stream(
                "POST",
                INFERENCE_ENGINE_URL,
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                if response.status_code != 200:
                    err_msg = await response.aread()
                    logger.error(f"Error desde el motor de inferencia: {err_msg.decode()}")
                    yield f"data: {json.dumps({'error': 'Fallo en motor de inferencia'})}\n\n"
                    yield "data: [DONE]\n\n"
                    return

                token_idx = 0
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    
                    # El estándar OpenAI emite líneas con prefijo 'data: '
                    if line.startswith("data: "):
                        raw_data = line[len("data: "):].strip()
                        if raw_data == "[DONE]":
                            yield "data: [DONE]\n\n"
                            break
                        
                        try:
                            chunk = json.loads(raw_data)
                            choices = chunk.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    sse_payload = json.dumps({
                                        "token": content,
                                        "index": token_idx,
                                        "done": False
                                    })
                                    yield f"data: {sse_payload}\n\n"
                                    token_idx += 1
                        except json.JSONDecodeError:
                            continue

        except httpx.ConnectError:
            logger.error("No se pudo conectar con el motor de inferencia interno.")
            yield f"data: {json.dumps({'error': 'Backend de inferencia no disponible'})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Error inesperado en streaming: {e}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield "data: [DONE]\n\n"


# ------------------------------------------------------------------------------
# 3. Endpoints del API Gateway
# ------------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Monitorización"])
async def health_check():
    """Comprueba el estado del Gateway y la conectividad con el motor de inferencia."""
    backend_status = "unreachable"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get("http://localhost:11434/api/tags")
            if resp.status_code == 200:
                backend_status = "connected"
    except Exception:
        backend_status = "unreachable"

    return HealthResponse(
        status="healthy",
        backend_engine=INFERENCE_ENGINE_URL,
        backend_status=backend_status,
    )


@app.post("/api/chat/stream", tags=["LLM Serving"])
async def chat_stream(request: ChatRequest):
    """
    Endpoint principal de inferencia en streaming.
    - Valida el payload de entrada con Pydantic.
    - Inyecta el System Prompt protegido.
    - Retransmite la respuesta en tiempo real mediante Server-Sent Events (SSE).
    """
    logger.info(f"Petición de streaming recibida | Usuario: {request.user_id} | Longitud query: {len(request.query)}")

    # Construcción de mensajes con System Prompt inmutable
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": request.query}
    ]

    backend_payload = {
        "model": request.model,
        "messages": messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "stream": True,
    }

    return StreamingResponse(
        sse_token_stream(backend_payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Desactiva buffer en Nginx/Proxies
        }
    )


if __name__ == "__main__":
    import uvicorn
    print("=" * 75)
    print(" 🚀 Iniciando LLMOps API Gateway en puerto 8080 (Conectando a Ollama/vLLM)...")
    print("=" * 75)
    uvicorn.run(app, host="127.0.0.1", port=8080, log_level="info")

