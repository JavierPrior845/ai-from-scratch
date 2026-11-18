# 🚀 Submódulo 02: High-Concurrency LLM Deployment & Serving (vLLM)

> **Ubicación:** `05_llmops_pipeline/02_deployment/`  
> **Fuente Teórica:** `[[Despliegue-de-LLMs-Inferencia-y-Serving]]`

---

## 🎯 Objetivo del Laboratorio

Desplegar un servidor de inferencia de producción desacoplado en dos capas:
1. **Motor de GPU con vLLM:** Exponer un servidor local optimizado con *PagedAttention* y *Continuous Batching*, compatible con la API de OpenAI (`/v1/chat/completions`).
2. **API Gateway / Proxy Envolvente (FastAPI / LitServe):** Implementar la capa de aplicación con validación de esquemas (Pydantic), inyección de System Prompts y streaming Server-Sent Events (SSE).

---

## 🏗️ Hoja de Ruta de Implementación

1. **Despliegue del Motor vLLM:**
   * Arrancar un contenedor o proceso vLLM con un modelo ligero (ej. `Qwen/Qwen2.5-0.5B-Instruct` o `HuggingFaceTB/SmolLM2-360M-Instruct` para GPU o CPU) con soporte para streaming:
     ```bash
     python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
     ```
2. **Construcción del Gateway de Aplicación (`gateway.py`):**
   * Endpoint `POST /api/chat` en FastAPI que reciba una petición tipada:
     ```python
     class ChatRequest(BaseModel):
         query: str
         user_id: str
         max_tokens: int = 256
     ```
   * Validación de cuotas de usuario y reenvío asíncrono hacia el backend de vLLM en `localhost:8000`.
3. **Respuesta en Streaming (SSE):**
   * Consumo y retransmisión de tokens en tiempo real mediante `StreamingResponse` de FastAPI hacia el cliente.

---

## 🛠️ Entregable Mínimo
* Un servidor proxy `gateway.py` que recibe peticiones en el puerto `8080`, valida el esquema y devuelve la respuesta generada por vLLM en streaming fluido.
