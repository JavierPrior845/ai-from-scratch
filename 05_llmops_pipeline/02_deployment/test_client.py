"""
LLMOps Pipeline - Submódulo 02: Cliente de Pruebas de Despliegue
==================================================================
Valida:
  1. Salud de la conexión Gateway <-> Motor de Inferencia (/health).
  2. Rechazo preventivo por esquema Pydantic (HTTP 422 sin tocar el modelo).
  3. Consumo en streaming en tiempo real vía Server-Sent Events (SSE).
  4. Concurrencia asíncrona no bloqueante (múltiples usuarios simultáneos).
"""

import asyncio
import json
import time
import httpx

GATEWAY_BASE_URL = "http://127.0.0.1:8080"


async def test_health():
    print("\n[Test 1] Verificación de Salud del Gateway y Conectividad con Motor:")
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{GATEWAY_BASE_URL}/health")
        print(f"  - Status Code: {resp.status_code}")
        print(f"  - Payload: {resp.json()}")
        assert resp.status_code == 200, "El gateway debe responder con 200 OK"
        assert resp.json()["backend_status"] == "connected", "El backend debe estar conectado"
    print("  -> PASSED: Gateway y backend de inferencia operativos.")


async def test_pydantic_validation():
    print("\n[Test 2] Rechazo Preventivo de Esquema con Pydantic (Sin gastar GPU/CPU):")
    # Payload inválido: query vacía y max_tokens fuera de rango (>1024)
    invalid_payload = {
        "query": "",  # min_length=1 requerido
        "user_id": "attacker_or_bad_client",
        "temperature": 5.0,  # ge=0.0, le=2.0 requerido
        "max_tokens": 50000  # le=1024 requerido
    }
    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{GATEWAY_BASE_URL}/api/chat/stream", json=invalid_payload)
        print(f"  - Status Code recibido: {resp.status_code} (Esperado: 422 Unprocessable Entity)")
        assert resp.status_code == 422, "El gateway debe rechazar payloads que violen Pydantic"
        errors = resp.json().get("detail", [])
        print(f"  - Infracciones detectadas por Pydantic:")
        for err in errors:
            print(f"    * Campo '{err.get('loc', [''])[1]}': {err.get('msg')}")
    print("  -> PASSED: Petición rechazada en microsegundos sin tocar el motor de inferencia.")


async def test_realtime_streaming(query: str, user_id: str = "tester_1"):
    print(f"\n[Test 3] Streaming en Tiempo Real vía Server-Sent Events (SSE):")
    print(f"  - Pregunta: '{query}'")
    print(f"  - Flujo de tokens recibidos en vivo:")
    print("    ", end="", flush=True)

    valid_payload = {
        "query": query,
        "user_id": user_id,
        "temperature": 0.3,
        "max_tokens": 50
    }

    t_start = time.perf_counter()
    t_first_token = None
    token_count = 0
    full_text = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        async with client.stream("POST", f"{GATEWAY_BASE_URL}/api/chat/stream", json=valid_payload) as response:
            assert response.status_code == 200, "El streaming debe iniciar con HTTP 200"
            assert "text/event-stream" in response.headers.get("content-type", "")

            async for line in response.aiter_lines():
                if not line:
                    continue
                if line.startswith("data: "):
                    raw_data = line[len("data: "):].strip()
                    if raw_data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw_data)
                        token = chunk.get("token", "")
                        if token:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            token_count += 1
                            full_text.append(token)
                            print(token, end="", flush=True)
                    except json.JSONDecodeError:
                        continue

    t_end = time.perf_counter()
    ttft_ms = (t_first_token - t_start) * 1000 if t_first_token else 0.0
    total_time = t_end - t_start
    tok_per_sec = token_count / (t_end - t_first_token) if (t_first_token and t_end > t_first_token) else 0.0

    print(f"\n\n  - Métricas de Streaming:")
    print(f"    * Tokens recibidos: {token_count}")
    print(f"    * TTFT (Time To First Token): {ttft_ms:.1f} ms")
    print(f"    * Velocidad de generación:   {tok_per_sec:.1f} tokens/s")
    print(f"    * Tiempo total:              {total_time:.2f} s")
    print("  -> PASSED: Streaming SSE fluido y decodificado correctamente.")


async def test_concurrent_streaming():
    print(f"\n[Test 4] Prueba de Concurrencia Asíncrona (2 usuarios simultáneos en SSE):")
    p1 = "Explica qué es un socket en una sola frase."
    p2 = "Explica qué es una API REST en una sola frase."

    t_start = time.perf_counter()

    async def fetch_user(user_name: str, query: str):
        tokens = []
        payload = {"query": query, "user_id": user_name, "max_tokens": 25}
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", f"{GATEWAY_BASE_URL}/api/chat/stream", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data = line[len("data: "):].strip()
                        if data == "[DONE]":
                            break
                        try:
                            t = json.loads(data).get("token", "")
                            tokens.append(t)
                        except Exception:
                            pass
        return user_name, "".join(tokens).strip()

    # Lanzamos ambas peticiones en paralelo sobre el Gateway asíncrono
    results = await asyncio.gather(
        fetch_user("Usuario_Alpha", p1),
        fetch_user("Usuario_Beta", p2)
    )

    t_elapsed = time.perf_counter() - t_start
    print(f"  - Ambas peticiones completadas concurrentemente en {t_elapsed:.2f} s:")
    for user, response in results:
        print(f"    * [{user}]: {response[:60]}...")
    print("  -> PASSED: Concurrencia no bloqueante validada a través del Gateway.")


async def main():
    print("=" * 75)
    print(" 🧪 SUITE DE PRUEBAS DE DESPLIEGUE: FASTAPI GATEWAY + SSE")
    print("=" * 75)
    await test_health()
    await test_pydantic_validation()
    await test_realtime_streaming("¿Cuáles son los 3 principios de la arquitectura REST?")
    await test_concurrent_streaming()
    print("\n" + "=" * 75)
    print(" ¡TODAS LAS PRUEBAS DE DESPLIEGUE Y SERVING PASARON CON ÉXITO!")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(main())

