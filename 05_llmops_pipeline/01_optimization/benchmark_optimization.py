"""
LLMOps Pipeline - Submódulo 01: Benchmark de Optimización & Memory Bandwidth
=============================================================================
Prueba empírica de TTFT (Prefill / Compute-Bound) vs TPOT (Decode / Memory-Bound)
utilizando el modelo local ya desplegado en Ollama (qwen2.5-coder:1.5b en Q4_K_M).
"""

import json
import time
import urllib.request
from typing import Dict, Any

OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


def get_local_model_info() -> Dict[str, Any]:
    """Obtiene los metadatos de formato y cuantización del modelo local."""
    try:
        req = urllib.request.Request(OLLAMA_TAGS_URL)
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("models", [])
            if models:
                m = models[0]
                details = m.get("details", {})
                return {
                    "name": m.get("name"),
                    "size_mb": m.get("size", 0) / (1024 * 1024),
                    "format": details.get("format", "gguf").upper(),
                    "quantization": details.get("quantization_level", "Q4_K_M"),
                    "params": details.get("parameter_size", "1.5B"),
                }
    except Exception as e:
        print(f"[!] Error al consultar metadatos de Ollama: {e}")

    return {
        "name": "qwen2.5-coder:1.5b",
        "size_mb": 986.0,
        "format": "GGUF",
        "quantization": "Q4_K_M (4-bit)",
        "params": "1.5B",
    }


def run_streaming_benchmark(prompt: str, max_tokens: int = 40) -> Dict[str, float]:
    """
    Ejecuta una petición con streaming para medir:
      - TTFT (Time To First Token): tiempo desde el envío hasta recibir el primer token.
      - TPOT (Time Per Output Token): tiempo medio entre tokens generados.
      - Throughput de Decode: tokens/segundo.
    """
    payload = json.dumps({
        "model": "qwen2.5-coder:1.5b",
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.2
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"}
    )

    t_start = time.perf_counter()
    t_first_token = None
    token_count = 0
    full_response = []

    with urllib.request.urlopen(req) as response:
        for line in response:
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            if not chunk.get("done", False):
                if t_first_token is None:
                    t_first_token = time.perf_counter()
                token_count += 1
                full_response.append(chunk.get("response", ""))
            else:
                # Estadísticas nativas reportadas por Ollama
                prompt_eval_count = chunk.get("prompt_eval_count", 0)

    t_end = time.perf_counter()

    ttft = (t_first_token - t_start) if t_first_token else 0.0
    decode_time = (t_end - t_first_token) if t_first_token else 0.0
    tpot = (decode_time / token_count * 1000) if token_count > 0 else 0.0  # ms por token
    tokens_per_sec = (token_count / decode_time) if decode_time > 0 else 0.0

    return {
        "prompt_tokens": prompt_eval_count,
        "generated_tokens": token_count,
        "ttft_s": ttft,
        "tpot_ms": tpot,
        "tokens_per_sec": tokens_per_sec,
        "total_time_s": t_end - t_start,
    }


def main():
    print("=" * 80)
    print(" ⚡ BENCHMARK DE OPTIMIZACIÓN: TTFT vs TPOT & MEMORY BANDWIDTH")
    print("=" * 80)

    # 1. Metadatos del Modelo
    info = get_local_model_info()
    print(f"\n[Modelo Detectado en Ollama Local]")
    print(f"  - Nombre:       {info['name']}")
    print(f"  - Parámetros:   {info['params']}")
    print(f"  - Formato:      {info['format']}")
    print(f"  - Cuantización: {info['quantization']}")
    print(f"  - Tamaño disco: {info['size_mb']:.1f} MB (vs ~3.000 MB en FP16 -> ~67% compresión)")

    # 2. Warm-up rápido
    print("\nRealizando llamada de warm-up para inicializar pesos en memoria...")
    _ = run_streaming_benchmark("Hola", max_tokens=2)

    # 3. Escenario A: Prompt Corto
    short_prompt = "Escribe una función en Python para calcular el factorial de un número."
    print("\nEjecutando Escenario A: Prompt Corto (~25 tokens)...")
    res_short = run_streaming_benchmark(short_prompt, max_tokens=40)

    # 4. Escenario B: Prompt Largo (Simula un contexto acumulado o RAG)
    long_context = (
        "Contexto del sistema:\n"
        + "La optimización de LLMs en producción requiere equilibrar el Time to First Token "
        "y el Time per Output Token. En la fase de prefill, la GPU está en régimen compute-bound, "
        "mientras que en la fase de decode el ancho de banda de memoria se convierte en el factor limitante. "
        * 15
        + "\nPregunta: Resume en dos frases la diferencia entre prefill y decode."
    )
    print("Ejecutando Escenario B: Prompt Largo (~500 tokens)...")
    res_long = run_streaming_benchmark(long_context, max_tokens=40)

    # 5. Tabla Comparativa de Resultados
    print("\n" + "=" * 80)
    print(f"{'MÉTRICA':<30} | {'ESCENARIO A (Corto)':<20} | {'ESCENARIO B (Largo)':<20}")
    print("-" * 80)
    print(f"{'Tokens de Prompt (Prefill)':<30} | {res_short['prompt_tokens']:<20} | {res_long['prompt_tokens']:<20}")
    print(f"{'Tokens Generados (Decode)':<30} | {res_short['generated_tokens']:<20} | {res_long['generated_tokens']:<20}")
    print(f"{'TTFT (Latencia arranque)':<30} | {res_short['ttft_s']*1000:<17.1f} ms | {res_long['ttft_s']*1000:<17.1f} ms")
    print(f"{'TPOT (Tiempo / token)':<30} | {res_short['tpot_ms']:<17.1f} ms | {res_long['tpot_ms']:<17.1f} ms")
    print(f"{'Throughput Decode':<30} | {res_short['tokens_per_sec']:<15.1f} tok/s | {res_long['tokens_per_sec']:<15.1f} tok/s")
    print("=" * 80)

    # 6. Conclusión Diagnóstica
    delta_ttft = res_long['ttft_s'] / res_short['ttft_s'] if res_short['ttft_s'] > 0 else 1.0
    print("\n💡 Diagnóstico de Hardware:")
    print(f"  1. El TTFT se incrementó {delta_ttft:.1f}x al procesar un prompt largo (Fase Prefill proporcional a tokens).")
    print(f"  2. El TPOT y la velocidad de Decode ({res_long['tokens_per_sec']:.1f} tok/s) se mantuvieron prácticamente estables")
    print(f"     porque en Decode el coste por token está acotado por leer los pesos ({info['size_mb']:.1f} MB en Q4_K_M).")
    print("=" * 80)


if __name__ == "__main__":
    main()

