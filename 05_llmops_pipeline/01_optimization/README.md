# ⚡ Submódulo 01: LLM Optimization & Memory Benchmarking

> **Ubicación:** `05_llmops_pipeline/01_optimization/`  
> **Fuente Teórica:** `[[Optimizacion-y-Compresion-de-Modelos-LLMs]]` | `[[LLMs-Inferencia-KV-Cache-y-Cuantizacion]]`

---

## 🎯 Objetivo del Laboratorio

Comprender empíricamente los dos grandes cuellos de botella de la inferencia de LLMs:
1. **Memory-Bandwidth Bound en la fase Decode:** Por qué mover pesos desde la VRAM a los núcleos domina el tiempo por token.
2. **Crecimiento del KV-Cache:** Comparar el consumo de VRAM y la fragmentación entre un modelo en FP16 nativo frente a versiones cuantizadas en **INT4 (AWQ)** o **GGUF**.

---

## 🏗️ Hoja de Ruta de Implementación

1. **Benchmark de Formatos de Peso:**
   * Cargar un modelo pequeño (ej. `Qwen2.5-0.5B` o `Llama-3.2-1B`) en precisión FP16/BF16 y medir la huella de memoria estática en reposo.
   * Cargar la variante cuantizada en INT4 (AWQ o bitsandbytes) y computar el ratio real de compresión de memoria ($-65\%$).
2. **Medición de TTFT (*Time To First Token*) vs. TPOT (*Time Per Output Token*):**
   * Crear un script en Python que registre el tiempo del primer token frente a la velocidad sostenida de generación (tokens/s) bajo prompts de 100, 500 y 2.000 tokens.
3. **Simulador de Prefix Caching:**
   * Demostrar la aceleración de TTFT al reutilizar el KV-Cache de un prompt común frente a recomputar desde cero.

---

## 🛠️ Entregable Mínimo
* Un script `benchmark_optimization.py` que imprima una tabla comparativa en consola: formato de precisión, VRAM utilizada, TTFT medio y tokens por segundo generados.
