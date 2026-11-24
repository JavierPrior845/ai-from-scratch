# ⚡ Submódulo 01: LLM Optimization & Memory Benchmarking

> **Ubicación:** `05_llmops_pipeline/01_optimization/`  
> **Estado:** ✅ Completado y Verificado  
> **Documentación Teórica:** [docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/docs.md)  
> **Script de Benchmark:** [benchmark_optimization.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/benchmark_optimization.py)

---

## 🎯 Objetivo del Laboratorio

Comprender empíricamente los dos grandes cuellos de botella de la inferencia de LLMs:
1. **Memory-Bandwidth Bound en la fase Decode:** Por qué mover pesos desde la memoria a los núcleos domina el tiempo por token.
2. **Crecimiento de la KV-Cache:** Por qué acumular matrices de claves y valores genera cuellos de botella masivos de memoria y cómo mitigar la interferencia Prefill/Decode mediante arquitecturas desagregadas.

---

## 🏗️ Implementación Realizada

1. **Documentación Formal ([docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/docs.md)):**
   * El modelo Roofline y la Intensidad Operativa ($\text{FLOPs} / \text{Byte}$).
   * Dicotomía matemática: Prefill (GEMM, Compute-Bound) vs. Decode (GEMV, Memory-Bound).
   * Interferencia Prefill/Decode y arquitecturas desagregadas (**Mooncake / Splitwise**).
   * Formulación matricial y causal de la KV-Cache (por qué $Q$ no se cachea y $K, V$ acumulan filas).
   * Soluciones de producción: PagedAttention, Prefix Caching con Radix Trees, y compresión latente (MLA).

2. **Benchmark Empírico ([benchmark_optimization.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/benchmark_optimization.py)):**
   * Conexión con modelo local cuantizado en GGUF `Q4_K_M` (`qwen2.5-coder:1.5b`, 940 MB).
   * Medición con streaming de **TTFT** (*Time to First Token*) y **TPOT** (*Time per Output Token*) bajo prompts cortos frente a prompts largos (~1000 tokens).

---

## 📊 Resultados Obtenidos en Local

```text
================================================================================
MÉTRICA                        | ESCENARIO A (Corto)  | ESCENARIO B (Largo) 
--------------------------------------------------------------------------------
Tokens de Prompt (Prefill)     | 43                   | 1041                
Tokens Generados (Decode)      | 40                   | 34                  
TTFT (Latencia arranque)       | 399.3             ms | 7387.6            ms
TPOT (Tiempo / token)          | 41.4              ms | 49.3              ms
Throughput Decode              | 24.1            tok/s | 20.3            tok/s
================================================================================
```

### 💡 Diagnóstico Empírico:
* **El TTFT escaló 18.5×** de forma proporcional al tamaño del prompt de entrada (**Compute-Bound**).
* **El TPOT se mantuvo estable a ~41-49 ms/token (~20-24 tokens/s)** porque la fase de Decode depende exclusivamente del ancho de banda necesario para transferir los 940 MB de pesos del modelo una vez por cada token generado (**Memory-Bandwidth Bound**).
