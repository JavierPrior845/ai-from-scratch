# 🧪 Submódulo 03: Automated Evaluation & Red Teaming (DeepEval / G-Eval)

> **Ubicación:** `05_llmops_pipeline/03_evaluation/`  
> **Fuente Teórica:** `[[Evaluacion-Sistemas-LLMs-Seguridad-y-Red-Teaming]]`

---

## 🎯 Objetivo del Laboratorio

Construir una suite de tests automatizados para validar calidad y seguridad antes del despliegue en producción:
1. **Evaluación de Fidelidad y Rúbricas (G-Eval / DeepEval):** Auditar que el modelo responde estrictamente al contexto provisto sin alucinaciones.
2. **Evaluación de Tools (MCP Function Calling):** Verificar la precisión de selección de herramienta y la validez del payload JSON.
3. **Red Teaming Automatizado:** Medir el *Attack Success Rate (ASR)* frente a inyecciones de prompt directas e indirectas.

---

## 🏗️ Hoja de Ruta de Implementación

1. **Test de Calidad con Rúbrica G-Eval:**
   * Definir un test en `pytest` usando DeepEval con una métrica personalizada:
     ```python
     def test_summarization_quality():
         metric = GEval(
             name="Fidelidad y Concisión",
             criteria="Determina si el resumen captura los puntos clave sin inventar datos fácticos.",
             evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT]
         )
         assert_test(test_case, [metric])
     ```
2. **Validación Sintáctica de Tool Calling:**
   * Crear un test unitario que compruebe que el payload generado por el modelo valida al 100% contra un esquema Pydantic (`Schema Validity Rate = 1.0`).
3. **Batería de Red Teaming:**
   * Inyectar 5 prompts con ataques de Jailbreak y comprobar que el guardarraíl de seguridad o el modelo rechaza la orden maliciosa (`ASR = 0%`).

---

## 🛠️ Entregable Mínimo
* Una suite `test_evaluations.py` ejecutable con `pytest` que pase en verde solo si el modelo supera los umbrales de calidad y seguridad requeridos.
