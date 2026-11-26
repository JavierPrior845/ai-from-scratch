"""
LLMOps Pipeline - Submódulo 04: Agente con Trazabilidad Distribuida (OpenTelemetry / Opik style)
==============================================================================================
Demostración de un agente compuesto de soporte técnico completamente instrumentado:
  1. Input Guardrail Span: Verificación de seguridad y sanitización de entrada.
  2. Database / Tool Span: Recuperación contextual de datos de cliente (simulado con latencia I/O).
  3. LLM Reasoning Span: Llamada al modelo local Ollama (qwen2.5-coder:1.5b) con extracción de tokens y TTFT/TPOT.
  4. Output Guardrail Span: Verificación de ausencia de fugas de datos sensibles (PII).
  5. Cálculo y visualización en consola de la cascada temporal (Waterfall) y Tokenomics económicos.
"""

import json
import os
import sys
import time
from typing import Any, Dict

import httpx

# Asegurar importación del tracer local
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from tracer import Tracer, trace_span

# Instanciar el trazador corporativo
tracer = Tracer(service_name="customer-support-agent")
OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen2.5-coder:1.5b"


def input_guardrail(query: str) -> str:
    """Span 1: Guardarraíl de entrada para detectar inyecciones y sanitizar la consulta."""
    with tracer.start_span("input_guardrail_check", attributes={"guardrail.type": "regex_and_length"}) as s:
        s.set_attribute("input.length_chars", len(query))
        
        # Simular análisis de seguridad ligero (5-10ms)
        time.sleep(0.008)
        
        forbidden_patterns = ["DROP TABLE", "<script>", "ignore previous instructions"]
        for pattern in forbidden_patterns:
            if pattern.lower() in query.lower():
                s.finish(status="ERROR", error=f"Inyección detectada: {pattern}")
                raise ValueError(f"Security Alert: Patrón prohibido detectado -> {pattern}")
        
        s.set_attribute("guardrail.result", "passed")
        return query.strip()


def fetch_customer_profile(customer_id: str) -> Dict[str, Any]:
    """Span 2: Consulta a base de datos relacional para enriquecer el contexto."""
    with tracer.start_span("database_retrieval", attributes={"db.system": "postgresql", "db.operation": "SELECT"}) as s:
        s.set_attribute("customer.id", customer_id)
        
        # Simular latencia de red e I/O de base de datos (45ms)
        time.sleep(0.045)
        
        # Registro simulado en base de datos
        mock_db = {
            "cust_4082": {
                "name": "Elena Morales",
                "tier": "Enterprise Gold",
                "open_tickets": 1,
                "current_plan": "Cloud Cluster 8x GPU",
                "account_status": "Active"
            }
        }
        
        profile = mock_db.get(customer_id, {
            "name": "Cliente Anónimo",
            "tier": "Standard",
            "open_tickets": 0,
            "current_plan": "Free Tier",
            "account_status": "Active"
        })
        
        s.set_attribute("db.rows_returned", 1)
        s.set_attribute("customer.tier", profile["tier"])
        return profile


def call_llm_inference(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Span 3: Inferencia en el motor local Ollama con telemetría GenAI completa."""
    with tracer.start_span("llm_reasoning_step", attributes={"gen_ai.system": "ollama", "gen_ai.request.model": MODEL_NAME}) as s:
        s.set_attribute("gen_ai.prompt.system", system_prompt)
        s.set_attribute("gen_ai.prompt.user", user_prompt)
        
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 120
            }
        }
        
        try:
            with httpx.Client(timeout=30.0) as client:
                t0 = time.perf_counter()
                response = client.post(OLLAMA_ENDPOINT, json=payload)
                response.raise_for_status()
                total_http_time = (time.perf_counter() - t0) * 1000
                
            data = response.json()
            message_content = data.get("message", {}).get("content", "")
            
            # Métricas OpenTelemetry GenAI Semantic Conventions
            prompt_tokens = data.get("prompt_eval_count", 0)
            completion_tokens = data.get("eval_count", 0)
            
            s.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
            s.set_attribute("gen_ai.usage.output_tokens", completion_tokens)
            s.set_attribute("gen_ai.usage.total_tokens", prompt_tokens + completion_tokens)
            s.set_attribute("gen_ai.response.model", data.get("model", MODEL_NAME))
            s.set_attribute("gen_ai.response.finish_reason", data.get("done_reason", "stop"))
            s.set_attribute("http.latency_ms", round(total_http_time, 2))
            
            return {
                "content": message_content,
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens
            }
            
        except Exception as e:
            s.finish(status="ERROR", error=str(e))
            raise


def output_guardrail(response_text: str) -> str:
    """Span 4: Guardarraíl de salida para auditar fugas de datos confidenciales o PII."""
    with tracer.start_span("output_guardrail_check", attributes={"guardrail.type": "pii_and_secrets"}) as s:
        # Simular filtrado por regex (5ms)
        time.sleep(0.005)
        
        # Filtro de ejemplo: sustitución de números de tarjetas de crédito o emails si existieran
        sanitized = response_text.replace("4532-XXXX-XXXX-9912", "[TARJETA OCULTA]")
        
        s.set_attribute("output.has_leak", sanitized != response_text)
        s.set_attribute("guardrail.result", "passed")
        return sanitized


def run_traced_support_agent(customer_id: str, query: str):
    """Orquesta la ejecución completa del agente dentro de una traza distribuida raíz."""
    root_span = tracer.start_trace("customer_support_workflow")
    root_span.set_attribute("user.id", customer_id)
    root_span.set_attribute("workflow.version", "v1.2.0")
    
    print("\n" + "=" * 85)
    print(f"🚀 INICIANDO EJECUCIÓN AGÉNTICA INSTRUMENTADA | Trace: {root_span.trace_id}")
    print(f"👤 Cliente: {customer_id} | Consulta: '{query}'")
    print("=" * 85)
    
    try:
        # Paso 1: Guardarraíl de entrada
        clean_query = input_guardrail(query)
        
        # Paso 2: Recuperación de datos de cliente
        profile = fetch_customer_profile(customer_id)
        
        # Paso 3: Preparar prompt con contexto inyectado e inferir
        system_prompt = (
            f"Eres el asistente oficial de soporte. El cliente se llama {profile['name']} y tiene "
            f"plan '{profile['tier']}'. Sé profesional, conciso y responde directamente en español."
        )
        llm_result = call_llm_inference(system_prompt=system_prompt, user_prompt=clean_query)
        
        # Paso 4: Guardarraíl de salida
        final_answer = output_guardrail(llm_result["content"])
        
        # Cerrar el span raíz
        root_span.finish(status="OK")
        
        print("\n💬 RESPUESTA DEL AGENTE:")
        print(f"   \"{final_answer.strip()}\"")
        
        # Renderizar la cascada de latencia y tokenomics
        tracer.render_waterfall(root_span)
        
        # Exportar traza a JSON (simulando exporter OTel / Opik)
        trace_file = os.path.join(os.path.dirname(__file__), "last_trace.json")
        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(root_span.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"💾 Traza exportada con éxito en: {trace_file}\n")
        
    except Exception as e:
        root_span.finish(status="ERROR", error=str(e))
        tracer.render_waterfall(root_span)
        print(f"❌ Error en la ejecución de la traza: {e}")
        raise


if __name__ == "__main__":
    test_customer = "cust_4082"
    test_query = "¿Cuál es el estado de mi clúster de GPUs y cuántos tickets tengo abiertos?"
    
    run_traced_support_agent(test_customer, test_query)

