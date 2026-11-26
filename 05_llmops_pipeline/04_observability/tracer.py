"""
LLMOps Pipeline - Submódulo 04: Motor de Trazabilidad y Telemetría Distribuida
=============================================================================
Implementación modular de observabilidad compatible con OpenTelemetry:
  - Estructura jerárquica de Árboles de Spans (Trace -> Parent -> Child Spans).
  - Context Manager y decorador para instrumentación transparente.
  - Telemetría de Tokenomics y contabilidad asimétrica de costes ($/1M tokens).
  - Renderizador visual en consola de Cascada Temporal (Waterfall).
  - Exportador a JSON para integración con dashboards (Opik, Langfuse, Jaeger).
"""

import contextvars
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

# ContextVar para propagación automática del span padre actual
_current_span_context: contextvars.ContextVar[Optional["Span"]] = contextvars.ContextVar(
    "current_span", default=None
)

# Tabla de Precios de Referencia ($ por 1 millón de tokens)
MODEL_PRICING = {
    "qwen2.5-coder:1.5b": {"input_per_m": 0.15, "output_per_m": 0.60},
    "llama-3.2-1b": {"input_per_m": 0.10, "output_per_m": 0.40},
    "gpt-4o-mini": {"input_per_m": 0.15, "output_per_m": 0.60},
    "default": {"input_per_m": 0.20, "output_per_m": 0.80},
}


@dataclass
class Span:
    """Representa una unidad atómica de trabajo dentro de una traza distribuida."""
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    duration_ms: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    children: List["Span"] = field(default_factory=list)
    status: str = "OK"  # "OK" o "ERROR"
    error_message: Optional[str] = None

    def finish(self, status: str = "OK", error: Optional[str] = None):
        """Finaliza el span y calcula su duración en milisegundos."""
        self.end_time = time.perf_counter()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)
        self.status = status
        self.error_message = error

    def set_attribute(self, key: str, value: Any):
        """Registra un metadato según las convenciones OpenTelemetry."""
        self.attributes[key] = value

    def to_dict(self) -> Dict[str, Any]:
        """Serializa el árbol de spans a diccionario recursivo."""
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "children": [child.to_dict() for child in self.children],
        }


class Tracer:
    """Gestor de trazas distribuidas para flujos agénticos y pipelines de IA."""

    def __init__(self, service_name: str = "llmops-agent"):
        self.service_name = service_name
        self.active_traces: Dict[str, Span] = {}

    def start_trace(self, root_name: str) -> Span:
        """Crea el span raíz de una nueva traza distribuida."""
        trace_id = uuid.uuid4().hex
        root_span = Span(name=root_name, trace_id=trace_id, parent_id=None)
        root_span.set_attribute("service.name", self.service_name)
        self.active_traces[trace_id] = root_span
        _current_span_context.set(root_span)
        return root_span

    def start_span(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> "SpanContextManager":
        """Context Manager para envolver bloques de código dentro de un span."""
        return SpanContextManager(self, name, attributes or {})

    def calculate_tokenomics(self, root_span: Span) -> Dict[str, Any]:
        """Calcula de forma agregada el consumo de tokens y el coste económico de la traza."""
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0

        def traverse(s: Span):
            nonlocal total_input_tokens, total_output_tokens, total_cost_usd
            inp = s.attributes.get("gen_ai.usage.input_tokens", 0)
            out = s.attributes.get("gen_ai.usage.output_tokens", 0)
            model = s.attributes.get("gen_ai.request.model", "default")

            total_input_tokens += inp
            total_output_tokens += out

            pricing = MODEL_PRICING.get(model, MODEL_PRICING["default"])
            cost = (inp / 1_000_000 * pricing["input_per_m"]) + (out / 1_000_000 * pricing["output_per_m"])
            total_cost_usd += cost

            for child in s.children:
                traverse(child)

        traverse(root_span)

        return {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            "total_cost_usd": round(total_cost_usd, 6),
        }

    def render_waterfall(self, root_span: Span):
        """Imprime una representación visual en consola de la cascada temporal (Waterfall)."""
        total_ms = max(root_span.duration_ms, 1.0)
        print("\n" + "=" * 85)
        print(f" 📊 CASCADA DE TRAZABILIDAD (WATERFALL) | Trace ID: {root_span.trace_id[:8]}...")
        print("=" * 85)
        print(f"{'OPERACIÓN / SPAN':<38} | {'DURACIÓN':<10} | {'BARRA TEMPORAL (0s -> Fin)'}")
        print("-" * 85)

        def print_span(s: Span, depth: int = 0):
            indent = "  " * depth + ("└── " if depth > 0 else "")
            display_name = (indent + s.name)[:37]
            
            # Cálculo de la barra visual de tiempo
            bar_width = 30
            span_ratio = min(s.duration_ms / total_ms, 1.0)
            bar_chars = int(span_ratio * bar_width)
            bar = "█" * max(bar_chars, 1) + "░" * (bar_width - max(bar_chars, 1))

            status_mark = "✔" if s.status == "OK" else "✖"
            print(f"{display_name:<38} | {s.duration_ms:>7.1f} ms | [{bar}] {status_mark}")

            for child in s.children:
                print_span(child, depth + 1)

        print_span(root_span)
        print("-" * 85)

        # Resumen de Métricas de Tokenomics
        metrics = self.calculate_tokenomics(root_span)
        print(f"💰 Tokenomics Agregados:")
        print(f"   * Tokens Input (Prompt):     {metrics['total_input_tokens']:,}")
        print(f"   * Tokens Output (Decode):    {metrics['total_output_tokens']:,}")
        print(f"   * Total Tokens de la Traza:  {metrics['total_tokens']:,}")
        print(f"   * Coste Financiero Estimado: ${metrics['total_cost_usd']:.6f} USD")
        print(f"   * Latencia de Extremo a Extremo: {root_span.duration_ms:.1f} ms")
        print("=" * 85)


class SpanContextManager:
    """Gestor de contexto interno para la creación y cierre limpio de spans."""

    def __init__(self, tracer: Tracer, name: str, attributes: Dict[str, Any]):
        self.tracer = tracer
        self.name = name
        self.attributes = attributes
        self.span: Optional[Span] = None
        self.parent_span: Optional[Span] = None

    def __enter__(self) -> Span:
        self.parent_span = _current_span_context.get()
        trace_id = self.parent_span.trace_id if self.parent_span else uuid.uuid4().hex
        parent_id = self.parent_span.span_id if self.parent_span else None

        self.span = Span(
            name=self.name,
            trace_id=trace_id,
            parent_id=parent_id,
            attributes=self.attributes.copy(),
        )

        if self.parent_span:
            self.parent_span.children.append(self.span)

        _current_span_context.set(self.span)
        return self.span

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.span.finish(status="ERROR", error=str(exc_val))
        else:
            self.span.finish(status="OK")

        _current_span_context.set(self.parent_span)
        return False  # No suprime excepciones


# Instancia global por defecto
default_tracer = Tracer()


def trace_span(name: Optional[str] = None, attributes: Optional[Dict[str, Any]] = None):
    """Decorador para instrumentar funciones de forma transparente."""
    def decorator(func: Callable):
        span_name = name or func.__name__

        def wrapper(*args, **kwargs):
            attrs = attributes.copy() if attributes else {}
            attrs["code.function"] = func.__name__
            with default_tracer.start_span(span_name, attributes=attrs) as s:
                result = func(*args, **kwargs)
                return result

        return wrapper

    return decorator

