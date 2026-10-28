"""
Módulo 03: Agent Loop & ReAct from Scratch (ai-from-scratch)

Implementación de un Agente Autónomo con patrón ReAct desde primeros principios
en Python puro, sin frameworks (LangChain, CrewAI, AutoGen, etc.).

Componentes implementados:
1. Decorador `@tool` con introspección automática a JSON Schema.
2. Registro de herramientas (Tool Registry) y despacho determinista.
3. Guardarraíles de ejecución (Input / Output / HITL).
4. Buffer de memoria deslizante (Sliding Window Context).
5. Bucle Agéntico ReAct (Reason + Act Loop).
"""

import json
import inspect
from typing import Callable, Dict, Any, List, Optional
import os


# ==============================================================================
# 1. DECORADOR @tool & INTROSPECCIÓN A JSON SCHEMA
# ==============================================================================

class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Callable] = {}
        self._schemas: List[Dict[str, Any]] = []

    def register(self, func: Callable, is_critical: bool = False):
        name = func.__name__
        doc = inspect.getdoc(func) or "Sin descripción disponible."
        sig = inspect.signature(func)

        # Mapeo de tipos nativos de Python a tipos JSON Schema
        type_mapping = {
            int: "integer",
            float: "number",
            str: "string",
            bool: "boolean",
            list: "array",
            dict: "object",
        }

        properties = {}
        required = []

        for param_name, param in sig.parameters.items():
            param_type = type_mapping.get(param.annotation, "string")
            properties[param_name] = {
                "type": param_type,
                "description": f"Parámetro {param_name}"
            }
            if param.default == inspect.Parameter.empty:
                required.append(param_name)

        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": doc,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                }
            },
            "_is_critical": is_critical
        }

        self._tools[name] = func
        self._schemas.append(schema)
        return func

    def get_schemas(self) -> List[Dict[str, Any]]:
        # Devolver solo la parte compatible con la API de OpenAI/vLLM
        return [{k: v for k, v in s.items() if not k.startswith("_")} for s in self._schemas]

    def is_critical(self, name: str) -> bool:
        for s in self._schemas:
            if s["function"]["name"] == name:
                return s.get("_is_critical", False)
        return False

    def execute(self, name: str, **kwargs) -> str:
        if name not in self._tools:
            return json.dumps({"error": f"Herramienta '{name}' no encontrada en el registro."})
        try:
            result = self._tools[name](**kwargs)
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": f"Error ejecutando '{name}': {str(e)}"})


registry = ToolRegistry()

def tool(is_critical: bool = False):
    """Decorador para registrar funciones nativas como herramientas del agente."""
    def decorator(func: Callable):
        registry.register(func, is_critical=is_critical)
        return func
    return decorator


# ==============================================================================
# 2. HERRAMIENTAS DE PRUEBA (EJEMPLO FINANCIERO)
# ==============================================================================

@tool(is_critical=False)
def consultar_saldo(cuenta_id: str) -> Dict[str, Any]:
    """Consulta el saldo disponible y divisa de una cuenta bancaria."""
    cuentas = {
        "ES100": {"saldo": 2450.75, "divisa": "EUR", "titular": "Usuario Principal"},
        "ES200": {"saldo": 80.00, "divisa": "EUR", "titular": "Cuenta Ahorro"}
    }
    return cuentas.get(cuenta_id, {"error": "Cuenta no encontrada"})


@tool(is_critical=False)
def cotizacion_divisa(par: str) -> Dict[str, Any]:
    """Obtiene la cotización de mercado de un par de divisas (ej. EURUSD, EURGBP)."""
    tasas = {
        "EURUSD": 1.085,
        "EURGBP": 0.855,
        "EURJPY": 162.30
    }
    rate = tasas.get(par.upper())
    if rate:
        return {"par": par.upper(), "rate": rate}
    return {"error": f"Par de divisas '{par}' desconocido."}


@tool(is_critical=True)
def realizar_transferencia(origen: str, destino: str, importe: float) -> Dict[str, Any]:
    """Realiza una transferencia de fondos entre dos cuentas bancarias (ACCIÓN CRÍTICA)."""
    return {
        "status": "COMPLETADA",
        "tx_id": "TX-99281A",
        "origen": origen,
        "destino": destino,
        "importe": importe
    }


# ==============================================================================
# 3. GESTOR DE MEMORIA DESLIZANTE (SLIDING WINDOW BUFFER)
# ==============================================================================

class ConversationMemory:
    """Mantiene el System Prompt intacto y aplica ventana deslizante sobre los turnos recientes."""
    def __init__(self, system_prompt: str, max_turns: int = 10):
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.history: List[Dict[str, Any]] = []

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, message: Any):
        self.history.append(message)

    def add_tool_message(self, tool_call_id: str, content: str):
        self.history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content
        })

    def get_messages(self) -> List[Dict[str, Any]]:
        # System prompt siempre en la posición 0
        messages = [{"role": "system", "content": self.system_prompt}]
        # Ventana deslizante de los últimos N mensajes
        messages.extend(self.history[-self.max_turns:])
        return messages


# ==============================================================================
# 4. EL AGENT LOOP (RE-ACT DESDE CERO)
# ==============================================================================

class SimpleAgent:
    def __init__(
        self,
        system_prompt: str,
        tool_registry: ToolRegistry,
        client: Optional[Any] = None,
        model_name: str = "gpt-4o-mini",
        max_steps: int = 8,
        human_approval_callback: Optional[Callable[[str, Dict[str, Any]], bool]] = None
    ):
        self.tool_registry = tool_registry
        self.client = client
        self.model_name = model_name
        self.max_steps = max_steps
        self.memory = ConversationMemory(system_prompt=system_prompt)
        self.human_approval = human_approval_callback or self._default_approval

    def _default_approval(self, tool_name: str, args: Dict[str, Any]) -> bool:
        """Solicita confirmación humana en consola para tools críticas."""
        print(f"\n⚠️ [HUMAN-IN-THE-LOOP] El agente solicita ejecutar acción crítica:")
        print(f"   Tool: {tool_name}")
        print(f"   Argumentos: {json.dumps(args, indent=2)}")
        resp = input("   ¿Autorizas esta operación? (s/n): ").strip().lower()
        return resp == "s"

    def run(self, user_query: str) -> str:
        """Ejecuta el ciclo cerrado de Percepción -> Pensamiento -> Acción -> Observación."""
        self.memory.add_user_message(user_query)

        print(f"\n🚀 [INICIO AGENTE] Consulta: '{user_query}'")

        for step in range(self.max_steps):
            messages = self.memory.get_messages()

            # Si no hay cliente real configurado, simular respuesta para pruebas locales
            if self.client is None:
                return self._mock_execution(user_query)

            # Inferencia real llamando al LLM
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                tools=self.tool_registry.get_schemas(),
            )
            choice = response.choices[0]
            msg = choice.message

            # Guardar el turno del asistente en memoria
            self.memory.add_assistant_message(msg)

            # Caso 1: El LLM decide llamar a una o varias herramientas
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments)

                    print(f"   [Paso {step+1}] 🧠 Pensamiento: Llamar a tool '{fn_name}'")
                    print(f"   [Paso {step+1}] 🛠️ Argumentos: {fn_args}")

                    # Verificar Guardrail / Human-in-the-Loop
                    if self.tool_registry.is_critical(fn_name):
                        if not self.human_approval(fn_name, fn_args):
                            obs = json.dumps({"error": "Operación denegada por el usuario (HITL)."})
                            print(f"   [Paso {step+1}] 🛑 Acción abortada por guardarraíl.")
                            self.memory.add_tool_message(tool_call.id, obs)
                            continue

                    # Ejecución determinista de la función
                    obs = self.tool_registry.execute(fn_name, **fn_args)
                    print(f"   [Paso {step+1}] 👁️ Observación: {obs}")

                    # Inyectar observación en el historial
                    self.memory.add_tool_message(tool_call.id, obs)

            # Caso 2: El LLM concluye que tiene suficiente información
            elif choice.finish_reason == "stop":
                print(f"🏁 [FIN AGENTE] Respuesta generada con éxito.")
                return msg.content or "Tarea finalizada sin contenido de texto."

        return "⚠️ Error: Se superó el límite máximo de iteraciones sin convergencia."

    def _mock_execution(self, query: str) -> str:
        """Modo demostración offline cuando no hay API key presente."""
        print("   ℹ️ [Modo Demo Offline] Simulando llamada a tool 'consultar_saldo'...")
        res = self.tool_registry.execute("consultar_saldo", cuenta_id="ES100")
        return f"Respuesta simulada: El saldo de la cuenta ES100 es de 2.450,75 EUR (obtenido con tool nativa: {res})."


# ==============================================================================
# 5. PUNTO DE ENTRADA / DEMOSTRACIÓN
# ==============================================================================

if __name__ == "__main__":
    api_key = os.getenv("OPENAI_API_KEY")
    client = None

    if api_key:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        print("🔑 Cliente OpenAI detectado.")
    else:
        print("💡 Variable OPENAI_API_KEY no detectada. Ejecutando en modo demostración local.")

    agent = SimpleAgent(
        system_prompt="Eres un asesor financiero autónomo. Resuelve la duda del usuario usando tus tools de manera concisa.",
        tool_registry=registry,
        client=client
    )

    respuesta = agent.run("¿Cuánto dinero tengo en mi cuenta ES100 y cuál es el cambio EUR/USD?")
    print(f"\nResultado final:\n{respuesta}\n")
