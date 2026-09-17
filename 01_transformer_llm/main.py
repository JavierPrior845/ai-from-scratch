import os
import torch
import torch.nn as nn

# ==============================================================================
# BLOQUE 1: ENTRADA, TOKENIZACIÓN Y EMBEDDINGS (TRANSFORMER DECODER-ONLY)
# ==============================================================================
# Basado en la documentación de `docs.md` (Bloque 1)
# Este script convierte texto crudo en representaciones vectoriales densas
# y añade información sobre el orden secuencial (posiciones).

# ------------------------------------------------------------------------------
# 1. Carga de datos y Tokenización (A nivel de caracteres)
# ------------------------------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "input.txt")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

print(f"--- 1. INFORMACIÓN DE LOS DATOS Y VOCABULARIO ---")
print(f"Longitud total del texto (caracteres): {len(text):,}")

# Obtenemos los caracteres únicos presentes en el texto para formar el Vocabulario (V)
chars = sorted(list(set(text)))
vocab_size = len(chars)

print(f"Tamaño del Vocabulario (|V|): {vocab_size} caracteres únicos")
print(f"Vocabulario: {''.join(chars[:30])}...")

# Crear mapeos bidireccionales entre caracteres e IDs numéricos
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for i, ch in enumerate(chars)}


def encode(s: str) -> list[int]:
    """Convierte una cadena de texto en una lista de IDs discretos."""
    return [char_to_id[ch] for ch in s]


def decode(l: list[int]) -> str:
    """Convierte una lista de IDs discretos de vuelta a una cadena de texto."""
    return "".join([id_to_char[i] for i in l])


# Ejemplo de tokenización sobre una frase de El Quijote
sample_text = "En un lugar de la Mancha"
sample_ids = encode(sample_text)
print(f"\nTexto de muestra: '{sample_text}'")
print(f"IDs tokenizados (T): {sample_ids}")
print(f"Texto decodificado: '{decode(sample_ids)}'\n")

# ------------------------------------------------------------------------------
# 2. Definición de Hiperparámetros de la Arquitectura
# ------------------------------------------------------------------------------
# d_model: Dimensión del espacio vectorial continuo (embedding dimension)
# max_len (L): Longitud de contexto máxima (ventana de atención)
# batch_size (B): Número de secuencias procesadas en paralelo
d_model = 64
max_len = 32
batch_size = 2

print(f"--- 2. HIPERPARÁMETROS DEL BLOQUE 1 ---")
print(f"Dimensión del modelo (d_model): {d_model}")
print(f"Longitud de contexto (max_len / L): {max_len}")
print(f"Tamaño del batch (batch_size / B): {batch_size}\n")


# ------------------------------------------------------------------------------
# 3. Clase PyTorch para el Bloque 1 (Input Embeddings)
# ------------------------------------------------------------------------------
class InputEmbeddingBlock(nn.Module):
    """Bloque 1 de la arquitectura Transformer:

    - W_E: Matriz de Embedding de Tokens (|V| x d_model)
    - P: Matriz de Posición Aprendible (max_len x d_model)
    """

    def __init__(self, vocab_size: int, d_model: int, max_len: int):
        super().__init__()
        # Matriz de Embedding de Tokens (W_E)
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=d_model
        )

        # Matriz de Embedding Posicional (P)
        self.position_embedding = nn.Embedding(
            num_embeddings=max_len, embedding_dim=d_model
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Args:
            idx: Tensor de IDs de entrada de dimensión (B, L)

        Returns:
            X: Tensor de salida de dimensión (B, L, d_model)
        """
        B, L = idx.shape

        # 1. Lookup de Tokens: W_E(T) -> Tensor (B, L, d_model)
        x_tok = self.token_embedding(idx)

        # 2. Generar posiciones de 0 a L-1 -> Tensor (L,)
        positions = torch.arange(0, L, device=idx.device)

        # Lookup de Posiciones: P(pos) -> Tensor (L, d_model)
        x_pos = self.position_embedding(positions)

        # 3. Suma Posicional: X = X_tok + P
        x = x_tok + x_pos

        return x, x_tok, x_pos


# ------------------------------------------------------------------------------
# 4. Clase PyTorch para el Bloque 2: Normalización de Capa (LayerNorm)
# ------------------------------------------------------------------------------
class LayerNorm(nn.Module):
    """Bloque 2: Normalización de Capa (Layer Normalization desde Cero)

    Calcula la media (μ) y la varianza (σ²) a lo largo de la dimensión de características (d_model)
    para cada token de forma independiente, normaliza a media 0 y varianza 1, y aplica
    parámetros aprendibles de escala (γ) y desplazamiento (β).
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Vector de escala (γ) inicializado a unos [d_model]
        self.gamma = nn.Parameter(torch.ones(d_model))
        # Vector de desplazamiento (β) inicializado a ceros [d_model]
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor):
        """Args:
            x: Tensor de entrada de dimensión (B, L, d_model)

        Returns:
            x_norm: Tensor normalizado de dimensión (B, L, d_model)
            mean: Media calculada por token (B, L, 1)
            var: Varianza calculada por token (B, L, 1)
        """
        # 1. Media μ a lo largo de d_model (dim=-1), keepdim=True mantiene (B, L, 1)
        mean = x.mean(dim=-1, keepdim=True)

        # 2. Varianza σ² a lo largo de d_model (dim=-1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # 3. Estandarización: X_hat = (X - μ) / sqrt(σ² + ε)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)

        # 4. Escalado y Desplazamiento: X_norm = γ * X_hat + β
        x_norm = self.gamma * x_hat + self.beta

        return x_norm, mean, var


# ------------------------------------------------------------------------------
# 5. Clase PyTorch para el Bloque 3: Causal Self-Attention (1 Cabeza)
# ------------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """Bloque 3: Mecanismo de Causal Self-Attention de 1 Cabeza (Single-Head)

    Calcula la atención entre tokens en la dimensión d_model:
    - Query (Q = X @ W_Q): Lo que cada token 'busca' comprender de su contexto.
    - Key (K = X @ W_K): La 'etiqueta/descriptor' de lo que cada token ofrece a los demás.
    - Value (V = X @ W_V): El 'contenido informativo real' que cada token transmitirá.
    - Q @ K^T: Mide la afinidad/relevancia entre la búsqueda de i y la etiqueta de j.
    - A @ V: Transfiere la información de V ponderada por los pesos de atención A.
    """

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        # Proyecciones lineales para Query, Key y Value
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        # Proyección de salida W_O
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Máscara Causal fija (L x L): Matriz triangular de unos (tril)
        # register_buffer guarda el tensor en el módulo sin ser un parámetro entrenable
        mask = torch.tril(torch.ones(max_len, max_len))
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor):
        """Args:
            x: Tensor de entrada normalizado de dimensión (B, L, d_model)

        Returns:
            y_att: Tensor de salida de atención de dimensión (B, L, d_model)
            Q, K, V: Tensores proyectados de dimensión (B, L, d_model)
            attention_weights: Matriz de atención enmascarada con Softmax (B, L, L)
        """
        B, L, d_model = x.shape

        # 1. Proyecciones Lineales: (B, L, d_model) -> (B, L, d_model)
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # 2. Producto Punto Escalado: S = (Q @ K^T) / sqrt(d_model) -> (B, L, L)
        # Multiplicación matricial: [B, L, d_model] @ [B, d_model, L] -> [B, L, L]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_model**0.5)

        # 3. Enmascaramiento Causal (Masking)
        # Donde la máscara sea 0 (triángulo superior estricto / futuro), colocamos -inf
        scores = scores.masked_fill(self.mask[:L, :L] == 0, float("-inf"))

        # 4. Pesos de Atención Softmax (por filas, dim=-1)
        # Los valores -inf pasan a ser exactamente 0.0 en la probabilidad
        attention_weights = torch.softmax(scores, dim=-1)

        # 5. Ponderación de Valores: A @ V -> [B, L, L] @ [B, L, d_model] -> [B, L, d_model]
        out = torch.matmul(attention_weights, V)

        # 6. Proyección final de salida W_O
        y_att = self.out_proj(out)

        return y_att, Q, K, V, attention_weights


# ------------------------------------------------------------------------------
# 6. Clase PyTorch para el Bloque 5: Perceptrón Multicapa / Feed-Forward (MLP)
# ------------------------------------------------------------------------------
class FeedForward(nn.Module):
    """Bloque 5: Red Feed-Forward Posición a Posición (MLP)

    Procesa cada vector de token de forma independiente:
    1. Proyección lineal de expansión: d_model -> 4 * d_model (64 -> 256)
    2. Activación no lineal GELU
    3. Proyección lineal de reducción: 4 * d_model -> d_model (256 -> 64)
    """

    def __init__(self, d_model: int):
        super().__init__()
        d_ff = 4 * d_model
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor):
        """Args:
            x: Tensor de entrada (B, L, d_model)

        Returns:
            y_mlp: Tensor procesado de dimensión (B, L, d_model)
            h_lin: Tensor proyectado de expansión (B, L, 4 * d_model)
            h_act: Tensor tras activación GELU (B, L, 4 * d_model)
        """
        # 1. Expansión: (B, L, d_model) -> (B, L, 4 * d_model)
        h_lin = self.fc1(x)

        # 2. Activación No Lineal GELU
        h_act = self.gelu(h_lin)

        # 3. Reducción: (B, L, 4 * d_model) -> (B, L, d_model)
        y_mlp = self.fc2(h_act)

        return y_mlp, h_lin, h_act


# ------------------------------------------------------------------------------
# 7. Demostración y Verificación de Dimensiones
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Instanciamos los bloques
    embedding_block = InputEmbeddingBlock(vocab_size, d_model, max_len)
    layernorm1 = LayerNorm(d_model)
    attention_block = CausalSelfAttention(d_model, max_len)
    layernorm2 = LayerNorm(d_model)
    mlp_block = FeedForward(d_model)

    # Lote de ejemplo (Batch)
    raw_seq1 = text[:max_len]
    raw_seq2 = text[100 : 100 + max_len]

    batch_ids = torch.tensor([encode(raw_seq1), encode(raw_seq2)], dtype=torch.long)

    print("--- 3. EJECUCIÓN BLOQUE 1 (EMBEDDINGS) ---")
    print(f"Tensor de IDs de entrada (idx) [B, L]: {batch_ids.shape}")

    # Pasamos los IDs por el Bloque 1
    x, x_tok, x_pos = embedding_block(batch_ids)

    print(f"Tensor de Embeddings de Token (X_tok) [B, L, d_model]: {x_tok.shape}")
    print(f"Tensor de Embeddings Posicionales (P) [L, d_model]: {x_pos.shape}")
    print(f"Tensor Final de Entrada al Transformer (X = X_tok + P) [B, L, d_model]: {x.shape}")
    print("✅ ¡Bloque 1 de Entrada y Tokenización implementado con éxito!\n")

    print("--- 4. EJECUCIÓN BLOQUE 2 (LAYERNORM 1) ---")
    print(f"X antes de LayerNorm 1 -> Media: {x[0, 0].mean().item():.4f}, Varianza: {x[0, 0].var(unbiased=False).item():.4f}")

    # Pasamos X por la primera LayerNorm
    x_norm1, mean1, var1 = layernorm1(x)

    print(f"Tensor Normalizado (X_norm1) [B, L, d_model]: {x_norm1.shape}")
    print(f"X_norm1 después de LayerNorm 1 -> Media: {x_norm1[0, 0].mean().item():.4f}, Varianza: {x_norm1[0, 0].var(unbiased=False).item():.4f}")
    print("✅ ¡Bloque 2 de Normalización de Capa 1 implementado con éxito!\n")

    print("--- 5. EJECUCIÓN BLOQUE 3 (CAUSAL SELF-ATTENTION - 1 CABEZA) ---")
    # Pasamos X_norm1 por el Bloque 3
    y_att, Q, K, V, att_weights = attention_block(x_norm1)

    print(f"Tensor Query (Q) [B, L, d_model]: {Q.shape}")
    print(f"Tensor Key (K) [B, L, d_model]: {K.shape}")
    print(f"Tensor Value (V) [B, L, d_model]: {V.shape}")
    print(f"Matriz de Pesos de Atención (A) [B, L, L]: {att_weights.shape}")
    print(f"Tensor Final de Atención (Y_att) [B, L, d_model]: {y_att.shape}")

    future_sum = att_weights[0].triu(diagonal=1).sum().item()
    print(f"Suma de pesos asignados a posiciones futuras (debe ser 0.0): {future_sum:.4f}")
    print("✅ ¡Bloque 3 de Causal Self-Attention (1 Cabeza) implementado con éxito!\n")

    print("--- 6. EJECUCIÓN BLOQUE 4 (PRIMERA CONEXIÓN RESIDUAL) ---")
    # Primera suma residual: X_res1 = X + Y_att
    x_res1 = x + y_att

    print(f"Tensor de Entrada Original (X) [B, L, d_model]: {x.shape}")
    print(f"Tensor Salida de Atención (Y_att) [B, L, d_model]: {y_att.shape}")
    print(f"Tensor con Conexión Residual (X_res1 = X + Y_att) [B, L, d_model]: {x_res1.shape}")
    print("✅ ¡Bloque 4 de Conexión Residual 1 implementado con éxito!\n")

    print("--- 7. EJECUCIÓN BLOQUE 5 (LAYERNORM 2 + FEED-FORWARD / MLP) ---")
    # Segunda LayerNorm sobre X_res1
    x_norm2, mean2, var2 = layernorm2(x_res1)
    print(f"Tensor Normalizado 2 (X_norm2) [B, L, d_model]: {x_norm2.shape}")

    # Pasamos X_norm2 por la MLP
    y_mlp, h_lin, h_act = mlp_block(x_norm2)

    print(f"Tensor de Expansión Linear (H_lin) [B, L, 4 * d_model]: {h_lin.shape}")
    print(f"Tensor tras Activación GELU (H_act) [B, L, 4 * d_model]: {h_act.shape}")
    print(f"Tensor Salida MLP (Y_mlp) [B, L, d_model]: {y_mlp.shape}")
    print("✅ ¡Bloque 5 de Perceptrón Multicapa (MLP) implementado con éxito!\n")

    print("--- 8. EJECUCIÓN BLOQUE 6 (SEGUNDA CONEXIÓN RESIDUAL) ---")
    # Segunda suma residual: X_res2 = X_res1 + Y_mlp
    x_res2 = x_res1 + y_mlp

    print(f"Tensor Entrada al Sub-bloque MLP (X_res1) [B, L, d_model]: {x_res1.shape}")
    print(f"Tensor Salida del MLP (Y_mlp) [B, L, d_model]: {y_mlp.shape}")
    print(f"Tensor Final del Bloque Transformer (X_res2 = X_res1 + Y_mlp) [B, L, d_model]: {x_res2.shape}")
    print("✅ ¡Bloque Transformer completo (Atención + MLP + Residuales) ejecutado con éxito!")




