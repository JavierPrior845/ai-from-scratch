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
# 5. Demostración y Verificación de Dimensiones
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Instanciamos los bloques 1 y 2
    embedding_block = InputEmbeddingBlock(vocab_size, d_model, max_len)
    layernorm_block = LayerNorm(d_model)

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

    print("--- 4. EJECUCIÓN BLOQUE 2 (LAYERNORM) ---")
    # Estadísticas de X antes de LayerNorm (primer token del primer elemento del batch)
    print(f"X antes de LayerNorm -> Media: {x[0, 0].mean().item():.4f}, Varianza: {x[0, 0].var(unbiased=False).item():.4f}")

    # Pasamos X por el Bloque 2
    x_norm, mean, var = layernorm_block(x)

    print(f"Tensor Normalizado (X_norm) [B, L, d_model]: {x_norm.shape}")
    # Estadísticas de X_norm después de LayerNorm (primer token del primer elemento del batch)
    print(f"X_norm después de LayerNorm -> Media: {x_norm[0, 0].mean().item():.4f}, Varianza: {x_norm[0, 0].var(unbiased=False).item():.4f}")

    print("✅ ¡Bloque 2 de Normalización de Capa (LayerNorm) implementado con éxito!")

