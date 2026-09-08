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
# 3. Clase PyTorch para el Bloque de Embeddings
# ------------------------------------------------------------------------------
class InputEmbeddingBlock(nn.Module):
    """Bloque 1 de la arquitectura Transformer:

    - W_E: Matriz de Embedding de Tokens (|V| x d_model)
    - P: Matriz de Posición Aprendible (max_len x d_model)
    """

    def __init__(self, vocab_size: int, d_model: int, max_len: int):
        super().__init__()
        # Matriz de Embedding de Tokens (W_E)
        # Busca la fila correspondiente a cada token_id y devuelve un vector de dimensión d_model
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=d_model
        )

        # Matriz de Embedding Posicional (P)
        # Asigna un vector aprendible a cada posición [0, 1, ..., max_len - 1]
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

        # 1. Lookup de Tokens: W_E(T) -> Tensor de forma (B, L, d_model)
        x_tok = self.token_embedding(idx)

        # 2. Generar posiciones de 0 a L-1 -> Tensor (L,)
        positions = torch.arange(0, L, device=idx.device)

        # Lookup de Posiciones: P(pos) -> Tensor de forma (L, d_model)
        x_pos = self.position_embedding(positions)

        # 3. Suma Posicional: X = X_tok + P
        # x_pos se difunde (broadcast) a lo largo del batch B: (B, L, d_model) + (L, d_model)
        x = x_tok + x_pos

        return x, x_tok, x_pos


# ------------------------------------------------------------------------------
# 4. Demostración y Verificación de Dimensiones
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Instanciamos el bloque
    embedding_block = InputEmbeddingBlock(vocab_size, d_model, max_len)

    # Creamos un lote de ejemplo (Batch) extrayendo 2 fragmentos de texto de longitud L=32
    raw_seq1 = text[:max_len]
    raw_seq2 = text[100 : 100 + max_len]

    # Convertimos a IDs y luego a un Tensor de PyTorch (B, L)
    batch_ids = torch.tensor([encode(raw_seq1), encode(raw_seq2)], dtype=torch.long)

    print("--- 3. EJECUCIÓN Y TRACE DE TENSORES ---")
    print(f"Tensor de IDs de entrada (idx) [B, L]: {batch_ids.shape}")

    # Pasamos los IDs por el Bloque 1
    x, x_tok, x_pos = embedding_block(batch_ids)

    print(
        f"Tensor de Embeddings de Token (X_tok) [B, L, d_model]: {x_tok.shape}"
    )
    print(f"Tensor de Embeddings Posicionales (P) [L, d_model]: {x_pos.shape}")
    print(
        f"Tensor Final de Entrada al Transformer (X = X_tok + P) [B, L, d_model]: {x.shape}"
    )

    print("\n✅ ¡Bloque 1 de Entrada y Tokenización implementado con éxito!")
