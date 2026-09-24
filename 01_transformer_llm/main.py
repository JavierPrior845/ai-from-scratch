import os
import torch
import torch.nn as nn
import torch.nn.functional as F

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


# División de los datos en Entrenamiento (90%) y Validación (10%)
data_tensor = torch.tensor(encode(text), dtype=torch.long)
n_train = int(0.9 * len(data_tensor))
train_data = data_tensor[:n_train]
val_data = data_tensor[n_train:]


def get_batch(split: str, batch_size: int, max_len: int, device: str = "cpu"):
    """Generador de Lotes (x, y):
    - x: Fragmentos de entrada de longitud L [B, L]
    - y: Mismos fragmentos desplazados 1 carácter a la derecha [B, L] (targets)
    """
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - max_len, (batch_size,))
    x = torch.stack([data[i : i + max_len] for i in ix])
    y = torch.stack([data[i + 1 : i + max_len + 1] for i in ix])
    return x.to(device), y.to(device)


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
# 7. Bloque Transformer Completo (TransformerBlock)
# ------------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """Bloque Transformer completo (Pre-LayerNorm architecture):

    1. LayerNorm 1 + Causal Self-Attention + Residual Connection
    2. LayerNorm 2 + FeedForward (MLP) + Residual Connection
    """

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, max_len)
        self.ln2 = LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(self, x: torch.Tensor):
        # 1. Pre-LayerNorm + Atención + Residual 1
        x_norm1, _, _ = self.ln1(x)
        x_att, _, _, _, _ = self.attn(x_norm1)
        x = x + x_att

        # 2. Pre-LayerNorm + MLP + Residual 2
        x_norm2, _, _ = self.ln2(x)
        x_mlp, _, _ = self.mlp(x_norm2)
        x = x + x_mlp

        return x


# ------------------------------------------------------------------------------
# 8. Modelo Transformer Completo Decoder-Only (TransformerLM)
# ------------------------------------------------------------------------------
class TransformerLM(nn.Module):
    """Modelo Transformer Decoder-Only Completo:

    - Bloque 1: Input Embedding + Positional Embedding
    - N Bloques Transformer (TransformerBlock)
    - LayerNorm Final
    - Bloque 7: Proyección Final al Vocabulario (LM Head W_U) -> Logits [B, L, |V|]
    """

    def __init__(
        self, vocab_size: int, d_model: int, max_len: int, num_layers: int = 4
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)

        # N capas independientes apiladas en un ModuleList
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, max_len) for _ in range(num_layers)]
        )

        # LayerNorm final
        self.ln_f = LayerNorm(d_model)

        # Bloque 7: Cabeza de lenguaje (LM Head W_U) -> Proyecta d_model a vocab_size
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """Args:
            idx: Tensor de IDs de entrada (B, L)
            targets: Tensor de IDs objetivo desplazados (B, L)

        Returns:
            logits: Tensor de predicciones sin normalizar (B, L, vocab_size)
            loss: Pérdida Cross-Entropy (si se proporcionan targets)
        """
        B, L = idx.shape

        # 1. Embeddings de Token y Posición
        x_tok = self.token_embedding(idx)
        positions = torch.arange(0, L, device=idx.device)
        x_pos = self.position_embedding(positions)
        x = x_tok + x_pos  # (B, L, d_model)

        # 2. Pase secuencial a través de las N capas del Transformer
        for block in self.blocks:
            x = block(x)

        # 3. LayerNorm Final
        x_final, _, _ = self.ln_f(x)

        # 4. Bloque 7: Proyección final a Logits del Vocabulario (W_U)
        logits = self.lm_head(x_final)  # (B, L, vocab_size)

        if targets is None:
            loss = None
        else:
            B, L, C = logits.shape
            logits_flat = logits.view(B * L, C)
            targets_flat = targets.view(B * L)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        """Generación de texto autorregresiva token a token:
        - idx: Tensor inicial de prompt de forma (B, T)
        - max_new_tokens: Número de caracteres adicionales a generar
        """
        max_len = self.position_embedding.num_embeddings
        for _ in range(max_new_tokens):
            # Recortar el contexto al tamaño máximo permitido max_len
            idx_cond = idx[:, -max_len:]
            # Pase hacia adelante para obtener logits
            logits, _ = self(idx_cond)
            # Tomar los logits de la última posición predicha
            logits = logits[:, -1, :]
            # Convertir a probabilidades con Softmax
            probs = F.softmax(logits, dim=-1)
            # Muestrear el siguiente token probabilísticamente
            idx_next = torch.multinomial(probs, num_samples=1)
            # Añadir el nuevo token generado al final de la secuencia
            idx = torch.cat((idx, idx_next), dim=1)
        return idx



# ------------------------------------------------------------------------------
# 9. Demostración, Entrenamiento y Generación de Texto Autorregresiva
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # Hiperparámetros del Entrenamiento
    num_layers = 4
    batch_size = 32
    max_len = 32
    max_steps = 1000
    learning_rate = 1e-3
    eval_interval = 200

    print("--- 3. VERIFICACIÓN Y ENTRENAMIENTO DEL MODELO TRANSFORMER ---")
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        max_len=max_len,
        num_layers=num_layers,
    )

    # 1. Probar un lote con get_batch y calcular el Loss inicial
    xb, yb = get_batch("train", batch_size=batch_size, max_len=max_len)
    logits, loss = model(xb, yb)

    print(f"Tensor de entrada (x) [B, L]: {xb.shape}")
    print(f"Tensor objetivo (y) [B, L]: {yb.shape}")
    print(f"Tensor de Logits [B, L, vocab_size]: {logits.shape}")
    print(f"Pérdida Inicial (Cross-Entropy Loss): {loss.item():.4f}\n")

    # 2. Generar texto SIN entrenar (Pesos Aleatorios)
    prompt_str = "En un lugar de la "
    context_ids = torch.tensor([encode(prompt_str)], dtype=torch.long)

    print(f"--- 4. MUESTRA DE GENERACIÓN SIN ENTRENAR ---")
    print(f"Prompt Semilla: '{prompt_str}'")
    gen_untrained = model.generate(context_ids, max_new_tokens=100)
    print(f"Texto Generado (Aleatorio):\n{decode(gen_untrained[0].tolist())}\n")

    # 3. Bucle de Entrenamiento con Optimizador AdamW
    print(f"--- 5. ENTRENANDO EL MODELO ({max_steps} PASOS CON ADAMW) ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(50)
            for k in range(50):
                X, Y = get_batch(split, batch_size=batch_size, max_len=max_len)
                _, l = model(X, Y)
                losses[k] = l.item()
            out[split] = losses.mean()
        model.train()
        return out

    for step in range(1, max_steps + 1):
        # Muestrear un lote de entrenamiento
        xb, yb = get_batch("train", batch_size=batch_size, max_len=max_len)

        # Pase hacia adelante y cálculo de loss
        logits, loss = model(xb, yb)

        # Pase hacia atrás (Backpropagation) y actualización de pesos
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Evaluación periódica
        if step % eval_interval == 0 or step == max_steps:
            losses = estimate_loss()
            print(
                f"Paso {step:4d}/{max_steps} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}"
            )

    print("\n✅ ¡Entrenamiento del Transformer completado con éxito!\n")

    # 4. Generar texto DESPUÉS de Entrenar
    print(f"--- 6. MUESTRA DE GENERACIÓN DESPUÉS DEL ENTRENAMIENTO ---")
    print(f"Prompt Semilla: '{prompt_str}'")
    gen_trained = model.generate(context_ids, max_new_tokens=200)
    print(f"Texto Generado por el Modelo:\n{decode(gen_trained[0].tolist())}")






