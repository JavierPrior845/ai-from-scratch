"""
Implementación de RAG (Retrieval-Augmented Generation) desde cero.
Estructurado en bloques pedagógicos independientes con PyTorch.

Bloque 1: Estrategias de Chunking (Segmentación de Texto)
Bloque 2: Embeddings Semánticos y Normalización L2
"""

from typing import List, Dict, Any, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# BLOQUE 1: ESTRATEGIAS DE CHUNKING (SEGMENTACIÓN DE TEXTO)
# ==============================================================================
# Basado en docs.md (Bloque 1). Divide texto largo en fragmentos procesables
# controlando el tamaño máximo (chunk_size) y solapamiento (overlap).

def sliding_window_chunking(
    text: str, chunk_size: int = 200, overlap: int = 50
) -> List[Dict[str, Any]]:
    """Divide texto en fragmentos utilizando una ventana deslizante de caracteres.
    
    Fórmulas:
        step = chunk_size - overlap
        Rango chunk i: [i * step, i * step + chunk_size]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe ser >= 0 y menor que chunk_size.")

    step = chunk_size - overlap
    chunks: List[Dict[str, Any]] = []
    text_len = len(text)

    start = 0
    chunk_id = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text = text[start:end]
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_idx": start,
            "end_idx": end,
        })
        chunk_id += 1
        start += step
        if end == text_len:
            break

    return chunks


def semantic_paragraph_chunking(
    text: str, max_chunk_size: int = 300, overlap: int = 50
) -> List[Dict[str, Any]]:
    """Divide respetando saltos de línea dobles (\\n\\n) antes de truncar por tamaño.
    
    Si un párrafo individual excede max_chunk_size, se subdivide aplicando ventana deslizante.
    """
    raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    current_buffer = ""
    for para in raw_paragraphs:
        # Si un solo párrafo supera el tamaño máximo permitido, subdividirlo
        if len(para) > max_chunk_size:
            if current_buffer:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": current_buffer.strip(),
                })
                chunk_id += 1
                current_buffer = ""

            sub_chunks = sliding_window_chunking(para, chunk_size=max_chunk_size, overlap=overlap)
            for sc in sub_chunks:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": sc["text"],
                })
                chunk_id += 1
            continue

        # Acumular párrafos mientras quepan en el tamaño máximo
        potential_text = f"{current_buffer}\n\n{para}".strip() if current_buffer else para
        if len(potential_text) <= max_chunk_size:
            current_buffer = potential_text
        else:
            if current_buffer:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": current_buffer,
                })
                chunk_id += 1
            current_buffer = para

    if current_buffer:
        chunks.append({
            "chunk_id": chunk_id,
            "text": current_buffer,
        })

    return chunks


# ==============================================================================
# BLOQUE 2: EMBEDDINGS SEMÁNTICOS (VECTORIZACIÓN & NORMALIZACIÓN L2)
# ==============================================================================
# Basado en docs.md (Bloque 2).
#
# Convierte cadenas de texto en vectores densos unitarios en R^d.
# Implementa:
#   1. Tokenización por sub-palabras/términos y generación de máscaras de atención.
#   2. Extracción de estados latentes contextuales (H in R^[B, L, d]).
#   3. Mean-Pooling ponderado por máscara (elimina contaminación por padding).
#   4. Normalización euclidiana L2 (||v||_2 = 1) para reducir Similitud Coseno
#      a un simple producto escalar directo: sim(u, v) = u · v^T.

class SimpleTokenizer:
    """Tokenizador léxico con vocabulario dinámico para propósitos pedagógicos.
    
    Separa texto en palabras/tokens, asigna IDs y genera tensores con padding
    y máscara de atención binaria (1 = token real, 0 = relleno).
    """
    def __init__(self):
        # Tokens especiales canónicos
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.token_to_id: Dict[str, int] = {self.pad_token: 0, self.unk_token: 1}
        self.id_to_token: Dict[int, str] = {0: self.pad_token, 1: self.unk_token}

    def build_vocab(self, texts: List[str]) -> None:
        """Construye el vocabulario a partir de una lista de textos."""
        for text in texts:
            words = self._tokenize(text)
            for w in words:
                if w not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[w] = idx
                    self.id_to_token[idx] = w

    def _tokenize(self, text: str) -> List[str]:
        """Limpia caracteres de puntuación simples y separa por espacios."""
        clean_text = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
        return [w for w in clean_text.split() if w]

    def encode(self, texts: List[str], max_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convierte una lista de textos en tensores por lotes:
        
        Returns:
            input_ids: Tensor de dimensión [B, L] con IDs de tokens.
            attention_mask: Tensor de dimensión [B, L] (1 para tokens reales, 0 para padding).
        """
        tokenized_seqs = [self._tokenize(t) for t in texts]
        if not tokenized_seqs:
            return torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.float32)

        actual_max_len = max(len(seq) for seq in tokenized_seqs) if max_len is None else max_len
        actual_max_len = max(actual_max_len, 1)

        batch_ids = []
        batch_masks = []

        pad_id = self.token_to_id[self.pad_token]
        unk_id = self.token_to_id[self.unk_token]

        for seq in tokenized_seqs:
            ids = [self.token_to_id.get(w, unk_id) for w in seq[:actual_max_len]]
            mask = [1.0] * len(ids)

            # Relleno con padding hasta actual_max_len
            padding_len = actual_max_len - len(ids)
            ids.extend([pad_id] * padding_len)
            mask.extend([0.0] * padding_len)

            batch_ids.append(ids)
            batch_masks.append(mask)

        return (
            torch.tensor(batch_ids, dtype=torch.long),
            torch.tensor(batch_masks, dtype=torch.float32),
        )

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)


class SemanticEmbeddingModel(nn.Module):
    """Modelo de embeddings con pooling con máscara y normalización L2.
    
    Flujo matemático:
      1. T, Mask = Tokenizer(texts)
      2. H = W_E(T) + P(pos)  --> Estados densos contextuales [B, L, d]
      3. s_sum = sum_j (H_j * Mask_j)  --> Suma ponderada [B, d]
      4. v_raw = s_sum / clamp(sum_j Mask_j, min=1e-9) --> Mean-Pooling [B, d]
      5. v_hat = v_raw / (||v_raw||_2 + eps) --> Proyección a hiperesfera unitaria S^{d-1}
    """
    def __init__(self, vocab_size: int, d_model: int = 64, max_seq_len: int = 128):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Tabla de embeddings de tokens (W_E)
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=0,
        )

        # Embedding posicional (P)
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=d_model,
        )

        # Proyección lineal interna para interacción de características
        self.proj = nn.Linear(d_model, d_model)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Args:
            input_ids: Tensor [B, L] con índices de tokens.
            attention_mask: Tensor [B, L] con 1.0 en tokens reales y 0.0 en padding.
            
        Returns:
            normalized_embeddings: Tensor [B, d_model] con norma L2 = 1.0.
        """
        B, L = input_ids.shape
        device = input_ids.device

        # 1. Lookup de tokens: [B, L, d_model]
        x_tok = self.token_embedding(input_ids)

        # 2. Lookup de posiciones: [1, L, d_model]
        positions = torch.arange(0, L, device=device).unsqueeze(0)
        positions = positions.clamp(max=self.max_seq_len - 1)
        x_pos = self.position_embedding(positions)

        # 3. Suma de token + posición y paso por proyección: [B, L, d_model]
        h = F.relu(self.proj(x_tok + x_pos))

        # 4. Mean-Pooling ponderado por la máscara:
        #    Expandimos la máscara de [B, L] a [B, L, d_model]
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(h)
        
        #    Suma de las representaciones únicamente en tokens válidos
        sum_embeddings = torch.sum(h * mask_expanded, dim=1)  # [B, d_model]
        
        #    Cantidad de tokens reales por secuencia (evitando división por cero)
        sum_mask = attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)  # [B, 1]
        
        #    Promedio de embeddings (v_raw)
        v_raw = sum_embeddings / sum_mask  # [B, d_model]

        # 5. Normalización Euclidiana L2:
        #    ||v_raw||_2 = sqrt(sum(v_j^2))
        #    v_norm = v_raw / ||v_raw||_2
        v_norm = F.normalize(v_raw, p=2, dim=-1, eps=1e-9)

        return v_norm


def compute_cosine_similarity(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Calcula la similitud coseno entre dos conjuntos de vectores.
    
    Si ambos tensores están normalizados en norma L2, la similitud es
    simplemente la multiplicación matricial (producto escalar):
        sim(u, v) = u · v^T
    """
    return torch.matmul(u, v.T)


# ==============================================================================
# PRUEBAS Y DEMOSTRACIÓN (BLOQUES 1 Y 2)
# ==============================================================================
if __name__ == "__main__":
    sample_text = (
        "El Retrieval-Augmented Generation (RAG) combina búsqueda de información y generación de lenguaje.\n\n"
        "El primer paso del pipeline es el chunking. Un texto largo no cabe de manera eficiente o pierde granularidad "
        "en los embeddings si se procesa como un único bloque.\n\n"
        "Al aplicar solapamiento (overlap), evitamos cortar oraciones o ideas clave en los bordes de cada fragmento. "
        "El chunking semántico por párrafos respeta la estructura natural del documento antes de considerar el tamaño."
    )

    print("=" * 70)
    print("DEMO BLOQUE 1: ESTRATEGIAS DE CHUNKING")
    print("=" * 70)
    
    print("\n--- 1. Ventana Deslizante (chunk_size=120, overlap=30) ---")
    window_chunks = sliding_window_chunking(sample_text, chunk_size=120, overlap=30)
    for c in window_chunks:
        print(f"[{c['chunk_id']}] ({c['start_idx']}:{c['end_idx']}) -> {repr(c['text'])}")

    print("\n--- 2. Chunking por Párrafos (max_chunk_size=180, overlap=30) ---")
    para_chunks = semantic_paragraph_chunking(sample_text, max_chunk_size=180, overlap=30)
    for c in para_chunks:
        print(f"[{c['chunk_id']}] -> {repr(c['text'])}")

    print("\n" + "=" * 70)
    print("DEMO BLOQUE 2: GENERACIÓN DE EMBEDDINGS Y NORMALIZACIÓN L2")
    print("=" * 70)

    # 1. Extraer textos de los chunks generados en el Bloque 1
    corpus_chunks = [c["text"] for c in para_chunks]
    
    # 2. Inicializar y construir vocabulario con el corpus
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(corpus_chunks)
    
    # Añadir queries de prueba al vocabulario para asegurar tokenización completa
    test_queries = [
        "El primer paso del pipeline es el chunking",
        "Generación de lenguaje y búsqueda de información",
    ]
    tokenizer.build_vocab(test_queries)
    
    print(f"\nTamaño del vocabulario construido: {tokenizer.vocab_size} tokens")

    # 3. Instanciar el modelo de embeddings
    d_model = 64
    embedding_model = SemanticEmbeddingModel(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        max_seq_len=64,
    )
    embedding_model.eval()

    # 4. Tokenizar corpus de chunks y obtener embeddings
    chunk_ids, chunk_mask = tokenizer.encode(corpus_chunks)
    with torch.no_grad():
        doc_embeddings = embedding_model(chunk_ids, chunk_mask)

    print(f"Dimensión del tensor de Documentos (M_docs): {list(doc_embeddings.shape)} [N, d]")

    # 5. Comprobar que los vectores están perfectamente normalizados (Norma L2 = 1.0)
    norms = torch.norm(doc_embeddings, p=2, dim=-1)
    print(f"Norma L2 de cada embedding (debe ser 1.0): {norms.tolist()}")

    # 6. Codificar queries y calcular similitud directa mediante producto punto
    query_ids, query_mask = tokenizer.encode(test_queries)
    with torch.no_grad():
        query_embeddings = embedding_model(query_ids, query_mask)

    similarity_matrix = compute_cosine_similarity(query_embeddings, doc_embeddings)
    print(f"\nMatriz de Similitud (Queries x Chunks): {list(similarity_matrix.shape)}")
    for q_idx, query in enumerate(test_queries):
        print(f"\nQuery: '{query}'")
        for d_idx, chunk_text in enumerate(corpus_chunks):
            score = similarity_matrix[q_idx, d_idx].item()
            print(f"  -> Similitud con Chunk {d_idx} ({score:.4f}): {repr(chunk_text[:60])}...")
