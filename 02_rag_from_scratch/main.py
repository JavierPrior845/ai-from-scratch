"""
Bloque 1: Estrategias de Chunking (Segmentación de Texto)
Implementación desde cero sin librerías externas pesadas.
"""

from typing import List, Dict, Any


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


if __name__ == "__main__":
    sample_text = (
        "El Retrieval-Augmented Generation (RAG) combina búsqueda de información y generación de lenguaje.\n\n"
        "El primer paso del pipeline es el chunking. Un texto largo no cabe de manera eficiente o pierde granularidad "
        "en los embeddings si se procesa como un único bloque.\n\n"
        "Al aplicar solapamiento (overlap), evitamos cortar oraciones o ideas clave en los bordes de cada fragmento. "
        "El chunking semántico por párrafos respeta la estructura natural del documento antes de considerar el tamaño."
    )

    print("=== Demo 1: Ventana Deslizante (chunk_size=120, overlap=30) ===")
    window_chunks = sliding_window_chunking(sample_text, chunk_size=120, overlap=30)
    for c in window_chunks:
        print(f"[{c['chunk_id']}] ({c['start_idx']}:{c['end_idx']}) -> {repr(c['text'])}")

    print("\n=== Demo 2: Chunking por Párrafos (max_chunk_size=180, overlap=30) ===")
    para_chunks = semantic_paragraph_chunking(sample_text, max_chunk_size=180, overlap=30)
    for c in para_chunks:
        print(f"[{c['chunk_id']}] -> {repr(c['text'])}")
