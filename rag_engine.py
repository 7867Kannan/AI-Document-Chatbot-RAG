import faiss
import numpy as np

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. LOAD EMBEDDING MODEL
# ==========================================

print("\n[INFO] Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("[SUCCESS] Embedding model loaded!")

print(
    "[INFO] Embedding dimensions:",
    model.get_embedding_dimension()
)


# ==========================================
# 2. CREATE FAISS VECTOR DATABASE
# ==========================================

def create_vector_store(chunks):

    if not chunks:
        raise ValueError("No document chunks available.")

    texts = [chunk["text"] for chunk in chunks]

    print("\n[INFO] Generating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    # Get embedding dimensions
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Store embeddings
    index.add(embeddings)

    print("[SUCCESS] FAISS database created!")

    print("[INFO] Total vectors:", index.ntotal)

    print("[INFO] Vector dimensions:", dimension)

    return index, chunks


# ==========================================
# 3. SEMANTIC SEARCH
# ==========================================

def search_documents(
    query,
    index,
    chunks,
    top_k=2,
    similarity_threshold=0.40
):

    if not query.strip():
        return []

    if index.ntotal == 0:
        return []

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Normalize query vector
    faiss.normalize_L2(query_embedding)

    # Retrieve nearest chunks
    k = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        k
    )

    results = []

    # Process retrieved results
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        if score < similarity_threshold:
            continue

        chunk = chunks[idx]

        results.append({

            "text": chunk["text"],

            "page": chunk["page"],

            "score": float(score)

        })

    return results


# ==========================================
# 4. DISPLAY SEARCH RESULTS
# ==========================================

def display_results(results):

    if not results:

        print("\n[INFO] No sufficiently relevant content found.")

        return

    print("\n========== RETRIEVED DOCUMENT CONTENT ==========")

    for number, result in enumerate(results, start=1):

        print(f"\nResult {number}")

        print("Page:", result["page"])

        print("Similarity:", round(result["score"], 4))

        print("Content:", result["text"])

    print("\n================================================")