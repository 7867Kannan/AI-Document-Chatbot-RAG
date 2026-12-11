from document_processor import extract_text, create_chunks

from rag_engine import create_vector_store, search_documents


# Step 1: Load PDF
pdf_path = input("Enter PDF path: ").strip().strip('"')

print("\n[INFO] Extracting document...")

pages = extract_text(pdf_path)

print("[SUCCESS] Pages extracted:", len(pages))


# Step 2: Create chunks
chunks = create_chunks(pages)

print("[SUCCESS] Chunks created:", len(chunks))


# Step 3: Generate embeddings and FAISS index
index, stored_chunks = create_vector_store(chunks)

print("[SUCCESS] Vector database created!")

print("Total vectors:", index.ntotal)


# Step 4: Ask a question
while True:

    query = input("\nAsk a question (or type exit): ")

    if query.lower() == "exit":
        break

    results = search_documents(query, index, stored_chunks)

    print("\n========== SEARCH RESULTS ==========")

    for result in results:

        print("\nPage:", result["page"])

        print("Similarity:", round(result["score"], 4))

        print("Content:", result["text"][:300])

print("\nTesting completed!")