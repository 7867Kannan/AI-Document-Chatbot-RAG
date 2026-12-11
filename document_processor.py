import pymupdf


# FUNCTION 1: Extract text from PDF
def extract_text(pdf_path):

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text()

        if text.strip():

            pages.append({
                "page": page_number + 1,
                "text": text
            })

    document.close()

    return pages


# FUNCTION 2: Divide text into smaller chunks
def create_chunks(pages, chunk_size=500, overlap=100):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "page": page["page"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


# MAIN PROGRAM
if __name__ == "__main__":

    pdf_path = input("Enter PDF path: ")

    pages = extract_text(pdf_path)

    print("\nTotal pages:", len(pages))

    chunks = create_chunks(pages)

    print("Total chunks:", len(chunks))

    if chunks:

        print("\nFirst chunk:")
        print(chunks[0]["text"])

        print("\nSource page:", chunks[0]["page"])