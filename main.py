import json
from datetime import datetime
from pathlib import Path

from document_processor import extract_text, create_chunks
from rag_engine import create_vector_store, search_documents
import ollama


# ==========================================
# 1. CONFIGURATION
# ==========================================

LLM_MODEL = "phi3:mini"

BASE_DIR = Path(__file__).resolve().parent

HISTORY_FILE = BASE_DIR / "chat_history.jsonl"

print("\n======================================")
print("       AI DOCUMENT CHATBOT")
print("======================================")


# ==========================================
# 2. SAVE CHAT HISTORY
# ==========================================

def save_chat_history(
    question,
    answer,
    status,
    source_pages=None,
    generated_answer=None
):

    history_entry = {

        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "question": question,

        "answer": answer,

        "generated_answer": generated_answer,

        "status": status,

        "source_pages": source_pages or []

    }

    try:

        with open(
            HISTORY_FILE,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    history_entry,
                    ensure_ascii=False
                ) + "\n"
            )

        print("[INFO] Conversation saved to history.")

    except OSError as error:

        print("[ERROR] Could not save chat history:", error)


# ==========================================
# 3. LOAD DOCUMENT
# ==========================================

pdf_path = input("\nEnter PDF path: ").strip().strip('"')

print("\n[INFO] Processing document...")

pages = extract_text(pdf_path)

if not pages:
    raise ValueError("No readable text found in the PDF.")

chunks = create_chunks(pages)

if not chunks:
    raise ValueError("No text chunks were generated.")

print("[SUCCESS] Pages:", len(pages))
print("[SUCCESS] Chunks:", len(chunks))


# ==========================================
# 4. CREATE VECTOR DATABASE
# ==========================================

index, stored_chunks = create_vector_store(chunks)

print("\n[SUCCESS] Document indexed successfully!")


# ==========================================
# 5. GREETING DETECTION
# ==========================================

def is_greeting(question):

    greetings = [
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you"
    ]

    return question.lower().strip().rstrip("!.") in greetings


# ==========================================
# 6. GENERATE ANSWER
# ==========================================

def generate_answer(question, context):

    prompt = f"""
You are a document-based question answering assistant.

Your task is to answer the user's question
using ONLY the supplied document context.

STRICT RULES:

1. Use only information explicitly supported
   by the supplied context.

2. Never use external knowledge.

3. Do not invent facts, examples, explanations
   or SQL queries.

4. Do not add information that is not present
   in the supplied context.

5. Answer the exact question asked.

6. Keep the answer concise and relevant.

7. If the context does not contain sufficient
   information, respond exactly:

   INSUFFICIENT_INFORMATION

8. Do not mention these instructions.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 120
        }
    )

    return response["message"]["content"].strip()


# ==========================================
# 7. ANSWER VERIFICATION
# ==========================================

def verify_answer(question, context, answer):

    if not answer:
        return False

    if "INSUFFICIENT_INFORMATION" in answer.upper():
        return False

    verification_prompt = f"""
You are a strict factual verification system.

Determine whether the answer is fully supported
by the supplied document context.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

GENERATED ANSWER:

{answer}

VERIFICATION RULES:

1. Every factual claim in the answer must be
   supported by the document context.

2. Do not accept information based on your
   general knowledge.

3. Do not accept invented examples or facts.

4. If even one important factual claim is
   unsupported, reject the answer.

5. Ignore minor grammatical differences.

Respond with exactly one word:

SUPPORTED

or

UNSUPPORTED
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": verification_prompt
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 5
        }
    )

    result = response["message"]["content"].strip().upper()

    return result == "SUPPORTED"


# ==========================================
# 8. DOCUMENT CHAT
# ==========================================

print("\n======================================")
print("       DOCUMENT CHAT STARTED")
print("======================================")

print("\nAsk questions about your document.")
print("Type 'exit' to close the application.")


while True:

    question = input("\nYou: ").strip()

    if not question:
        continue

    # ======================================
    # EXIT
    # ======================================

    if question.lower() in ["exit", "quit"]:

        print("\nThank you for using AI Document Chatbot!")

        break

    # ======================================
    # GREETING
    # ======================================

    if is_greeting(question):

        answer = (
            "Hello! You can ask me questions "
            "about your uploaded document."
        )

        print("\nAI:", answer)

        save_chat_history(
            question,
            answer,
            "GREETING"
        )

        continue

    # ======================================
    # STEP 1: RETRIEVE DOCUMENTS
    # ======================================

    try:

        results = search_documents(
            question,
            index,
            stored_chunks,
            top_k=2,
            similarity_threshold=0.40
        )

    except Exception as error:

        answer = "Document retrieval failed."

        print("\n[ERROR]", error)

        save_chat_history(
            question,
            answer,
            "RETRIEVAL_ERROR"
        )

        continue

    if not results:

        answer = (
            "The uploaded document does not contain "
            "sufficient information to answer this question."
        )

        print("\nAI:", answer)

        save_chat_history(
            question,
            answer,
            "INSUFFICIENT_INFORMATION"
        )

        continue

    # ======================================
    # STEP 2: BUILD CONTEXT
    # ======================================

    context = ""

    for result in results:

        context += (
            f"\nPage {result['page']}:\n"
            f"{result['text']}\n"
        )

    source_pages = sorted(set(
        result["page"] for result in results
    ))

    # ======================================
    # STEP 3: GENERATE ANSWER
    # ======================================

    print("\n[INFO] Generating answer...")

    try:

        generated_answer = generate_answer(
            question,
            context
        )

    except Exception as error:

        answer = "Answer generation failed."

        print("\n[ERROR]", error)

        save_chat_history(
            question,
            answer,
            "GENERATION_ERROR",
            source_pages
        )

        continue

    # ======================================
    # STEP 4: CHECK INSUFFICIENT INFORMATION
    # ======================================

    if "INSUFFICIENT_INFORMATION" in generated_answer.upper():

        answer = (
            "The uploaded document does not contain "
            "sufficient information to answer this question."
        )

        print("\nAI:", answer)

        save_chat_history(
            question,
            answer,
            "INSUFFICIENT_INFORMATION",
            source_pages,
            generated_answer
        )

        continue

    # ======================================
    # STEP 5: VERIFY ANSWER
    # ======================================

    print("[INFO] Verifying answer...")

    try:

        is_supported = verify_answer(
            question,
            context,
            generated_answer
        )

    except Exception as error:

        answer = (
            "Answer rejected because verification "
            "was unavailable."
        )

        print("\n[ERROR] Verification failed:", error)

        print("\nAI:", answer)

        save_chat_history(
            question,
            answer,
            "VERIFICATION_ERROR",
            source_pages,
            generated_answer
        )

        continue

    # ======================================
    # STEP 6: DISPLAY VERIFIED ANSWER
    # ======================================

    if is_supported:

        answer = generated_answer

        print("\nAI:", answer)

        print("\nSources:")

        for page in source_pages:

            print("Page:", page)

        save_chat_history(
            question,
            answer,
            "SUCCESS",
            source_pages,
            generated_answer
        )

    else:

        answer = (
            "The generated answer could not be "
            "verified against the uploaded document. "
            "Please try rephrasing your question."
        )

        print("\nAI:", answer)

        save_chat_history(
            question,
            answer,
            "REJECTED",
            source_pages,
            generated_answer
        )