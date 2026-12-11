\# AI Document Chatbot Using Retrieval-Augmented Generation (RAG)



\## Project Overview



AI Document Chatbot is a terminal-based application that allows users to ask questions about PDF documents and receive context-based answers using Retrieval-Augmented Generation (RAG).



The system extracts text from PDF documents, divides it into smaller chunks, generates semantic embeddings, and stores them in a FAISS vector database. When a user asks a question, the system retrieves relevant document content and uses a locally running Large Language Model to generate an answer.



\## Technologies Used



\- Python

\- Retrieval-Augmented Generation (RAG)

\- Sentence Transformers

\- all-MiniLM-L6-v2

\- FAISS

\- Ollama

\- Phi-3 Mini

\- PyMuPDF

\- NumPy



\## Key Features



\- PDF text extraction.

\- Text chunking with overlapping segments.

\- Semantic embedding generation.

\- FAISS-based vector similarity search.

\- Context-based answer generation.

\- Source page identification.

\- Answer verification using an LLM.

\- Rejection of unsupported answers.

\- Automatic conversation history storage.



\## System Architecture



1\. PDF document is uploaded or placed in the documents folder.

2\. PyMuPDF extracts the document text.

3\. Extracted text is divided into overlapping chunks.

4\. Sentence Transformers converts chunks into numerical embeddings.

5\. FAISS stores and searches the embeddings.

6\. Relevant document chunks are retrieved for a user query.

7\. Ollama runs Phi-3 Mini to generate an answer using the retrieved context.

8\. An additional verification step checks whether the generated answer is supported by the retrieved content.

9\. Conversation details can be stored in a local history file.



\## Installation



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

```



\### 2. Navigate into the project



```bash

cd AI\_DOCUMENT\_CHATBOT

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Install Ollama



Download Ollama from:



https://ollama.com/



\### 5. Download the language model



```bash

ollama pull phi3:mini

```



\### 6. Run the application



```bash

python main.py

```



\## Project Structure



```text

AI\_DOCUMENT\_CHATBOT/

│

├── documents/

├── vector\_store/

├── document\_processor.py

├── rag\_engine.py

├── test\_rag.py

├── main.py

├── requirements.txt

├── .gitignore

└── README.md

```



\## Important Notes



\- Place your PDF document in the documents folder.

\- Configure the PDF path in the application before running it.

\- The embedding model is downloaded automatically when required.

\- Ollama must be installed and the Phi-3 Mini model must be available locally.

\- The answer verification mechanism is an additional safeguard, not a guarantee against hallucinations.



\## Project Status



Functional terminal-based RAG prototype.



\## Author



B.Tech Artificial Intelligence and Data Science Student

