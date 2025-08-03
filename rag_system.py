import os
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from dotenv import load_dotenv
import time
from groq import Groq # <-- Import Groq

# --- CONFIGURATION ---
load_dotenv()
PDF_DIRECTORY = "biology_docs"
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'

# We don't need a generative model name here anymore, 
# as we will specify it in the function call.

# Chunking parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# --- HELPER FUNCTIONS (load_and_parse_pdfs, chunk_documents, etc. remain the same) ---
# ... (Keep all your other functions exactly as they were) ...

def load_and_parse_pdfs(directory: str) -> list[dict]:
    """
    Loads all PDF files from a directory, extracts text, and includes metadata.
    """
    documents = []
    print(f"Loading PDFs from '{directory}'...")
    if not os.path.isdir(directory):
        print(f"Error: Directory '{directory}' not found.")
        return []
    for filename in os.listdir(directory):
        if filename.lower().endswith(".pdf"):
            filepath = os.path.join(directory, filename)
            try:
                with fitz.open(filepath) as doc:
                    text = ""
                    for page in doc:
                        text += page.get_text()
                    if text.strip():
                        documents.append({"text": text, "source": filename})
                        print(f"  - Loaded and parsed {filename}")
                    else:
                        print(f"  - Warning: No text extracted from {filename}")
            except Exception as e:
                print(f"  - Error processing {filename}: {e}")
    return documents

def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Splits the text of each document into smaller, overlapping chunks.
    """
    print("\nChunking documents...")
    all_chunks = []
    for doc in documents:
        text = doc["text"]
        source = doc["source"]
        if not text:
            continue
        for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk_text = text[i:i + CHUNK_SIZE]
            all_chunks.append({"text": chunk_text, "source": source})
    print(f"Created {len(all_chunks)} chunks.")
    return all_chunks

def create_vector_store(chunks: list[dict], model: SentenceTransformer):
    """
    Creates a FAISS vector store from the text chunks.
    """
    print("\nCreating vector store... (This may take a while for large document sets)")
    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(chunk_texts, show_progress_bar=True)
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(np.array(embeddings).astype('float32'))
    print("Vector store created successfully.")
    return index, chunks

def search_vector_store(query: str, index: faiss.Index, chunks: list[dict], model: SentenceTransformer, k: int = 5) -> list[dict]:
    """
    Searches the vector store for the most relevant chunks.
    """
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding).astype('float32'), k)
    relevant_chunks = [chunks[i] for i in indices[0]]
    return relevant_chunks

# ==================================================================
# ===> THIS IS THE ONLY FUNCTION YOU NEED TO REPLACE <===
# ==================================================================
def generate_answer(query: str, context_chunks: list[dict]):
    """
    Generates an answer using the Groq API (Llama 3) based on the query and retrieved context.
    """
    try:
        # Initialize the Groq client
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

        context = "\n---\n".join([chunk['text'] for chunk in context_chunks])
        sources = set([chunk['source'] for chunk in context_chunks])

        # We create a system prompt and a user prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert biology assistant. Your task is to answer the user's question based *only* "
                    "on the provided context from their biology documents. If the context does not contain the answer, "
                    "state that clearly. Do not use any external knowledge."
                )
            },
            {
                "role": "user",
                "content": f"**Context from documents:**\n{context}\n\n**User's Question:**\n{query}"
            }
        ]

        print("\nGenerating answer with Groq (Llama 3)...")
        
        # Make the API call
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="llama3-8b-8192", # A great, fast model from Meta
        )

        answer = chat_completion.choices[0].message.content
        answer_with_sources = answer + f"\n\n**Sources:** {', '.join(sources)}"
        return answer_with_sources

    except Exception as e:
        return f"An error occurred while generating the answer with Groq: {e}"

# --- MAIN EXECUTION (remains the same) ---

def main():
    """
    Main function to run the RAG system.
    """
    print("Initializing RAG system...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    documents = load_and_parse_pdfs(PDF_DIRECTORY)
    if not documents:
        print("No documents were loaded. Please check the 'biology_docs' directory.")
        return

    chunks = chunk_documents(documents)
    if not chunks:
        print("No chunks were created from the documents.")
        return
        
    vector_store, chunk_list = create_vector_store(chunks, embedding_model)

    print("\n--- Biology RAG System is Ready ---")
    print("Type your question and press Enter. Type 'exit' to quit.")
    
    while True:
        query = input("\nAsk a question: ")
        if query.lower() == 'exit':
            break
        if not query.strip():
            continue

        start_time = time.time()
        
        relevant_chunks = search_vector_store(query, vector_store, chunk_list, embedding_model)
        
        answer = generate_answer(query, relevant_chunks)
        
        end_time = time.time()
        
        print("\n--- Answer ---")
        print(answer)
        print(f"\n(Responded in {end_time - start_time:.2f} seconds)")


if __name__ == "__main__":
    main()
