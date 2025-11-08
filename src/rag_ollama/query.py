import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import requests  # <-- Import requests

# --- 1. Configuration ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Must match the model from ingest.py
FAISS_INDEX_PATH = "knowledge_base/index/index.faiss"
CHUNKS_FILE_PATH = "knowledge_base/index/chunks.json"
OLLAMA_MODEL = "gemma3:1b"  # The model you are serving with Ollama
TOP_K = 3  # Number of relevant chunks to retrieve

# (NEW) Define Ollama API endpoints
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/generate"  # Updated endpoint for generation

def build_prompt(query, context_chunks):
    """
    Builds a prompt for the LLM, incorporating the retrieved context.
    """
    # (This function is identical to before)
    context = "\n\n---\n\n".join(context_chunks)
    prompt_template = f"""
    You are a helpful assistant. Answer the user's question based ONLY on the following story.
    If the answer is not found in the context, say "I do not have that information."

    STORY:
    {context}

    QUESTION:
    {query}
    """
    return prompt_template

def load_knowledge():
    """
    Loads the FAISS index and text chunks from disk.
    """
    # 1. Load FAISS index
    try:
        index = faiss.read_index(FAISS_INDEX_PATH)
    except Exception as e:
        print(f"Error loading FAISS index: {e}\nDid you run 'ingest.py' first?")
        return

    # 2. Load text chunks
    try:
        with open(CHUNKS_FILE_PATH, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
    except Exception as e:
        print(f"Error loading chunks file: {e}\nDid you run the *updated* 'ingest.py'?")
        return

    return index, chunks

def get_context(query, index, chunks, top_k=TOP_K):
    """
    Retrieves the top_k relevant text chunks from the FAISS index for the given query.
    """
    # 1. Load embedding model
    model = SentenceTransformer(EMBEDDING_MODEL)

    # 2. Embed the query
    query_embedding = model.encode([query]).astype("float32")
    
    # 3. Search the index
    distances, indices = index.search(query_embedding, top_k)
    retrieved_chunks = [chunks[i] for i in indices[0]]
    
    return retrieved_chunks

def get_llm_response(query, index, chunks):
    """
    Sends the prompt to the Ollama API and returns the generated response.
    """
    # Get context for the query
    context_chunks = get_context(query, index, chunks, top_k=TOP_K)

    # Build prompt
    prompt = build_prompt(query, context_chunks)

    # Prepare the payload for the /api/chat endpoint
    api_payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_CHAT_URL, json=api_payload)
        response.raise_for_status()

        try:
            json_chunk = response.json()
            message = json_chunk.get('response', '')
            return message
        except Exception as e:
            print(f"Error parsing response: {e}\nRaw response: {response.text}")
            return "Error: Unable to parse response from Ollama."
    except Exception as e:
        print(f"Error communicating with Ollama API: {e}")
        return f"Error: {e}"


def main():
    # --- PHASE 1: LOAD ALL COMPONENTS ---
    print("Loading components...")
    
    # 1. Load FAISS index
    try:
        index = faiss.read_index(FAISS_INDEX_PATH)
    except Exception as e:
        print(f"Error loading FAISS index: {e}\nDid you run 'ingest.py' first?")
        return

    # 2. Load text chunks
    try:
        with open(CHUNKS_FILE_PATH, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
    except Exception as e:
        print(f"Error loading chunks file: {e}\nDid you run the *updated* 'ingest.py'?")
        return

    # 3. Load embedding model
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # --- (CHANGED) 4. Check Ollama connection ---
    print("Checking Ollama connection...")
    try:
        response = requests.get(OLLAMA_BASE_URL)
        response.raise_for_status() # Raise an exception for bad status codes
        print(f"Connected to Ollama at {OLLAMA_BASE_URL}")
    except requests.exceptions.RequestException as e:
        print(f"Error connecting to Ollama at {OLLAMA_BASE_URL}: {e}")
        print("Please ensure Ollama is running.")
        return

    print("--- System Ready. Ask your questions. ---")

    # --- PHASE 2: RUN THE QUERY LOOP ---
    while True:
        try:
            # 1. Get user query
            query = input("\nYour question (or 'exit'): ")
            print("User query received: " + query) # Debugger
            if query.lower() == 'exit':
                break
                
            # 2. Embed the query
            print("Embedding query...")
            query_embedding = model.encode([query]).astype("float32")
            
            # 3. Retrieve (The "R" in RAG)
            print(f"Searching index for {TOP_K} relevant chunks...")
            distances, indices = index.search(query_embedding, TOP_K)
            retrieved_chunks = [chunks[i] for i in indices[0]]
            
            print("Retrieved Chunks:" + retrieved_chunks[0])  # Debugger

            # 4. Build the prompt
            prompt = build_prompt(query, retrieved_chunks)
            
            # 5. Generate (The "G" in RAG) ---
            print("Sending prompt to Ollama API...")
            print("\n--- Prompt Sent to Ollama : " + prompt)
            
            # 6. Prepare the payload for the /api/chat endpoint
            api_payload = {
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            }

            response = requests.post(OLLAMA_CHAT_URL, json=api_payload)
            response.raise_for_status()

            try:
                json_chunk = response.json()
                message_part = json_chunk.get('response', '')
                print(message_part)
            except Exception as e:
                print(f"Error parsing response: {e}\nRaw response: {response.text}")
            print("---------------")

        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()