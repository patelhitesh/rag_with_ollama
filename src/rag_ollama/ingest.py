import os
import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import json  # <-- ADD THIS IMPORT

# --- 1. Configuration ---
PDF_SOURCE_DIR = "knowledge_base"  # The folder where your PDFs are stored
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # A fast, effective embedding model
FAISS_INDEX_PATH = "knowledge_base/index/index.faiss"  # The file path to save your index
CHUNKS_FILE_PATH = "knowledge_base/index/chunks.json"  # <-- ADD THIS FILENAME

def extract_text_from_pdfs(pdf_directory):
    # (This function is identical to before)
    print(f"Loading PDFs from '{pdf_directory}'...")
    all_text = ""
    for filename in os.listdir(pdf_directory):
        if filename.endswith(".pdf"):
            file_path = os.path.join(pdf_directory, filename)
            try:
                with open(file_path, 'rb') as pdf_file:
                    reader = PyPDF2.PdfReader(pdf_file)
                    num_pages = len(reader.pages)
                    for page_num in range(num_pages):
                        page = reader.pages[page_num]
                        text = page.extract_text()
                        if text:
                            all_text += text # + "\n"
                print(f"  Successfully loaded: {filename}")
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
    if not all_text:
        print("Warning: No text was extracted.")
    return all_text

def main():
    # --- PHASE 1: LOAD ---
    raw_text = extract_text_from_pdfs(PDF_SOURCE_DIR)
    
    if not raw_text:
        print("Exiting: No text found to process.")
        return

    # --- PHASE 2: CHUNK ---
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_text(raw_text)
    print(f"Total chunks created: {len(chunks)}")
    if not chunks:
        print("Exiting: No chunks were created from the text.")
        return

    # --- PHASE 3: EMBED ---
    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Creating embeddings for chunks...")
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    # --- PHASE 4: STORE ---
    print("Building FAISS index...")
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    
    # Save the index to disk
    faiss.write_index(index, FAISS_INDEX_PATH)
    
    # --- (NEW) PHASE 5: SAVE CHUNKS ---
    print(f"Saving text chunks to '{CHUNKS_FILE_PATH}'...")
    with open(CHUNKS_FILE_PATH, 'w', encoding='utf-8') as f:
        json.dump(chunks, f)
    
    print(f"--- Success! ---")
    print(f"FAISS index saved to '{FAISS_INDEX_PATH}'")
    print(f"Text chunks saved to '{CHUNKS_FILE_PATH}'")

if __name__ == "__main__":
    main()