import faiss
from sentence_transformers import SentenceTransformer
import PyPDF2
import numpy as np
import pickle
import os

# Load local embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')  # lightweight & fast

def pdf_to_vectors(pdf_path):
    # Read PDF
    print(f"📄 Reading PDF: {pdf_path}")
    with open(pdf_path, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        total_pages = len(pdf_reader.pages)

        page_texts = []
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text() or ""
            page_texts.append({
                'text': page_text,
                'page_number': page_num + 1
            })

        text = ''.join([p['text'] for p in page_texts])

    print(f"📊 Total pages: {total_pages}")
    print(f"📊 Total text length: {len(text):,} characters")
    print(f"📊 Average characters per page: {len(text) // total_pages:,}")

    # Create chunks
    chunks = []
    chunk_metadata = []

    chunk_size = 500
    step = 400
    for i in range(0, len(text), step):
        chunk_text = text[i:i + chunk_size]
        if chunk_text.strip() == "":
            continue
        chunks.append(chunk_text)
        estimated_page = min((i // (len(text) // total_pages)) + 1, total_pages)
        chunk_metadata.append({
            'start_pos': i,
            'estimated_page': estimated_page
        })

    print(f"✂️  Created {len(chunks)} chunks")

    # Generate embeddings locally
    print("🔄 Generating embeddings locally...")
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)

    # Create FAISS index
    print("🗂️  Creating FAISS index...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype('float32'))

    # Save to files
    print("💾 Saving to files...")
    faiss.write_index(index, "vectors.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump({
            'chunks': chunks,
            'metadata': chunk_metadata,
            'total_pages': total_pages
        }, f)

    print("✅ Vector database created successfully!")
    print(f"📁 Files saved: vectors.index, chunks.pkl")
    print(f"📊 Vector shape: {embeddings.shape}")
    print(f"🔢 Sample vector (first 5 dims): {embeddings[0][:5]}")

    return embeddings, chunks

# Usage
if __name__ == "__main__":
    pdf_file = "/home/cartrabbit/Documents/latest/Delta Wing web Details final version.pdf"  # Update path
    embeddings, chunks = pdf_to_vectors(pdf_file)

    print("\n🎉 Setup complete! You can now query your PDF locally!")

