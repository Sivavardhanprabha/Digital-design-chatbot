import fitz
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

print("1. Booting up PyMuPDF engine...")
pdf_path = "digital_design.pdf"
doc = fitz.open(pdf_path)

full_text = ""

print(f"2. Scanning {len(doc)} pages. This might take a few seconds...")

for page_num, page in enumerate(doc):
    text = page.get_text()
    if text:
        full_text += text.replace('\n', ' ') + " "

print("3. Cleaning and normalizing the data...")
clean_text = " ".join(full_text.split())

print("4. Slicing into overlapping chunks...")
chunk_size = 800
overlap = 100
step = chunk_size - overlap

chunks = []

for i in range(0, len(clean_text), step):
    chunks.append(clean_text[i:i + chunk_size])

print(f"   Total chunks created: {len(chunks)}")

print("5. Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("6. Converting chunks into embeddings...")
vectors = model.encode(chunks)

print("7. Converting embeddings to NumPy float32 format...")
vectors_as_numpy = np.array(vectors).astype("float32")

print("8. Building FAISS index...")
dimension = vectors_as_numpy.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(vectors_as_numpy)

print("9. Saving FAISS index to disk...")
faiss.write_index(index, "textbook_vector_db.index")

print("10. Saving chunk text to disk...")
with open("textbook_chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("\n=== DATABASE BUILD COMPLETE ===")
print(f"Pages Read: {len(doc)}")
print(f"Chunks Saved: {len(chunks)}")
print("Saved files:")
print("- textbook_vector_db.index")
print("- textbook_chunks.pkl")
print("================================")