
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import os

# Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Vector database
client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="my_documents"
)


# Read PDF
def read_pdf(file_path):
    reader = PdfReader(file_path)
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append((page_num, text))

    return pages


# Split text into chunks
def split_text(text, chunk_size=500, overlap=75):
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# Add PDF to database
def add_pdf(file_path):
    pages = read_pdf(file_path)

    chunks = []
    metadata = []
    ids = []

    filename = os.path.basename(file_path)

    for page_num, text in pages:

        page_chunks = split_text(text)

        for i, chunk in enumerate(page_chunks):

            chunks.append(chunk)

            metadata.append({
                "source": filename,
                "page": page_num
            })

            ids.append(
                f"{filename}_{page_num}_{i}"
            )

    if not chunks:
        return 0

    embeddings = model.encode(chunks).tolist()

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata
    )

    return len(chunks)


# Retrieve PDF information
def retrieve_context(question):
    if collection.count() == 0:
        return []

    embedding = model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=embedding,
        n_results=min(3, collection.count())
    )

    retrieved = []

    for i, document in enumerate(results["documents"][0]):

        meta = results["metadatas"][0][i]

        retrieved.append({
            "text": document,
            "source": meta["source"],
            "page": meta["page"]
        })

    return retrieved
