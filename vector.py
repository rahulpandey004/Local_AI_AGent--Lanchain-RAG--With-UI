# pdf_to_chroma_minimal.py
# pip install pymupdf pandas langchain-ollama langchain-chroma langchain-core
import os, hashlib
import fitz                             # PyMuPDF
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

PDF_PATH = "DIP Kanpur Nagar.pdf"
DB_DIR = "./chroma_langchain_db"
COLLECTION = "pdf_docs"
EMB = OllamaEmbeddings(model="mxbai-embed-large")

# simple chunker: ~1000 chars with 200 overlap
def chunk_text(text, size=1000, overlap=200):
    chunks=[]
    i=0
    n=len(text)
    while i<n:
        j=i+size
        if j<n:
            # try cut at sentence end
            k=text.rfind(".", i, j)
            if k>i: j=k+1
        chunk=text[i:j].strip()
        if chunk:
            chunks.append((i,j,chunk))
        i=max(j-overlap, j) if j<n else j
    return chunks

def extract_and_build_docs(pdf_path):
    doc = fitz.open(pdf_path)
    file_hash = hashlib.sha256(open(pdf_path,"rb").read()).hexdigest()[:16]
    docs=[]
    for pno in range(doc.page_count):
        page_text = doc.load_page(pno).get_text("text")
        if not page_text.strip(): 
            continue
        for idx, (start,end,txt) in enumerate(chunk_text(page_text)):
            chunk_id = f"pdf-{file_hash}-p{pno+1}-c{idx+1}"
            meta = {
                "source": os.path.abspath(pdf_path),
                "page": pno+1,
                "chunk_id": chunk_id,
            }
            docs.append(Document(page_content=txt, metadata=meta, id=chunk_id))
    return docs

# only ingest if DB folder not present (same idea as your CSV code)
add_documents = not os.path.exists(DB_DIR) or not os.listdir(DB_DIR)
vector_store = Chroma(collection_name=COLLECTION, persist_directory=DB_DIR, embedding_function=EMB)

if add_documents:
    documents = extract_and_build_docs(PDF_PATH)
    ids = [d.id for d in documents]
    print(f"Indexing {len(documents)} chunks ...")
    vector_store.add_documents(documents=documents, ids=ids)
    try: vector_store.persist()
    except: pass
else:
    print("DB exists — skipping ingestion.")

retriever = vector_store.as_retriever(search_kwargs={"k":5})
# example usage: hits = retriever.get_relevant_documents("your query")
