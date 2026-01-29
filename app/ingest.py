from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import chromadb

print("Inizio ingestion PDF...")

# 1. Carica PDF dalla cartella docs/
loader = PyPDFDirectoryLoader("../docs/")
docs = loader.load()
print(f"Caricati {len(docs)} documenti PDF")

# 2. Split in chunk piccoli
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Creati {len(chunks)} chunk di testo")

# 3. Embeddings con Ollama (Docker)
embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")

# 4. ChromaDB (Docker)
client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_or_create_collection("documenti_aziendali")

# 5. Salva tutto
ids = [f"chunk_{i}" for i in range(len(chunks))]
texts = [chunk.page_content for chunk in chunks]
metadata = [chunk.metadata for chunk in chunks]

collection.add(embeddings=embeddings.embed_documents(texts), 
               documents=texts, 
               metadatas=metadata, 
               ids=ids)

print(f" SALVATO in ChromaDB: {collection.count()} vettori")
