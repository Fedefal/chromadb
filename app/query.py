from langchain_ollama import OllamaEmbeddings, ChatOllama
import chromadb

query = input("Inserisci la tua domanda sui documenti: ")

# Connetti ChromaDB (dove hai salvato i 1062 chunk)
embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
client = chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_collection("documenti_aziendali")  # Stesso nome di ingest

# Cerca chunk simili alla query
query_emb = embeddings.embed_query(query)
results = collection.query(
    query_embeddings=[query_emb], 
    n_results=5, 
    include=["documents", "metadatas"]
)

# LLM genera risposta basata sui chunk trovati
llm = ChatOllama(model="llama3.2", base_url="http://localhost:11434")
context = "\n\n".join(results["documents"][0])
prompt = f"""Contesto dai documenti aziendali:

{context}

Domanda: {query}

Rispondi in italiano, usando solo le informazioni del contesto:"""

response = llm.invoke(prompt)
print("\n RISPOSTA:", response.content)
