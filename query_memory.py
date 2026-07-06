import sys
import chromadb
from datetime import datetime

def query_episodic_memory(search_term):
    try:
        chroma_client = chromadb.PersistentClient(path="./memory_db")
        memory_collection = chroma_client.get_or_create_collection(name="office_memory")
    except Exception as e:
        print(f"[Error] Failed to connect to ChromaDB: {e}")
        return

    if memory_collection.count() == 0:
        print("-> Database is empty. Waiting for camera to log some visual memories.")
        return

    try:
        results = memory_collection.query(
            query_texts=[search_term], 
            n_results=5,
            include=["documents", "metadatas"] 
        )
    except Exception as e:
        print(f"[Error] Query failed: {e}")
        return
        
    if not results or 'documents' not in results or not results['documents'][0]:
        print(f"-> No memories found matching '{search_term}'.")
        return

    print(f"\nLast seen instances related to '{search_term}':")
    docs = results['documents'][0]
    metas = results['metadatas'][0] if results['metadatas'] else []
    
    for i, doc in enumerate(docs):
        time_str = "Unknown time"
        loc_str = "unknown_location"
        if i < len(metas) and metas[i]:
            time_val = metas[i].get('timestamp', 0.0)
            if time_val:
                time_str = datetime.fromtimestamp(time_val).strftime('%I:%M %p, %Y-%m-%d')
            else:
                time_str = metas[i].get('readable', time_str)
            loc_str = metas[i].get('location', loc_str)
            
        print(f" * Scene details (near {loc_str}) at {time_str}:\n   \"{doc}\"")

if __name__ == "__main__":
    target = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Search memory: ")
    if target:
        query_episodic_memory(target)