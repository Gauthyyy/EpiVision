import time
import chromadb
import ollama
import threading
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Episodic Intelligence Engine API")

# Enable CORS so your future web/mobile front-ends can talk to it cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ChromaDB Client
chroma_client = chromadb.PersistentClient(path="./memory_db")
memory_collection = chroma_client.get_or_create_collection(name="office_memory")

# Global Ollama Lock to serialize queries
ollama_lock = threading.Lock()

@app.get("/health")
def health():
    return {"status": "online", "timestamp": time.time()}

@app.get("/recent")
def get_recent(limit: int = 20):
    """Returns the most recent semantic state changes logged by the camera."""
    try:
        results = memory_collection.get()
        if not results or 'documents' not in results or not results['documents']:
            return []
            
        docs = results['documents']
        metas = results['metadatas']
        ids = results['ids']
        
        items = []
        for i in range(len(docs)):
            m = metas[i] if metas else {}
            timestamp = m.get('timestamp', 0.0)
            readable = m.get('readable', 'Unknown time')
            location = m.get('location', 'an unknown location')
            items.append({
                "object_id": ids[i],
                "label": docs[i],
                "location": location,
                "timestamp": timestamp,
                "readable_time": readable
            })
            
        # Sort by timestamp descending
        items.sort(key=lambda x: x['timestamp'], reverse=True)
        return items[:limit]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/find")
def find_object(q: str):
    """Semantic location search matching the previous endpoint scheme."""
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required.")
        
    try:
        if memory_collection.count() == 0:
            return {"found": False, "answer": "I haven't logged any visual memories yet."}
            
        results = memory_collection.query(
            query_texts=[q],
            n_results=1,
            include=["documents", "metadatas"]
        )
        
        if not results or 'documents' not in results or not results['documents'][0]:
            return {"found": False, "answer": f"I haven't seen any {q} yet."}
            
        doc = results['documents'][0][0]
        meta = results['metadatas'][0][0] if results['metadatas'] else {}
        time_val = meta.get('timestamp', 0.0)
        readable = meta.get('readable', 'Unknown time')
        location = meta.get('location', 'an unknown location')
        
        hours_ago = (time.time() - time_val) / 3600
        
        return {
            "found": True,
            "label": q,
            "location": location,
            "timestamp": time_val,
            "hours_ago": round(hours_ago, 2),
            "answer": f"I saw the {q} (described as: '{doc}') near {location} at {readable}."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ask")
def ask_memory(q: str):
    """Semantic Q&A search over physical episodic memories using Qwen2.5 RAG."""
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required.")
        
    try:
        if memory_collection.count() == 0:
            return {"found": False, "answer": "I haven't logged any visual memories yet."}
            
        # 1. Query ChromaDB
        results = memory_collection.query(
            query_texts=[q],
            n_results=3,
            include=["documents", "metadatas"]
        )
        
        if not results or 'documents' not in results or not results['documents'][0]:
            return {"found": False, "answer": "I don't remember seeing anything related to that."}
            
        # 2. Build Context
        context_lines = []
        docs = results['documents'][0]
        metas = results['metadatas'][0] if results['metadatas'] else []
        
        for i, doc in enumerate(docs):
            time_str = "Unknown time"
            loc_str = "an unknown location"
            if i < len(metas) and metas[i]:
                time_str = metas[i].get('readable', time_str)
                loc_str = metas[i].get('location', loc_str)
            
            # Context formatting structured for clean pronoun injection
            context_lines.append(f"At {time_str}, while looking at {loc_str}, the camera observed: {doc}")
            
        context_string = "\n".join(context_lines)
        
        # 3. Prompt Qwen2.5 with lock
        reasoning_prompt = f"""
        ### INSTRUCTION:
        You are an episodic memory assistant for smart glasses. 
        Synthesize an answer using the provided Visual History Data.
        DO NOT output any "Thinking...", "<think>", or "Reasoning Process" blocks. 
        Provide the final answer directly as a single natural, casual sentence.

        User asked: "{q}"
        
        Visual History Data:
        {context_string}
        
        Synthesize the data and respond relative to the item. 
        Example: "The phone was seen on your desk at 03:14 PM."
        If the location data says 'an unknown location', phrase it as 'somewhere'.
        If the item isn't in the data, reply: "I haven't seen that object recently."
        """
        
        with ollama_lock:
            response = ollama.chat(
                model='qwen2.5:3b-instruct',
                messages=[{'role': 'user', 'content': reasoning_prompt}],
                options={'temperature': 0.1}
            )
            
        final_text = response['message']['content'].strip()
        return {"found": True, "answer": final_text, "context": context_lines}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))