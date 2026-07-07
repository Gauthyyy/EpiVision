import cv2
import time
import threading
import sys
import os
import chromadb
import ollama
from vision_llm_client import VisionClient
from anchor_engine import AnchorEngine
from camera_stream import ThreadedCamera

# Lock to prevent concurrent Ollama queries from choking the local engine
ollama_lock = threading.Lock()

# Initialize Vector DB (ChromaDB)
chroma_client = chromadb.PersistentClient(path="./memory_db")
memory_collection = chroma_client.get_or_create_collection(name="office_memory")

RUNNING = True
LOG_INTERVAL = 20.0  # Cooldown rate of memory logging

# --- BACKGROUND EVENT-DRIVEN LOGGER ---
def visual_logger_thread():
    global RUNNING
    
    # print("[System] Background Vision Logger initializing...")
    vision_client = VisionClient()
    anchor_engine = AnchorEngine()
    
    # Decoupled thread-safe camera
    try:
        cap = ThreadedCamera(0)
    except Exception as e:
        print(f"\n[Fatal Error] Camera thread failed: {e}")
        RUNNING = False
        return
        
    time.sleep(2) # Hardware warm-up buffer

    # --- MOG2 Setup (Calibrated for High Noise Rejection) ---
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=75, detectShadows=True)
    MIN_MOTION_AREA = 100000
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    
    LAST_LOG_TIME = 0
    last_processed_frame_id = -1
    
    # print("[System] Camera armed. Motion-triggered cortex is active.")

    while RUNNING:
        current_time = time.time()
        
        # 1. Cooldown Gate
        if (current_time - LAST_LOG_TIME) < LOG_INTERVAL:
            time.sleep(0.5)
            continue
            
        ret, frame, frame_id = cap.read()
        if not ret or frame is None:
            time.sleep(0.1)
            continue
            
        if frame_id == last_processed_frame_id:
            time.sleep(0.01)
            continue
        last_processed_frame_id = frame_id
        
        # 2. Downsample frame for motion check to save CPU
        h, w = frame.shape[:2]
        target_w = 320
        scale = target_w / w if w > target_w else 1.0
        if scale < 1.0:
            small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small_frame = frame
            
        # Add Gaussian Blur to eliminate false motion triggers from sensor noise
        gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        blurred_frame = cv2.GaussianBlur(gray_small, (21, 21), 0)
            
        fg_mask = back_sub.apply(blurred_frame)
        _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_ERODE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)
        
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scaled_min_area = MIN_MOTION_AREA * (scale ** 2)
        
        motion_detected = False
        for contour in contours:
            if cv2.contourArea(contour) > scaled_min_area:
                motion_detected = True
                break
                
        if motion_detected:
            # 3. Motion triggered! Retrieve room anchor and map it to natural phrasing
            raw_anchor = anchor_engine.get_anchor(frame)
            
            # --- CONVERSATIONAL ANCHOR MAPPING ---
            anchor_map = {
                "desk": "your desk",
                "bed": "your bed",
                "door": "the main entrance door",
                "kitchen": "the kitchen counter"
            }
            if raw_anchor == "unknown_location":
                current_anchor = "an unknown location"
            else:
                current_anchor = anchor_map.get(raw_anchor, f"the {raw_anchor}")
            
            sys.stdout.write("\n[TRIGGER] Visual delta detected. Pinging Moondream...\nAsk your Memory: ")
            sys.stdout.flush()
            
            with ollama_lock:
                description = vision_client.describe_frame(frame)
                
            if description:
                # Clean watermark/placeholder artifacts from description
                description_clean = description
                if any(sub in description.lower() for sub in ["iriun webcam", "iriun"]):
                    description_clean = "A scene with camera watermarks visible."
                
                current_time = time.time()
                readable_time = time.strftime("%I:%M %p", time.localtime(current_time))
                
                # 4. Commit to vector store (ChromaDB)
                memory_collection.add(
                    documents=[description_clean],
                    metadatas=[{
                        "timestamp": current_time,
                        "readable": readable_time,
                        "location": current_anchor
                    }],
                    ids=[f"frame_{current_time}"]
                )
                
                LAST_LOG_TIME = current_time
                sys.stdout.write(f"\n[Memory Logged] Spot: {current_anchor} | Info: {description_clean[:60]}...\nAsk your Memory: ")
                sys.stdout.flush()
                
    cap.stop()
    cv2.destroyAllWindows()

# --- MAIN INTERACTIVE RAG CHAT ---
def interactive_chat():
    global RUNNING
    
    # Give a tiny buffer for startup outputs to print cleanly
    time.sleep(1)
    
    print("\n" + "="*65)
    print("EPISODIC MEMORY ENGINE")
    print("Type your question to search memories. Type 'quit' to exit.")
    print("="*65 + "\n")
    
    while RUNNING:
        try:
            query = input("Ask your Memory: ").strip()
            if not query: continue
            
            if query.lower() in ['exit', 'quit']:
                RUNNING = False
                break
                
            if memory_collection.count() == 0:
                print("-> System: Waiting for the camera to log the first frame... (or trigger motion)\n")
                continue

            sys.stdout.write("-> Searching semantic visual memories...\r")
            sys.stdout.flush()

            # 1. Query ChromaDB for a larger pool (n_results=5) to capture multi-day events
            results = memory_collection.query(
                query_texts=[query], 
                n_results=5,
                include=["documents", "metadatas"] 
            )
            
            if not results or 'documents' not in results or not results['documents'][0]:
                print(" " * 45 + "\r", end="")
                print("-> System: No matching memories found.\n")
                continue

            # 2. Reconstruct RAG Context and SORT by timestamp descending (Newest first)
            raw_docs = results['documents'][0]
            raw_metas = results['metadatas'][0] if results['metadatas'] else []
            
            combined_records = []
            for i, doc in enumerate(raw_docs):
                meta = raw_metas[i] if i < len(raw_metas) else {}
                combined_records.append({
                    'doc': doc,
                    'timestamp': meta.get('timestamp', 0.0),
                    'readable': meta.get('readable', 'Unknown time'),
                    'location': meta.get('location', 'an unknown location')
                })
            
            # CRITICAL OPTIMIZATION: Sort matches so today's / the absolute newest observations are first
            combined_records.sort(key=lambda x: x['timestamp'], reverse=True)
            
            # Take only the top 2-3 freshest relevant items to keep the prompt clean
            fresh_records = combined_records[:3]
            
            context_lines = []
            for record in fresh_records:
                context_lines.append(
                    f"At {record['readable']}, while looking at {record['location']}, the camera observed: {record['doc']}"
                )
            
            context_string = "\n".join(context_lines)
            
            # 3. Query Text Model Qwen2.5 with explicit instructions to prioritize the newest entry
            reasoning_prompt = f"""
            ### INSTRUCTION:
            You are an episodic memory assistant for smart glasses. 
            Synthesize an answer using the provided Visual History Data.
            The historical data is pre-sorted from NEWEST to OLDEST. Prioritize the newest entries.
            DO NOT output any "Thinking...", "<think>", or "Reasoning Process" blocks. 
            Provide the final answer directly as a single natural, casual sentence.

            User asked: "{query}"
            
            Visual History Data (Newest to Oldest):
            {context_string}
            
            Synthesize the data and respond relative to the item's most recent known state. 
            Example: "The phone was seen on your desk at 09:26 AM."
            If the location data says 'an unknown location', phrase it as 'somewhere'.
            If the item isn't in the data, reply: "I haven't seen that object recently."
            """
            
            with ollama_lock:
                response = ollama.chat(
                    model='qwen2.5:3b-instruct',
                    messages=[{'role': 'user', 'content': reasoning_prompt}],
                    options={'temperature': 0.1}
                )
                
            print(" " * 45 + "\r", end="") 
            final_text = response['message']['content'].strip()
            print(f"-> {final_text}\n")
            
        except (KeyboardInterrupt, EOFError):
            RUNNING = False
            break
        except Exception as e:
            print(" " * 45 + "\r", end="") 
            print(f"-> Error parsing request: {e}\n")

# --- EXECUTION ENGINE ---
if __name__ == "__main__":
    # Start logger thread as daemon
    logger = threading.Thread(target=visual_logger_thread, daemon=True)
    logger.start()
    
    try:
        interactive_chat()
    except KeyboardInterrupt:
        print("\nShutdown signal caught.")
    finally:
        RUNNING = False
        print("Shutting down episodic memory...")