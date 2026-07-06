# EpiVision: Edge AI Episodic Memory Engine for Smart Glasses

EpiVision is an asynchronous, low-overhead visual logging and spatial reasoning system designed for wearable edge devices (like smart glasses). By utilizing a dual-engine architecture—pairing lightweight local keypoint matching (spatial anchors) with local Vision-Language Models (VLMs)—EpiVision continuously tracks, identifies, and remembers the physical location and state deltas of objects in the user's environment.

The system minimizes computational overhead and battery drain on edge hardware by gating heavyweight VLM inferences behind background subtraction motion-filters and a local cache-based fingerprinting engine.

---

## System Overview & Architecture

EpiVision runs an event-driven loop that captures incoming frames, evaluates environmental changes, and commits memory states to a semantic vector store.

```mermaid
graph TD
    A[Threaded Camera Capture] --> B[MOG2 Motion Gating]
    B -- Motion Detected --> C[Anchor Engine: ORB Localization]
    B -- Static Scene --> H[Edge Cooldown Sleep]
    C --> D[VLM: Moondream Description]
    D --> E[Vector Store: ChromaDB]
    E --> F[Local LLM RAG: Qwen2.5]
    F --> G[FastAPI Endpoint / CLI Chat]
```

### Core Pipeline Components

1. **Multi-Threaded Camera Acquisition:** Isolates the hardware frame-grabber loop on a dedicated thread. This prevents sensor latency from blocking downstream image processing or RAG queries.
2. **MOG2 Background Subtraction & Morphology Filters:** Evaluates structural changes between subsequent frames. VLM query logic is completely bypassed unless a significant spatial delta (configurable threshold) is detected, saving critical CPU/GPU cycles.
3. **Spatial Anchor Engine (ORB Matching):** Resolves the user's current room or environment (e.g., `kitchen`, `office`) by matching camera features against a set of downsampled visual anchors.
4. **Composite Fingerprint Engine ("The RAM Gatekeeper"):** Evaluates localized bounding boxes using a combination of **Perceptual Hashing (pHash)** and **HSV color histograms**. It prevents redundant database writes and model calls by verifying if a detected object is a new state or a previously matched object that has drifted.
5. **Thread-Safe SQLite WAL / ChromaDB Storage:** Commits semantic visual data alongside spatial locations and timestamps to ChromaDB, running with a thread-safe Write-Ahead Logging (WAL) layout to enable simultaneous writing (cortex thread) and reading (FastAPI/CLI queries).

---

## Directory Structure

```text
.
├── anchors/              # Reference images for spatial room landmarking
├── anchor_engine.py      # Spatial ORB keypoint localization engine
├── api.py                # FastAPI REST backend for remote applications
├── camera_stream.py      # Thread-safe, non-blocking camera frame grabber
├── fingerprint_engine.py # Composite object tracking (pHash + HSV histogram)
├── main_loop.py          # Main coordinator loop & CLI RAG interface
├── query_memory.py       # Standalone CLI query utility
├── vision_llm_client.py  # Local Ollama Moondream VLM wrapper & JSON extractor
├── .gitignore            # Tailored git file exclusion configurations
└── requirements.txt      # Pipeline Python dependencies
```

---

## Getting Started

### Prerequisites

* **Python 3.9+**
* **Ollama** running locally.
* A connected camera (USB webcam, integrated laptop camera, or virtual camera feeds like Iriun).

### 1. Model Initialization

EpiVision relies on local models served via Ollama. Download the required VLM and LLM models:

```bash
# Pull the Moondream vision-language model for frame descriptions
ollama pull moondream

# Pull the Qwen2.5 instruct model for semantic RAG synthesis
ollama pull qwen2.5:3b-instruct
```

### 2. Environment Setup & Dependency Installation

Initialize a clean virtual environment and install the required libraries:

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade package manager
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

### 3. Register Spatial Landmark Anchors

Before running the main pipeline, capture or place clear reference images representing specific rooms or workspaces in the `anchors/` directory:

```text
anchors/
├── office.jpg
├── kitchen.jpg
└── entryway.png
```

*Note: The anchor engine automatically downsamples these templates to 640px wide at runtime to keep memory footprints small and accelerate ORB keypoint extraction.*

---

## Execution & Usage

### Running the Core Memory Logging Pipeline

To start the thread-safe camera acquisition loop, activate the visual gating sub-systems, and open the interactive CLI query chat:

```bash
python main_loop.py
```

* **Live Logging:** When you move objects or walk between room anchors, the console will print `[TRIGGER] Visual delta detected.` and log descriptions to ChromaDB.
* **CLI Querying:** Type questions directly in the terminal prompt to query your memory (e.g., *Where is my red mug?*). Type `quit` to exit safely.

### Launching the REST API Server

To expose the episodic memory endpoints for web dashboards or mobile companion apps:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

#### Key API Endpoints

* **`GET /health`**: Returns status and system epoch timestamp.
* **`GET /recent`**: Returns a list of the most recent logged memories sorted chronologically.
* **`GET /find?q=<item>`**: Performs a semantic search for a specific object, returning its last seen location, timestamp, and duration elapsed.
* **`GET /ask?q=<question>`**: Integrates the Qwen2.5 model for localized RAG synthesis over memory context data.

### Executing Standalone CLI Queries

If you want to run quick queries against your local ChromaDB vector store without launching the webcam or API server:

```bash
python query_memory.py "Where did I leave my keys?"
```
