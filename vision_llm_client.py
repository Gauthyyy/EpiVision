import cv2
import json
import ollama
import re

class VisionClient:
    def __init__(self, model_name="moondream"):
        self.model_name = model_name

    def _extract_json(self, raw_text):
        if not raw_text:
            return None
        
        cleaned = raw_text.strip()
        
        # 1. Clean markdown code fences if present
        if "```" in cleaned:
            matches = re.findall(r'```(?:json)?\s*(.*?)\s*```', cleaned, re.DOTALL)
            for match in matches:
                try:
                    data = json.loads(match.strip())
                    if data is not None:
                        return data
                except json.JSONDecodeError:
                    pass

        # 2. Try loading direct cleaned text
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # 3. Use regex to search for outermost structure arrays [...] or dicts {...}
        array_match = re.search(r'\[\s*\{.*\}\s*\]', cleaned, re.DOTALL)
        if array_match:
            try:
                return json.loads(array_match.group(0))
            except json.JSONDecodeError:
                pass

        dict_match = re.search(r'\{\s*.*?\s*\}', cleaned, re.DOTALL)
        if dict_match:
            try:
                return json.loads(dict_match.group(0))
            except json.JSONDecodeError:
                pass

        # 4. Fallback search for any brackets or braces
        for pattern in [r'\[.*\]', r'\{.*\}']:
            match = re.search(pattern, cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        
        # 5. Even more fallback: manual brace scanner if regex is greedy and gets confused
        for start_char, end_char in [('[', ']'), ('{', '}')]:
            start_idx = cleaned.find(start_char)
            if start_idx != -1:
                end_idx = cleaned.rfind(end_char)
                if end_idx > start_idx:
                    candidate = cleaned[start_idx:end_idx+1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        pass
        return None

    def describe_frame(self, frame):
        """Asks Moondream to describe the scene, returning clean text."""
        # OPTIMIZATION: Compress JPEG payload. Saves memory/latency on edge devices.
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        success, buffer = cv2.imencode('.jpg', frame, encode_param)
        if not success: 
            return ""
            
        image_bytes = buffer.tobytes()
        prompt = "What distinct objects are visible in this room right now? List them briefly."

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt, 'images': [image_bytes]}]
            )
            
            if not response or 'message' not in response or 'content' not in response['message']:
                return ""
                
            raw_output = response['message']['content']
            if not raw_output:
                return ""
                
            return raw_output.strip()

        except Exception as e:
            print(f"[Fatal] Moondream description failed: {e}")
            return ""

    def analyze_frame(self, frame):
        # OPTIMIZATION: Compress JPEG payload. Saves memory/latency on edge devices.
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        success, buffer = cv2.imencode('.jpg', frame, encode_param)
        if not success: 
            return []
            
        image_bytes = buffer.tobytes()

        # SUPER-SHORT PROMPT: Gives a concrete example ("laptop") instead of "string"
        prompt = """
        Detect physical objects. Return ONLY a JSON list.
        Format: [{"label": "laptop", "bbox": [0.1, 0.2, 0.5, 0.6]}]
        Coordinates must be normalized (0.0 to 1.0).
        """

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt, 'images': [image_bytes]}],
                format="json"
            )
            
            if not response or 'message' not in response or 'content' not in response['message']:
                print("[Warn] VLM returned empty or malformed response structure.")
                return []
                
            raw_output = response['message']['content']
            if not raw_output:
                return []
                
            raw_output = raw_output.strip()
            
            data = self._extract_json(raw_output)
            if data is None:
                print(f"[Warn] VLM hallucinated non-JSON text. Raw: {raw_output}")
                return []
            
            # Normalize structure
            if isinstance(data, dict):
                if "objects" in data and isinstance(data["objects"], list):
                    data = data["objects"]
                elif "detected_objects" in data and isinstance(data["detected_objects"], list):
                    data = data["detected_objects"]
                elif "items" in data and isinstance(data["items"], list):
                    data = data["items"]
                else:
                    data = [data]
            
            if not isinstance(data, list):
                print(f"[Warn] Extracted data is not a list: {data}")
                return []
                
            # PYTHON-SIDE FILTER: Drop bad labels and watermarks, validate bbox
            bad_substrings = ["iriun", "webcam", "placeholder", "unknown", "string", "label", "object"]
            bad_labels = {"string", "label", "object", "unknown", "", "placeholder"}
            
            sanitized_data = []
            for item in data:
                if isinstance(item, dict) and 'label' in item and 'bbox' in item:
                    label_clean = str(item['label']).strip().lower()
                    bbox = item['bbox']
                    
                    # 1. Reject placeholders and watermarks
                    if label_clean in bad_labels or any(sub in label_clean for sub in bad_substrings):
                        continue
                    
                    # 2. Validate bounding box coordinates (must be list/tuple of 4 floats/ints)
                    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                        continue
                    if not all(isinstance(v, (int, float)) for v in bbox):
                        continue
                        
                    # Re-assign cleaned label
                    item['label'] = label_clean
                    sanitized_data.append(item)
                    
            return sanitized_data

        except Exception as e:
            print(f"[Fatal] VLM Pipeline crash: {e}")
            return []