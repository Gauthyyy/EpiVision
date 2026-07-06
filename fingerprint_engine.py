import cv2
import imagehash
from PIL import Image
import numpy as np

class FingerprintEngine:
    def __init__(self, hash_size=8, phash_threshold=14, color_threshold=0.6):
        """
        Initializes the Composite Fingerprinting Engine.
        phash_threshold: Forgiving structural threshold (allows rotation/angle shifts).
        color_threshold: Strict color profile matching (correlation score 0.0 to 1.0).
        """
        self.hash_size = hash_size
        self.phash_threshold = phash_threshold
        self.color_threshold = color_threshold
        
        # In-memory registry: {object_id: {'hash': phash_obj, 'hist': hist_array}}
        self.tracked_objects = {} 
        self.object_counter = 0

    def _get_color_hist(self, img_crop):
        """Calculates a normalized 2D HSV color histogram (lighting invariant)."""
        hsv = cv2.cvtColor(img_crop, cv2.COLOR_BGR2HSV)
        # Bins: 50 for Hue, 60 for Saturation
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def _crop_frame(self, frame, bbox):
        """Safely extracts the bounding box array from the frame with bounds clamping."""
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return frame
            
        try:
            bbox = [float(v) for v in bbox]
        except (ValueError, TypeError):
            return frame
            
        h, w = frame.shape[:2]
        ymin, xmin, ymax, xmax = bbox
        
        # Swap if min and max are inverted
        ymin, ymax = min(ymin, ymax), max(ymin, ymax)
        xmin, xmax = min(xmin, xmax), max(xmin, xmax)
        
        # Handle normalized coordinates vs absolute pixel coordinates
        if all(0.0 <= v <= 1.01 for v in [ymin, xmin, ymax, xmax]):
            left = int(xmin * w)
            top = int(ymin * h)
            right = int(xmax * w)
            bottom = int(ymax * h)
        else:
            left = int(xmin)
            top = int(ymin)
            right = int(xmax)
            bottom = int(ymax)
        
        # Clamp to bounds to prevent indexing/shape crashes
        left = max(0, min(w - 1, left))
        right = max(left + 1, min(w, right))
        top = max(0, min(h - 1, top))
        bottom = max(top + 1, min(h, bottom))
        
        if right <= left or bottom <= top:
            return frame
            
        return frame[top:bottom, left:right]

    def identify_object(self, frame, label, bbox=None):
        """
        Evaluates structural AND color data to return a unique, persistent ID.
        """
        crop = self._crop_frame(frame, bbox)
        
        # 1. Extract Current Features
        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        current_hash = imagehash.phash(pil_img, hash_size=self.hash_size)
        current_hist = self._get_color_hist(crop)
        
        best_match_id = None
        best_score = 0 

        # 2. Evaluate against known profiles
        for obj_id, profile in self.tracked_objects.items():
            if obj_id.startswith(label):
                
                # Compare Structure
                hash_dist = current_hash - profile['hash']
                
                # Compare Color (Correlation: 1.0 is perfect match)
                color_sim = cv2.compareHist(current_hist, profile['hist'], cv2.HISTCMP_CORREL)
                
                # Composite Gatekeeper
                if hash_dist <= self.phash_threshold and color_sim >= self.color_threshold:
                    # Score weighs color accuracy against structural deviation
                    score = color_sim * (1 - (hash_dist / 64.0)) 
                    if score > best_score:
                        best_score = score
                        best_match_id = obj_id

        # 3. Handle Result
        if best_match_id:
            # Drift Compensation: Overwrite the stored profile with the newest view
            self.tracked_objects[best_match_id] = {'hash': current_hash, 'hist': current_hist}
            return best_match_id
                    
        # Register new instance
        self.object_counter += 1
        new_id = f"{label}_{self.object_counter}"
        self.tracked_objects[new_id] = {'hash': current_hash, 'hist': current_hist}
        return new_id