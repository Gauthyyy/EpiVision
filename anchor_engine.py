import cv2
import os

class AnchorEngine:
    def __init__(self, anchor_dir="anchors"):
        """
        Loads reference images of landmarks (e.g., 'desk', 'door') 
        to detect room location using ORB feature matching.
        Optimized to downsample reference images and queries to 640 width.
        """
        self.anchor_dir = anchor_dir
        # Max features 500 is usually enough for room anchors and saves CPU cycles
        self.orb = cv2.ORB_create(nfeatures=500) 
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.anchor_db = {} 

        if not os.path.exists(anchor_dir):
            os.makedirs(anchor_dir)
            print(f"Created '{anchor_dir}' folder. Put your landmark images here.")
        
        self._load_anchors()

    def _load_anchors(self):
        for filename in os.listdir(self.anchor_dir):
            if filename.endswith((".jpg", ".png")):
                path = os.path.join(self.anchor_dir, filename)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                
                # OPTIMIZATION: Downsample reference anchors to width 640 to match query scale and save memory
                h, w = img.shape[:2]
                target_w = 640
                if w > target_w:
                    scale = target_w / w
                    img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                
                kp, des = self.orb.detectAndCompute(img, None)
                if des is not None:
                    # Strip extension for clean DB names (e.g., 'desk.jpg' -> 'desk')
                    name = os.path.splitext(filename)[0]
                    self.anchor_db[name] = {"kp": kp, "des": des}

    def get_anchor(self, frame, min_good_matches=15, max_distance=50):
        """
        Compares the current frame to anchor DB. 
        Returns anchor name if found, else 'unknown_location'.
        """
        if not self.anchor_db:
            return "unknown_location"

        # OPTIMIZATION: Downsample live query frame to width 640 for feature extraction to save CPU
        h, w = frame.shape[:2]
        target_w = 640
        if w > target_w:
            scale = target_w / w
            small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small_frame = frame

        gray_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        kp_f, des_f = self.orb.detectAndCompute(gray_frame, None)
        
        if des_f is None: 
            return "unknown_location"

        best_match = "unknown_location"
        max_good_matches = 0

        for name, data in self.anchor_db.items():
            matches = self.bf.match(des_f, data["des"])
            
            # Hamming distance for ORB: lower is better. > 50 is usually noise.
            good_matches = [m for m in matches if m.distance < max_distance]
            
            if len(good_matches) > max_good_matches and len(good_matches) >= min_good_matches:
                max_good_matches = len(good_matches)
                best_match = name
                
        return best_match