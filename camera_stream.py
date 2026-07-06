import cv2
import threading

class ThreadedCamera:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        if not self.stream.isOpened():
            raise RuntimeError(f"[Fatal] Camera hardware unreachable (source={src}). Check bus/tether.")
            
        self.lock = threading.Lock()
        self.ret, frame = self.stream.read()
        self.frame = frame.copy() if frame is not None else None
        self.frame_id = 0
        self.stopped = False
        
        # Daemon thread ensures it dies when the main program exits
        self.thread = threading.Thread(target=self.update, args=(), daemon=True)
        self.thread.start()

    def update(self):
        # The Producer: constantly pulls the freshest frame from the hardware
        while not self.stopped:
            ret, frame = self.stream.read()
            if not ret or frame is None:
                continue
            with self.lock:
                self.ret = ret
                self.frame = frame.copy()
                self.frame_id += 1

    def read(self):
        # The Consumer: instantly returns the latest frame in RAM under lock
        with self.lock:
            frame_copy = self.frame.copy() if self.frame is not None else None
            return self.ret, frame_copy, self.frame_id

    def stop(self):
        self.stopped = True
        # Safety check to prevent thread-join lockups on dirty shutdowns
        if self.thread.is_alive():
            self.thread.join()
        self.stream.release()