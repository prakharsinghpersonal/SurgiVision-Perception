import cv2
import torch
import numpy as np
import time
from models.vision_foundation import FoundationModel

class PerceptionEngine:
    def __init__(self, model_path=None):
        print("Initializing SurgiVision Perception Engine...")
        self.model = FoundationModel(model_path)
        self.fps_limit = 30

    def run(self, source=0):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("Error: Could not open video source.")
            return

        print("Starting real-time processing...")
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            # Pre-processing
            blob = self._preprocess(frame)

            # Model Inference
            predictions = self.model.predict(blob)

            # Post-processing / Rendering
            processed_frame = self._render(frame, predictions)

            # Calculate Latency
            latency = (time.time() - start_time) * 1000
            cv2.putText(processed_frame, f"Latency: {latency:.2f}ms", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow('SurgiVision Perception', processed_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def _preprocess(self, frame):
        # Resize and normalize for the model
        return cv2.resize(frame, (640, 640))

    def _render(self, frame, predictions):
        # Apply visualization logic
        return frame

if __name__ == "__main__":
    engine = PerceptionEngine()
    # engine.run() # Commented out as it requires a display and camera
    print("Engine initialization successful. Ready for video processing.")
