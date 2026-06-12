from collections import deque
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

try:
    from src.backend.landmark_classifier import LandmarkClassifier
except ImportError:
    from backend.landmark_classifier import LandmarkClassifier


class ExerciseDetector:
    """
        Class to detect the exercise being performed by the user
    """
    def __init__(self, model_path: Optional[str] = None, label_encoder=None,
                 sequence_length: int = 30, classifier: Optional[LandmarkClassifier] = None):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        if classifier is None:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            classifier = LandmarkClassifier(model, label_encoder)
        self.classifier = classifier
        self.sequence_length = sequence_length
        self.sequence_buffer = deque(maxlen=sequence_length)

    def preprocess_frame(self, frame: np.array) -> Optional[np.array]:
        """
            Function to preprocess the frame for pose detection
            Args:
                frame (np.array): Frame from the webcam
            Returns:
                landmarks (np.array): Pose landmarks detected in the frame
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)

        if results.pose_landmarks:
            landmarks = [[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]
            return np.array(landmarks).flatten()
        return None

    def detect_exercise(self, frame: np.array) -> tuple[Optional[str], float, Optional[np.ndarray]]:
        """
            Function to detect the exercise being performed by the user
            Args:
                frame (np.array): Frame from the webcam
            Returns:
                exercise_name (str): Name of the exercise being performed
                confidence (float): Confidence of the model
                landmarks (np.array): Flattened pose landmarks (x,y,z) for the current frame
        """
        landmarks = self.preprocess_frame(frame)

        if landmarks is not None:
            self.sequence_buffer.append(landmarks)

            if len(self.sequence_buffer) == self.sequence_length:
                exercise_name, confidence = self.classifier.classify(
                    np.array(self.sequence_buffer)
                )
                if exercise_name:
                    return exercise_name, confidence, landmarks

        return None, 0.0, landmarks
