import threading

import numpy as np


class LandmarkClassifier:
    """Thread-safe wrapper around the Keras exercise classifier.

    Operates on landmark sequences directly, so it works both for the
    browser-side pose pipeline (landmarks over WebSocket) and the legacy
    server-side MediaPipe path.
    """

    def __init__(self, model, label_encoder):
        self.model = model
        self.label_encoder = label_encoder
        # Keras predict is not guaranteed concurrency-safe
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_path: str, encoder_path: str) -> "LandmarkClassifier":
        import tensorflow as tf
        try:
            from src.tools.data_preprocessing import LabelEncoder
        except ImportError:
            from tools.data_preprocessing import LabelEncoder

        label_encoder = LabelEncoder()
        label_encoder.classes_ = np.load(encoder_path, allow_pickle=True)
        model = tf.keras.models.load_model(model_path)
        return cls(model, label_encoder)

    def classify(self, sequence: np.ndarray, threshold: float = 0.9):
        """Classify a (sequence_length, 99) landmark sequence.

        Returns (exercise_name | None, confidence). Name is None when the
        top prediction falls below the threshold.
        """
        with self._lock:
            prediction = self.model.predict(np.asarray([sequence]), verbose=0)[0]
        exercise_id = int(np.argmax(prediction))
        confidence = float(prediction[exercise_id])
        if confidence > threshold:
            return self.label_encoder.inverse_transform([exercise_id])[0], confidence
        return None, confidence
