import numpy as np
from typing import Dict, Tuple, Optional

# MediaPipe Pose Landmark Indices
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW = 13
R_ELBOW = 14
L_WRIST = 15
R_WRIST = 16
L_HIP = 23
R_HIP = 24
L_KNEE = 25
R_KNEE = 26
L_ANKLE = 27
R_ANKLE = 28

def calculate_angle(a: tuple, b: tuple, c: tuple) -> float:
    """Calculate the angle between three points a, b, and c (vertex b)."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    # Calculate dot product and norms
    dot_product = np.dot(ba, bc)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
        
    cosine_angle = dot_product / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    
    angle = np.arccos(cosine_angle)
    angle = np.degrees(angle)
    
    if angle > 180.0:
        angle = 360.0 - angle
        
    return float(angle)

class ExerciseRepCounter:
    def __init__(self):
        # State tracking for each exercise type
        # keys: 'squats', 'push-ups', 'pull-ups', 'triceps-dips', 'deadlift', 'triceps-pushdown'
        self.counts: Dict[str, int] = {
            'squats': 0,
            'push-ups': 0,
            'pull-ups': 0,
            'triceps-dips': 0,
            'deadlift': 0,
            'triceps-pushdown': 0
        }
        self.phases: Dict[str, str] = {
            'squats': 'neutral',
            'push-ups': 'neutral',
            'pull-ups': 'neutral',
            'triceps-dips': 'neutral',
            'deadlift': 'neutral',
            'triceps-pushdown': 'neutral'
        }
        self.depths: Dict[str, bool] = {
            'squats': False,
            'push-ups': False,
            'pull-ups': False,
            'triceps-dips': False,
            'deadlift': False,
            'triceps-pushdown': False
        }
        
    def reset(self):
        """Reset all counters and states."""
        for ex in self.counts:
            self.counts[ex] = 0
            self.phases[ex] = 'neutral'
            self.depths[ex] = False

    def seed(self, counts: Dict[str, int]):
        """Seed rep counts, e.g. to restore a session after a reconnect."""
        for ex, value in counts.items():
            key = str(ex).lower().strip()
            if key not in self.counts:
                continue
            try:
                self.counts[key] = max(0, int(value))
            except (TypeError, ValueError):
                continue

    def process_landmarks(self, landmarks_flat: np.ndarray, detected_exercise: str) -> Tuple[int, str, str, float]:
        """
        Process the flat landmarks array (len 99) and the detected exercise name.
        Returns:
            rep_count (int): Current rep count for the detected exercise.
            phase (str): 'up', 'down', or 'neutral'.
            feedback (str): Real-time user form advice.
            angle (float): The current primary joint angle tracked.
        """
        # Ensure we have enough landmarks
        if len(landmarks_flat) < 99:
            return 0, 'neutral', 'Waiting for full body visibility...', 0.0
            
        # Helper to get coordinate tuple (x, y, z)
        def get_point(idx: int) -> tuple:
            start = idx * 3
            return (landmarks_flat[start], landmarks_flat[start+1], landmarks_flat[start+2])

        # Normalize exercise label to match keys
        ex_label = detected_exercise.lower().strip()
        if ex_label not in self.counts:
            return 0, 'neutral', f"Unknown exercise: {detected_exercise}", 0.0

        feedback = "Keep going!"
        primary_angle = 0.0

        if ex_label == 'squats':
            # Squat tracked using Knee angles
            l_knee = calculate_angle(get_point(L_HIP), get_point(L_KNEE), get_point(L_ANKLE))
            r_knee = calculate_angle(get_point(R_HIP), get_point(R_KNEE), get_point(R_ANKLE))
            primary_angle = (l_knee + r_knee) / 2.0
            
            # State machine: neutral -> down -> neutral (rep increment)
            if self.phases['squats'] == 'neutral':
                if primary_angle < 120.0:
                    self.phases['squats'] = 'down'
                    feedback = "Squatting down..."
            elif self.phases['squats'] == 'down':
                if primary_angle < 105.0:
                    self.depths['squats'] = True
                    feedback = "Excellent depth!"
                else:
                    feedback = "Go lower for full range!"
                
                # Returning to standing position
                if primary_angle > 155.0:
                    if self.depths['squats']:
                        self.counts['squats'] += 1
                        feedback = f"Rep {self.counts['squats']}! Great job!"
                    else:
                        # Count the rep but warn
                        self.counts['squats'] += 1
                        feedback = f"Rep {self.counts['squats']}! Try to squat deeper next time."
                    self.phases['squats'] = 'neutral'
                    self.depths['squats'] = False
            else:
                self.phases['squats'] = 'neutral'

        elif ex_label == 'push-ups':
            # Pushup tracked using Elbow angles
            l_elbow = calculate_angle(get_point(L_SHOULDER), get_point(L_ELBOW), get_point(L_WRIST))
            r_elbow = calculate_angle(get_point(R_SHOULDER), get_point(R_ELBOW), get_point(R_WRIST))
            primary_angle = (l_elbow + r_elbow) / 2.0
            
            if self.phases['push-ups'] == 'neutral':
                if primary_angle < 110.0:
                    self.phases['push-ups'] = 'down'
                    feedback = "Lowering down..."
            elif self.phases['push-ups'] == 'down':
                if primary_angle < 90.0:
                    self.depths['push-ups'] = True
                    feedback = "Good depth reached!"
                else:
                    feedback = "Keep lowering your chest!"
                
                if primary_angle > 150.0:
                    if self.depths['push-ups']:
                        self.counts['push-ups'] += 1
                        feedback = f"Rep {self.counts['push-ups']}! Push-up complete."
                    else:
                        self.counts['push-ups'] += 1
                        feedback = f"Rep {self.counts['push-ups']}! Push down lower next time."
                    self.phases['push-ups'] = 'neutral'
                    self.depths['push-ups'] = False
            else:
                self.phases['push-ups'] = 'neutral'

        elif ex_label == 'triceps-dips':
            # Dips tracked using Elbow angles
            l_elbow = calculate_angle(get_point(L_SHOULDER), get_point(L_ELBOW), get_point(L_WRIST))
            r_elbow = calculate_angle(get_point(R_SHOULDER), get_point(R_ELBOW), get_point(R_WRIST))
            primary_angle = (l_elbow + r_elbow) / 2.0
            
            if self.phases['triceps-dips'] == 'neutral':
                if primary_angle < 115.0:
                    self.phases['triceps-dips'] = 'down'
                    feedback = "Lowering hips..."
            elif self.phases['triceps-dips'] == 'down':
                if primary_angle < 95.0:
                    self.depths['triceps-dips'] = True
                    feedback = "Nice 90-degree bend!"
                else:
                    feedback = "Lower your hips more!"
                
                if primary_angle > 145.0:
                    if self.depths['triceps-dips']:
                        self.counts['triceps-dips'] += 1
                        feedback = f"Rep {self.counts['triceps-dips']}! Clean dip."
                    else:
                        self.counts['triceps-dips'] += 1
                        feedback = f"Rep {self.counts['triceps-dips']}! Go deeper next time."
                    self.phases['triceps-dips'] = 'neutral'
                    self.depths['triceps-dips'] = False
            else:
                self.phases['triceps-dips'] = 'neutral'

        elif ex_label == 'pull-ups':
            # Pull-ups tracked using Elbow angles
            l_elbow = calculate_angle(get_point(L_SHOULDER), get_point(L_ELBOW), get_point(L_WRIST))
            r_elbow = calculate_angle(get_point(R_SHOULDER), get_point(R_ELBOW), get_point(R_WRIST))
            primary_angle = (l_elbow + r_elbow) / 2.0
            
            # In pull-up: neutral is arm straight (> 150), up is arm bent (< 80)
            if self.phases['pull-ups'] == 'neutral':
                if primary_angle < 110.0:
                    self.phases['pull-ups'] = 'up'
                    feedback = "Pulling up..."
            elif self.phases['pull-ups'] == 'up':
                if primary_angle < 75.0:
                    self.depths['pull-ups'] = True
                    feedback = "Chin over bar!"
                else:
                    feedback = "Pull all the way up!"
                
                if primary_angle > 145.0:
                    if self.depths['pull-ups']:
                        self.counts['pull-ups'] += 1
                        feedback = f"Rep {self.counts['pull-ups']}! Perfect pull-up."
                    else:
                        self.counts['pull-ups'] += 1
                        feedback = f"Rep {self.counts['pull-ups']}! Make sure chin clears the bar."
                    self.phases['pull-ups'] = 'neutral'
                    self.depths['pull-ups'] = False
            else:
                self.phases['pull-ups'] = 'neutral'

        elif ex_label == 'deadlift':
            # Deadlift tracked using Hip angles (Shoulder-Hip-Knee)
            l_hip = calculate_angle(get_point(L_SHOULDER), get_point(L_HIP), get_point(L_KNEE))
            r_hip = calculate_angle(get_point(R_SHOULDER), get_point(R_HIP), get_point(R_KNEE))
            primary_angle = (l_hip + r_hip) / 2.0
            
            # Neutral standing (>160), down bending (<110)
            if self.phases['deadlift'] == 'neutral':
                if primary_angle < 120.0:
                    self.phases['deadlift'] = 'down'
                    feedback = "Hinging down..."
            elif self.phases['deadlift'] == 'down':
                if primary_angle < 100.0:
                    self.depths['deadlift'] = True
                    feedback = "Hinged fully. Keep back flat!"
                else:
                    feedback = "Hinge deeper at the hip."
                
                if primary_angle > 155.0:
                    if self.depths['deadlift']:
                        self.counts['deadlift'] += 1
                        feedback = f"Rep {self.counts['deadlift']}! Lockout complete."
                    else:
                        self.counts['deadlift'] += 1
                        feedback = f"Rep {self.counts['deadlift']}! Flex deeper next time."
                    self.phases['deadlift'] = 'neutral'
                    self.depths['deadlift'] = False
            else:
                self.phases['deadlift'] = 'neutral'

        elif ex_label == 'triceps-pushdown':
            # Triceps Pushdown tracked using Elbow angles (Shoulder-Elbow-Wrist)
            l_elbow = calculate_angle(get_point(L_SHOULDER), get_point(L_ELBOW), get_point(L_WRIST))
            r_elbow = calculate_angle(get_point(R_SHOULDER), get_point(R_ELBOW), get_point(R_WRIST))
            primary_angle = (l_elbow + r_elbow) / 2.0
            
            # Neutral is bent arm (< 90), down is pushdown extension (> 145)
            if self.phases['triceps-pushdown'] == 'neutral':
                if primary_angle > 115.0:
                    self.phases['triceps-pushdown'] = 'down'
                    feedback = "Pushing down..."
            elif self.phases['triceps-pushdown'] == 'down':
                if primary_angle > 145.0:
                    self.depths['triceps-pushdown'] = True
                    feedback = "Full tricep contraction!"
                else:
                    feedback = "Extend your arms completely."
                
                if primary_angle < 95.0:
                    if self.depths['triceps-pushdown']:
                        self.counts['triceps-pushdown'] += 1
                        feedback = f"Rep {self.counts['triceps-pushdown']}! Perfect pushdown."
                    else:
                        self.counts['triceps-pushdown'] += 1
                        feedback = f"Rep {self.counts['triceps-pushdown']}! Fully extend your elbow."
                    self.phases['triceps-pushdown'] = 'neutral'
                    self.depths['triceps-pushdown'] = False
            else:
                self.phases['triceps-pushdown'] = 'neutral'

        return self.counts[ex_label], self.phases[ex_label], feedback, primary_angle
