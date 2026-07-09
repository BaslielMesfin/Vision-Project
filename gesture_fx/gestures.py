"""
gestures.py

Contains the pure geometry gesture classification logic from 21 hand landmarks.
This file is kept pure (no OpenCV or external UI drawing dependencies) to facilitate unit testing.
"""

import time
import collections

class Gestures:
    PEACE = "PEACE"
    THUMBS_UP = "THUMBS_UP"
    FIST = "FIST"
    OPEN_PALM = "OPEN_PALM"
    ROCK = "ROCK"
    NONE = "NONE"
    
    # New Static Gestures
    OK_SIGN = "OK_SIGN"
    POINTING = "POINTING"
    SHAKA = "SHAKA"
    
    # New Finger Count Gestures
    COUNT_1 = "COUNT_1"
    COUNT_2 = "COUNT_2"
    COUNT_3 = "COUNT_3"
    
    # New Dynamic Swipe Gestures
    SWIPE_LEFT = "SWIPE_LEFT"
    SWIPE_RIGHT = "SWIPE_RIGHT"
    SWIPE_UP = "SWIPE_UP"
    SWIPE_DOWN = "SWIPE_DOWN"
    
    # New Two-Hand Gesture
    HEART_HANDS = "HEART_HANDS"
    FRAME_BOX = "FRAME_BOX"


def get_coord(landmark):
    """
    Extracts (x, y) coordinates from a landmark.
    Supports MediaPipe Landmark objects, dictionaries, and tuple/list formats.
    """
    if hasattr(landmark, 'x') and hasattr(landmark, 'y'):
        return landmark.x, landmark.y
    elif isinstance(landmark, dict):
        return landmark.get('x', 0.0), landmark.get('y', 0.0)
    elif isinstance(landmark, (list, tuple)) and len(landmark) >= 2:
        return landmark[0], landmark[1]
    return 0.0, 0.0

def distance(pt1, pt2):
    """Calculates the Euclidean distance between two landmarks/points."""
    x1, y1 = get_coord(pt1)
    x2, y2 = get_coord(pt2)
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

class WristSwipeTracker:
    """
    Tracks wrist coordinates across frames to classify dynamic swipe gestures.
    This class is maintained in main.py's state machine.
    """
    def __init__(self, buffer_size=8, threshold=0.18, time_window=0.4, cooldown=0.8):
        self.buffer = collections.deque(maxlen=buffer_size)  # Stores (x, y, timestamp)
        self.threshold = threshold
        self.time_window = time_window
        self.cooldown = cooldown
        self.last_swipe_time = 0.0

    def update(self, wrist_landmark):
        """
        Updates the tracker with the wrist position in the current frame.
        Returns a swipe gesture string if detected, otherwise None.
        """
        if wrist_landmark is None:
            return None

        x, y = get_coord(wrist_landmark)
        now = time.time()
        self.buffer.append((x, y, now))

        # Enforce cooldown between swipes to prevent double firing
        if now - self.last_swipe_time < self.cooldown:
            return None

        if len(self.buffer) < 4:
            return None

        # Filter out points older than our time window
        valid_points = [pt for pt in self.buffer if now - pt[2] <= self.time_window]
        if len(valid_points) < 3:
            return None

        oldest = valid_points[0]
        newest = valid_points[-1]

        # Calculate horizontal and vertical displacement
        dx = newest[0] - oldest[0]
        dy = newest[1] - oldest[1]

        # Determine swipe direction if displacement exceeds threshold
        if abs(dx) > self.threshold or abs(dy) > self.threshold:
            if abs(dx) > abs(dy):
                # Horizontal swipe
                if dx > self.threshold:
                    swipe = Gestures.SWIPE_RIGHT
                elif dx < -self.threshold:
                    swipe = Gestures.SWIPE_LEFT
                else:
                    swipe = None
            else:
                # Vertical swipe
                if dy > self.threshold:
                    swipe = Gestures.SWIPE_DOWN  # y increases downwards in image space
                elif dy < -self.threshold:
                    swipe = Gestures.SWIPE_UP
                else:
                    swipe = None

            if swipe:
                self.buffer.clear()  # Reset buffer to avoid multi-triggering
                self.last_swipe_time = now
                return swipe

        return None

def classify_pinch_amount(landmarks):
    """
    Measures the normalized distance between thumb tip (4) and index tip (8).
    Returns a continuous float: 0.0 (pinched together) to 1.0 (fully apart).
    Uses palm length as a reference to ensure scale-invariance.
    """
    if not landmarks or len(landmarks) < 21:
        return 1.0

    # Reference distance: Wrist (0) to Middle Finger MCP (9)
    palm_len = distance(landmarks[0], landmarks[9])
    if palm_len <= 0.0:
        palm_len = 0.2  # Default fallback reference

    # Calculate raw tip distance
    tip_dist = distance(landmarks[4], landmarks[8])
    raw_pinch = tip_dist / palm_len

    # Map raw pinch from [0.18, 0.75] to [0.0, 1.0]
    pinch_val = (raw_pinch - 0.18) / (0.75 - 0.18)
    # Clamp results to [0.0, 1.0]
    return max(0.0, min(1.0, pinch_val))

def is_l_shape(landmarks):
    """
    Checks if a hand forms an 'L' shape: index and thumb extended,
    angle between index vector and thumb vector is roughly perpendicular (70-110 deg),
    and middle, ring, and pinky fingers are curled.
    Uses 360-degree distance-based extension checks for rotation invariance.
    """
    if not landmarks or len(landmarks) < 21:
        return False

    # Reference length: Wrist (0) to middle MCP (9)
    palm_len = distance(landmarks[0], landmarks[9])
    if palm_len <= 0.0:
        palm_len = 0.2

    # Distance-based extension checks
    idx_ext = distance(landmarks[5], landmarks[8]) > 0.55 * palm_len # Index MCP to Tip
    mid_curled = distance(landmarks[9], landmarks[12]) < 0.40 * palm_len # Middle MCP to Tip
    rng_curled = distance(landmarks[13], landmarks[16]) < 0.40 * palm_len # Ring MCP to Tip
    pnk_curled = distance(landmarks[17], landmarks[20]) < 0.40 * palm_len # Pinky MCP to Tip
    
    # Thumb extension: MCP (2) to Tip (4)
    thumb_ext = distance(landmarks[2], landmarks[4]) > 0.38 * palm_len

    if not idx_ext or not mid_curled or not rng_curled or not pnk_curled or not thumb_ext:
        return False

    # Extract points for angle check
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_tip = landmarks[8]
    index_mcp = landmarks[5]

    # Thumb vector: IP to TIP
    v1_x = thumb_tip.x - thumb_ip.x
    v1_y = thumb_tip.y - thumb_ip.y

    # Index vector: MCP to TIP
    v2_x = index_tip.x - index_mcp.x
    v2_y = index_tip.y - index_mcp.y

    len1 = (v1_x ** 2 + v1_y ** 2) ** 0.5
    len2 = (v2_x ** 2 + v2_y ** 2) ** 0.5
    if len1 < 0.015 or len2 < 0.015:
        return False

    dot = v1_x * v2_x + v1_y * v2_y
    cos_angle = dot / (len1 * len2 + 1e-6)

    # Perpendicular check: angle between 70 and 110 degrees (abs(cos_angle) <= 0.35)
    return abs(cos_angle) <= 0.35

def classify_two_hand_gesture(hand1_landmarks, hand2_landmarks):
    """
    Detects two-hand cooperative gestures:
    1. HEART_HANDS (takes priority)
    2. FRAME_BOX
    """
    if not hand1_landmarks or not hand2_landmarks:
        return None

    # Get index tips (8) and thumb tips (4)
    h1_thumb = hand1_landmarks[4]
    h1_index = hand1_landmarks[8]
    h2_thumb = hand2_landmarks[4]
    h2_index = hand2_landmarks[8]

    # Calculate cross-hand distances
    d_thumb1_index2 = distance(h1_thumb, h2_index)
    d_thumb2_index1 = distance(h2_thumb, h1_index)

    # 1. HEART_HANDS check
    d_thumbs = distance(h1_thumb, h2_thumb)
    d_indexes = distance(h1_index, h2_index)
    
    h1_wrist_y = get_coord(hand1_landmarks[0])[1]
    h2_wrist_y = get_coord(hand2_landmarks[0])[1]
    y_aligned = abs(h1_wrist_y - h2_wrist_y) < 0.18
    
    proximity_threshold = 0.13
    
    if (d_thumb1_index2 < proximity_threshold and 
        d_thumb2_index1 < proximity_threshold and 
        d_thumbs < proximity_threshold and 
        d_indexes < proximity_threshold and 
        y_aligned):
        return Gestures.HEART_HANDS

    # 2. FRAME_BOX check
    # Check L-shape on both hands and oppositional layout (index tip near opposite thumb tip)
    if is_l_shape(hand1_landmarks) and is_l_shape(hand2_landmarks):
        box_proximity = 0.23
        if d_thumb1_index2 < box_proximity and d_thumb2_index1 < box_proximity:
            return Gestures.FRAME_BOX

    return None

def classify_gesture(landmarks):
    """
    Classifies a hand gesture based on the 21 MediaPipe hand landmarks.
    Prioritizes specific shapes before falling back to generic finger counts.
    
    Returns:
        tuple (gesture_name, confidence)
    """
    if not landmarks or len(landmarks) < 21:
        return Gestures.NONE, 0.0

    # Extract coordinates for required joints
    wrist = landmarks[0]
    idx_tip_x, idx_tip_y = get_coord(landmarks[8])
    idx_pip_x, idx_pip_y = get_coord(landmarks[6])
    idx_mcp_x, idx_mcp_y = get_coord(landmarks[5])

    mid_tip_x, mid_tip_y = get_coord(landmarks[12])
    mid_pip_x, mid_pip_y = get_coord(landmarks[10])
    mid_mcp = landmarks[9]
    mid_mcp_x, mid_mcp_y = get_coord(mid_mcp)

    rng_tip_x, rng_tip_y = get_coord(landmarks[16])
    rng_pip_x, rng_pip_y = get_coord(landmarks[14])

    pnk_tip_x, pnk_tip_y = get_coord(landmarks[20])
    pnk_pip_x, pnk_pip_y = get_coord(landmarks[18])
    pnk_mcp_x, pnk_mcp_y = get_coord(landmarks[17])

    thumb_tip_x, thumb_tip_y = get_coord(landmarks[4])
    thumb_ip_x, thumb_ip_y = get_coord(landmarks[3])

    # FINGER DETECTION MATH:
    # y-coordinate is smaller at the top of the image.
    # If tip y is less than PIP y, the finger is extended (up).
    index_up = idx_tip_y < idx_pip_y
    middle_up = mid_tip_y < mid_pip_y
    ring_up = rng_tip_y < rng_pip_y
    pinky_up = pnk_tip_y < pnk_pip_y

    # THUMB DETECTION MATH:
    # 1. Determine orientation (thumb left or right)
    thumb_is_left = idx_mcp_x < pnk_mcp_x

    # 2. Check horizontal extension
    if thumb_is_left:
        thumb_extended_horiz = thumb_tip_x < thumb_ip_x
    else:
        thumb_extended_horiz = thumb_tip_x > thumb_ip_x

    # 3. Check vertical extension
    thumb_pointing_up = thumb_tip_y < thumb_ip_y

    thumb_active = thumb_extended_horiz or thumb_pointing_up

    # Reference length for relative distances
    palm_len = distance(wrist, mid_mcp)
    if palm_len <= 0.0:
        palm_len = 0.2

    # OK_SIGN CHECK:
    # Distance between thumb tip and index tip is small
    thumb_index_dist = distance(landmarks[4], landmarks[8]) / palm_len
    ok_touching = thumb_index_dist < 0.25

    # Count of main extended fingers
    main_fingers_up_count = sum([index_up, middle_up, ring_up, pinky_up])

    # GESTURE CLASSIFICATION RULES:

    # 1. OPEN_PALM: All 5 fingers extended and spread
    if index_up and middle_up and ring_up and pinky_up and thumb_active:
        return Gestures.OPEN_PALM, 1.0

    # 2. OK_SIGN: Thumb and Index tips touch, Middle/Ring/Pinky extended, Index curled
    if ok_touching and middle_up and ring_up and pinky_up and not index_up:
        return Gestures.OK_SIGN, 1.0

    # 3. PEACE: Index + Middle extended, Ring + Pinky curled
    if index_up and middle_up and not ring_up and not pinky_up:
        return Gestures.PEACE, 1.0

    # 4. ROCK: Index + Pinky extended, Middle + Ring curled
    if index_up and pinky_up and not middle_up and not ring_up:
        return Gestures.ROCK, 1.0

    # 5. SHAKA: Thumb active, Pinky extended, Index/Middle/Ring curled
    if thumb_active and pinky_up and not index_up and not middle_up and not ring_up:
        return Gestures.SHAKA, 1.0

    # 6. POINTING: Only index extended, others curled
    if index_up and not middle_up and not ring_up and not pinky_up and not thumb_active:
        return Gestures.POINTING, 1.0

    # 7. THUMBS_UP: Thumb up, others curled
    if thumb_pointing_up and (thumb_tip_y < idx_mcp_y) and not index_up and not middle_up and not ring_up and not pinky_up:
        return Gestures.THUMBS_UP, 1.0

    # 8. FIST: All curled
    if not index_up and not middle_up and not ring_up and not pinky_up and not thumb_active:
        return Gestures.FIST, 1.0

    # 9. FINGER_COUNT fallbacks (for 1, 2, or 3 fingers)
    if main_fingers_up_count == 1:
        return Gestures.COUNT_1, 1.0
    elif main_fingers_up_count == 2:
        return Gestures.COUNT_2, 1.0
    elif main_fingers_up_count == 3:
        return Gestures.COUNT_3, 1.0

    # Default
    return Gestures.NONE, 0.0
