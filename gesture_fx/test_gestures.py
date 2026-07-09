"""
test_gestures.py

Unit tests for gesture classification logic in gestures.py.
Mocks hand landmark structures to verify rules for:
PEACE, THUMBS_UP, FIST, OPEN_PALM, ROCK,
OK_SIGN, POINTING, SHAKA, HEART_HANDS, COUNT_1, COUNT_2, COUNT_3,
and the WristSwipeTracker.
"""

import sys
import os
import time

# Append the current directory so we can import gestures
sys.path.append(os.path.dirname(__file__))
import gestures

class MockLandmark:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z

def create_base_landmarks():
    """Creates a base set of 21 landmarks representing a closed fist (default)."""
    landmarks = []
    # Wrist (0)
    landmarks.append(MockLandmark(0.5, 0.8))
    
    # Thumb (1-4): tucked
    landmarks.append(MockLandmark(0.45, 0.75)) # CMC (1)
    landmarks.append(MockLandmark(0.42, 0.70)) # MCP (2)
    landmarks.append(MockLandmark(0.40, 0.68)) # IP (3)
    landmarks.append(MockLandmark(0.42, 0.68)) # TIP (4) - tucked inside (to the right of IP)
    
    # Index (5-8): curled (tip.y > pip.y)
    landmarks.append(MockLandmark(0.40, 0.60)) # MCP (5)
    landmarks.append(MockLandmark(0.38, 0.50)) # PIP (6)
    landmarks.append(MockLandmark(0.39, 0.53)) # DIP (7)
    landmarks.append(MockLandmark(0.40, 0.55)) # TIP (8)
    
    # Middle (9-12): curled (tip.y > pip.y)
    landmarks.append(MockLandmark(0.46, 0.60)) # MCP (9)
    landmarks.append(MockLandmark(0.46, 0.48)) # PIP (10)
    landmarks.append(MockLandmark(0.46, 0.51)) # DIP (11)
    landmarks.append(MockLandmark(0.46, 0.54)) # TIP (12)
    
    # Ring (13-16): curled (tip.y > pip.y)
    landmarks.append(MockLandmark(0.52, 0.60)) # MCP (13)
    landmarks.append(MockLandmark(0.53, 0.50)) # PIP (14)
    landmarks.append(MockLandmark(0.53, 0.53)) # DIP (15)
    landmarks.append(MockLandmark(0.52, 0.55)) # TIP (16)
    
    # Pinky (17-20): curled (tip.y > pip.y)
    landmarks.append(MockLandmark(0.58, 0.60)) # MCP (17)
    landmarks.append(MockLandmark(0.60, 0.52)) # PIP (18)
    landmarks.append(MockLandmark(0.60, 0.55)) # DIP (19)
    landmarks.append(MockLandmark(0.59, 0.57)) # TIP (20)
    
    return landmarks

def test_fist():
    landmarks = create_base_landmarks()
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"FIST test: classified as {gesture} (expected: FIST), confidence={confidence}")
    assert gesture == gestures.Gestures.FIST

def test_peace():
    landmarks = create_base_landmarks()
    # Extend index (tip.y < pip.y)
    landmarks[8].y = 0.35
    # Extend middle (tip.y < pip.y)
    landmarks[12].y = 0.33
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"PEACE test: classified as {gesture} (expected: PEACE), confidence={confidence}")
    assert gesture == gestures.Gestures.PEACE

def test_rock():
    landmarks = create_base_landmarks()
    # Extend index
    landmarks[8].y = 0.35
    # Extend pinky
    landmarks[20].y = 0.37
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"ROCK test: classified as {gesture} (expected: ROCK), confidence={confidence}")
    assert gesture == gestures.Gestures.ROCK

def test_open_palm():
    landmarks = create_base_landmarks()
    # Extend all 4 main fingers
    landmarks[8].y = 0.35
    landmarks[12].y = 0.33
    landmarks[16].y = 0.36
    landmarks[20].y = 0.37
    # Extend thumb horizontally (left side, tip.x < IP.x)
    landmarks[4].x = 0.28
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"OPEN_PALM test: classified as {gesture} (expected: OPEN_PALM), confidence={confidence}")
    assert gesture == gestures.Gestures.OPEN_PALM

def test_thumbs_up():
    landmarks = create_base_landmarks()
    # Extend thumb vertically pointing up (tip.y < IP.y AND tip.y < Index MCP y)
    landmarks[4].y = 0.45
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"THUMBS_UP test: classified as {gesture} (expected: THUMBS_UP), confidence={confidence}")
    assert gesture == gestures.Gestures.THUMBS_UP

# --- NEW GESTURE TESTS ---

def test_ok_sign():
    landmarks = create_base_landmarks()
    # Extend middle, ring, pinky
    landmarks[12].y = 0.33
    landmarks[16].y = 0.36
    landmarks[20].y = 0.37
    # Curl index (already curled, tip.y > pip.y)
    
    # Touch thumb tip and index tip:
    # index_tip is at (0.40, 0.55), place thumb_tip close to it
    landmarks[4].x = 0.41
    landmarks[4].y = 0.54
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"OK_SIGN test: classified as {gesture} (expected: OK_SIGN), confidence={confidence}")
    assert gesture == gestures.Gestures.OK_SIGN

def test_pointing():
    landmarks = create_base_landmarks()
    # Extend ONLY index finger
    landmarks[8].y = 0.35
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"POINTING test: classified as {gesture} (expected: POINTING), confidence={confidence}")
    assert gesture == gestures.Gestures.POINTING

def test_shaka():
    landmarks = create_base_landmarks()
    # Extend ONLY thumb and pinky
    # Pinky extended vertically
    landmarks[20].y = 0.37
    # Thumb extended horizontally (tip.x < IP.x)
    landmarks[4].x = 0.28
    
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"SHAKA test: classified as {gesture} (expected: SHAKA), confidence={confidence}")
    assert gesture == gestures.Gestures.SHAKA

def test_finger_counts():
    # 1. Test COUNT_1 (e.g. only middle finger extended)
    landmarks = create_base_landmarks()
    landmarks[12].y = 0.33 # Extend middle only
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"COUNT_1 test: classified as {gesture} (expected: COUNT_1), confidence={confidence}")
    assert gesture == gestures.Gestures.COUNT_1

    # 2. Test COUNT_2 (e.g. middle + ring extended)
    landmarks = create_base_landmarks()
    landmarks[12].y = 0.33
    landmarks[16].y = 0.36
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"COUNT_2 test: classified as {gesture} (expected: COUNT_2), confidence={confidence}")
    assert gesture == gestures.Gestures.COUNT_2

    # 3. Test COUNT_3 (index + middle + ring extended)
    landmarks = create_base_landmarks()
    landmarks[8].y = 0.35
    landmarks[12].y = 0.33
    landmarks[16].y = 0.36
    gesture, confidence = gestures.classify_gesture(landmarks)
    print(f"COUNT_3 test: classified as {gesture} (expected: COUNT_3), confidence={confidence}")
    assert gesture == gestures.Gestures.COUNT_3

def test_heart_hands():
    h1 = create_base_landmarks()
    h2 = create_base_landmarks()
    
    # Position hand1 at x=0.3, hand2 at x=0.7
    # Thumbs touch at bottom center, index fingers touch at top center
    # Set thumb tips (4) close to index tips (8)
    h1[4].x = 0.48
    h1[4].y = 0.50
    h1[8].x = 0.49
    h1[8].y = 0.42
    
    h2[4].x = 0.52
    h2[4].y = 0.50
    h2[8].x = 0.51
    h2[8].y = 0.42
    
    # Set wrist alignment
    h1[0].y = 0.70
    h2[0].y = 0.71
    
    res = gestures.classify_two_hand_gesture(h1, h2)
    print(f"HEART_HANDS test: classified as {res} (expected: HEART_HANDS)")
    assert res == gestures.Gestures.HEART_HANDS

def make_mock_l_shape(wrist_x, wrist_y, mcp_x, mcp_y, idx_tip_x, idx_tip_y, thumb_tip_x, thumb_tip_y):
    hand = create_base_landmarks()
    # Set Wrist (0)
    hand[0].x = wrist_x
    hand[0].y = wrist_y
    
    # Set Middle MCP (9) to define palm length
    hand[9].x = mcp_x
    hand[9].y = mcp_y
    
    # Set Index MCP (5)
    hand[5].x = mcp_x
    hand[5].y = mcp_y
    # Set Index PIP (6) halfway
    hand[6].x = (mcp_x + idx_tip_x) / 2
    hand[6].y = (mcp_y + idx_tip_y) / 2
    # Set Index Tip (8)
    hand[8].x = idx_tip_x
    hand[8].y = idx_tip_y
    
    # Set Thumb MCP (2) and IP (3)
    hand[2].x = mcp_x
    hand[2].y = mcp_y
    hand[3].x = mcp_x
    hand[3].y = mcp_y
    # Set Thumb Tip (4)
    hand[4].x = thumb_tip_x
    hand[4].y = thumb_tip_y
    
    # Set all other finger MCPs and Tips near the MCP to ensure they are curled
    for joint in [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:
        hand[joint].x = mcp_x
        hand[joint].y = mcp_y
        
    return hand

def test_frame_box():
    print("Testing Frame Box static gesture...")
    # Hand 1 forms the top-left corner
    h1 = make_mock_l_shape(
        wrist_x=0.5, wrist_y=0.8,
        mcp_x=0.3, mcp_y=0.65,
        idx_tip_x=0.30, idx_tip_y=0.40,
        thumb_tip_x=0.45, thumb_tip_y=0.65
    )
    
    # Hand 2 forms the bottom-right corner
    h2 = make_mock_l_shape(
        wrist_x=0.2, wrist_y=0.2,
        mcp_x=0.45, mcp_y=0.40,
        idx_tip_x=0.45, idx_tip_y=0.65,
        thumb_tip_x=0.30, thumb_tip_y=0.40
    )
    
    res = gestures.classify_two_hand_gesture(h1, h2)
    print(f"FRAME_BOX test: classified as {res} (expected: FRAME_BOX)")
    assert res == gestures.Gestures.FRAME_BOX

def test_swipe_tracker():
    tracker = gestures.WristSwipeTracker(buffer_size=8, threshold=0.15, time_window=0.5, cooldown=0.1)
    
    # 1. Test SWIPE_RIGHT (x increasing)
    print("Testing Swipe Right Tracker...")
    results_right = []
    # Mock wrist updates over time
    for i in range(8):
        x = 0.1 + (i * 0.03) # 0.1 to 0.31 (delta = 0.21 > 0.15)
        time.sleep(0.01)
        res = tracker.update(MockLandmark(x, 0.5))
        results_right.append(res)
        
    has_swipe_right = any(r == gestures.Gestures.SWIPE_RIGHT for r in results_right)
    print(f"Swipe Right Result: {results_right} (expected SWIPE_RIGHT to be in list)")
    assert has_swipe_right

    # 2. Test SWIPE_UP (y decreasing)
    print("Testing Swipe Up Tracker...")
    time.sleep(0.15) # let cooldown expire
    tracker.last_swipe_time = 0.0 # reset cooldown manually
    tracker.buffer.clear()
    
    results_up = []
    for i in range(8):
        y = 0.8 - (i * 0.03) # 0.8 to 0.59 (delta = -0.21 < -0.15)
        time.sleep(0.01)
        res = tracker.update(MockLandmark(0.5, y))
        results_up.append(res)
        
    has_swipe_up = any(r == gestures.Gestures.SWIPE_UP for r in results_up)
    print(f"Swipe Up Result: {results_up} (expected SWIPE_UP to be in list)")
    assert has_swipe_up

if __name__ == "__main__":
    print("Running extended gesture classification unit tests...\n")
    try:
        test_fist()
        test_peace()
        test_rock()
        test_open_palm()
        test_thumbs_up()
        
        # New Tests
        test_ok_sign()
        test_pointing()
        test_shaka()
        test_finger_counts()
        test_heart_hands()
        test_frame_box()
        test_swipe_tracker()
        print("\nAll unit tests passed successfully!")
    except AssertionError as e:
        print("\nAssertion error during test execution. Test failed.")
        sys.exit(1)
