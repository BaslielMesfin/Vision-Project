"""
main.py

The core loop of the GestureFX application.
Handles webcam capture, MediaPipe Hands pipeline, gesture classification,
action dispatching (edge/level triggers), visual rendering, HUD overlay,
and optional pyvirtualcam streaming.
Extended to support two hands, new gestures, and new visual effects.
"""

import os
import sys
import cv2
import time
import random
import argparse
import datetime
import collections
import logging
import numpy as np
import mediapipe as mp
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing

# Import custom modules
import gestures
import effects
import audio

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main_loop")

def parse_args():
    parser = argparse.ArgumentParser(description="GestureFX - Webcam Gesture Control App")
    parser.add_argument(
        "--virtual-cam", 
        action="store_true", 
        help="Output the filtered video stream to a pyvirtualcam virtual webcam"
    )
    parser.add_argument(
        "--no-skeleton", 
        action="store_true", 
        help="Hide the landmark skeleton overlay by default (toggled with 's' key)"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    # Create directories if missing
    screenshots_dir = os.path.join(os.path.dirname(__file__), "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    # Initialize Pygame audio manager
    logger.info("Initializing audio engine...")
    audio.init_audio()

    # Initialize MediaPipe Hands
    logger.info("Initializing MediaPipe Hands tracker...")
    
    # Configure hands tracking: max 2 hands for HEART_HANDS gesture
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    )

    # Open Webcam Capture (0 is standard integrated webcam)
    logger.info("Opening webcam capture...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Error: Could not access the webcam. Please verify it is connected and not in use by another app.")
        sys.exit(1)

    # Read a sample frame to determine resolution
    ret, test_frame = cap.read()
    if not ret:
        logger.error("Error: Failed to read from the webcam at startup.")
        cap.release()
        sys.exit(1)
        
    height, width = test_frame.shape[:2]
    logger.info(f"Webcam opened successfully. Resolution: {width}x{height}")

    # Set up resizable OpenCV window
    window_name = "GestureFX (Press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)

    # Initialize virtual camera if requested
    vcam = None
    if args.virtual_cam:
        try:
            import pyvirtualcam
            # We use 30 FPS as a baseline for the virtual camera stream
            vcam = pyvirtualcam.Camera(width=width, height=height, fps=30)
            logger.info(f"Virtual camera initialized successfully: {vcam.device}")
        except ImportError:
            logger.warning("pyvirtualcam module not found. Run 'pip install pyvirtualcam' or check requirements. Virtual camera disabled.")
        except Exception as e:
            logger.warning(f"Failed to initialize virtual camera: {e}")

    # State variables for single-hand debounce
    prev_detected_gesture = gestures.Gestures.NONE
    stable_gesture_counter = 0
    confirmed_gesture = gestures.Gestures.NONE
    last_confirmed_gesture = gestures.Gestures.NONE

    # Dynamic Swipe Tracker
    swipe_tracker = gestures.WristSwipeTracker(buffer_size=10, threshold=0.18, time_window=0.4, cooldown=0.8)

    # Persistent effect state machine (last-triggered-wins)
    # Valid values: "NONE", "TRIPPY", "KALEIDOSCOPE", "LUT_WARM", "LUT_COOL", "LUT_BW"
    active_persistent_filter = "NONE"
    
    # Continuous Pinch amount state (1.0 = no zoom blur, 0.0 = max zoom blur)
    pinch_amount = 1.0

    # Motion blur history ring buffer (OPEN_PALM)
    frame_history = collections.deque(maxlen=12)
    
    # Laser pointing trail history (POINTING)
    laser_trail = collections.deque(maxlen=15)
    
    # Particle system state list (ROCK sparkles and vertical swipe bursts)
    particles = []
    
    # Snapshot shutter flash state
    flash_frame = 0
    max_flash_frames = 3

    # VHS Glitch effect state
    glitch_frame = 0
    max_glitch_frames = 18

    # Swipe slide transition state
    swipe_direction = None
    swipe_transition_frame = 0
    max_swipe_transition_frames = 10
    swipe_prev_frame = None

    # Heart hands overlay state
    heart_frame = 0
    max_heart_frames = 60
    heart_center = None
    heart_scale = 0.0

    # Viewfinder box frame smoothing history
    frame_box_history = collections.deque(maxlen=5)

    # Skeleton overlay visibility
    show_skeleton = not args.no_skeleton

    # FPS calculation variables
    prev_time = time.time()
    fps = 0.0

    logger.info("Application started. Press 'q' to quit, 's' to toggle skeleton overlay.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            logger.warning("Webcam frame drop or failure to read.")
            continue

        # 1. Mirror the frame horizontally for standard mirror behavior
        frame = cv2.flip(frame, 1)

        # Save a clean copy of the frame for transition blending
        current_clean_frame = frame.copy()

        # 2. Convert BGR to RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 3. Process the frame through MediaPipe Hands
        results = hands.process(rgb_frame)

        # Variables to store fingertip pixel coordinates for the ROCK sign / POINTING laser
        index_tip_pt = None
        pinky_tip_pt = None
        current_frame_gesture = gestures.Gestures.NONE

        if results.multi_hand_landmarks:
            num_detected_hands = len(results.multi_hand_landmarks)
            
            # Identify primary and secondary hands
            hand0_landmarks = results.multi_hand_landmarks[0]
            hand1_landmarks = results.multi_hand_landmarks[1] if num_detected_hands > 1 else None

            # --- TWO-HAND HEART_HANDS DETECTION ---
            is_two_hand_gesture = False
            if hand1_landmarks is not None:
                two_hand_res = gestures.classify_two_hand_gesture(hand0_landmarks.landmark, hand1_landmarks.landmark)
                if two_hand_res == gestures.Gestures.HEART_HANDS:
                    current_frame_gesture = gestures.Gestures.HEART_HANDS
                    is_two_hand_gesture = True
                    
                    # Extract positions for heart overlay centering
                    h0_wrist = gestures.get_coord(hand0_landmarks.landmark[0])
                    h1_wrist = gestures.get_coord(hand1_landmarks.landmark[0])
                    cx = int((h0_wrist[0] + h1_wrist[0]) / 2 * width)
                    cy = int((h0_wrist[1] + h1_wrist[1]) / 2 * height)
                    heart_center = (cx, cy)
                    
                    # Compute scale based on wrist distance
                    wrist_dist = gestures.distance(hand0_landmarks.landmark[0], hand1_landmarks.landmark[0])
                    heart_scale = max(20.0, wrist_dist * width * 0.4)
                elif two_hand_res == gestures.Gestures.FRAME_BOX:
                    current_frame_gesture = gestures.Gestures.FRAME_BOX
                    is_two_hand_gesture = True

            # --- SINGLE-HAND GESTURE CLASSIFICATION ---
            if not is_two_hand_gesture:
                # We always classify single-hand gestures based on the primary hand (hand0)
                # This guarantees that the secondary hand (hand1) entering the frame incidentally does not trigger single-hand gestures.
                current_frame_gesture, confidence = gestures.classify_gesture(hand0_landmarks.landmark)

                # Extract fingertip pixel coordinates for ROCK sparkles and POINTING laser
                idx_tip = hand0_landmarks.landmark[8]
                pnk_tip = hand0_landmarks.landmark[20]
                index_tip_pt = (int(idx_tip.x * width), int(idx_tip.y * height))
                pinky_tip_pt = (int(pnk_tip.x * width), int(pnk_tip.y * height))

                # Track continuous pinch amount on primary hand
                pinch_amount = gestures.classify_pinch_amount(hand0_landmarks.landmark)
                
                # Check for dynamic swipe gesture (fires immediately on wrist displacement delta)
                wrist_landmark = hand0_landmarks.landmark[0]
                swipe_gesture = swipe_tracker.update(wrist_landmark)
                
                if swipe_gesture:
                    # Swipe dynamic triggers:
                    if swipe_gesture in [gestures.Gestures.SWIPE_LEFT, gestures.Gestures.SWIPE_RIGHT]:
                        # Start horizontal page slide transition
                        swipe_direction = "LEFT" if swipe_gesture == gestures.Gestures.SWIPE_LEFT else "RIGHT"
                        swipe_prev_frame = frame.copy()  # Save the previous frame state
                        swipe_transition_frame = max_swipe_transition_frames
                        logger.info(f"SWIPE Horizontal detected: {swipe_direction}")
                        
                    elif swipe_gesture in [gestures.Gestures.SWIPE_UP, gestures.Gestures.SWIPE_DOWN]:
                        # Trigger particle burst from the center of the screen
                        logger.info(f"SWIPE Vertical detected: {swipe_gesture}")
                        cx, cy = width // 2, height // 2
                        is_up = swipe_gesture == gestures.Gestures.SWIPE_UP
                        
                        # Spawn 35 particles exploding in the swipe direction
                        for _ in range(35):
                            vx = random.uniform(-10.0, 10.0)
                            # Upward swipe -> upward velocity (negative y), downward swipe -> positive y
                            vy = random.uniform(-18.0, -8.0) if is_up else random.uniform(8.0, 18.0)
                            color = random.choice([
                                (255, 0, 0),     # Bright blue
                                (255, 255, 255), # White sparkle
                                (0, 255, 255),   # Yellow
                                (255, 0, 255)    # Magenta
                            ])
                            particles.append(effects.SparkleParticle(cx, cy, vx=vx, vy=vy, color=color))
        else:
            # No hand detected: reset trackers
            pinch_amount = 1.0
            swipe_tracker.buffer.clear()

        # 4. Debounce: Stable gesture check (must hold for 4 consecutive frames)
        # Note: Swipe gestures are skipped here since they bypass debounce.
        if current_frame_gesture == prev_detected_gesture:
            stable_gesture_counter += 1
        else:
            prev_detected_gesture = current_frame_gesture
            stable_gesture_counter = 1

        # Check if the gesture has stabilized
        if stable_gesture_counter >= 4:
            if current_frame_gesture != confirmed_gesture:
                last_confirmed_gesture = confirmed_gesture
                confirmed_gesture = current_frame_gesture
                
                # --- EDGE-TRIGGERED ACTIONS (Fire ONCE on gesture entry) ---
                
                # 1. PEACE (Toggle Trippy Filter)
                if confirmed_gesture == gestures.Gestures.PEACE:
                    if active_persistent_filter == "TRIPPY":
                        active_persistent_filter = "NONE"
                    else:
                        active_persistent_filter = "TRIPPY"
                    audio.play("blip")
                    logger.info(f"PEACE detected: Set persistent filter to {active_persistent_filter}")
                    
                # 2. OK_SIGN (Toggle Kaleidoscope)
                elif confirmed_gesture == gestures.Gestures.OK_SIGN:
                    if active_persistent_filter == "KALEIDOSCOPE":
                        active_persistent_filter = "NONE"
                    else:
                        active_persistent_filter = "KALEIDOSCOPE"
                    audio.play("blip")
                    logger.info(f"OK_SIGN detected: Set persistent filter to {active_persistent_filter}")
                    
                # 3. THUMBS_UP (celebratory air horn)
                elif confirmed_gesture == gestures.Gestures.THUMBS_UP:
                    audio.play("air_horn")
                    logger.info("THUMBS_UP detected: Playing air horn")
                    
                # 4. FIST (screenshot, camera flash, shutter sound)
                elif confirmed_gesture == gestures.Gestures.FIST:
                    # Capture frame exactly as rendered before laying the camera shutter flash
                    temp_capture = frame.copy()
                    
                    # Apply active persistent filter to the screenshot
                    if active_persistent_filter == "TRIPPY":
                        temp_capture = effects.trippy_filter(temp_capture)
                    elif active_persistent_filter == "KALEIDOSCOPE":
                        temp_capture = effects.kaleidoscope_effect(temp_capture)
                    elif active_persistent_filter in ["LUT_WARM", "LUT_COOL", "LUT_BW"]:
                        temp_capture = effects.apply_lut_filter(temp_capture, active_persistent_filter)

                    # Apply active level filters to screenshot
                    if confirmed_gesture == gestures.Gestures.OPEN_PALM:
                        temp_capture = effects.freeze_motion_blur(temp_capture, frame_history)
                    elif confirmed_gesture == gestures.Gestures.POINTING and index_tip_pt is not None:
                        temp_capture = effects.laser_pointer(temp_capture, index_tip_pt, laser_trail)
                        
                    # Apply active continuous pinch radial blur to screenshot
                    if pinch_amount < 0.95:
                        temp_capture = effects.zoom_blur_radial(temp_capture, pinch_amount)
                    
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    filepath = os.path.join(screenshots_dir, f"gesturefx_{timestamp}.png")
                    cv2.imwrite(filepath, temp_capture)
                    
                    flash_frame = max_flash_frames
                    audio.play("shutter")
                    logger.info(f"FIST detected: Captured screenshot to {filepath}")

                # 5. SHAKA (VHS glitch)
                elif confirmed_gesture == gestures.Gestures.SHAKA:
                    glitch_frame = max_glitch_frames
                    audio.play("blip")
                    logger.info("SHAKA detected: Triggering VHS Glitch")

                # 6. HEART_HANDS (pulsing overlay)
                elif confirmed_gesture == gestures.Gestures.HEART_HANDS:
                    heart_frame = max_heart_frames
                    audio.play("blip")
                    logger.info("HEART_HANDS detected: Triggering Pulsing Heart Overlay")

                # 7. FINGER_COUNTS (Cycle color LUTs)
                elif confirmed_gesture == gestures.Gestures.COUNT_1:
                    active_persistent_filter = "LUT_WARM"
                    audio.play("blip")
                    logger.info("COUNT_1 (1 finger) detected: Switched to Warm Sepia Filter")
                elif confirmed_gesture == gestures.Gestures.COUNT_2:
                    active_persistent_filter = "LUT_COOL"
                    audio.play("blip")
                    logger.info("COUNT_2 (2 fingers) detected: Switched to Cyberpunk Teal Filter")
                elif confirmed_gesture == gestures.Gestures.COUNT_3:
                    active_persistent_filter = "LUT_BW"
                    audio.play("blip")
                    logger.info("COUNT_3 (3 fingers) detected: Switched to High-Contrast B&W Filter")

        # --- LEVEL-TRIGGERED / PARAMETRIC ACTIONS (Processed every frame) ---

        # A. Apply Continuous Radial Zoom Blur (driven by pinch distance)
        if pinch_amount < 0.96 and confirmed_gesture != gestures.Gestures.FIST:
            frame = effects.zoom_blur_radial(frame, pinch_amount)

        # B. Apply Persistent Color Filters (Last-Triggered-Wins)
        if active_persistent_filter == "TRIPPY":
            frame = effects.trippy_filter(frame)
        elif active_persistent_filter == "KALEIDOSCOPE":
            frame = effects.kaleidoscope_effect(frame)
        elif active_persistent_filter in ["LUT_WARM", "LUT_COOL", "LUT_BW"]:
            frame = effects.apply_lut_filter(frame, active_persistent_filter)

        # C. Open Palm (Freeze/Motion Blur)
        if confirmed_gesture == gestures.Gestures.OPEN_PALM:
            frame_history.append(frame.copy())
            frame = effects.freeze_motion_blur(frame, frame_history)
        else:
            if len(frame_history) > 0:
                frame_history.clear()

        # D. Pointing (Laser Pointer Trail)
        if confirmed_gesture == gestures.Gestures.POINTING and index_tip_pt is not None:
            laser_trail.append(index_tip_pt)
            frame = map_laser_pointer = effects.laser_pointer(frame, index_tip_pt, laser_trail)
        else:
            if len(laser_trail) > 0:
                laser_trail.clear()

        # E. Rock Sign (Particle Sparkles overlay)
        # Note: If particles are active from a vertical swipe burst, we still update and draw them
        # even if ROCK is not held (passing None for fingertips).
        if confirmed_gesture == gestures.Gestures.ROCK:
            particles = effects.update_and_draw_particles(frame, index_tip_pt, pinky_tip_pt, particles)
        else:
            if len(particles) > 0:
                particles = effects.update_and_draw_particles(frame, None, None, particles)

        # F. Page Wipe Horizontal Slide Transition
        if swipe_transition_frame > 0 and swipe_prev_frame is not None:
            progress = 1.0 - (swipe_transition_frame / max_swipe_transition_frames)
            frame = effects.page_wipe_transition(frame, swipe_prev_frame, swipe_direction, progress)
            swipe_transition_frame -= 1
        else:
            swipe_prev_frame = None

        # G. VHS Glitch Overlay
        if glitch_frame > 0:
            frame = effects.vhs_glitch_effect(frame, glitch_frame, max_glitch_frames)
            glitch_frame -= 1

        # H. Pulsing Heart Overlay
        if heart_frame > 0:
            frame = effects.heart_overlay_effect(frame, heart_center, heart_scale, heart_frame, max_heart_frames)
            heart_frame -= 1

        # I. Snapshot Shutter Flash
        if flash_frame > 0:
            frame = effects.snapshot_flash(frame, flash_frame, max_flash_frames)
            flash_frame -= 1

        # I2. Viewfinder Frame Box Overlay
        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2 and confirmed_gesture == gestures.Gestures.FRAME_BOX:
            hand0 = results.multi_hand_landmarks[0]
            hand1 = results.multi_hand_landmarks[1]
            
            # Sort hands so that hand1 is the top-left hand (thumb pointing down)
            # and hand2 is the bottom-right hand (thumb pointing up)
            # Larger y-coordinate is lower in screen space
            h0_thumb_down = hand0.landmark[4].y > hand0.landmark[3].y
            if h0_thumb_down:
                left_h = hand0
                right_h = hand1
            else:
                left_h = hand1
                right_h = hand0
                
            # Extract corners based on fingertips
            pt1 = (int(left_h.landmark[4].x * width), int(left_h.landmark[4].y * height)) # Left Hand Thumb Tip
            pt2 = (int(left_h.landmark[8].x * width), int(left_h.landmark[8].y * height)) # Left Hand Index Tip
            pt3 = (int(right_h.landmark[4].x * width), int(right_h.landmark[4].y * height)) # Right Hand Thumb Tip
            pt4 = (int(right_h.landmark[8].x * width), int(right_h.landmark[8].y * height)) # Right Hand Index Tip
            
            frame_box_history.append([pt1, pt2, pt3, pt4])
            
            # Smooth the corners across the moving average history window
            smoothed_corners = []
            for i in range(4):
                avg_x = sum(c[i][0] for c in frame_box_history) / len(frame_box_history)
                avg_y = sum(c[i][1] for c in frame_box_history) / len(frame_box_history)
                smoothed_corners.append((int(avg_x), int(avg_y)))
                
            frame = effects.viewfinder_effect(frame, smoothed_corners)
        else:
            if len(frame_box_history) > 0:
                frame_box_history.clear()

        # J. Draw Hand Landmark Skeleton (faintly overlayed, supports 2 hands)
        if show_skeleton and results.multi_hand_landmarks:
            overlay = frame.copy()
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    overlay,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),  # Green connections
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)                    # Red landmarks
                )
            # Alpha blend overlay (40% skeleton, 60% original frame)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, dst=frame)

        # K. Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time

        # L. Render UI HUD overlays (top and bottom bars)
        # Top HUD bar
        top_hud = frame.copy()
        cv2.rectangle(top_hud, (0, 0), (width, 45), (0, 0, 0), -1)
        cv2.addWeighted(top_hud, 0.5, frame, 0.5, 0, dst=frame)
        
        cv2.putText(frame, f"Gesture: {confirmed_gesture}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Active Filter: {active_persistent_filter}", (width // 2 - 130, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Display pinch amount in HUD if active
        if pinch_amount < 0.96:
            cv2.putText(frame, f"Pinch: {pinch_amount:.2f}", (width - 240, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            
        cv2.putText(frame, f"FPS: {int(fps)}", (width - 90, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

        # Bottom HUD instruction bar
        bottom_hud = frame.copy()
        cv2.rectangle(bottom_hud, (0, height - 35), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(bottom_hud, 0.5, frame, 0.5, 0, dst=frame)
        
        instructions = "[q] Quit | [s] Skeleton | OK: Kaleidoscope | Point: Laser | Shaka: Glitch | 1-3: LUT | Frame: Viewfinder"
        cv2.putText(frame, instructions, (15, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

        # Display window
        cv2.imshow(window_name, frame)

        # Push to virtual camera if active
        if vcam is not None:
            vcam_rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            vcam.send(vcam_rgb_frame)
            vcam.sleep_until_next_frame()

        # Keyboard checks
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            logger.info("Quitting application...")
            break
        elif key == ord('s'):
            show_skeleton = not show_skeleton
            logger.info(f"Toggled skeleton overlay: {show_skeleton}")

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    if vcam is not None:
        vcam.close()
    logger.info("GestureFX clean shutdown completed.")

if __name__ == "__main__":
    main()
