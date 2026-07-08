# Vision Project - GestureFX ✌️✊👍🖐️🤟

**GestureFX** is a real-time, interactive desktop application that captures a webcam video feed, processes it using MediaPipe Hands landmark tracking, and applies dynamic visual filters and synchronized Pygame audio effects. The application features robust, scale-invariant, geometry-based gesture classification for a wide variety of static, dynamic, continuous, and two-hand cooperative shapes, coupled with a debounced input pipeline for stable state toggles and horizontal/vertical wrist-velocity swipe tracking for page wipes and explosive particle bursts.

---

## 📂 Project Layout

All source code files and setup scripts are located in the [gesture_fx](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx) directory:
*   **[gesture_fx/main.py](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx/main.py)**: The main webcam acquisition, hand processing, and UI event orchestrator.
*   **[gesture_fx/gestures.py](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx/gestures.py)**: Pure geometry classification engine and wrist swipe velocity trackers.
*   **[gesture_fx/effects.py](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx/effects.py)**: Custom BGR frame processors including kaleidoscope quadrant tiling, radial zoom blurs, and neon particle overlays.
*   **[gesture_fx/audio.py](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx/audio.py)**: pyGame channel managers and synthetic sine wave PCM fallback generators.
*   **[gesture_fx/test_gestures.py](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx/test_gestures.py)**: Comprehensive mocked coordinate gesture unit tests.

For detailed setup steps, gesture reference lists, keyboard commands, and customization tutorials, check the **[gesture_fx/README.md](file:///c:/Users/H/Desktop/Code/Test%20Projects/Vision%20Project/gesture_fx/README.md)** guide.
