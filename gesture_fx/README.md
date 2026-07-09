# GestureFX ✌️✊👍🖐️🤟

GestureFX is a real-time, zero-latency desktop application that utilizes your computer's webcam to detect hand gestures, apply rich visual filter effects, and trigger synchronized spatial audio sounds. It is powered by **OpenCV**, **MediaPipe**, and **Pygame**.

---

## 🚀 Features

*   **Real-time Gesture Recognition**: Fast, rule-based classification engine using direct 3D landmark geometries.
*   **Two-Hand Interaction**: Supports simultaneous two-hand tracking and cooperative gestures (e.g. Heart Hands).
*   **Debounced Input System**: Features a 4-frame stabilization delay to eliminate flickers and false-triggers.
*   **Edge, Level, & Continuous Triggering**: Action pathways for one-shot triggers (e.g. glitch), state toggles (e.g. kaleidoscope), level holdings (e.g. laser), and continuous parameters (e.g. pinch radial blur).
*   **Dynamic Swipe Tracker**: Real-time wrist-velocity swipe engine (Left/Right/Up/Down).
*   **Psychedelic Visual Effects**: High-quality cartoonization, 4-way kaleidoscope tiling, rolling motion blur, glowing lasers, pulsing heart geometry overlays, slide wipes, and retro VHS scanline glitch filters.
*   **Audio Engine**: Dynamic sound playback over overlapping channels with programmatically synthesized fallbacks if assets are missing.

---

## 🖐️ Gesture Mapping & Effects

| Gesture | Trigger | Visual Effect | Sound Effect | Action / Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **✌️ PEACE** | Edge (Toggle) | **Trippy Filter** | High-pitch blip | Toggles a psychedelic cartoon & HSV colormap. |
| **👌 OK SIGN** | Edge (Toggle) | **Kaleidoscope Filter** | High-pitch blip | Toggles a 4-way mirrored quadrant tile layout. |
| **👍 THUMBS UP** | Edge | None | **Air Horn** blast | Plays a celebratory horn-chord overlay. |
| **✊ FIST** | Edge | **Snapshot Flash** | **Camera Shutter** | Saves a `.png` screenshot to the `screenshots/` folder. |
| **🖐️ OPEN PALM** | Level (held) | **Motion Blur Trail** | None | Blends a rolling history of the last 12 frames. |
| **☝️ POINTING** | Level (held) | **Laser Pointer** | None | Draws a red glowing pointer and a fading cyan trail. |
| **🤙 SHAKA** | Edge | **VHS Glitch** | High-pitch blip | Plays a retro scanline row displacement glitch (auto-reverts). |
| **1 FINGER (COUNT_1)** | Edge on change | **LUT: Warm Sepia** | High-pitch blip | Persistent sepia matrix color grade. |
| **2 FINGERS (COUNT_2)**| Edge on change | **LUT: Cyberpunk Teal** | High-pitch blip | Persistent teal-split cool color grade. |
| **3 FINGERS (COUNT_3)**| Edge on change | **LUT: High Contrast B&W**| High-pitch blip | Persistent monochrome high-contrast filter. |
| **🤏 PINCH** | Continuous | **Radial Zoom Blur** | None | Continuous thumb-to-index distance adjusts blur strength. |
| **↔️ SWIPE LEFT / RIGHT**| Edge | **Slide Wipe Transition**| None | Smooth sliding page transition from the last frame. |
| **↕️ SWIPE UP / DOWN** | Edge | **Particle Burst** | None | Central outward explosion of particles in the swipe direction. |
| **🫶 HEART HANDS** | Edge | **Pulsing Heart Overlay** | High-pitch blip | Draws an animated, pulsing hot-pink heart between hands. |
| **🖼️ FRAME BOX** | Level (held) | **Viewfinder Crop** | None | Darkens/desaturates the outside, and warps/rectifies the inside with sharp contrast, vignettes, corner brackets, and blinking red REC text. |

---

## 🛠️ Setup & Installation

### Prerequisites
*   **Python 3.12** (Ensure you checked *"Add python.exe to PATH"* during installation)

### 1. Initialize Virtual Environment
Open PowerShell or your command line in the project folder and run:
```powershell
# Create venv using Python 3.12
py -3.12 -m venv venv

# Activate the venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r gesture_fx/requirements.txt
```

---

## 🎮 How to Run

Activate the virtual environment and run `main.py`:
```bash
python gesture_fx/main.py
```

### CLI Arguments
*   `--virtual-cam`: Stream output to a virtual camera (e.g. OBS Virtual Camera).
*   `--no-skeleton`: Hide the landmark connections overlay by default.

### Key Controls
*   `[q]`: Quit the application.
*   `[s]`: Toggle landmark skeleton overlay visibility on/off.

---

## 🎵 Customizing Audio Assets

At startup, the application creates `gesture_fx/assets/sounds/` automatically. To use custom sounds instead of the built-in programmatically generated synthetic fallbacks, drop your own `.mp3` files in this folder with the following names:
*   `blip.mp3` (PEACE, OK_SIGN, SHAKA, COUNT, HEART_HANDS gestures)
*   `air_horn.mp3` (THUMBS_UP gesture)
*   `shutter.mp3` (FIST screenshot gesture)

The application will detect and load them automatically on next launch!
