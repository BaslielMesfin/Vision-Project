# GestureFX — Product Requirements Document

**Owner:** Basliel
**Status:** Draft v1
**Last updated:** July 8, 2026

---

## 1. Summary

GestureFX is a free, local, Python desktop application that uses a laptop webcam to detect hand gestures in real time and trigger visual effects and sounds. It's a portfolio/demo project meant to look impressive on camera while staying simple to build and run — no paid APIs, no cloud dependency, no ML training required for v1.

## 2. Goals

- Ship a working, runnable demo that reliably recognizes 5 hand gestures from a webcam feed.
- Each gesture triggers a distinct, visually or audibly obvious effect — good for a demo video or live show-off.
- Keep the entire stack free and local (no paid services, no internet dependency at runtime).
- Codebase should be clean enough to extend later (new gestures, new effects, virtual camera output).

## 3. Non-Goals

- Not building a production product or SaaS.
- Not supporting multiple simultaneous users/hands beyond a basic two-hand case.
- Not training a custom ML model in v1 (MediaPipe's pretrained hand landmarks are sufficient).
- Not optimizing for mobile or non-webcam camera sources.

## 4. Target User

Just Basliel, for a personal/portfolio demo. Should run on a normal Windows/Mac/Linux laptop with an integrated or USB webcam, no special hardware.

## 5. Core User Flow

1. User runs the app from the command line.
2. App opens the webcam and displays a live mirrored video window.
3. User makes a hand gesture in frame.
4. App detects the gesture, confirms it's stable (not a one-frame flicker), and fires the mapped action.
5. Visual/audio effect plays; video feed continues live.
6. User presses `q` to quit.

## 6. Features & Requirements

### 6.1 Hand Tracking
- Use MediaPipe Hands for real-time landmark detection (21 landmarks per hand).
- Support at least 1 hand tracked reliably; 2-hand tracking is a stretch goal.
- Mirror the webcam feed horizontally so it behaves like a mirror.
- Display live FPS counter in a corner for performance visibility.

### 6.2 Gesture Recognition
Detect the following gestures from landmark geometry (finger-extended/curled logic — no ML training needed):

| Gesture | Definition |
|---|---|
| ✌️ Peace | Index + middle extended, ring + pinky curled |
| 👍 Thumbs Up | Thumb extended upward, all other fingers curled |
| ✊ Fist | All fingers curled |
| 🖐️ Open Palm | All 5 fingers extended |
| 🤟 Rock Sign | Index + pinky extended, middle + ring curled |

- Gestures must be debounced: held stable for ~4 consecutive frames before being "confirmed," to avoid false triggers from transient hand shapes.
- Two trigger modes:
  - **Edge-triggered** (fires once per gesture entry): Peace, Thumbs Up, Fist
  - **Level-triggered** (active only while held): Open Palm, Rock Sign

### 6.3 Gesture → Action Mapping

| Gesture | Trigger type | Action |
|---|---|---|
| ✌️ Peace | Edge | Toggle a "trippy" color filter (invert / cartoonize) on or off |
| 👍 Thumbs Up | Edge | Play an air-horn or applause sound effect |
| ✊ Fist | Edge | Take a screenshot of the current frame; flash effect + shutter sound |
| 🖐️ Open Palm | Level (held) | Motion-blur / freeze-trail effect blending recent frames |
| 🤟 Rock Sign | Level (held) | Animated sparkle/particle overlay following fingertips |

### 6.4 Audio
- Non-blocking playback (must not freeze the video loop while a sound plays).
- Support overlapping sounds (e.g. shutter sound shouldn't cut off an in-progress applause).
- Gracefully handle missing sound files (warn, don't crash) — placeholder tones acceptable if real MP3s aren't provided yet.

### 6.5 Visual Effects
- **Trippy filter:** invert colors or cartoonize (edge detection + color simplification). Persistent toggle.
- **Freeze/motion-blur:** blend a short rolling buffer of recent frames while palm is held; reverts to live feed on release.
- **Particle overlay:** small sparkle particles spawn near fingertips, animate with fade-out, while rock sign is held.
- **Snapshot flash:** brief full-frame white flash to simulate a camera shutter on screenshot capture.

### 6.6 Error Handling
- Clear error message if webcam fails to open.
- Clear warning (not crash) if sound assets are missing.
- Auto-create required folders (`assets/sounds/`, `screenshots/`) if missing.

## 7. Technical Requirements

- **Language:** Python 3.10+
- **Libraries:** `opencv-python`, `mediapipe`, `pygame` (audio only), `numpy`
- **Structure:** separate modules for main loop, gesture logic, effects, and audio — gesture logic should be pure/testable (no OpenCV drawing calls inside it).
- **Performance:** should run at a usable frame rate on a standard laptop webcam without unnecessary per-frame allocation.
- **Cost:** $0 — all libraries are free and open-source, runs fully locally.

## 8. Stretch Goals (post-v1)

- Virtual camera output via `pyvirtualcam` so the filtered feed can be used live in Zoom/Discord/OBS as a selectable webcam source, gated behind an optional CLI flag.
- Two-hand gesture combos (e.g. both hands forming a frame/heart shape).
- Custom gesture training via a simple MLP on collected landmark data (like the kinivi/hand-gesture-recognition-mediapipe approach), for gestures that are hard to define with pure geometry.
- On-screen gesture legend / HUD showing available gestures and current active effect.

## 9. Success Criteria

- All 5 gestures are recognized reliably under normal indoor lighting within ~0.5s of holding the pose.
- No crashes on missing webcam or missing audio assets.
- Runs at a smooth, demo-able frame rate (no visible lag between gesture and effect).
- Effects are visually/audibly obvious enough to be compelling in a screen-recorded demo video.

## 10. Open Questions

- Final choice of "trippy filter" style — invert vs. cartoonize vs. both, user-selectable?
- Where to source free sound effects (freesound.org, placeholder generated tones, or user-provided MP3s)?
- Whether virtual camera output is worth prioritizing into v1 or staying a stretch goal.
