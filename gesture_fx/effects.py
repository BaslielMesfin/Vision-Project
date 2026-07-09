"""
effects.py

Implements the visual filters, motion trail, snapshot flash, particle overlays,
and all new additive effects: kaleidoscope, laser pointer, VHS glitch, color LUTs,
radial zoom blur, page wipe slide, and pulsing heart overlays.
These functions run operations on BGR numpy arrays (OpenCV frames).
"""

import cv2
import numpy as np
import random

class SparkleParticle:
    def __init__(self, x, y, vx=None, vy=None, color=None):
        self.x = float(x)
        self.y = float(y)
        # Use custom velocity if provided (e.g. for swipe bursts), else random sparkle spread
        self.vx = float(vx) if vx is not None else random.uniform(-4.0, 4.0)
        self.vy = float(vy) if vy is not None else random.uniform(-6.0, -1.0)
        # Lifespan: starts at 1.0, decreases over time
        self.life = 1.0
        self.decay = random.uniform(0.04, 0.08)  # Lasts about 12-25 frames
        # Sparkle properties: random size, neon color
        self.size = random.randint(2, 6)
        # Neon palette (Neon Pink, Neon Cyan, Neon Green, Neon Yellow, Neon Orange) in BGR
        self.color = color if color is not None else random.choice([
            (255, 0, 255),    # Neon Pink
            (255, 255, 0),    # Neon Cyan
            (0, 255, 0),      # Neon Green
            (0, 255, 255),    # Neon Yellow
            (0, 128, 255)     # Neon Orange
        ])

    def update(self):
        """Updates particle position and life."""
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.3  # Mild gravity simulation pulling particles downwards
        self.life -= self.decay
        if self.life < 0:
            self.life = 0.0

def trippy_filter(frame):
    """
    Applies a trippy cartoonized filter:
    1. Smooths the frame using a bilateral filter to keep edges sharp.
    2. Converts to gray, blurs, and finds high-contrast edges via adaptive threshold.
    3. Maps the smoothed color image to a psychedelic colormap (HSV/JET).
    4. Overlays the dark edge lines on the colormapped image.
    """
    color_smooth = cv2.bilateralFilter(frame, d=7, sigmaColor=150, sigmaSpace=150)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
    )
    psychedelic = cv2.applyColorMap(color_smooth, cv2.COLORMAP_HSV)
    trippy_result = cv2.bitwise_and(psychedelic, psychedelic, mask=edges)
    return trippy_result

def freeze_motion_blur(frame, frame_history):
    """
    Blends the last N frames together to create a smooth, long-exposure motion trail.
    """
    if not frame_history:
        return frame

    accumulated = np.zeros_like(frame, dtype=np.float32)
    for f in frame_history:
        accumulated += f.astype(np.float32)
    
    accumulated /= len(frame_history)
    return accumulated.astype(np.uint8)

def update_and_draw_particles(frame, index_tip_pt, pinky_tip_pt, particles):
    """
    Spawns, updates, and draws particles near index and pinky fingertips.
    """
    if index_tip_pt is not None:
        for _ in range(4):
            particles.append(SparkleParticle(index_tip_pt[0], index_tip_pt[1]))

    if pinky_tip_pt is not None:
        for _ in range(4):
            particles.append(SparkleParticle(pinky_tip_pt[0], pinky_tip_pt[1]))

    active_particles = []
    for p in particles:
        p.update()
        if p.life > 0.0:
            active_particles.append(p)
            b, g, r = p.color
            fade_color = (int(b * p.life), int(g * p.life), int(r * p.life))
            current_size = max(1, int(p.size * p.life))
            cv2.circle(frame, (int(p.x), int(p.y)), current_size, fade_color, -1)
            
    return active_particles

def snapshot_flash(frame, flash_frame, max_flash_frames=3):
    """
    Overlays a bright white camera shutter flash.
    """
    alpha = (flash_frame / max_flash_frames) * 0.95
    white_overlay = np.ones_like(frame) * 255
    cv2.addWeighted(white_overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)
    return frame


# --- NEW GESTURE EFFECTS ---

def kaleidoscope_effect(frame):
    """
    Mirrors the top-left quadrant of the frame 4-way to create a kaleidoscope pattern.
    """
    h, w = frame.shape[:2]
    # Get top-left quadrant
    quad = frame[0:h//2, 0:w//2]
    # Mirror horizontally to top-right
    top_right = cv2.flip(quad, 1)
    # Mirror vertically to bottom-left
    bottom_left = cv2.flip(quad, 0)
    # Mirror both horizontally and vertically to bottom-right
    bottom_right = cv2.flip(quad, -1)
    
    # Assemble quadrants
    top = np.hstack((quad, top_right))
    bottom = np.hstack((bottom_left, bottom_right))
    result = np.vstack((top, bottom))
    
    # Resize to exact dimensions if division was uneven
    if result.shape[:2] != (h, w):
        result = cv2.resize(result, (w, h))
    return result

def laser_pointer(frame, index_tip_pt, laser_trail):
    """
    Draws a glowing red/cyan laser dot at the index tip position
    and a fading light-saber style trail behind it.
    """
    if index_tip_pt is None:
        return frame

    # Draw the fading trail (cyan lines connecting recent points)
    # Connect consecutive points in the queue
    trail_len = len(laser_trail)
    for i in range(1, trail_len):
        pt1 = laser_trail[i-1]
        pt2 = laser_trail[i]
        
        # Linear fade: older points are narrower and darker
        alpha = i / trail_len
        # Cyan color BGR fading out: (255 * alpha, 255 * alpha, 0)
        color = (int(255 * alpha), int(255 * alpha), 0)
        thickness = int(2 + 5 * alpha)
        cv2.line(frame, pt1, pt2, color, thickness, cv2.LINE_AA)

    # Draw the glowing red/orange index tip pointer
    overlay = frame.copy()
    cv2.circle(overlay, index_tip_pt, 18, (0, 0, 255), -1)      # Soft red outer glow
    cv2.circle(overlay, index_tip_pt, 8, (0, 128, 255), -1)     # Inner orange glow
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, dst=frame)     # Alpha blend glow
    cv2.circle(frame, index_tip_pt, 4, (255, 255, 255), -1)     # White hot core
    return frame

def vhs_glitch_effect(frame, glitch_frame, max_glitch_frames=15):
    """
    Applies horizontal row rolling slices, RGB chromatic aberration offsets,
    and a horizontal scanline filter to simulate a retro VHS tracking glitch.
    """
    h, w = frame.shape[:2]
    glitched = frame.copy()

    # 1. Horizontal slice displacement (rolling horizontal bars)
    # Intensity decays as the glitch frame approaches 0
    intensity = glitch_frame / max_glitch_frames
    num_slices = random.randint(2, 6)
    for _ in range(num_slices):
        slice_y = random.randint(0, h - 30)
        slice_h = random.randint(6, 20)
        shift = int(random.randint(-25, 25) * intensity)
        if shift == 0:
            continue
        
        # Roll row pixels horizontally
        row_slice = glitched[slice_y:slice_y+slice_h, :]
        glitched[slice_y:slice_y+slice_h, :] = np.roll(row_slice, shift, axis=1)

    # 2. Chromatic aberration (RGB channel offsets)
    b, g, r = cv2.split(glitched)
    r_shift = int(random.choice([-8, -4, 4, 8]) * intensity)
    b_shift = int(random.choice([-8, -4, 4, 8]) * intensity)
    
    r = np.roll(r, r_shift, axis=1)
    b = np.roll(b, b_shift, axis=1)
    glitched = cv2.merge((b, g, r))

    # 3. Horizontal Scanlines overlay (darken every 3rd scanline)
    glitched[::3, :, :] = (glitched[::3, :, :] * 0.45).astype(np.uint8)

    # Blend slightly with the original frame to fade out over time
    cv2.addWeighted(glitched, 0.9, frame, 0.1, 0, dst=frame)
    return frame

def apply_lut_filter(frame, lut_type):
    """
    Applies color grading filters:
    - LUT_WARM: Sepia BGR transformation.
    - LUT_COOL: Cyberpunk teal boost.
    - LUT_BW: High-contrast monochrome.
    """
    if lut_type == "LUT_WARM":
        # Standard Sepia BGR matrix transformation
        # B' = 0.131*B + 0.534*G + 0.272*R
        # G' = 0.168*B + 0.686*G + 0.349*R
        # R' = 0.189*B + 0.769*G + 0.393*R
        sepia_matrix = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ])
        # cv2.transform automatically handles uint8 conversion and clipping
        return cv2.transform(frame, sepia_matrix)
        
    elif lut_type == "LUT_COOL":
        # Cyberpunk teal: Boost blue/green channels, decrease red channel
        b, g, r = cv2.split(frame)
        b = np.clip(b.astype(np.float32) * 1.35, 0, 255).astype(np.uint8)
        g = np.clip(g.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
        r = np.clip(r.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
        return cv2.merge((b, g, r))
        
    elif lut_type == "LUT_BW":
        # High contrast Black & White
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Shift contrast centered at 128, multiply by 1.6
        contrast = np.clip((gray.astype(np.float32) - 128.0) * 1.6 + 128.0, 0, 255).astype(np.uint8)
        # Merge back to BGR channels
        return cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)
        
    return frame

def zoom_blur_radial(frame, pinch_amount):
    """
    Renders a live radial zoom-blur effect. 
    Pinch amount closer to 0.0 (pinched) increases intensity.
    Downscales to 50% for performance to maintain full FPS.
    """
    # If pinch is fully open (1.0), do nothing
    if pinch_amount >= 0.96:
        return frame

    # Zoom scaling factor: stronger blur when fingers are pinched close
    intensity = (1.0 - pinch_amount) * 0.16
    if intensity <= 0.01:
        return frame

    h, w = frame.shape[:2]
    
    # 1. Downscale frame by 50% for faster rendering
    small_w = w // 2
    small_h = h // 2
    small_frame = cv2.resize(frame, (small_w, small_h))
    
    # 2. Blend concentric scaled copies centered
    blended = small_frame.astype(np.float32)
    num_steps = 4
    for i in range(1, num_steps):
        # Scale gets smaller per step
        scale = 1.0 - (i / num_steps) * intensity
        new_w = int(small_w * scale)
        new_h = int(small_h * scale)
        if new_w <= 0 or new_h <= 0:
            continue
            
        resized = cv2.resize(small_frame, (new_w, new_h))
        
        # Center resized image on canvas
        canvas = np.zeros_like(small_frame)
        dx = (small_w - new_w) // 2
        dy = (small_h - new_h) // 2
        canvas[dy:dy+new_h, dx:dx+new_w] = resized
        
        blended += canvas.astype(np.float32)

    # Average the blends
    blended /= num_steps
    blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
    
    # 3. Upscale back to original size
    result = cv2.resize(blended_uint8, (w, h))
    return result

def page_wipe_transition(frame, prev_frame, direction, progress):
    """
    Blends previous frame and current frame in a horizontal sliding wipe.
    progress goes from 0.0 (prev_frame) to 1.0 (current frame).
    """
    if prev_frame is None or progress <= 0.0 or progress >= 1.0:
        return frame

    h, w = frame.shape[:2]
    offset = int(w * progress)
    result = frame.copy()

    if direction == "LEFT":
        # Sliding left (new frame enters from the right side)
        result[:, 0:w-offset] = prev_frame[:, offset:w]
        result[:, w-offset:w] = frame[:, 0:offset]
    elif direction == "RIGHT":
        # Sliding right (new frame enters from the left side)
        result[:, 0:offset] = frame[:, w-offset:w]
        result[:, offset:w] = prev_frame[:, 0:w-offset]
        
    return result

def get_heart_points(cx, cy, scale):
    """Generates standard heart shape polygon coordinates in pixel space."""
    points = []
    # Parametric equations:
    # x = 16 * sin^3(t)
    # y = 13 * cos(t) - 5 * cos(2t) - 2 * cos(3t) - cos(4t)
    for t in np.linspace(0, 2 * np.pi, 90):
        x_val = 16 * (np.sin(t) ** 3)
        y_val = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        
        px = int(cx + x_val * scale)
        py = int(cy - y_val * scale)  # Invert y since image y starts at top
        points.append((px, py))
    return np.array(points, dtype=np.int32)

def heart_overlay_effect(frame, center_pt, scale, heart_frame, max_heart_frames=60):
    """
    Draws a glowing, pulsing pink heart overlay centered at center_pt.
    """
    if center_pt is None:
        return frame

    cx, cy = center_pt
    
    # Pulsing factor: scale oscillates using a sine wave based on frame ticks
    pulse = 1.0 + 0.12 * np.sin(heart_frame * 0.25)
    current_scale = scale * pulse
    
    # Calculate decaying opacity as the timer fades out (last 15 frames fade out)
    alpha = 0.45
    if heart_frame < 15:
        alpha *= (heart_frame / 15.0)

    overlay = frame.copy()
    pts = get_heart_points(cx, cy, current_scale)
    
    # Draw filled pink heart
    cv2.fillPoly(overlay, [pts], (180, 105, 255))
    # Draw glowing red border
    cv2.polylines(overlay, [pts], True, (0, 0, 255), 7, cv2.LINE_AA)
    
    # Overlay alpha blend
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)
    
    # Draw inner bright white/pink crisp border on the final frame
    fade_color = (255, int(200 + 55 * (alpha / 0.45)), 255)
    cv2.polylines(frame, [pts], True, fade_color, 2, cv2.LINE_AA)
    
    return frame

def viewfinder_effect(frame, corner_points):
    """
    Applies perspective transformation to the quadrilateral region formed by corner_points.
    Inside the box: subtle sharpen, increased contrast, and radial vignette.
    Outside the box: desaturated and darkened.
    Draws a glowing green border, corner brackets, and blinking red REC light.
    """
    import time
    if not corner_points or len(corner_points) < 4:
        return frame

    pts_arr = np.array(corner_points, dtype=np.int32)

    # 1. Degenerate check: must be convex and have non-trivial area
    if not cv2.isContourConvex(pts_arr) or cv2.contourArea(pts_arr) < 1200:
        return frame

    # Bounding rectangle of the quadrilateral
    rx, ry, rw, rh = cv2.boundingRect(pts_arr)
    if rw < 40 or rh < 40:
        return frame

    h, w = frame.shape[:2]

    # Source points for perspective warp (floating point)
    src_pts = np.array(corner_points, dtype=np.float32)

    # Destination points: axis-aligned rectangle centered at bounding box coordinates
    dst_pts = np.array([
        [rx, ry],
        [rx + rw, ry],
        [rx + rw, ry + rh],
        [rx, ry + rh]
    ], dtype=np.float32)

    try:
        # Get perspective transform matrices
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)

        # Warp the full frame to rectify perspective inside the box
        warped = cv2.warpPerspective(frame, M, (w, h))

        # Crop the rectified quadrilateral sub-frame
        sub_frame = warped[ry:ry+rh, rx:rx+rw].copy()

        # Apply visual treatments to the rectified inside of the viewfinder:
        # A. Subtle Sharpen
        sharpen_kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)
        sub_frame = cv2.filter2D(sub_frame, -1, sharpen_kernel)

        # B. Increased Contrast
        sub_frame = cv2.convertScaleAbs(sub_frame, alpha=1.25, beta=8)

        # C. Faint Vignette
        # Generate 1D Gaussian kernels
        kernel_x = cv2.getGaussianKernel(rw, rw / 2.8)
        kernel_y = cv2.getGaussianKernel(rh, rh / 2.8)
        vignette_mask = np.dot(kernel_y, kernel_x.T)
        vignette_mask = vignette_mask / (np.max(vignette_mask) + 1e-6)
        
        # Vignette multiplier (gently darkens edges to 72% intensity)
        vignette_mult = 0.72 + 0.28 * vignette_mask[:, :, np.newaxis]
        sub_frame = np.clip(sub_frame * vignette_mult, 0, 255).astype(np.uint8)

        # Place the modified sub-frame back on a warped canvas and warp back to perspective space
        warped_canvas = np.zeros_like(frame)
        warped_canvas[ry:ry+rh, rx:rx+rw] = sub_frame
        warped_back = cv2.warpPerspective(warped_canvas, M_inv, (w, h))

        # 2. Treat the region OUTSIDE the viewfinder (darken and desaturate)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Desaturate and drop brightness (35% mono, 25% original color, -15 intensity shift)
        outside_treated = cv2.addWeighted(gray_bgr, 0.35, frame, 0.25, -15)

        # Create quadrilateral masks
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts_arr], 255)
        mask_inv = cv2.bitwise_not(mask)

        # Merge treated outside and warped inside back together
        cv2.copyTo(outside_treated, mask_inv, frame)
        cv2.copyTo(warped_back, mask, frame)

        # 3. Draw outlines and camera corner brackets
        # Glowing green boundary line
        cv2.polylines(frame, [pts_arr], True, (0, 255, 0), 2, cv2.LINE_AA)

        # Perspective-aligned corner brackets
        bracket_len = 16
        for i in range(4):
            P = pts_arr[i]
            P_prev = pts_arr[(i - 1) % 4]
            P_next = pts_arr[(i + 1) % 4]

            # Compute normalized direction vectors along adjacent quad edges
            v_prev = P_prev - P
            norm_prev = np.linalg.norm(v_prev)
            if norm_prev > 0:
                pt_prev = P + (v_prev / norm_prev) * bracket_len
                cv2.line(frame, tuple(P), tuple(pt_prev.astype(np.int32)), (0, 255, 0), 4, cv2.LINE_AA)

            v_next = P_next - P
            norm_next = np.linalg.norm(v_next)
            if norm_next > 0:
                pt_next = P + (v_next / norm_next) * bracket_len
                cv2.line(frame, tuple(P), tuple(pt_next.astype(np.int32)), (0, 255, 0), 4, cv2.LINE_AA)

        # 4. Blinking red "● REC" overlay near the top-left corner (Corner 1 = pts_arr[0])
        tx, ty = pts_arr[0][0], pts_arr[0][1]
        
        # Blink dot every 1 second (500ms on, 500ms off)
        if int(time.time() * 2) % 2 == 0:
            cv2.circle(frame, (tx + 22, ty + 25), 5, (0, 0, 255), -1, cv2.LINE_AA)
            
        cv2.putText(frame, "REC", (tx + 34, ty + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    except cv2.error as e:
        # If any perspective transform matrix calculation or warp fails, fall back to unmodified frame
        pass

    return frame
