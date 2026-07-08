"""
audio.py

Manages sound effect loading and non-blocking playback using pygame.mixer.
Automatically falls back to programmatically generated numpy tones if MP3 files are missing.
"""

import os
import pygame
import numpy as np
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("audio_manager")

# Dictionary to store preloaded pygame.mixer.Sound objects
sounds = {}

def generate_beep(frequency=880, duration=0.1, volume=0.3):
    """Generates a clean sine wave beep tone."""
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(2 * np.pi * frequency * t) * 32767 * volume
    audio_data = wave.astype(np.int16)
    stereo_data = np.column_stack((audio_data, audio_data))
    return pygame.sndarray.make_sound(stereo_data)

def generate_shutter_noise(duration=0.15, volume=0.3):
    """Generates white noise that mimics a mechanical camera shutter."""
    sample_rate = 22050
    num_samples = int(sample_rate * duration)
    # Generate random noise and shape it with a quick decay envelope
    noise = np.random.uniform(-1.0, 1.0, num_samples)
    envelope = np.exp(-5.0 * np.linspace(0, 1.0, num_samples))
    wave = noise * envelope * 32767 * volume
    audio_data = wave.astype(np.int16)
    stereo_data = np.column_stack((audio_data, audio_data))
    return pygame.sndarray.make_sound(stereo_data)

def generate_horn(duration=0.6, volume=0.3):
    """Generates a multi-frequency chord resembling an air horn."""
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    # Mix three sine frequencies to create a rich brassy horn tone (F4, A4, C5)
    wave = (np.sin(2 * np.pi * 349.23 * t) + 
            np.sin(2 * np.pi * 440.00 * t) + 
            np.sin(2 * np.pi * 523.25 * t)) / 3.0
    wave = wave * 32767 * volume
    audio_data = wave.astype(np.int16)
    stereo_data = np.column_stack((audio_data, audio_data))
    return pygame.sndarray.make_sound(stereo_data)

def init_audio():
    """
    Initializes the pygame mixer and preloads audio files.
    If sounds directory or files are missing, fallback generated sounds are loaded.
    """
    # 1. Create assets directory if missing
    assets_dir = os.path.join(os.path.dirname(__file__), "assets", "sounds")
    os.makedirs(assets_dir, exist_ok=True)
    
    # 2. Initialize pygame mixer
    try:
        pygame.mixer.init(frequency=22050, size=-16, channels=2)
    except Exception as e:
        logger.error(f"Failed to initialize pygame mixer: {e}. Audio is disabled.")
        return

    # Sound files mapping
    sound_files = {
        "blip": os.path.join(assets_dir, "blip.mp3"),
        "shutter": os.path.join(assets_dir, "shutter.mp3"),
        "air_horn": os.path.join(assets_dir, "air_horn.mp3")
    }

    # Load or generate each sound
    for name, filepath in sound_files.items():
        if os.path.exists(filepath):
            try:
                sounds[name] = pygame.mixer.Sound(filepath)
                logger.info(f"Loaded sound: {name} from {filepath}")
            except Exception as e:
                logger.warning(f"Failed to load {filepath}: {e}. Generating fallback tone.")
                load_fallback(name)
        else:
            logger.warning(f"Sound file not found: {filepath}. Generating fallback tone.")
            load_fallback(name)

def load_fallback(name):
    """Loads a programmatically generated fallback tone for a sound."""
    try:
        if name == "blip":
            sounds[name] = generate_beep(frequency=880, duration=0.1)
        elif name == "shutter":
            sounds[name] = generate_shutter_noise(duration=0.15)
        elif name == "air_horn":
            sounds[name] = generate_horn(duration=0.6)
        logger.info(f"Successfully generated fallback synthesized sound for: {name}")
    except Exception as e:
        logger.error(f"Error generating fallback sound for {name}: {e}")

def play(sound_name):
    """
    Plays a preloaded sound by name on an available channel.
    Does not block the main execution thread.
    """
    sound = sounds.get(sound_name)
    if sound:
        try:
            # Sound.play() automatically finds an open channel
            sound.play()
        except Exception as e:
            logger.error(f"Failed to play sound {sound_name}: {e}")
    else:
        logger.debug(f"Sound '{sound_name}' is not loaded.")
