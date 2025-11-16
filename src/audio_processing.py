import librosa
import numpy as np
from moviepy.editor import VideoFileClip
import os
import tempfile
import sys

# The function signature remains the same, as the argument is for internal use
def detect_audio_peaks(video_path: str, delta: float = 2, wait: int = 560, progress_file=None) -> np.ndarray:
    """
    Analyzes the audio track of a video to find timestamps of high-energy events.

    This function extracts the audio, computes an onset strength envelope which acts as
    a proxy for excitement (e.g., crowd roars), and then picks the most prominent
    peaks from that envelope.

    Args:
        video_path (str): The full path to the input video file.
        delta (float): A threshold for peak picking. Higher values make detection less sensitive.
        wait (int): The number of frames to wait after a peak before detecting another.
        progress_file: A file object (like sys.stderr) to direct tqdm output, preventing conflicts.

    Returns:
        np.ndarray: An array of timestamps (in seconds) corresponding to the detected audio peaks.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = os.path.join(temp_dir, "temp_audio.wav")

        try:
            print("Extracting audio...")
            with VideoFileClip(video_path) as video:
                # --- MODIFIED: Removed all newer, unrecognized arguments ---
                # This call is now compatible with older versions of moviepy.
                video.audio.write_audiofile(
                    audio_path,
                    codec='pcm_s16le'
                )
        except Exception as e:
            raise IOError(f"Error extracting audio from video: {e}")

        # The rest of the function is correct and remains the same
        print("Loading audio and computing onset strength...")
        try:
            y, sr = librosa.load(audio_path)
        except Exception as e:
            raise IOError(f"Error loading audio file with librosa: {e}")

        hop_length = 512
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

        print("Detecting peaks...")
        peaks = librosa.util.peak_pick(
            onset_env,
            pre_max=40, post_max=800,
            pre_avg=7, post_avg=7,
            delta=delta,
            wait=wait
        )

        peak_times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop_length)
        print(f"Found {len(peak_times)} audio peaks.")

        return peak_times

if __name__ == '__main__':
    try:
        test_video_path = "data/test_match.mp4" 
        tuned_delta = 2
        tuned_wait = 560
        
        timestamps = detect_audio_peaks(test_video_path, delta=tuned_delta, wait=tuned_wait, progress_file=sys.stderr)
        
        print("\n--- Final Detected Timestamps (seconds) ---")
        print(np.round(timestamps, 2))
        
    except (FileNotFoundError, IOError) as e:
        print(f"Error: {e}")