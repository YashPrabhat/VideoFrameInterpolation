import numpy as np
import os
import sys

# --- Path setup to allow running this script directly for testing ---
# This ensures that we can import from the 'src' directory
if __name__ == '__main__':
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from src.audio_processing import detect_audio_peaks
from src.video_processing import calculate_motion_scores

def find_candidate_events(
    audio_peak_times: np.ndarray,
    motion_scores: np.ndarray,
    video_fps: float,
    audio_weight: float = 0.7,
    smooth_window_sec: float = 0.5,
    region_threshold: float = 0.02,
    clip_half_duration_sec: float = 3.0,
    min_event_separation_sec: float = 3.0
) -> list:
    """ 
    Fuses audio and motion signals to find and define highlight event timestamps.
    This implementation matches the robust logic from the 03_Fusion_logic.ipynb notebook.

    Args:
        audio_peak_times (np.ndarray): Array of timestamps for audio peaks.
        motion_scores (np.ndarray): Array of motion scores, one per video frame.
        video_fps (float): The frames per second of the video.
        audio_weight (float): The weight to give the audio signal in the fusion.
        smooth_window_sec (float): The size of the smoothing window in seconds.
        region_threshold (float): The threshold to identify a high-energy region from the smoothed signal.
        clip_half_duration_sec (float): Seconds to capture before and after the true peak.
        min_event_separation_sec (float): Minimum time between two distinct highlights.

    Returns:
        list: A list of (start_time, end_time) tuples for each highlight event.
    """
    # --- Alignment and Normalization (Same as notebook) ---
    num_video_frames = len(motion_scores) + 1
    audio_scores_aligned = np.zeros(num_video_frames)
    peak_frames = (audio_peak_times * video_fps).astype(int)
    peak_frames = peak_frames[peak_frames < num_video_frames]
    audio_scores_aligned[peak_frames] = 1.0

    def min_max_normalize(arr):
        if np.max(arr) == np.min(arr): return np.zeros_like(arr)
        return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    
    norm_motion = min_max_normalize(motion_scores)
    norm_audio = audio_scores_aligned[:len(norm_motion)]

    # --- Fusion (Same as notebook) ---
    fused_score = (audio_weight * norm_audio) + ((1 - audio_weight) * norm_motion)

    # --- NEW & ROBUST DETECTION LOGIC (Matches the notebook) ---
    
    # 1. Smooth the fused score to find general regions of interest.
    window_size_frames = int(smooth_window_sec * video_fps)
    if window_size_frames < 1: window_size_frames = 1
    window = np.ones(window_size_frames) / window_size_frames
    # 'mode=same' ensures the output array has the same length as the input
    smoothed_fused_score = np.convolve(fused_score, window, mode='same')

    # 2. Find continuous regions where the smoothed score is above the threshold.
    is_in_event_region = False
    event_regions = []
    for i, score in enumerate(smoothed_fused_score):
        if score > region_threshold and not is_in_event_region:
            is_in_event_region = True
            region_start_frame = i
        elif score < region_threshold and is_in_event_region:
            is_in_event_region = False
            region_end_frame = i
            event_regions.append((region_start_frame, region_end_frame))

    # 3. For each found region, find the TRUE peak of the RAW score inside it.
    candidate_events = []
    video_duration_sec = num_video_frames / video_fps
    last_peak_time = -np.inf  # Used to enforce separation between events

    for start_frame, end_frame in event_regions:
        # Get the slice of the RAW (not smoothed) fused score for this region
        region_slice = fused_score[start_frame:end_frame]
        
        if len(region_slice) > 0:
            # Find the index of the highest point within this region
            local_peak_index = np.argmax(region_slice)
            # Convert that to a frame index for the whole video
            global_peak_frame = start_frame + local_peak_index
            
            peak_time = global_peak_frame / video_fps
            
            # 4. Filter out events that are too close to each other.
            if peak_time > last_peak_time + min_event_separation_sec:
                last_peak_time = peak_time
                
                # 5. Define the final clip around this true peak time.
                start_time = peak_time - clip_half_duration_sec
                end_time = peak_time + clip_half_duration_sec
                
                # Handle edge cases where clip goes beyond video boundaries
                if start_time < 0:
                    start_time = 0
                if end_time > video_duration_sec:
                    end_time = video_duration_sec
                    
                candidate_events.append((start_time, end_time))
    
    print(f"Finalized {len(candidate_events)} highlight events after filtering.")
    return candidate_events

# --- Test block to run this script directly ---
if __name__ == '__main__':
    try:
        # Path to your test video
        VIDEO_PATH = os.path.join(project_root, "data", "test_match1.mp4")

        # --- TUNED PARAMETERS (from your notebook) ---
        AUDIO_DELTA = 2.0
        AUDIO_WAIT = 560
        AUDIO_WEIGHT = 0.7
        SMOOTH_WINDOW_SEC = 0.5
        REGION_THRESHOLD = 0.02
        CLIP_HALF_DURATION_SEC = 3.0
        MIN_EVENT_SEPARATION_SEC = 3.0
        # ---------------------------------------------
        
        print("--- Running Full Detection Pipeline for Testing ---")

        # Step 1: Get Audio Peaks
        audio_peak_times = detect_audio_peaks(VIDEO_PATH, delta=AUDIO_DELTA, wait=AUDIO_WAIT)
        
        # Step 2: Get Motion Scores
        motion_scores, video_fps = calculate_motion_scores(VIDEO_PATH)

        # Step 3: Find Candidate Events using the fusion logic
        highlight_timestamps = find_candidate_events(
            audio_peak_times=audio_peak_times,
            motion_scores=motion_scores,
            video_fps=video_fps,
            audio_weight=AUDIO_WEIGHT,
            smooth_window_sec=SMOOTH_WINDOW_SEC,
            region_threshold=REGION_THRESHOLD,
            clip_half_duration_sec=CLIP_HALF_DURATION_SEC,
            min_event_separation_sec=MIN_EVENT_SEPARATION_SEC
        )
        
        print("\n--- Final Detected Timestamps ---")
        if not highlight_timestamps:
            print("No highlight events found with the current parameters.")
        else:
            for start, end in highlight_timestamps:
                print(f"  - Highlight from {start:.2f}s to {end:.2f}s (Duration: {end-start:.2f}s)")
                
    except (FileNotFoundError, IOError) as e:
        print(f"\nError: {e}")