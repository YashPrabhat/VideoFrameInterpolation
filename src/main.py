# In src/main.py

import os
import sys
import argparse
import moviepy.editor as mp

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.audio_processing import detect_audio_peaks
from src.video_processing import calculate_motion_scores
from src.event_detection import find_candidate_events

# In src/main.py

def main(args):
    """
    Main orchestration function for the highlight generation pipeline.
    """
    video_path = args.video
    output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)
    print(f"Input video: {video_path}")
    print(f"Output directory: {output_dir}")

    try:
        AUDIO_DELTA = 2.0
        AUDIO_WAIT = 560
        AUDIO_WEIGHT = 0.7
        REGION_THRESHOLD = 0.02
        CLIP_HALF_DURATION_SEC = 3.0
        MIN_EVENT_SEPARATION_SEC = 3.0

        print("\n--- STEP 1: Running Event Detection Pipeline ---")
        
        audio_peak_times = detect_audio_peaks(video_path, delta=AUDIO_DELTA, wait=AUDIO_WAIT, progress_file=sys.stderr)
        motion_scores, video_fps = calculate_motion_scores(video_path)
        
        highlight_timestamps = find_candidate_events(
            audio_peak_times=audio_peak_times,
            motion_scores=motion_scores,
            video_fps=video_fps,
            audio_weight=AUDIO_WEIGHT,
            region_threshold=REGION_THRESHOLD,
            clip_half_duration_sec=CLIP_HALF_DURATION_SEC,
            min_event_separation_sec=MIN_EVENT_SEPARATION_SEC
        )

        print("\n--- STEP 2: Extracting Highlight Clips ---")
        if not highlight_timestamps:
            print("No highlight events were detected. Exiting.")
            return

        source_video = mp.VideoFileClip(video_path)
        
        for i, (start_time, end_time) in enumerate(highlight_timestamps):
            print(f"  -> Extracting clip {i+1}/{len(highlight_timestamps)}: from {start_time:.2f}s to {end_time:.2f}s")
            
            output_filename = f"highlight_{i}.mp4"
            output_path = os.path.join(output_dir, output_filename)
            
            highlight_clip = source_video.subclip(start_time, end_time)
            
            # --- THE DEFINITIVE FIX (v2): Disable audio writing ---
            # By setting audio=False, we tell moviepy to only process the video
            # frames. This completely avoids the part of its code that is causing
            # the intermittent stdout error.
            highlight_clip.write_videofile(
                output_path, 
                codec="libx264", 
                audio=False,  # <--- THIS IS THE CRITICAL CHANGE
                logger=None
            )
            
            highlight_clip.close()

        source_video.close()
        
        print(f"\n✅ Success! {len(highlight_timestamps)} highlight clips have been saved to the '{output_dir}' directory.")

    except (FileNotFoundError, IOError) as e:
        print(f"\n❌ Error: {e}")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Automated Video Highlight Generator")
    parser.add_argument("--video", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--output_dir", type=str, default="output", help="Directory to save the output highlight clips.")
    
    args = parser.parse_args()
    main(args)