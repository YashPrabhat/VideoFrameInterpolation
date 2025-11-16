# In src/vfi.py

import os
import subprocess
import shutil

def enhance_clip_with_rife(
    input_clip_path: str,
    output_clip_path: str,
    rife_dir: str,
    multi: int = 2
) -> None:
    """
    Enhances a video clip using the RIFE model.
    This version robustly finds the output file instead of guessing its exact name.

    Args:
        input_clip_path (str): Absolute path to the clip to be enhanced.
        output_clip_path (str): Absolute path to save the final enhanced clip.
        rife_dir (str): Absolute path to the root of the cloned RIFE repository.
        multi (int): The interpolation multiplier (2x, 4x, etc.).
    """
    print(f"    - Starting RIFE enhancement (target: {multi}x)...")

    rife_script_path = os.path.join(rife_dir, 'inference_video.py')

    command = [
        "python", os.path.basename(rife_script_path),
        "--video", input_clip_path,
        "--multi", str(multi)
    ]
    
    print("    - Running frame interpolation model. This is the slowest step...")
    process = subprocess.run(command, capture_output=True, text=True, cwd=rife_dir)

    if process.returncode != 0:
        print("--- RIFE Error ---")
        print(process.stderr)
        print("--- End RIFE Error ---")
        raise RuntimeError(f"RIFE process failed with return code {process.returncode}")

    # --- THIS IS THE KEY FIX ---
    # Instead of guessing the exact name, we search for the file.
    input_dir = os.path.dirname(input_clip_path)
    base_name, _ = os.path.splitext(os.path.basename(input_clip_path))
    expected_prefix = f"{base_name}_{multi}X"
    
    rife_generated_path = None
    for filename in os.listdir(input_dir):
        if filename.startswith(expected_prefix) and filename.endswith(".mp4"):
            # We found a file that matches, e.g., "highlight_1_2X_50fps.mp4"
            rife_generated_path = os.path.join(input_dir, filename)
            break # Stop after finding the first match

    if rife_generated_path and os.path.exists(rife_generated_path):
        print(f"    - RIFE process complete. Found output: {os.path.basename(rife_generated_path)}")
        print(f"    - Moving final video to output path.")
        shutil.move(rife_generated_path, output_clip_path)
    else:
        # If no matching file was found.
        raise RuntimeError(f"RIFE process finished, but could not find an output file starting with '{expected_prefix}' in '{input_dir}'")

    # Cleanup is still a good idea for any intermediate silent files
    silent_video_path = os.path.join(input_dir, f"{base_name}_{multi}X_noaudio.mp4")
    if os.path.exists(silent_video_path):
        os.remove(silent_video_path)