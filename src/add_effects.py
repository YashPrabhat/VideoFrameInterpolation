# In src/add_effects.py

import os
import sys
import argparse
import moviepy.editor as mp
import tempfile
import shutil

# Use explicit relative import
from .vfi import enhance_clip_with_rife

# In src/add_effects.py

def apply_slow_motion(args):
    """
    Takes an input video clip, enhances it with RIFE, and applies a slow-motion effect.
    """
    input_clip = args.input_clip
    output_path = args.output
    rife_dir = args.rife_dir
    interpolation_factor = args.multi
    slowdown_factor = args.slowdown

    # ... (path setup and print statements are all correct) ...
    full_input_path = os.path.abspath(input_clip)
    full_output_path = os.path.abspath(output_path)
    full_rife_dir = os.path.abspath(rife_dir)

    # ... (the rest of the function setup is correct) ...
    
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            enhanced_clip_path = os.path.join(temp_dir, "enhanced_clip.mp4")

            # === STEP 1: Enhance the clip with RIFE ===
            enhance_clip_with_rife(
                input_clip_path=full_input_path,
                output_clip_path=enhanced_clip_path,
                rife_dir=full_rife_dir,
                multi=interpolation_factor
            )

            # === STEP 2: Apply slow-motion effect using moviepy ===
            print("\n  -> Applying slow-motion effect...")
            enhanced_clip = mp.VideoFileClip(enhanced_clip_path)

            # This part is correct for the video
            slowmo_clip = enhanced_clip.fx(mp.vfx.speedx, 1 / slowdown_factor)
            
            if slowmo_clip.audio:
                # --- THIS IS THE FIX ---
                # Use the vfx.speedx function, which also works on audio clips
                # in older versions of moviepy.
                slowmo_clip.audio = slowmo_clip.audio.fx(mp.vfx.speedx, 1 / slowdown_factor)

            print(f"  -> Writing final slow-motion video to '{full_output_path}'...")
            slowmo_clip.write_videofile(full_output_path, codec="libx264", logger='bar')

            enhanced_clip.close()
            slowmo_clip.close()
            
            print(f"\n✅ Success! Slow-motion video saved to '{full_output_path}'.")

        except Exception as e:
            print(f"\n❌ An unexpected error occurred: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Apply AI slow-motion to a video clip.")
    parser.add_argument(
        "-i", "--input_clip",
        type=str,
        required=True,
        help="Path to the input video clip to be processed (e.g., 'output/highlight_1.mp4')."
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        required=True,
        help="Path to save the final slow-motion video (e.g., 'output/slowmo_highlight_1.mp4')."
    )
    parser.add_argument(
        "--rife_dir",
        type=str,
        default="RIFE",
        help="Path to the cloned 'Practical-RIFE' repository directory. (Default: 'RIFE/')"
    )
    parser.add_argument(
        "--multi",
        type=int,
        default=2,
        help="Frame interpolation multiplier (e.g., 2 for 2x). (Default: 2)"
    )
    parser.add_argument(
        "--slowdown",
        type=int,
        default=2,
        help="Slow-motion factor (e.g., 2 for 2x slower). Should usually match --multi. (Default: 2)"
    )
    
    args = parser.parse_args()
    apply_slow_motion(args)