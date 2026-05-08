import os
import glob
import re
from PIL import Image


def numerical_sort_key(filepath):
    filename = os.path.basename(filepath)

    match = re.search(r"frame_(\d+)\.png", filename)
    return int(match.group(1)) if match else -1


def create_gif(
    input_dir="./output/frames",
    output_dir= "./output",
    output_filename="simulation_render.gif",
    duration_ms=50
):
    search_pattern = os.path.join(input_dir, "frame_*.png")

    frame_files = glob.glob(search_pattern)
    frame_files.sort(key=numerical_sort_key)

    if not frame_files:
        print(f"Error: No frames found matching {search_pattern}", flush=True)
        return

    print(f"Found {len(frame_files)} frames. Compiling GIF...", flush=True)

    frames = [Image.open(f).convert("P", palette=Image.ADAPTIVE)
              for f in frame_files]

    output_path = os.path.join(output_dir, output_filename)

    frames[0].save(
        output_path,
        format="GIF",
        append_images=frames[1:],
        save_all=True,
        duration=duration_ms,
        loop=0,
        optimize=False
    )

    print(f"GIF successfully created and saved to: {output_path}", flush=True)


if __name__ == "__main__":
    create_gif(duration_ms=50)