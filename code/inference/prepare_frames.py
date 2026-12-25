"""Rebuild the requested windows from locally obtained source videos using FFmpeg."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from records import frame_path, selected, video_index

def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", *map(str,args)], check=True)

def prepare(clips, rows, media, output):
    times = defaultdict(set)
    for row in rows:
        times[row["clip_id"]].update(row["old_frame_times_s"] + row["new_frame_times_s"])
    for clip_id, values in times.items():
        missing = [t for t in sorted(values) if not frame_path(output,clip_id,t).is_file()]
        if not missing:
            continue
        meta = clips[clip_id]
        source = media / meta["media_file"]
        if not source.is_file():
            raise FileNotFoundError(f"Place the source video at {source}")
        folder = output / clip_id
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            tmp = Path(tmp)
            if meta["source_dataset"] == "EgoBlind":
                clip = tmp / "clip.mp4"
                start, stop = meta["clip_start_s"], meta["clip_end_s"]
                ffmpeg("-ss",start,"-i",source,"-t",f"{stop-start:.6f}","-map","0:v:0","-map","0:a:0?",
                       "-c:v","libx264","-threads:v","2","-preset","veryfast","-crf","18","-pix_fmt","yuv420p",
                       "-c:a","aac","-movflags","+faststart",clip)
                source = clip
            for time in missing:
                frame = tmp / "frame.jpg"
                ffmpeg("-ss",f"{time:.6f}","-i",source,"-frames:v","1","-q:v","2",frame)
                if not frame.exists() or not frame.stat().st_size:
                    raise ValueError(f"No frame for {clip_id} at {time}s")
                frame.replace(frame_path(output,clip_id,time))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","media","frames"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--config",default="main_t16")
    p.add_argument("--split",default="test")
    p.add_argument("--id")
    a=p.parse_args()
    prepare(video_index(a.data,a.config,a.split),selected(a.data,a.config,a.split,a.id),a.media,a.frames)
