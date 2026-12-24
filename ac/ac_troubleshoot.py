# Ayman Aghel 12-24
from ac_init import *

video1 = "../2026_10_08 muted/1muted.mp4"
video2 = "../2026_10_08 muted/2muted.mp4"
video3 = "../2026_10_08 muted/3muted.mp4"
video4 = "../2026_10_08 muted/4muted.mp4"
video5 = "../2026_10_08 muted/5muted.mp4"
video6 = "../2026_10_08 muted/6muted.mp4"
video7 = "../2026_10_08 muted/7muted.mp4"
video8 = "../2026_10_08 muted/8muted.mp4"
video9 = "../2026_10_08 muted/9muted.mp4"
video10 = "../2026_10_08 muted/10muted.mp4"

video11 = "../DKX videos/2026_12_20/video1.MP4"
video12 = "../DKX videos/2026_12_20/video2.MP4"
video13 = "../DKX videos/2026_12_20/video3.MP4"
video14 = "../DKX videos/2026_12_20/video4.MP4"
video15 = "../DKX videos/2026_12_20/video5.MP4"
video16 = "../DKX videos/2026_12_20/video6.MP4"

FPS = 30000 / 1001

def runs(a, b):
    f = np.where(rows[a:b])[0] + a
    if not len(f): return "-"
    br = np.where(np.diff(f) > 3)[0]
    return " ".join(f"{s}-{e}" if e > s else f"{s}" for s, e in zip(np.r_[f[0], f[br + 1]], np.r_[f[br], f[-1]]))[:200]

watch = {"vanish_trigger": vanish_trigger, "far_vanish_trigger": far_vanish_trigger, "soon_after_vanish": soon_after_vanish,
        "near_return": near_return, "far_return": far_return, "came_down": came_down, "climb_didnt_vanish": climb_didnt_vanish,
        "went_around": went_around, "raw_gone": raw_gone, "window_open": window_open, "near_back": near_back, "far_back": far_back,
        "near_seen": near_seen, "near_big": near_big, "near_takeoff_feat": near_takeoff_feat, "near_climb_acc": near_climb_accumulator,
        "takeoff_feat": takeoff_feat, "takeoff_acc": takeoff_accumulator[0], "takeoff_gate": takeoff_gate[0], "plane_gone": plane_gone_layer[0],
        "near_left_recent": near_left_recent, "same_plane": same_plane}

miss_watch = {**watch, "near_rising": near_rising, "far_rising": far_rising, "ascent_near": ascent_near_layer[0], "ascent_far": ascent_far_layer[0],
                        "landing_feat": landing_feat, "landing_acc": landing_accumulator[0], "landing_gate": landing_gate[0],
                        "touch_go_feat": touch_go_feat, "touch_go_acc": touch_go_accumulator[0], "touch_go_gate": touch_go_gate[0]}

lag = {"t": 5 * 30, "l": 45 * 30, "t/g": 5 * 30}
lead = {"t": 10 * 30, "l": 0, "t/g": 0}

start_diff = {"t": 30 * FPS, "l": 30 * FPS, "t/g": 55 * FPS}

def run_diagnostic(video, event, error_type, time):
    issue_min, issue_sec = time.seperate(":")
    issue_frame = int(((issue_min * 60) + issue_sec) * FPS)

    start_diff = {"takeoff": 30 * FPS, "landing": 30 * FPS, "t/g": 55 * FPS}
    frame_num = run_model(video, reverse_video=False)
    rows = snn.ispikes[0 : frame_num + frames(45)]

    start = int(issue_frame - start_diff[event] - lead[event])
    window = rows[max(0, start):issue_frame + lag[event]]

    if error_type == 'miss':
        a = max(0, start - lead[event])
        b = issue_frame + lag[event]
        for name, n in miss_watch.items():
            print(f"\n{name:18s} {runs(n.idx, a, b)}")
    elif error_type == 'miscount':
        for name, n in watch.items():
            print(f"{name:18s} {runs(n.idx, a, b)}")


