# Ayman Aghel 12-24
import ac_init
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

# note: troubleshoot designed for videos11-16, likely will face an error if 1-10 tried. 1-10 have dedicated CSVs, so error detection is autonomous (prints automatically)

FPS = 30000 / 1001

videos = {"video11": video11, "video12": video12, "video13": video13, "video14": video14, "video15": video15, "video16": video16}

def frame_time(frame):
    secs = frame / FPS
    return f"{int(secs // 60)}:{int(secs % 60):02d}"

def runs(rows, idx, a, b):
    f = np.where(rows[a:b, idx])[0] + a
    if not len(f): return "-"
    br = np.where(np.diff(f) > 3)[0]
    return " ".join(f"{frame_time(s)}-{frame_time(e)}" if e > s else f"{frame_time(s)}" for s, e in zip(np.r_[f[0], f[br + 1]], np.r_[f[br], f[-1]]))[:500]

watch = {"vanish_trigger": vanish_trigger, "far_vanish_trigger": far_vanish_trigger, "near_seen": near_seen, "far_seen": far_seen,
        "plane_absent": plane_absent, "window_open": window_open, "touched": touched, "near_return": near_return, "far_return": far_return,
        "near_junk": near_junk, "far_junk": far_junk, "plane_gone": plane_gone_layer[0]}

landing_watch = {**watch, "recent_descent": recent_descent, "far_recent_descent": far_recent_descent, "far_recent_gdesc": far_recent_gdesc,
                "far_sink": far_sink, "far_sink_ground": far_sink_ground, "far_desc_ok": far_desc_ok, "far_desc_ground": far_desc_ground,
                "far_gdesc_count": far_gdesc_count, "far_on_ground": far_on_ground, "is_taxi": is_taxi, "crossing": crossing,
                "ground_recent": ground_recent, "in_window": in_window, "overdue": overdue, "expired": expired, "land_now": land_now,
                "went_around": went_around, "landing_feat": landing_feat, "landing_acc": landing_accumulator[0], "landing_gate": landing_gate[0]}

takeoff_watch = {**watch, "near_rising": near_rising, "far_rising": far_rising, "soon_after_vanish": soon_after_vanish, "climb_prior": climb_prior,
                "near_left_recent": near_left_recent, "same_plane": same_plane, "departed": departed, "tg_climb": tg_climb, "near_big": near_big,
                "near_takeoff_feat": near_takeoff_feat, "near_climb_acc": near_climb_accumulator, "takeoff_feat": takeoff_feat,
                "takeoff_acc": takeoff_accumulator[0], "takeoff_gate": takeoff_gate[0]}

touch_go_watch = {**watch, "came_down": came_down, "climb_didnt_vanish": climb_didnt_vanish, "went_around": went_around, "near_back": near_back,
                 "far_back": far_back, "near_rising": near_rising, "far_rising": far_rising, "touch_go_feat": touch_go_feat,
                 "touch_go_acc": touch_go_accumulator[0], "touch_go_gate": touch_go_gate[0]}

event_watch = {"l": landing_watch, "t": takeoff_watch, "t/g": touch_go_watch}
decisions = {"l": landing_decision[0], "t": takeoff_decision[0], "t/g": touch_go_decision[0]}
accumulators = {"l": landing_accumulator[0], "t": takeoff_accumulator[0], "t/g": touch_go_accumulator[0]}

lag = {"t": 15 * 30, "l": 10 * 30, "t/g": 15 * 30}
start_diff = {"t": 40 * FPS, "l": 65 * FPS, "t/g": 65 * FPS}

saved_runs = {}

def save_run(video, rows):
    saved_runs[video] = (np.packbits(rows, axis=1), rows.shape[1])

def neuron_name(idx):
    for name, value in vars(ac_init).items():
        if getattr(value, "idx", None) == idx and type(value).__name__ == "Neuron":
            return name
        if isinstance(value, list) and len(value) and all(type(n).__name__ == "Neuron" for n in value):
            for k, n in enumerate(value):
                if n.idx == idx:
                    return name if len(value) == 1 else f"{name}[{k}]"
    return f"#{idx}"

known = {n.idx for n in list(decisions.values()) + list(accumulators.values()) + [near_climb_accumulator]}
for layer in (landing_layer, takeoff_layer, touch_go_layer):
    known |= {n.idx for n in layer}

def turned_on_at(rows, idx, frame):
    while frame > 0 and rows[frame - 1, idx]:
        frame -= 1
    return frame

def feeders(rows, idx, frame):
    if snn.neuron_leaks[idx] == float("inf"):
        back = 1
    else:
        back = int(3 * FPS)
    fed = []
    for pre, post, weight in zip(snn.pre_synaptic_neuron_ids, snn.post_synaptic_neuron_ids, snn.synaptic_weights):
        if post == idx and pre != post:
            spikes = rows[max(0, frame - back):frame, pre].sum()
            if spikes:
                fed.append((weight * spikes, turned_on_at(rows, pre, frame - 1), pre))
    return sorted(fed, reverse=True)

def trace_back(rows, idx, frame, steps=10):
    last_group = None
    for i in range(300):
        fed = feeders(rows, idx, frame)
        name = neuron_name(idx)
        group = name.split("[")[0]
        if not fed:
            print(f"{name:22s} {frame_time(frame)}  <- encoder input")
            return
        if idx not in known and not name.startswith("#") and group != last_group:
            inputs = ", ".join(f"{neuron_name(pre)} {total:+.2f} (on {frame_time(on)})" for total, on, pre in fed[:4])
            print(f"{name:22s} {frame_time(frame)}  <- {inputs}")
            last_group = group
            steps -= 1
        if steps == 0:
            return
        total, frame, idx = fed[0]

def check_valid(video, event, error_type, time_string):
    valid_events = "t", "l", "t/g"
    is_break = False
    is_invalid = False

    if not video and not event and not error_type and not time_string:
        is_break = True

    elif video == 'q' or event == 'q' or error_type == 'q' or time_string == 'q':
        is_break = True

    elif not video or not event or not error_type or not time_string:
        print("ERROR: one or more inputs were empty.")
        is_invalid = True

    if is_break or is_invalid:
        return is_invalid, is_break

    if video not in videos and video not in videos.values():
        print(f"{video} is an invalid video. Should be in format 'videoXX")
        is_invalid = True

    if event not in valid_events:
        print(f"{event} is an invalid event; 't', 'l', or 't/g'")
        is_invalid = True

    if error_type not in ('miss', 'miscount'):
        print(f"{error_type} is an invalid error type; 'miss' or 'miscount'")
        is_invalid = True

    if ':' not in time_string:
        print(f"{time_string} is an invalid time; should be in x:xx format")
        is_invalid = True

    return is_invalid, is_break


def run_diagnostic(video, event, error_type, time_string):
    invalid, is_break = check_valid(video, event, error_type, time_string)
    if invalid or is_break:
        return is_break

    video = videos.get(video, video)
    if video not in saved_runs:
        print(f"No saved run for {video}")
        return False
    
    packed, neuron_count = saved_runs[video]
    rows = np.unpackbits(packed, axis=1, count=neuron_count).astype(bool)

    issue_min, issue_sec = time_string.split(":")
    issue_frame = int(((int(issue_min) * 60) + int(issue_sec)) * FPS)

    a = max(1, int(issue_frame - start_diff[event]))
    b = issue_frame + lag[event]
    print(f"\n{frame_time(a)} - {frame_time(b)}")

    for name, n in event_watch[event].items():
        print(f"{name:18s} {runs(rows, n.idx, a, b)}")

    if error_type == 'miscount':
        fired = np.where(rows[a:b, decisions[event].idx])[0] + a
        if len(fired):
            frame = fired[np.argmin(abs(fired - issue_frame))]
            print(f"\n{neuron_name(decisions[event].idx)} at {frame_time(frame)}, traced back:")
            trace_back(rows, decisions[event].idx, frame)
