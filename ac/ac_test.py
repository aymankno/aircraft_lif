### Ayman Aghel 10/5/2026
import ac_init
from ac_init import *

### 10-8
video1 = "../2026_10_08 muted/1muted.mp4"
video2 = "../2026_10_08 muted/2muted.mp4"
video3 = "../2026_10_08 muted/3muted.mp4"
video4 = "../2026_10_08 muted/4muted.mp4"
video5 = "../2026_10_08 muted/5muted.mp4"
video6 = "../2026_10_08 muted/6muted.mp4"
video7 = "../2026_10_08 muted/7muted.mp4"
video8 = "../2026_10_08 muted/8muted.mp4"
video10 = "../2026_10_08 muted/10muted.mp4"

video1_labels = "CSVs/video1_labels.csv"
video2_labels = "CSVs/video2_labels.csv"
video3_labels = "CSVs/video3_labels.csv"
video4_labels = "CSVs/video4_labels.csv"
video5_labels = "CSVs/video5_labels.csv"
video6_labels = "CSVs/video6_labels.csv"
video7_labels = "CSVs/video7_labels.csv"
video8_labels = "CSVs/video8_labels.csv"
video10_labels = "CSVs/video10_labels.csv"

### 12-20:
video11 = "../DKX videos/2026_12_20/video1.MP4"
video12 = "../DKX videos/2026_12_20/video2.MP4"
video13 = "../DKX videos/2026_12_20/video3.MP4"
video14 = "../DKX videos/2026_12_20/video4.MP4"
video15 = "../DKX videos/2026_12_20/video5.MP4"
video16 = "../DKX videos/2026_12_20/video6.MP4"

print("'y' to enable, any other key to disable")
troubleshoot = input("diagnositc? ")
if troubleshoot == 'y':
    troubleshoot = True
else:
    troubleshoot = False

trains = input("training? ")
if trains == 'y':
    print("\nTRAINING:")
    import ac_train

trained = np.load("trained_network.npz")                                 # from ac_train
if len(trained["weights"]) != len(snn.synaptic_weights):
    raise RuntimeError("trained_network.npz doesn't match ac_init (network changed since training); re-run ac_train")       # courtesy moon_mesh
snn.synaptic_weights[:] = trained["weights"].tolist()
snn.enable_stdp[:] = [False] * len(snn.enable_stdp)                      # testing: the flight zone, return window and plane appearance keep learning
for syn in zone_synapses + window_synapses + appearance_synapses:        # zone resets per clip, the other two carry over
    snn.enable_stdp[syn.idx] = True

print(f"{total_neurons} neurons initialized, {total_synapses} synapses")
print(f"Video testing . . . {get_time()}")
snn.stdp_setup(Apos, Aneg, positive_update=True, negative_update=False)  # zone, return window, appearance only (above)
snn.reset()                                                              # to clear spike history for accurate spike counts.

if troubleshoot == True:
    frame_num = run_model(video10, reverse_video=False)                  # simulates as it goes
    print()
    print("NEAR Descent layer", snn.ispikes[0:frame_num, descent_near_ids ].sum())
    print("NEAR Ascent layer", snn.ispikes[0:frame_num, ascent_near_ids ].sum())
    print("FAR Descent layer", snn.ispikes[0:frame_num, descent_far_ids ].sum())
    print("FAR Ascent layer", snn.ispikes[0:frame_num, ascent_far_ids ].sum())
    print("Vanished layer", snn.ispikes[0:frame_num, vanish_ids ].sum())
    print("Takeoff layer", snn.ispikes[0:frame_num, takeoff_ids ].sum())
    print("Landing layer", snn.ispikes[0:frame_num, landing_ids ].sum())
    print("Touch/go layer", snn.ispikes[0:frame_num, touch_go_ids ].sum())
    print()

def frame_time(f):
    times = []
    for frame in f:
        secs = int(frame / FPS)
        times.append(f"{secs // 60}:{secs % 60:02d}")      # was: // FPS and % FPS (frame 16049 printed 17.0:26, is 8:55)
    return times

def test_video(video, video_label, diagnostic_enabled, reversed):
    snn.stdp_setup(Apos, Aneg, positive_update=True, negative_update=False)
    snn.reset()

    frame_num = run_model(video, reverse_video=reversed)                  # simulates the video itself (1 s chunks)
    snn.simulate(time_steps=frames(45), callback=record_acc)                # 45 s tail so late landings can decide
    rows = snn.ispikes[0 : frame_num + frames(45)]

    landings    = rows[:, landing_decision[0].idx].sum()
    takeoffs    = rows[:, takeoff_decision[0].idx].sum()
    touch_gos   = rows[:, touch_go_decision[0].idx].sum()

    measure = {
    "landing":  landing_decision_ids,
    "takeoff":  takeoff_decision_ids,
    "touch/go": touch_go_decision_ids,
    "landing_layer": landing_ids,
    "takeoff_layer": takeoff_ids,
    "touch_go_layer": touch_go_ids,
    }

    landing_frames, takeoff_frames, touch_go_frames = np.where(rows[:, landing_decision[0].idx])[0], np.where(rows[:, takeoff_decision[0].idx])[0], np.where(rows[:, touch_go_decision[0].idx])[0]

    print("Landing at:", frame_time(landing_frames))
    print("Takeoff at:", frame_time(takeoff_frames))
    print("Touch & go at:", frame_time(touch_go_frames))
    print()
    print("Landings:", landings, " Takeoffs:", takeoffs, " Touch-and-goes:", touch_gos)
    print("Operations:", landings + takeoffs + 2 * touch_gos) # In FAA reporting, touch/go count as 2 movements
    print("Aircraft types:", {name: int(rows[:, d[0].idx].sum()) for name, d in aircraft_event_types.items() if rows[:, d[0].idx].sum()})
    print("Wing engines hand:", {"pods": int(rows[:, pods_acc.idx].sum()), "flat": int(rows[:, flat_acc.idx].sum())},
          " learned:", {name: int(rows[:, n.idx].sum()) for name, n in wing_learned.items()})


        # which path fired each takeoff: spike runs of the deciding neurons in the 30 s before it
    def runs(col, a, b):
        f = np.where(rows[a:b, col])[0] + a
        if not len(f): return "-"
        br = np.where(np.diff(f) > 3)[0]
        return " ".join(f"{s}-{e}" if e > s else f"{s}" for s, e in zip(np.r_[f[0], f[br + 1]], np.r_[f[br], f[-1]]))[:200]
    
    watch = {"vanish_trigger": vanish_trigger, "far_vanish_trigger": far_vanish_trigger, "soon_after_vanish": soon_after_vanish,
            "near_return": near_return, "far_return": far_return, "came_down": came_down, "climb_didnt_vanish": climb_didnt_vanish,
            "went_around": went_around, "raw_gone": raw_gone, "window_open": window_open, "near_back": near_back, "far_back": far_back,
            "near_seen": near_seen, "near_big": near_big, "near_takeoff_feat": near_takeoff_feat, "near_climb_acc": near_climb_accumulator,
            "takeoff_feat": takeoff_feat, "takeoff_acc": takeoff_accumulator[0], "takeoff_gate": takeoff_gate[0], "plane_gone": plane_gone_layer[0],
            "near_left_recent": near_left_recent, "same_plane": same_plane}
    
    if diagnostic_enabled == True:
        print(zone_grid(snn.spike_train[-1]))
        print("frames:", frame_num, " blob_detected:", rows[:, blob_detected_layer[0].idx].sum(),
        " descent_near:", rows[:, descent_near_layer[0].idx].sum(), " ascent_near:", rows[:, ascent_near_layer[0].idx].sum(),
        " descent_far:", rows[:, descent_far_layer[0].idx].sum(), "  ascent_far:", rows[:, ascent_far_layer[0].idx].sum())
        print("BLIND frames:", rows[:, blind.idx].sum(), " peak lit tiles:", encoder_stats["peak_lit_tiles"],
            f"(flood at {flood_tiles})")
        
        for t in np.where(rows[:, takeoff_decision[0].idx])[0]:
            print(f"\n  takeoff {t}: last 30 s")
            for name, n in watch.items():
                    print(f"    {name:18s} {runs(n.idx, max(0, t - frames(30)), t + 1)}")

    miss_watch = {**watch, "near_rising": near_rising, "far_rising": far_rising, "ascent_near": ascent_near_layer[0], "ascent_far": ascent_far_layer[0],
                    "landing_feat": landing_feat, "landing_acc": landing_accumulator[0], "landing_gate": landing_gate[0],
                    "touch_go_feat": touch_go_feat, "touch_go_acc": touch_go_accumulator[0], "touch_go_gate": touch_go_gate[0]}

    labels = ["takeoff", "landing", "touch/go"]
    flip = {"landing": "takeoff", "takeoff": "landing", "touch/go": "touch/go"}   # reversed footage
    results = {lab: {layer: [] for layer in measure} for lab in labels}
    type_charges = []
    type_results = []                                                       # (movement, start, end, labeled type, decided type)

    lag = {"takeoff": 5 * 30, "landing": 45 * 30, "touch/go": 5 * 30}
    lead = {"takeoff": 10 * 30, "landing": 0, "touch/go": 0}
    
    rev_lag = {"takeoff": 10 * 30, "landing": 55 * 30, "touch/go": 15 * 30}
    rev_lead = {"takeoff": 10 * 30, "landing": 0, "touch/go": 0}
    if reversed:
        lead, lag = rev_lead, rev_lag

    if video_label is not None:
        with open(video_label) as f:
            next(f)
            for row in f:
                row = row.strip()
                if not row:
                    continue
                start, end, area, movement, direction, aircraft = [x.strip() for x in row.split(',')]
                start, end = int(start), int(end)
                if reversed:                                     # labels are forward frames: mirror them and swap landing/takeoff
                    movement = flip[movement]
                    start, end = frame_num - 1 - end, frame_num - 1 - start

                window = rows[max(0, start - lead[movement]):end + lag[movement]]   # max(0) so an early event can't wrap to the end
                for layer, ids in measure.items():
                    avg_frame = window[:, ids].sum()
                    results[movement][layer].append(avg_frame)
                first = {name: np.where(window[:, d[0].idx])[0] for name, d in aircraft_event_types.items()}
                first = {name: f[0] for name, f in first.items() if len(f)}
                decided = "/".join(n for n in first if first[n] == min(first.values())) or "none"   # first type decided in the event's window (a tie lists both)
                type_results.append((movement, start, end, aircraft, decided))
                ev = np.where(window[:, event_any.idx])[0]
                read_at = max(0, start - lead[movement]) + (ev[0] if len(ev) else 0)
                type_charges.append({name: round(float(type_trace[read_at][k]), 2) for k, name in enumerate(aircraft_names)} if len(ev) and read_at < len(type_trace) else None)
                if window[:, measure[movement]].sum() == 0:                 # labeled event with no decision: what each circuit did in its window
                    a, b = max(0, start - lead[movement]), end + lag[movement]
                    print(f"\n  MISSED {movement} {start}-{end} (window {a}-{b})")
                    for name, n in miss_watch.items():
                        print(f"    {name:18s} {runs(n.idx, a, b)}")

        if diagnostic_enabled == True:
            for lab in labels:
                if not any(results[lab].values()):          # no labeled events of this type, skip it
                    continue
                print(f"\n{lab.upper()} events:")
                for layer, vals in results[lab].items():
                    if not vals:
                        continue
                    v = np.array(vals)
                    print(f"  {layer:9} min {v.min()}  median {np.median(v)}  max {v.max()}  mean {v.mean():.2f}")

    if type_results:
        print("\nAIRCRAFT TYPE events:")
        for k, (movement, start, end, aircraft, decided) in enumerate(type_results):
            print(f"  {movement:8} {start}-{end}  labeled {aircraft:13}  decided {decided:13}  {'OK' if decided == aircraft else 'X'}")
            if decided != aircraft:
                print(f"           charges at event: {type_charges[k]}")
        right = sum(decided == aircraft for movement, start, end, aircraft, decided in type_results)
        print(f"  type accuracy {right}/{len(type_results)} = {(right / len(type_results) * 100):.2f}\n")

labeled_videos = [(video1, video1_labels), (video2, video2_labels), (video3, video3_labels), (video4, video4_labels),       # 10-8
                  (video5, video5_labels), (video6, video6_labels), (video7, video7_labels), (video8, video8_labels)]  

dec_videos = video11, video12, video13, video14, video15, video16

idx = 11
for video in dec_videos:
    print(f"\nVIDEO {idx}")
    test_video(video, None, False, False)
    idx += 1