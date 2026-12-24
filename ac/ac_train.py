### Ayman Aghel 10/5/2026
from ac_init import *

video9 = "../2026_10_08 muted/9muted.mp4"
video2 = "../2026_10_08 muted/2muted.mp4"
video9_labels = "CSVs/video9_labels.csv"
video2_labels = "CSVs/video2_labels.csv"
video13_labels = "CSVs/video13_labels.csv"
video13 = "../DKX videos/2026_12_20/video3.MP4"

troubleshoot = False

defined_outputs = {"takeoff": takeoff_layer,
                   "landing": landing_layer,
                   "touch/go": touch_go_layer}

defined_directions = {"away": traffic_away_layer, 
                      "torwards": traffic_torwards_layer}

snn.stdp_setup(Apos, Aneg, positive_update=True, negative_update=False)              # Sets up stdp based on values above

teacher_count = {"takeoff": 0, "landing": 0, "touch/go": 0}
aircraft_count = {name: 0 for name in aircraft_names}                   # labeled events per type
wing_count = {"pods": 0, "flat": 0}
def teach(labels):                                  # teacher spikes for ONE training video, queued before its run
    with open(labels) as f:
        next(f)
        for row in f:                                    # Teacher Spike:
            row = row.strip()
            if not row:
                continue
            start, end, area, movement, direction, aircraft = [x.strip() for x in row.split(',')]
            start, end = int(start), int(end)
            for f_idx in range(start, end):
                snn.add_spike((f_idx + 1), plane_teach, 1.0, exist="dontadd")
            for f_idx in range(start, end, 11):
                teacher_count[movement] += 1
                for n in defined_outputs[movement]:
                    snn.add_spike((f_idx + 1), n, 9)
                for n in defined_directions[direction]:
                    snn.add_spike((f_idx + 1), n, 9)
            aircraft_count[aircraft] += 1
            for f_idx in range(start, end):                                          # aircraft type teacher: every frame, the class inputs only fire a few times a pass
                for n in aircraft_outputs[aircraft]:
                    snn.add_spike((f_idx + 1), n, 9, exist="dontadd")                  # events can overlap
            if aircraft in wing_teacher:
                wing_count[wing_teacher[aircraft]] += 1
                for f_idx in range(start, end):
                    for n in wing_outputs[wing_teacher[aircraft]]:
                        snn.add_spike((f_idx + 1), n, 9, exist="dontadd")

teach(video9_labels)

W = snn.weight_mat()

descent_landing_before = W[np.ix_(descent_near_ids[:11], landing_ids)].mean()
descent_takeoff_before = W[np.ix_(descent_near_ids[:11], takeoff_ids)].mean()

ascent_landing_before = W[np.ix_(ascent_far_ids[:11], landing_ids)].mean()
ascent_takeoff_before = W[np.ix_(ascent_far_ids[:11], takeoff_ids)].mean()

vanish_landing_before = W[np.ix_(vanish_ids, landing_ids)].mean()

frame_idx = run_model(video9, reverse_video=False)    # simulates as it goes (1 s chunks) so zones update during training, stdp + teacher spikes
teach(video2_labels)                                  # 2nd training video: the twin (Seminole) out and back, + a Cessna
frame_idx = run_model(video2, reverse_video=False)
teach(video13_labels)
frame_idx = run_model(video13, reverse_video=False)

if troubleshoot == True:
    print("zone teaches:", snn.ispikes[:, zone_teach.idx].sum())
    print(zone_grid(snn.ispikes[-1]))

if troubleshoot == True:
    labels = []
    with open(video9_labels) as f:
        next(f)
        for row in f:
            if row.strip():
                s, e, area, movement, direction, aircraft = [x.strip() for x in row.split(',')]
                labels.append((int(s), int(e), movement))
    for fr in np.where(snn.ispikes[:, zone_teach.idx])[0]:
        inside = [f"{m} {s}-{e}" for s, e, m in labels if s <= fr <= e + frames(3)]
        print(fr, inside[0] if inside else "NOT IN ANY EVENT")
    print("BLIND frames:", snn.ispikes[:, blind.idx].sum(), " peak lit tiles:", encoder_stats["peak_lit_tiles"])
    print("Vanish spikes:", snn.ispikes[:, vanish_ids].sum())
    print("Takeoff teacher:", teacher_count["takeoff"] * 10, "actual:", snn.ispikes[:, takeoff_ids].sum())
    print("Landing teachers", teacher_count["landing"] * 10, "actual:", snn.ispikes [:, landing_ids].sum())
    print("Touch/go teacher:", teacher_count["touch/go"] * 10, "actual:", snn.ispikes[:, touch_go_ids].sum())

W = snn.weight_mat() # saves the NEW weights after training from training spikes

descent_landing_after = W[np.ix_(descent_near_ids[:11], landing_ids)].mean()
descent_takeoff_after = W[np.ix_(descent_near_ids[:11], takeoff_ids)].mean()

ascent_landing_after = W[np.ix_(ascent_far_ids[:11], landing_ids)].mean()
ascent_takeoff_after = W[np.ix_(ascent_far_ids[:11], takeoff_ids)].mean()

vanish_landing_after = W[np.ix_(vanish_ids, landing_ids)].mean()

if troubleshoot:
    print()
    print("BEFORE:")
    print("Descent-landing:", descent_landing_before)
    print("Descent-takeoff:", descent_takeoff_before)
    print("Ascent-landing:", ascent_landing_before)
    print("Ascent-takeoff:", ascent_takeoff_before)
    print("Vanish-landing:", vanish_landing_before)

    print()

    print("AFTER:")
    print("Descent-landing:", descent_landing_after, "percent change:", ((descent_landing_after - descent_landing_before) / descent_landing_before) * 100)
    print("Descent-takeoff:", descent_takeoff_after, "percent change:", ((descent_takeoff_after - descent_takeoff_before) / descent_takeoff_before) * 100)
    print("Ascent-landing:", ascent_landing_after, "percent change:", ((ascent_landing_after - ascent_landing_before) / ascent_landing_before) * 100)
    print("Ascent-takeoff:", ascent_takeoff_after, "percent change:", ((ascent_takeoff_after - ascent_takeoff_before) / ascent_takeoff_before) * 100)
    print("Vanish-landing:", vanish_landing_after, "percent change:", (vanish_landing_after - vanish_landing_before) / vanish_landing_before * 100)
    print()

for syn in feature_synapses:            # feature neurons ON for test below 
    syn.weight = feature_weight

# aircraft type: keep only what training added, strongest synapse = aircraft_peak (one scale for all types, so the DKX mix stays)
for group, counts in [(aircraft_synapses, aircraft_count), (wing_synapses, wing_count)]:
    peak = max(max(syn.weight - w0 for syn, w0 in syns) for syns in group.values())
    for name, syns in group.items():
        for syn, w0 in syns:
            syn.weight = max(syn.weight - w0, 0.0) * aircraft_peak / max(peak, 1e-9)
        print(f"{name}: {counts[name]} events")

for name, syns in event_synapses.items():
    peak = max(syn.weight - w0 for syn, w0 in syns)
    for syn, w0 in syns:
        syn.weight = w0 + max(syn.weight - w0, 0.0) * event_peak[name] / max(peak, 1e-9)

np.savez("trained_network.npz", weights=np.array(snn.synaptic_weights))
print(f"Saved trained_network.npz . . . {get_time()}")
