### Ayman Aghel 10/5/2026
from superneuromat import SNN
import cv2
import numpy as np
import time

rng = np.random.default_rng(0)

snn = SNN()

video1 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/1muted.mp4'
video2 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/2muted.mp4'
video3 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/3muted.mp4'
video4 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/4muted.mp4'
video5 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/5muted.mp4'
video6 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/6muted.mp4'
video7 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/7muted.mp4'
video8 = '/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/8muted.mp4'
video9 = "/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/9muted.mp4"
video10 = "/Users/aymanaghel/Desktop/LIF/2026_10_08 muted/10muted.mp4"

video9_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video9_labels.csv"
video10_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video10_labels.csv"
video1_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video1_labels.csv"
video2_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video2_labels.csv"
video3_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video3_labels.csv"
video4_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video4_labels.csv"
video5_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video5_labels.csv"
video6_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video6_labels.csv"
video7_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video7_labels.csv"
video8_labels = "/Users/aymanaghel/Desktop/LIF/aircraft_lif/CSVs/video8_labels.csv"

far_return_min_area = 20
vanish_dead_sec = 8
plane_gone_sec = 15

print("'y' to enable, any other key to disable")
troubleshoot = input("diagnositc? ")
if troubleshoot == 'y':
    troubleshoot = True
else:
    troubleshoot = False

start_time = time.time()
def get_time():
    secs = time.time() - start_time
    if secs < 60:
        elapsed_time = f"{time.time() - start_time:.3f}secs"
    else:
        time_mins = int(secs // 60)
        time_secs = int(secs % 60)
        if time_secs < 10:
            time_secs = f"0{time_secs}"  
        elapsed_time = f"{time_mins}:{time_secs}"
    return elapsed_time

min_near_delta = 1.0
max_near_delta_away = 6.0
max_near_delta_torwards = 6.9
min_far_delta = 0.25
max_far_delta = 1.5
far_dy_scale = 4.0

FPS = 30000 / 1001               # footage is 29.97 fps; every timer below counts frames
SEEN_N = int(2 * FPS) + 1        # was: n_seen > min_frames_plane_seen (2 s)
INH = -1e6                       # bigger than any value injected (even a blob swap), so it always wins
EPS = 1e-6                       # dy sits on a 0.5 px grid; keeps the old strict "<" at the max

def frames(sec):
    return int(sec * FPS)

def gate(threshold, **kw):       # leak=inf: forgets every step, fires if this step's input > threshold
    return snn.create_neuron(threshold=threshold, **kw)

def latch():                     # boolean: self-loop holds it on, a -10 turns off
    n = snn.create_neuron(threshold=0.5)
    snn.create_synapse(n, n, weight=1.0)
    return n

def counter(n):                  # frame counter: +1 per input, 0.5 leak -> fires on the nth input, drains on gaps
    return snn.create_neuron(threshold=0.5 * n + 0.25, leak=0.5)

def connect(pres, post, w=1.0):
    for p in pres:
        snn.create_synapse(p, post, weight=w)

def set_reset(l, on, off):       # latch = True on "on", False on "off"
    snn.create_synapse(on, l, weight=1.0)
    snn.create_synapse(off, l, weight=-10.0)

def edge(src):                   # was: seen and not was_seen -> fires on src's first step only
    e, relay = gate(0.5), gate(0.5)          # relay: SuperNeuroMAT allows one synapse per pre/post pair
    snn.create_synapse(src, e, weight=1.0)
    snn.create_synapse(src, relay, weight=1.0)
    snn.create_synapse(relay, e, weight=-1.0)
    return e

def one_shot(src, rearm, n):     # was: n_confirmed == plane_gone_frames -> fires once n steps into src, silent until rearm
    c, done = counter(n), latch()
    snn.create_synapse(src, c, weight=1.0)
    snn.create_synapse(done, c, weight=-1.0)
    set_reset(done, c, rearm)
    return c

def presence():                  # was: n_seen / n_missing counters + seen / missing booleans
    present_count, missing_count = counter(SEEN_N), counter(SEEN_N)
    seen, missing = latch(), latch()
    set_reset(seen, present_count, missing_count)
    set_reset(missing, missing_count, present_count)
    return present_count, missing_count, seen, missing

# presence: encoder sends raw "blob this frame" facts, debounce lives here
plane_present_count, plane_missing_count, plane_seen, plane_absent = presence()   # plane_seen = a blob in either box for 2 s, plane_absent = no blob for 2 s
near_present_count, near_missing_count, near_seen, near_missing = presence()         # was: box["near"]
far_present_count, far_missing_count, far_seen, far_missing = presence()             # was: box["far"]

blob_detected_layer = [gate(0.5)]
connect([plane_seen], blob_detected_layer[0])                              # blob_detected fires while plane_seen is on

# 25 neurons each - eyes of SNN (input layers)
# thermometers: lowest threshold = band min, veto = band max, plane_absent blocks them until plane_seen
def thermometer(floor):
    return [gate(max((i+1) * 0.5, floor)) for i in range(25)]

descent_near_layer = thermometer(min_near_delta)
ascent_near_layer = thermometer(min_near_delta)

descent_far_layer = thermometer(min_far_delta * far_dy_scale)
ascent_far_layer = thermometer(min_far_delta * far_dy_scale)

thermometers = {"descent_near": descent_near_layer, "ascent_near": ascent_near_layer,
                "descent_far": descent_far_layer, "ascent_far": ascent_far_layer}

veto = {"descent_near": gate(max_near_delta_away - EPS),
        "ascent_near": gate(max_near_delta_torwards - EPS),
        "descent_far": gate(max_far_delta * far_dy_scale - EPS),
        "ascent_far": gate(max_far_delta * far_dy_scale - EPS)}
for name, layer in thermometers.items():
    for n in layer:
        snn.create_synapse(veto[name], n, weight=INH)
        snn.create_synapse(plane_absent, n, weight=INH)

grow_layer = [snn.create_neuron(threshold=((i+1) * 0.5)) for i in range(25)]
shrink_layer = [snn.create_neuron(threshold=((i+1) * 0.5)) for i in range(25)]
for n in grow_layer + shrink_layer:
    snn.create_synapse(plane_absent, n, weight=INH)                         # plane_absent blocks grow/shrink until plane_seen

# recent descent: was descent_streak >= min_descent_frames + frames_since_descent <= recent_descent_frames (10 s)
descent_count = counter(5)
recent_descent = latch()
recent_timer = counter(frames(10))
snn.create_synapse(descent_near_layer[0], descent_count, weight=1.0)
set_reset(recent_descent, descent_count, recent_timer)
down_steps = [gate(0.25), gate(0.75)]
up_steps = [gate(0.25), gate(0.75)]
slow_win = gate(2.75)
slow_rise = gate(2.75)
for steps, w in ((down_steps, 0.5), (up_steps, -0.5)):
    for s in steps:
        prev = s
        for k in range(15):
            r = gate(0.5)
            snn.create_synapse(prev, r, weight=1.0)
            snn.create_synapse(r, slow_win, weight=w)
            snn.create_synapse(r, slow_rise, weight=-w)
            prev = r
slow_desc_acc = snn.create_neuron(threshold=30, leak=0.3)
snn.create_synapse(slow_win, slow_desc_acc, weight=1.0)
slow_ok = gate(0.5)
snn.create_synapse(slow_desc_acc, slow_ok, weight=1.0)
snn.create_synapse(slow_ok, recent_descent, weight=1.0)
rise_acc = snn.create_neuron(threshold=30, leak=0.3)
snn.create_synapse(slow_rise, rise_acc, weight=1.0)
near_rising = latch()
set_reset(near_rising, rise_acc, near_missing_count)
snn.create_synapse(recent_descent, recent_timer, weight=1.0)
snn.create_synapse(descent_near_layer[0], recent_timer, weight=-1.0)       # still descending = timer drains, so 10 s counts from the end
recent_descent_layer = [recent_descent]                                     # one neuron because recent_descent is yes/no

# was_descending + vanish (was: near seen + recent -> was_descending, near missing + was_descending -> frames_since_vanish = 0)
was_descending = latch()
descent_and_seen = gate(1.5)
connect([near_seen, recent_descent], descent_and_seen)
vanish_trigger = gate(1.5, refractory_period=5)                             # refractory = fires once
connect([near_missing, was_descending], vanish_trigger)
set_reset(was_descending, descent_and_seen, vanish_trigger)

# far-box mirror for torwards traffic: descend in far, disappear from far -> same vanish timer. For reverse traffic
far_descent_count = snn.create_neuron(threshold=5, leak=0.1)
far_recent_descent = latch()
far_recent_timer = counter(frames(10))
snn.create_synapse(descent_far_layer[0], far_descent_count, weight=1.0)
snn.create_synapse(ascent_far_layer[0], far_descent_count, weight=-1.0)
set_reset(far_recent_descent, far_descent_count, far_recent_timer)
snn.create_synapse(far_recent_descent, far_recent_timer, weight=1.0)
snn.create_synapse(descent_far_layer[0], far_recent_timer, weight=-1.0)
far_was_descending = latch()
far_descent_and_seen = gate(1.5)
connect([far_seen, far_recent_descent], far_descent_and_seen)
far_vanish_trigger = gate(1.5, refractory_period=5)
connect([far_missing, far_was_descending], far_vanish_trigger)
set_reset(far_was_descending, far_descent_and_seen, far_vanish_trigger)

# vanish timer: 45 latches that hand off to the next one every second (was: frames_since_vanish // fps)
vanished_layer = [latch() for i in range(45)]                               # 45 neurons to make the layer into a timer, one neuron / sec
for k, cell in enumerate(vanished_layer):
    tick = counter(round(FPS) - 1)                                          # 30-frame cells
    snn.create_synapse(cell, tick, weight=1.0)
    snn.create_synapse(tick, cell, weight=-10.0)
    if k + 1 < len(vanished_layer):
        snn.create_synapse(tick, vanished_layer[k + 1], weight=1.0)
for trigger in (vanish_trigger, far_vanish_trigger):                       # either box's vanish starts the timer
    snn.create_synapse(trigger, vanished_layer[0], weight=1.0)
    for cell in vanished_layer[1:]:
        snn.create_synapse(trigger, cell, weight=-10.0)                    # new vanish restarts the timer
window_open = gate(0.5)                                                     # was: vanish_dead_zone <= frames_since_vanish < vanish_frames
connect(vanished_layer[vanish_dead_sec:], window_open)
for cell in vanished_layer:
    snn.create_synapse(cell, slow_ok, weight=-1.0)

# returned: a box's first seen frame inside the window; far blob must be plane-sized (was: median(areas) >= far_return_min_area)
far_big = gate(far_return_min_area - 0.5)
far_sized_count, far_sized = counter(SEEN_N), latch()
snn.create_synapse(far_big, far_sized_count, weight=1.0)
set_reset(far_sized, far_sized_count, far_missing_count)
near_back_trig = gate(1.5)
connect([edge(near_seen), window_open], near_back_trig)
near_back = latch()
set_reset(near_back, near_back_trig, near_missing_count)
near_still = gate(2.5)
connect([near_back, near_seen, near_rising], near_still)
stay_acc = snn.create_neuron(threshold=84, leak=0.3)
snn.create_synapse(near_still, stay_acc, weight=1.0)
near_stayed = latch()
set_reset(near_stayed, stay_acc, near_missing_count)
near_return = edge(near_stayed)
# far return has to climb (was: back in the window = return, so a plane taxiing back in cancelled its own landing)
far_climb_n = 8             # net far-ascent frames (descents subtract) -> ~1 s of climb; tune on video 9 touch/gos
far_ascent_count = snn.create_neuron(threshold=far_climb_n, leak=0.2)      # mirror of far_descent_count, leak drains taxi jitter
snn.create_synapse(ascent_far_layer[0], far_ascent_count, weight=1.0)
snn.create_synapse(descent_far_layer[0], far_ascent_count, weight=-1.0)
far_rising = latch()
set_reset(far_rising, far_ascent_count, far_missing_count)
far_back_trig = gate(1.5)
connect([edge(far_sized), window_open], far_back_trig)                     # was: far_return
far_back = latch()
set_reset(far_back, far_back_trig, far_missing_count)
far_climb = gate(1.5)
connect([far_back, far_rising], far_climb)
far_return = edge(far_climb)
for r in (near_return, far_return):
    for cell in vanished_layer:
        snn.create_synapse(r, cell, weight=-10.0)                          # was: frames_since_vanish = None

# gone pulses: once per empty stretch (was: n_confirmed / frames_confirmed_missing == plane_gone_frames)
plane_gone_layer = [one_shot(plane_absent, plane_present_count, frames(plane_gone_sec))]   # one-frame pulse when BOTH boxes have been empty 15 s
near_gone_layer = [one_shot(near_missing, near_present_count, frames(plane_gone_sec))]     # one-frame pulse when the near box has been empty 15 s
far_gone_layer = [one_shot(far_missing, far_present_count, frames(plane_gone_sec))]        # one-frame pulse when the far box has been empty 15 s

# returned latch per box (was: returned + returned_box), cleared by that box's gone pulse or after 75 s
returned_near, returned_far, returned_timer = latch(), latch(), counter(frames(75))
set_reset(returned_near, near_return, near_gone_layer[0])
set_reset(returned_far, far_return, far_gone_layer[0])
for r in (returned_near, returned_far): 
    snn.create_synapse(r, returned_timer, weight=1.0)
    snn.create_synapse(returned_timer, r, weight=-10.0)
returned_layer = [gate(0.5)]                                                # on while a vanished plane is back (came back after the dead zone)
connect([returned_near, returned_far], returned_layer[0])

event_learning_inputs = descent_near_layer + ascent_near_layer +\
         descent_far_layer + ascent_far_layer

sizing_inputs = grow_layer + shrink_layer

event_memory_inputs = recent_descent_layer + vanished_layer + returned_layer + plane_gone_layer + near_gone_layer + far_gone_layer + blob_detected_layer

# 10 neurons each - output layers
landing_layer = [snn.create_neuron(threshold=1.0, leak=0.1, refractory_period=10) for i in range(10)]
takeoff_layer = [snn.create_neuron(threshold=1.0, leak=0.1, refractory_period=10) for i in range(10)]
touch_go_layer = [snn.create_neuron(threshold=1.0, leak=0.1, refractory_period=10) for i in range(10)]

traffic_away_layer = [snn.create_neuron(threshold=1.0, leak=0.1, refractory_period=10) for i in range(10)]
traffic_torwards_layer = [snn.create_neuron(threshold=1.0, leak=0.1, refractory_period=10) for i in range(10)]

aircraft_detected_layer = [snn.create_neuron(threshold=1.0, leak=0.1, refractory_period=10) for i in range(10)]

event_outputs = landing_layer + takeoff_layer + touch_go_layer # + aircraft_detected_layer

sizing_outputs = traffic_away_layer + traffic_torwards_layer

# Decision layers
# event:
landing_accumulator = [snn.create_neuron(threshold=5, leak=0.05, reset_state=0)]
takeoff_accumulator = [snn.create_neuron(threshold=8, leak=0.025, reset_state=0)]
touch_go_accumulator = [snn.create_neuron(threshold=10, leak=0.05, reset_state=0)]

landing_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]     # leak=inf: fires on accumulator AND NOT gate
takeoff_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]
touch_go_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]

landing_gate = [snn.create_neuron(threshold=0.5)]                               # latch: on after deciding, off on plane_gone
takeoff_gate = [snn.create_neuron(threshold=0.5)]
touch_go_gate = [snn.create_neuron(threshold=0.5)]

traffic_away_decision = [snn.create_neuron(threshold=1)]
traffic_torwards_decision = [snn.create_neuron(threshold=1)]

aircraft_detected_decision = [snn.create_neuron(threshold=1)]

decision_event_neurons = landing_decision + takeoff_decision + touch_go_decision + traffic_away_decision + traffic_torwards_decision

# each gate unlocks when both boxes have been empty 15 s (traffic can go either direction, so no box owns an event)
event_decisions = [(landing_layer, landing_accumulator, landing_decision, landing_gate, plane_gone_layer),
                   (takeoff_layer, takeoff_accumulator, takeoff_decision, takeoff_gate, plane_gone_layer),
                   (touch_go_layer, touch_go_accumulator, touch_go_decision, touch_go_gate, plane_gone_layer)]

for layer, acc, decision, lock, gone in event_decisions:
    for pre in layer:
        snn.create_synapse(pre, acc[0], weight=0.1, stdp_enabled=False)        # one full 10-neuron burst = 1.0
    snn.create_synapse(acc[0], decision[0], weight=1.0, stdp_enabled=False)
    snn.create_synapse(decision[0], lock[0], weight=1.0, stdp_enabled=False)    # deciding locks the gate
    snn.create_synapse(lock[0], lock[0], weight=1.0, stdp_enabled=False)        # self-loop holds it
    snn.create_synapse(lock[0], decision[0], weight=-2.0, stdp_enabled=False)   # locked gate blocks the decision
    snn.create_synapse(gone[0], lock[0], weight=-5.0, stdp_enabled=False)           # plane left? unlock
    snn.create_synapse(gone[0], acc[0], weight=-0.5 * acc[0].threshold, stdp_enabled=False)  # clear leftover evidence

output_decisions = [(traffic_away_layer, traffic_away_decision),
                    (traffic_torwards_layer, traffic_torwards_decision),
                    (aircraft_detected_layer, aircraft_detected_decision)]

for layer, decision in output_decisions:
    for pre in layer:
        for post in decision:
            snn.create_synapse(pre, post, weight=1.0, stdp_enabled=False)

for pre in event_learning_inputs:
    for post in landing_layer + takeoff_layer:          # touch/go is decided by returned; learned direction weights only added noise
        snn.create_synapse(pre, post, weight=rng.uniform(0.0035, 0.0084), stdp_enabled=True)

for pre in sizing_inputs:
    for post in sizing_outputs:
        snn.create_synapse(pre, post, weight=1.0, stdp_enabled=False)

for pre in vanished_layer:
    for post in landing_layer:
        snn.create_synapse(pre, post, weight=rng.uniform(0.0035, 0.0084), stdp_enabled=True)

for pre in blob_detected_layer:
    for post in aircraft_detected_layer:
        snn.create_synapse(pre, post, weight=1.0, stdp_enabled=False)

# Feature neurons: fixed logic (no STDP, leak=inf so each is a same-frame detector)
# takeoff  = ascent AND NOT returned
# touch/go = returned (came down, left, came back within the window); fires on returned alone
takeoff_feat = snn.create_neuron(threshold=0.5)
touch_go_feat = snn.create_neuron(threshold=1.0)

ascent_any = [ascent_near_layer[0], ascent_far_layer[0]]     # any ascent this frame
for pre in ascent_any:
    snn.create_synapse(pre, takeoff_feat, weight=0.6, delay=5, stdp_enabled=False)    # 1 ascent alone fires takeoff_feat; delay 5 = returned's circuit settles first
    snn.create_synapse(pre, touch_go_feat, weight=0.4, stdp_enabled=False)   # 2 ascents = 0.8, not enough alone

for pre in returned_layer:
    snn.create_synapse(pre, takeoff_feat, weight=-2.0, stdp_enabled=False)
    snn.create_synapse(pre, touch_go_feat, weight=1.1, stdp_enabled=False)    # back after vanishing = touch/go evidence on its own

# near climb:
near_climb_frames = 30
near_takeoff_feat = snn.create_neuron(threshold=1.5)
near_big = gate(299.5)
snn.create_synapse(near_big, near_takeoff_feat, weight=1.0, delay=5)
snn.create_synapse(near_back, near_takeoff_feat, weight=-2.0)
snn.create_synapse(near_back, takeoff_feat, weight=-2.0)
snn.create_synapse(far_back, takeoff_feat, weight=-2.0)       # far mirror (was: video 8 touch/go climbed into a takeoff before far_rising caught up)
snn.create_synapse(ascent_near_layer[0], near_takeoff_feat, weight=1.0, delay=5, stdp_enabled=False)   # delay 5 = returned settles first
for pre in returned_layer:
    snn.create_synapse(pre, near_takeoff_feat, weight=-2.0, stdp_enabled=False)                        # climbing after a return = touch/go
near_climb_accumulator = snn.create_neuron(threshold=15, leak=0.1)       # ~17 frames of climb (was 20: video 10 reversed last takeoff climbed 22 frames, peaked at 19.8)
snn.create_synapse(near_takeoff_feat, near_climb_accumulator, weight=1.0, stdp_enabled=False)
snn.create_synapse(near_climb_accumulator, takeoff_decision[0], weight=1.0, stdp_enabled=False)          # takeoff_gate still blocks repeats

feature_weight = 0.6        # feature -> output weight used in testing
feature_synapses = []       # kept at 0 during training (teacher-only learning), set to feature_weight after
for feat, layer in [(takeoff_feat, takeoff_layer), (touch_go_feat, touch_go_layer)]:
    for post in layer:
        feature_synapses.append(snn.create_synapse(feat, post, weight=0.0, stdp_enabled=False))

# landing = still gone late in the vanish timer (no ascent)
landing_sec = 39            # landing_feat fires once the timer passes this (longest touch/go gap in video 9 was 34 s)
ramp_tau = 6.0              # seconds; how sharply rises
landing_feat = snn.create_neuron(threshold=1.0)

for k, pre in enumerate(vanished_layer):
    if k >= vanish_dead_sec:
        w = np.exp((k - landing_sec) / ramp_tau)                            # 0.04 at 20 s, 1.0 at 39 s, 1.18 at 40 s
        snn.create_synapse(pre, landing_feat, weight=w, stdp_enabled=False)
for pre in ascent_any:
    snn.create_synapse(pre, landing_feat, weight=-2.0, stdp_enabled=False)  # climbing = not a landing

for post in landing_layer:
    feature_synapses.append(snn.create_synapse(landing_feat, post, weight=0.0, stdp_enabled=False))
landing_clear = gate(0.5)
snn.create_synapse(plane_gone_layer[0], landing_accumulator[0], weight=0.0, stdp_enabled=False, exist="overwrite")
snn.create_synapse(plane_gone_layer[0], landing_clear, weight=1.0)
for cell in vanished_layer:
    snn.create_synapse(cell, landing_clear, weight=-1.0)
snn.create_synapse(landing_clear, landing_accumulator[0], weight=-0.5 * landing_accumulator[0].threshold)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, landing_gate[0], weight=-5.0)              # new vanish unlocks (was: plane_gone only, and it fires before a landing is decided)

# touch / go vs go-around logic
came_down = latch()                                                     # came_down representing descend w/o disappear
for d in (recent_descent, far_recent_descent):
    snn.create_synapse(edge(d), came_down, 1.0)
snn.create_synapse(plane_gone_layer[0], came_down, -10.0)        # near/far vanishes no longer clear it

climb_didnt_vanish = gate(1.5)                                          # represent if came_down, then ascend, NO DISAPPEAR
snn.create_synapse(came_down, climb_didnt_vanish, 1.0)
snn.create_synapse(far_rising, climb_didnt_vanish, 0.6)                # rising latches (was: ascent layers, one jitter frame on a landing latched went_around)
snn.create_synapse(near_rising, climb_didnt_vanish, 0.6)

went_around = latch()                                                   # final layer; with set_reset to turn off if gone
set_reset(went_around, climb_didnt_vanish, plane_gone_layer[0])
for d in (near_takeoff_feat, takeoff_feat, landing_feat, touch_go_feat):
    snn.create_synapse(went_around, d, -13.0)
snn.create_synapse(went_around, vanished_layer[0], -13.0)              # a go-around leaving isn't a new vanish (was: landing 39 s after go-around 2 left)

go_around_sec = 20          # video 9 touch/gos hidden 28-35 s, go-arounds 6-13 s (+1-4 s before the return pulse)
early_window = gate(0.5)
connect(vanished_layer[vanish_dead_sec:go_around_sec], early_window)
early_return = gate(1.5)
for r in (near_return, far_return):
    snn.create_synapse(r, early_return, 1.0)
snn.create_synapse(early_window, early_return, 1.0)
snn.create_synapse(early_return, went_around, 1.0)
low_approach = edge(went_around)          # one pulse per go-around = the count

# no takeoff within 20 s of a vanish: a climb that soon is the same plane coming back
soon_after_vanish = gate(0.5)
connect(vanished_layer[:go_around_sec], soon_after_vanish)
snn.create_synapse(soon_after_vanish, takeoff_decision[0], -13.0)     # on the decision, learned ascent -> takeoff weights skip the feature vetoes

# no near-climb takeoff from a plane that left the near zone < 20 s ago (was: go-around 2 on reversed video 10, descent never registered so nothing armed)
near_left_recent = latch()                                  # a plane left the near zone in the last 20 s
near_left_timer = counter(frames(go_around_sec))
set_reset(near_left_recent, edge(near_missing), near_left_timer)
snn.create_synapse(near_left_recent, near_left_timer, 1.0)
back_soon = gate(1.5)                                       # seen in near again while that's on
connect([edge(near_seen), near_left_recent], back_soon)
same_plane = latch()                                        # held until it leaves near again
set_reset(same_plane, back_soon, near_missing_count)
snn.create_synapse(same_plane, near_takeoff_feat, -13.0)

def track(mask, zone, min_area, max_area):     # zone = (box, keep) from the zone tiles; keep zeroes pixels outside the tiles
    if zone is None:                              # empty zone = nothing to see
        return None, None, None, None, None
    (x, y, w, h), keep = zone
    crop = mask[y:y+h, x:x+w]
    if keep is not None:
        crop = crop * keep
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(crop)
    if num_labels <= 1:
        return None, None, None, None, None
    best_i = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    area = stats[best_i, cv2.CC_STAT_AREA]
    if not (min_area <= area <= max_area):
        return None, None, None, None, None
    top = stats[best_i, cv2.CC_STAT_TOP]
    height = stats[best_i, cv2.CC_STAT_HEIGHT]
    left = stats[best_i, cv2.CC_STAT_LEFT]
    width = stats[best_i, cv2.CC_STAT_WIDTH]

    return y + top + height / 2, area, x + left + width / 2, width, height

def wing_offset(mask, cx, cy, w, h):          # widest row (wing) vs fuselage middle / height, < 0 = wing above body (same as ac_class_tests)
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    fg = mask[y0:y0 + h, x0:x0 + w] > 0
    if fg.size == 0 or not fg.any():
        return None
    xs = (np.arange(fg.shape[1]) - fg.shape[1] / 2) / fg.shape[1]          # -0.5 to 0.5 across the span
    body_ys = np.nonzero(fg[:, abs(xs) < 0.08])[0]                         # fuselage = middle 16%
    if not body_ys.size:
        return None
    return (np.argmax(fg.sum(1)) - body_ys.mean()) / max(h, 1)

# TILE NEURONS + 'BLIND":
TILE_COLS, TILE_ROWS = 16, 9      # 120 px tiles at 1080p
tile_lit_frac = 0.10              # tile is lit when > 10% foreground
flood_tiles = 60                  # lit tiles to call a flood (normal footage peaks at 52)
calm_tiles = 4                    # under this many lit = calm
flood_frames = 3                  # flood frames to turn blind on
calm_frames = 15                  # calm frames to turn it off, no timeout so waits out MOG2

always_on = latch()                                                         # on from t=0
tile_layer = [gate(tile_lit_frac) for i in range(TILE_COLS * TILE_ROWS)]    # 144 neurons, one per tile, OVERFLOW TILES
flood, busy = gate(flood_tiles - 0.5), gate(calm_tiles - 0.5)
connect(tile_layer, flood)
connect(tile_layer, busy)
flood_count, calm_count = counter(flood_frames), counter(calm_frames)
snn.create_synapse(flood, flood_count, weight=1.0)
calm = gate(0.5)                                                            # always_on AND NOT busy
snn.create_synapse(always_on, calm, weight=1.0)
snn.create_synapse(busy, calm, weight=-1.0)
snn.create_synapse(calm, calm_count, weight=1.0)
blind = latch()
set_reset(blind, flood_count, calm_count)

# habituation: tiles busy most of the time (grass, trees, shimmer) get ignored by every tracker until they calm down
act_frac = 0.005                  # tile is active when > 0.5% foreground
habit_leak = 0.3                  # active more than 30% of the time -> charges up
habit_T = 300                     # ~15 s of steady noise to call it noisy; a plane passing or rolling never gets there
quiet_sec = 20                    # 20 s mostly calm -> tracked again
act_layer = [gate(act_frac) for i in range(TILE_COLS * TILE_ROWS)]
habit = [snn.create_neuron(threshold=habit_T, leak=habit_leak) for i in range(TILE_COLS * TILE_ROWS)]
noisy_tile = [latch() for i in range(TILE_COLS * TILE_ROWS)]
quiet = [counter(frames(quiet_sec)) for i in range(TILE_COLS * TILE_ROWS)]
for k in range(TILE_COLS * TILE_ROWS):
    snn.create_synapse(blind, act_layer[k], INH)                           # a camera bump isn't noise
    snn.create_synapse(act_layer[k], habit[k], 1.0)
    snn.create_synapse(noisy_tile[k], quiet[k], 1.0)                       # calm frames count up...
    snn.create_synapse(act_layer[k], quiet[k], -1.0)                       # ...active frames count down
    set_reset(noisy_tile[k], habit[k], quiet[k])

def presence_inputs(present_count, missing_count):   # encoder -> gate -> counter so blind can block it (INH on a leaky counter never wears off)
    blob_in, noblob_in = gate(0.5), gate(0.5)
    snn.create_synapse(blob_in, present_count, weight=1.0)
    snn.create_synapse(noblob_in, missing_count, weight=1.0)
    snn.create_synapse(blind, blob_in, weight=INH)
    snn.create_synapse(blind, noblob_in, weight=INH)
    return blob_in, noblob_in

def neighbors(k):
    row, col = k // TILE_COLS, k % TILE_COLS
    return [r * TILE_COLS + c for r in (row - 1, row, row + 1) for c in (col - 1, col, col + 1)
            if 0 <= r < TILE_ROWS and 0 <= c < TILE_COLS]

blob_tiles = [latch() for i in range(TILE_COLS * TILE_ROWS)]      # blob tiles, just one tile representing location of blobs centroid. for dynamic zones
raw_present_count, raw_missing_count, raw_seen, raw_missing = presence()
raw_blob_in, raw_noblob_in = presence_inputs(raw_present_count, raw_missing_count)

# pointer continuity: while a plane is followed the pointer can only step to a neighbouring tile, so filter noise blob
free_count = counter(15)                                                    # raw gone 2 s + 0.5 s
snn.create_synapse(raw_missing, free_count, 1.0)
ptr_free = latch()
set_reset(ptr_free, free_count, raw_present_count)
ptr_empty = gate(0.5)                                                       # always_on AND no tile lit
snn.create_synapse(always_on, ptr_empty, 1.0)
for n in blob_tiles:
    snn.create_synapse(n, ptr_empty, -1.0)
tile_in = [gate(2.5) for i in range(TILE_COLS * TILE_ROWS)]                 # encoder +2 (centroid here) AND (next to pointer OR free OR empty)
for k in range(TILE_COLS * TILE_ROWS):
    snn.create_synapse(blind, tile_in[k], INH)
    for n in neighbors(k):
        snn.create_synapse(blob_tiles[n], tile_in[k], 1.0)
    snn.create_synapse(ptr_free, tile_in[k], 1.0)
    snn.create_synapse(ptr_empty, tile_in[k], 1.0)
    for j in range(TILE_COLS * TILE_ROWS):                                  # accepted tile switches itself on, every other tile off, same step (no hub race)
        snn.create_synapse(tile_in[k], blob_tiles[j], 11.0 if j == k else -10.0)
raw_down, raw_up, raw_jump = gate(0.25), gate(0.25), gate(6 - EPS)          # raw dy >= 0.5 px down / up; jump = blob swap, not motion
raw_descent_count = snn.create_neuron(threshold=5, leak=0.1)                # mirror of far_descent_count (slow far descents count too)
snn.create_synapse(raw_down, raw_descent_count, 1.0)
snn.create_synapse(raw_up, raw_descent_count, -1.0)
raw_recent = latch()
raw_recent_timer = counter(frames(10))
set_reset(raw_recent, raw_descent_count, raw_recent_timer)
snn.create_synapse(raw_recent, raw_recent_timer, 1.0)
snn.create_synapse(raw_down, raw_recent_timer, -1.0)                       # still descending = timer drains (same as recent_timer)
for n in (raw_down, raw_up):
    snn.create_synapse(raw_jump, n, INH)
    snn.create_synapse(blind, n, INH)
recent_any = gate(0.5)
snn.create_synapse(recent_descent, recent_any, 1.0)
snn.create_synapse(far_recent_descent, recent_any, 1.0)
snn.create_synapse(raw_recent, recent_any, 1.0)                            # raw = zone-free, so a shifted camera can still teach
raw_gone = edge(raw_missing)
snn.create_synapse(raw_gone, came_down, -10.0)                 # came_down clears only when the plane leaves every zone
vanish_teach = gate(1.5)
snn.create_synapse(raw_gone, vanish_teach, 1.0)
snn.create_synapse(recent_any, vanish_teach, 1.0)   #
snn.create_synapse(blind, vanish_teach, INH)
for k in range(TILE_COLS * TILE_ROWS):
    if not (0 < k // TILE_COLS < TILE_ROWS - 1 and 0 < k % TILE_COLS < TILE_COLS - 1):
        snn.create_synapse(blob_tiles[k], vanish_teach, INH)               # last seen on the frame edge = flew out of shot, not the ground line
moving_v = gate(0.5)                                                        # |raw dy| >= 1 px
moving_x = gate(0.25)                                                       # |raw dx| >= 0.5 px (x sits on a 0.5 px grid)
roll_frame = gate(0.5)
snn.create_synapse(blind, roll_frame, INH)
snn.create_synapse(moving_x, roll_frame, 1.0)
snn.create_synapse(moving_v, roll_frame, -1.0)
roll_count = counter(30)
snn.create_synapse(roll_frame, roll_count, 1.0)
roll_teach = gate(1.5)
snn.create_synapse(roll_count, roll_teach, 1.0)
snn.create_synapse(recent_any, roll_teach, 1.0)
snn.create_synapse(blind, roll_teach, INH)
teach_any = gate(0.5)
snn.create_synapse(vanish_teach, teach_any, 1.0)

interior = [k for k in range(TILE_COLS * TILE_ROWS)
            if 0 < k // TILE_COLS < TILE_ROWS - 1 and 0 < k % TILE_COLS < TILE_COLS - 1]   # 98 tiles, no frame edges
hit    = {k: gate(1.5) for k in interior}
hit_count = {k: snn.create_neuron(threshold=1.5, leak=0) for k in interior}
member = {k: latch() for k in interior}
for k in interior:
    snn.create_synapse(blob_tiles[k], hit[k], weight=1.0)
    snn.create_synapse(teach_any, hit[k], weight=1.0)
    snn.create_synapse(hit[k], hit_count[k], weight=1.0)     # 2 hits -> member, one stray vanish can't make a zone
    snn.create_synapse(hit_count[k], member[k], weight=1.0)

# near zone: tiles near-sized planes fly through (raw blob >= 100 px moving up/down for 1 s), same 2-hit rule
all_tiles = range(TILE_COLS * TILE_ROWS)                                     # edges allowed, planes enter at the top
raw_big = gate(99.5)                                                        # raw area >= 100 px (min_near_area)
near_fly = gate(1.5)                                                        # big AND moving up/down this frame
snn.create_synapse(raw_big, near_fly, 1.0)
snn.create_synapse(moving_v, near_fly, 1.0)
snn.create_synapse(blind, near_fly, INH)
near_teach = counter(30)                                                    # 1 s of near flight
snn.create_synapse(near_fly, near_teach, 1.0)
near_hit = {k: gate(1.5) for k in all_tiles}
near_hit_count = {k: snn.create_neuron(threshold=1.5, leak=0) for k in all_tiles}
near_member = {k: latch() for k in all_tiles}
for k in all_tiles:
    for n in neighbors(k):
        if n in member:
            snn.create_synapse(member[n], near_hit[k], INH)                # next to the far zone = runway, never near (was: near_mask)
    snn.create_synapse(blob_tiles[k], near_hit[k], weight=1.0)
    snn.create_synapse(near_teach, near_hit[k], weight=1.0)
    snn.create_synapse(near_hit[k], near_hit_count[k], weight=1.0)
    snn.create_synapse(near_hit_count[k], near_member[k], weight=1.0)

# day-one seeds: the old hand-drawn boxes, only used to switch zone latches on at the start (not zones anymore)
SEED_NEAR_BOX = (468, 1, 967, 747)
SEED_FAR_BOX = (974, 604, 265, 151)
FRAME_W, FRAME_H = 1920, 1080
seed_zones = True                 # False = learn from nothing
seed_overlap = 0.5                # tile is seeded if >= 50% of it is inside the old box (0.25 pulled in the noisy strip under the far box)

def box_tiles(box, tiles):
    x, y, w, h = box
    tw, th = FRAME_W // TILE_COLS, FRAME_H // TILE_ROWS
    out = []
    for k in tiles:
        tx, ty = (k % TILE_COLS) * tw, (k // TILE_COLS) * th
        ox = max(0, min(x + w, tx + tw) - max(x, tx))
        oy = max(0, min(y + h, ty + th) - max(y, ty))
        if ox * oy >= seed_overlap * tw * th:
            out.append(k)
    return out

far_seed = box_tiles(SEED_FAR_BOX, interior)
near_seed = box_tiles(SEED_NEAR_BOX, all_tiles)
noisy_seed = []                   # filled after training, so tests start knowing which tiles are noise

# far zone forgets: a vanish away from a far tile = strike, 3 strikes and it's out, a vanish on it clears its strikes ONLY ON EVENTS; planned field can get pretty quiet!
miss, strike1, strike2, drop = {}, {}, {}, {}
for k in interior:
    miss[k] = gate(1.5)                                                    # member AND vanish AND plane not in k's 3x3
    snn.create_synapse(member[k], miss[k], 1.0)
    snn.create_synapse(vanish_teach, miss[k], 1.0)
    for n in neighbors(k):
        snn.create_synapse(blob_tiles[n], miss[k], -2.0)
    strike1[k] = latch()
    strike2[k] = snn.create_neuron(threshold=1.5)                         # miss AND strike1 sets it, self-loop 2 holds it
    snn.create_synapse(strike2[k], strike2[k], 2.0)
    drop[k] = gate(1.5)                                                    # miss AND strike2 = third strike
    snn.create_synapse(miss[k], strike1[k], 1.0)
    snn.create_synapse(miss[k], strike2[k], 1.0)
    snn.create_synapse(strike1[k], strike2[k], 1.0)
    snn.create_synapse(miss[k], drop[k], 1.0)
    snn.create_synapse(strike2[k], drop[k], 1.0)
    for n in (member[k], strike1[k], strike2[k]):
        snn.create_synapse(drop[k], n, -10.0)
    for n in neighbors(k):                                                 # vanished here or next door again = trust restored
        if n in hit:
            snn.create_synapse(hit[n], strike1[k], -10.0)
            snn.create_synapse(hit[n], strike2[k], -10.0)

plane_blob_in, plane_noblob_in = presence_inputs(plane_present_count, plane_missing_count)
near_blob_in, near_noblob_in = presence_inputs(near_present_count, near_missing_count)
far_blob_in, far_noblob_in = presence_inputs(far_present_count, far_missing_count)

blind_blocks = [n for layer in thermometers.values() for n in layer] + grow_layer + shrink_layer + down_steps + up_steps + [far_big]
for n in blind_blocks:
    snn.create_synapse(blind, n, weight=INH)                                # no dy / size evidence while blind

# zone readout: the only place python looks at the network. which zone latches are on -> what each tracker can see
ZONE_SYNC = round(FPS)            # frames between zone reads (1 s)

def zone_tiles(on):
    far = [k for k in interior if on[member[k].idx]]
    near = [k for k in all_tiles if on[near_member[k].idx] and k not in far]   # far zone wins (was: near_mask)
    noisy = [k for k in all_tiles if on[noisy_tile[k].idx]]
    return near, far, noisy

def tracked(near, far, noisy):    # noisy tiles are left out of every tracker; raw also looks 1 tile around the zones (so zones can move)
    look = {n for k in near + far for n in neighbors(k)}
    return ([k for k in near if k not in noisy], [k for k in far if k not in noisy],
            [k for k in sorted(look) if k not in noisy])

def zone_box(tiles, shape):       # -> (bounding box, keep mask) for track(), None if no tiles
    if not tiles:
        return None
    th, tw = shape[0] // TILE_ROWS, shape[1] // TILE_COLS
    rows, cols = [k // TILE_COLS for k in tiles], [k % TILE_COLS for k in tiles]
    r0, c0 = min(rows), min(cols)
    keep = np.zeros(((max(rows) - r0 + 1) * th, (max(cols) - c0 + 1) * tw), dtype=np.uint8)
    for r, c in zip(rows, cols):
        keep[(r - r0) * th:(r - r0 + 1) * th, (c - c0) * tw:(c - c0 + 1) * tw] = 1
    return (c0 * tw, r0 * th, keep.shape[1], keep.shape[0]), keep

def print_zones(on):              # # = far zone, + = near zone, x = noisy (ignored)
    near, far, noisy = zone_tiles(on)
    for r in range(TILE_ROWS):
        print("".join("x" if k in noisy else "#" if k in far else "+" if k in near else "." for k in range(r * TILE_COLS, (r + 1) * TILE_COLS)))

def get_slope(y_old, y_new):
    delta_y = y_old - y_new
    return delta_y

# AIRCRAFT CLASSIFICATION INPUTS
speed_rows = range(TILE_ROWS)
speed_cell_frames = 5             # frames per timer cell; speed_layer[k] = row took k cells (low k = fast vice versa)
row_debounce = 3                  # frames the blob has to hold a row (centroid flickers on row lines)
row_on = {r: gate(0.5) for r in speed_rows}                                 # near blob centroid is in row r (encoder: which row this frame)
row_hold = {r: counter(row_debounce) for r in speed_rows}
row_in = {r: latch() for r in speed_rows}                                   # debounced row, one-hot
for r in speed_rows:
    snn.create_synapse(blind, row_on[r], INH)
    snn.create_synapse(row_on[r], row_hold[r], 1.0)
    snn.create_synapse(near_missing_count, row_in[r], -10.0)               # near empty 2 s = forget
    for r2 in speed_rows:
        snn.create_synapse(row_hold[r], row_in[r2], 1.0 if r2 == r else -10.0)
row_step = {}                                                               
for r in speed_rows:
    row_step[r] = gate(1.5)
    snn.create_synapse(edge(row_in[r]), row_step[r], 1.0)
    for r2 in (r - 1, r + 1):
        if r2 in row_in:
            snn.create_synapse(row_in[r2], row_step[r], 1.0, delay=3)       # old row's last spike lands with the edge
any_step = gate(0.5)
connect(row_step.values(), any_step)
speed_cells = [latch() for i in range(25)]                                  # timer, same hand-off as vanished_layer
for k, cell in enumerate(speed_cells):
    tick = counter(speed_cell_frames - 1)                                   # counter(n) holds a cell n + 1 frames
    snn.create_synapse(cell, tick, 1.0)
    snn.create_synapse(tick, cell, -10.0)
    if k + 1 < len(speed_cells):
        snn.create_synapse(tick, speed_cells[k + 1], 1.0)
snn.create_synapse(any_step, speed_cells[0], 1.0)
for cell in speed_cells[1:]:
    snn.create_synapse(any_step, cell, -10.0)                               # every row restarts the timer
speed_layer = [gate(1.5) for i in range(25)]                                # step AND cell k = the row before took k cells
for k in range(25):
    connect([any_step, speed_cells[k]], speed_layer[k])

# wingspan: near blob width when it steps into a fixed row
wingspan_row = 4
wingspan_scale = 1 / 25           # value = width / 25 (step 0.5 = 12.5 px)
width_layer = thermometer(0.5)                                              # near width
wingspan_layer = [gate(1.5) for i in range(25)]
for k in range(25):
    connect([row_step[wingspan_row], width_layer[k]], wingspan_layer[k])

# speed & wingspan scaling (prevent distance decay)
wingspan_band = [gate(0.5) for i in range(25)]
for i in range(25):
    snn.create_synapse(wingspan_layer[i], wingspan_band[i], 1.0)
    if i < 24:
        snn.create_synapse(wingspan_layer[i + 1], wingspan_band[i], -1.0)
span_speed_layer = [gate(0.5) for i in range(25)]
for k in range(25):
    for i in range(25):
        cell = gate(1.5)
        snn.create_synapse(speed_layer[k], cell, 1.0)
        snn.create_synapse(wingspan_band[i], cell, 1.0)
        snn.create_synapse(cell, span_speed_layer[min(int(np.log((k + 1) * (i + 1)) / np.log(625) * 25), 24)], 1.0)

# Shrink rate
shrink_window = 10                # frames
shrink_jump = 6                   # pix
shrink_step = 0.125
shrink_in = thermometer(0.5)                                                # width lost
grow_in = thermometer(0.5)                                                  # width gained 1 frame (same above)
shrink_veto = gate(shrink_jump - EPS)
shrink_rate_layer = []
for k in range(25):
    leak = (k + 1) * shrink_step * 2                                        # 2 spikes per pix
    lvl = snn.create_neuron(threshold=leak * shrink_window, leak=leak)
    for n in shrink_in:
        snn.create_synapse(n, lvl, 1.0)
    for n in grow_in:
        snn.create_synapse(n, lvl, -1.0)
    shrink_rate_layer.append(lvl)

# climb rate: same leak trick on the far dy thermometers, their veto already drops blob swaps (was: python 1 s window)
climb_window = round(FPS)         # 1 s
climb_step = 2.0                  # pix/s between row
climb_rate_layer = []
for k in range(25):
    leak = (k + 1) * climb_step * 2 * far_dy_scale / FPS
    lvl = snn.create_neuron(threshold=leak * climb_window, leak=leak)
    for n in ascent_far_layer:
        snn.create_synapse(n, lvl, 1.0)
    for n in descent_far_layer:
        snn.create_synapse(n, lvl, -1.0)
    climb_rate_layer.append(lvl)

# wing position
wing_scale = 20
wing_min_width = 150
wing_margin = 2
wing_votes = 15
wing_high_in = thermometer(0.5)
wing_low_in = thermometer(0.5)
too_small = gate(0.5)
snn.create_synapse(always_on, too_small, 1.0)
wing_size = gate(wing_min_width * wingspan_scale)                          # near width > 150 px this frame; no 2 s plane_seen wait, planes are biggest when they first come over
snn.create_synapse(blind, wing_size, INH)
snn.create_synapse(wing_size, too_small, -1.0)                              # was: width_layer[11], which plane_absent blocks for the first 2 s of a pass
wing_high_acc = snn.create_neuron(threshold=wing_votes, leak=0.05)
wing_low_acc = snn.create_neuron(threshold=wing_votes, leak=0.05)
snn.create_synapse(wing_high_in[wing_margin], wing_high_acc, 1.0)
snn.create_synapse(wing_low_in[wing_margin], wing_high_acc, -1.0)
snn.create_synapse(wing_low_in[wing_margin], wing_low_acc, 1.0)
snn.create_synapse(wing_high_in[wing_margin], wing_low_acc, -1.0)
wing_high, wing_low = latch(), latch()
set_reset(wing_high, wing_high_acc, wing_low_acc)
set_reset(wing_low, wing_low_acc, wing_high_acc)
for l in (wing_high, wing_low):
    snn.create_synapse(near_gone_layer[0], l, -10.0)

class_inputs = {"speed": speed_layer, "shrink_rate": shrink_rate_layer, "climb_rate": climb_rate_layer, "wingspan": wingspan_layer,
                "wing_high": [wing_high], "wing_low": [wing_low]}
for n in width_layer + shrink_in + grow_in:                             # vetos for absent plane                     
    snn.create_synapse(plane_absent, n, weight=INH)
    snn.create_synapse(blind, n, weight=INH)
for n in shrink_in + grow_in:
    snn.create_synapse(shrink_veto, n, weight=INH)
for n in wing_high_in + wing_low_in:
    snn.create_synapse(blind, n, weight=INH)
    snn.create_synapse(too_small, n, weight=INH)

# engines (on wings):
def nacelle(mask, cx, cy, w, h):              # wing thickness where pods sit / thickness at the tips, per wing; ~1 = flat (single), >1 = pods
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    fg = mask[y0:y0 + h, x0:x0 + w] > 0       # the plane's pixels (same crop as wing_offset)
    if fg.size == 0 or not fg.any():
        return None, None
    col = fg.sum(0)                           # thickness at every x
    xs = (np.arange(fg.shape[1]) - fg.shape[1] / 2) / fg.shape[1]   # -0.5 left tip .. 0.5 right tip
    def ratio(side):                          # side = -1 left wing, +1 right wing
        d = xs * side                         # how far out along that wing (0 center, 0.5 tip)
        pod, tip = col[(d >= 0.08) & (d < 0.22)], col[(d >= 0.42) & (d < 0.48)]   # was 0.25-0.40: missed the Seminole's nacelles (~8-22% out)
        if not pod.size or not tip.size:
            return None
        return pod.mean() / max(tip.mean(), 0.5)
    return ratio(-1), ratio(+1)

nacelle_scale = 5            # conversion ---> thermometer units (was 10, ratio 3.5 now fits)
nacelle_min_width = 200     # min width of entire plane to count nacelles
nacelle_margin = 14        # what thermometer read counts as a bump for PODS (ratio > 2.5: singles ~2.0, twin ~3.0)

nacelle_left_in = thermometer(0.5)
nacelle_right_in = thermometer(0.5)
too_small_eng = gate(0.5)
snn.create_synapse(always_on, too_small_eng, 1.0)       # for future veto; no eng = too small
eng_size = gate(nacelle_min_width * wingspan_scale)                         # near width > 200 px this frame (same reason as wing_size)
snn.create_synapse(blind, eng_size, INH)
snn.create_synapse(eng_size, too_small_eng, -1.0)     # <--- the future veto
pods = gate(1.5)        # BOTH left + right saw engine = two eng (multi from decision layer)
snn.create_synapse(nacelle_left_in[nacelle_margin], pods, 1.0)
snn.create_synapse(nacelle_right_in[nacelle_margin], pods, 1.0)
pods_acc = snn.create_neuron(threshold=15.0, leak=0.05)
snn.create_synapse(pods, pods_acc)
wing_engines = latch()
set_reset(wing_engines, pods_acc, near_gone_layer[0])
for n in nacelle_left_in + nacelle_right_in:
    snn.create_synapse(blind, n, weight=INH)
    snn.create_synapse(too_small_eng, n, weight=INH)

# far size: own MOG2 for far
far2_var = 40
far2_scale = 1 / 4
far2_min_w = 8
far2_min_area, far2_max_area = 10, 3000
far2_kernel = np.ones((3, 3), np.uint8)
_tw, _th = FRAME_W // TILE_COLS, FRAME_H // TILE_ROWS
FAR2_ROI = (max(0, (min(k % TILE_COLS for k in far_seed) - 1) * _tw), max(0, (min(k // TILE_COLS for k in far_seed) - 1) * _th),
            min(FRAME_W, (max(k % TILE_COLS for k in far_seed) + 2) * _tw), min(FRAME_H, (max(k // TILE_COLS for k in far_seed) + 2) * _th))
far_width_in = thermometer(0.5)
far_width_band = [gate(0.5) for i in range(25)]
for i in range(25):
    snn.create_synapse(far_width_in[i], far_width_band[i], 1.0)
    if i < 24:
        snn.create_synapse(far_width_in[i + 1], far_width_band[i], -1.0)
for n in far_width_in:
    snn.create_synapse(plane_absent, n, weight=INH)
    snn.create_synapse(blind, n, weight=INH)

# hover (dy / dx)
hover_sec = 3
hover_leak = 0.3
hover_drift = 30
hover_size_leak = 0.1
hover_size_drift = 12
is_hover = gate(0.5)
snn.create_synapse(near_blob_in, is_hover, 1.0)
snn.create_synapse(blind, is_hover, INH)
hover_count = counter(frames(hover_sec))
snn.create_synapse(is_hover, hover_count, 1.0)
drift_down, drift_up, drift_right, drift_left = [snn.create_neuron(threshold=hover_drift, leak=hover_leak) for i in range(4)]           # for typical deviations to movement; not perfect still
drift_shrink, drift_grow = [snn.create_neuron(threshold=hover_size_drift, leak=hover_size_leak) for i in range(2)]
for d in (drift_down, drift_up, drift_right, drift_left, drift_shrink, drift_grow):
    snn.create_synapse(d, hover_count, -0.5 * frames(hover_sec))
hover = latch()
set_reset(hover, hover_count, near_gone_layer[0])

# off path; NOT in standard path for aircraft.
off_path_sec = 1
sky_rows = min(k // TILE_COLS for k in far_seed)
off_tile = {}
for k in all_tiles:
    if k // TILE_COLS >= sky_rows:
        continue
    off_tile[k] = gate(1.5)
    snn.create_synapse(blob_tiles[k], off_tile[k], 1.0)
    snn.create_synapse(raw_big, off_tile[k], 1.0)
    snn.create_synapse(near_member[k], off_tile[k], -10.0)
    if k in member:
        snn.create_synapse(member[k], off_tile[k], -10.0)
is_off_path = gate(0.5)
connect(off_tile.values(), is_off_path)
snn.create_synapse(blind, is_off_path, INH)
off_path_count = counter(frames(off_path_sec))
snn.create_synapse(is_off_path, off_path_count, 1.0)
off_path = latch()
set_reset(off_path, off_path_count, near_gone_layer[0])

is_helicopter = gate(1.5)
snn.create_synapse(off_path, is_helicopter, 1.0)
snn.create_synapse(hover, is_helicopter, 1.0)

aircraft_learning_inputs = speed_layer + shrink_rate_layer + climb_rate_layer + wingspan_layer + [wing_high, wing_low] + wing_high_in + wing_low_in  + nacelle_left_in + nacelle_right_in + [wing_engines] + span_speed_layer + far_width_band    # what the class outputs learn from (STDP)

aircraft_raw_inputs = width_layer + shrink_in + grow_in + wing_high_in + wing_low_in + nacelle_left_in + nacelle_right_in + far_width_in                                            # encoder-fed thermometers, feed the layers above

aircraft_memory_inputs = speed_cells + list(row_in.values()) + [wing_high_acc, wing_low_acc] + [pods_acc]                                        # speed timer + debounced row

# aircraft classification decisions/accumulators:
# likely gonna need to change THRESH, LEAK
single_piston_layer = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]
multi_piston_layer = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]
turboprop_layer = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]
jet_layer = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]
helicopter_layer = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]
unknown_layer = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]

single_piston_accumulator = [snn.create_neuron(threshold=5, leak=0, reset_state=0)]        # single-engine piston
multi_piston_accumulator = [snn.create_neuron(threshold=5, leak=0, reset_state=0)]        # multi-engine piston
turboprop_accumulator = [snn.create_neuron(threshold=5, leak=0, reset_state=0)]
jet_accumulator = [snn.create_neuron(threshold=5, leak=0, reset_state=0)]
helicopter_accumulator = [snn.create_neuron(threshold=5, leak=0, reset_state=0)]
unknown_accumulator = [snn.create_neuron(threshold=5, leak=0, reset_state=0)]        # ex. glider, even balloon like blimb. Extra

single_piston_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]
multi_piston_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]
turboprop_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]
jet_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]
helicopter_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]
unknown_decision = [snn.create_neuron(threshold=0.5, refractory_period=2)]

single_piston_gate = [snn.create_neuron(threshold=0.5)]
multi_piston_gate = [snn.create_neuron(threshold=0.5)]
turboprop_gate = [snn.create_neuron(threshold=0.5)]
jet_gate = [snn.create_neuron(threshold=0.5)]
helicopter_gate = [snn.create_neuron(threshold=0.5)]
unknown_gate = [snn.create_neuron(threshold=0.5)]

aircraft_decisions = [(single_piston_layer, single_piston_accumulator, single_piston_decision, single_piston_gate, plane_gone_layer),
                      (multi_piston_layer, multi_piston_accumulator, multi_piston_decision, multi_piston_gate, plane_gone_layer),
                      (turboprop_layer, turboprop_accumulator, turboprop_decision, turboprop_gate, plane_gone_layer),
                      (jet_layer, jet_accumulator, jet_decision, jet_gate, plane_gone_layer),
                      (helicopter_layer, helicopter_accumulator, helicopter_decision, helicopter_gate, plane_gone_layer),
                      (unknown_layer, unknown_accumulator, unknown_decision, unknown_gate, plane_gone_layer)]

for layer, acc, decision, lock, gone in aircraft_decisions:                     # copied over from event                
    for pre in layer:
        snn.create_synapse(pre, acc[0], weight=0.1, stdp_enabled=False)
    snn.create_synapse(acc[0], decision[0], weight=1.0, stdp_enabled=False)
    snn.create_synapse(decision[0], lock[0], weight=1.0, stdp_enabled=False)
    snn.create_synapse(lock[0], lock[0], weight=1.0, stdp_enabled=False)
    snn.create_synapse(lock[0], decision[0], weight=-2.0, stdp_enabled=False)

# type readout
type_ramp = 0.125                 # added to every acc per frame
unknown_min = 0.5
event_any = gate(0.5)
connect([landing_decision[0], takeoff_decision[0], touch_go_decision[0]], event_any)
reading = latch()                                                           # reading the max
start_read = gate(0.5)                                                      # event AND no type locked
snn.create_synapse(event_any, start_read, 1.0)
snn.create_synapse(start_read, reading, 1.0)
snn.create_synapse(start_read, unknown_accumulator[0], unknown_min)         # head start: best type under unknown_min = unknown
type_unlock = gate(0.5)                                                     # plane left (30 s ago), or an event's read is over
snn.create_synapse(event_any, type_unlock, 1.0, delay=50)                   # any event: unlock after its read (40 frames max)
type_identified = gate(0.5)                                                 # done: any type decided, early or at the read
late_wipe_sec = 30
wipe_pending = latch()                                                      # plane_gone: wipe 30 s later, main tracker can lose a far plane that's still there
wipe_timer = counter(frames(late_wipe_sec))
late_clear = gate(0.5)
snn.create_synapse(landing_clear, wipe_pending, 1.0)
snn.create_synapse(wipe_pending, wipe_timer, 1.0)
snn.create_synapse(wipe_timer, late_clear, 1.0)
snn.create_synapse(late_clear, wipe_pending, -10.0)
snn.create_synapse(type_identified, wipe_pending, -10.0)
snn.create_synapse(type_identified, wipe_timer, -0.5 * frames(late_wipe_sec))
snn.create_synapse(late_clear, type_unlock, 1.0)
type_reset = gate(0.5)
connect([type_identified, late_clear, type_unlock], type_reset)
type_block = gate(0.5)
snn.create_synapse(type_reset, type_block, 1.0)
snn.create_synapse(type_reset, reading, -10.0)
fresh = gate(2.5)                             
snn.create_synapse(wipe_pending, fresh, 1.0)
snn.create_synapse(aircraft_decisions[0][3][0], fresh, 1.0)
snn.create_synapse(type_block, fresh, INH)
snn.create_synapse(fresh, late_clear, 1.0)
for layer, acc, decision, lock, gone in aircraft_decisions:
    snn.create_synapse(acc[0], fresh, 1.0)
    snn.create_synapse(lock[0], start_read, -1.0)
    snn.create_synapse(reading, acc[0], type_ramp)
    snn.create_synapse(decision[0], reading, -10.0)
    snn.create_synapse(decision[0], type_identified, 1.0)
    snn.create_synapse(type_unlock, lock[0], -10.0)
    snn.create_synapse(type_reset, acc[0], 1e3)                             # forced spike = back to exactly 0
    snn.create_synapse(type_block, decision[0], INH)                        # that spike isn't a type
    for other_layer, other_acc, other_decision, other_lock, other_gone in aircraft_decisions:
        if other_lock is not lock:
            snn.create_synapse(decision[0], other_lock[0], 1.0)              # lock the rest once fired (own lock wired above)
            snn.create_synapse(decision[0], other_decision[0], -2.0)         # and block them next frame, a lock takes 2

# Wing engines: Bands, learned pod, flat, vetoes
nacelle_left_band = [gate(0.5) for i in range(25)]
nacelle_right_band = [gate(0.5) for i in range(25)]
for therm, band in [(nacelle_left_in, nacelle_left_band), (nacelle_right_in, nacelle_right_band)]:
    for i in range(25):
        snn.create_synapse(therm[i], band[i], 1.0)
        if i < 24:
            snn.create_synapse(therm[i + 1], band[i], -1.0)

pods_out = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]          # engines on wings
flat_out = [snn.create_neuron(threshold=1.0, leak=0.1) for i in range(10)]          # no engines on wings; FLAT
pods_learned_acc = snn.create_neuron(threshold=15.0, leak=0.05)
flat_learned_acc = snn.create_neuron(threshold=15.0, leak=0.05)
wing_outputs = {"pods": pods_out, "flat": flat_out}
wing_learned = {"pods": pods_learned_acc, "flat": flat_learned_acc}
wing_teacher = {"multi_piston": "pods", "single_piston": "flat", "jet": "flat"}
wing_synapses = {}
for name, layer in wing_outputs.items():
    wing_synapses[name] = []
    for post in layer:
        snn.create_synapse(post, wing_learned[name], 0.1)
        for pre in nacelle_left_band + nacelle_right_band:
            w0 = rng.uniform(0.0035, 0.0084)
            wing_synapses[name].append((snn.create_synapse(pre, post, weight=w0, stdp_enabled=True), w0))       # the OUTS learn (STDP synapse) what makes there be pods vs no pods (flat) and feeds the learned ones. 

flat_frame = gate(0.5)
snn.create_synapse(eng_size, flat_frame, 1.0, delay=4)
snn.create_synapse(nacelle_left_in[nacelle_margin], flat_frame, -1.0, delay=2)
snn.create_synapse(nacelle_right_in[nacelle_margin], flat_frame, -1.0, delay=2)
flat_acc = snn.create_neuron(threshold=15.0, leak=0.05)
snn.create_synapse(flat_frame, flat_acc)

pods_seen = latch()
snn.create_synapse(pods_acc, pods_seen, 1.0)
snn.create_synapse(late_clear, pods_seen, -10.0)                           # plane gone
snn.create_synapse(event_any, pods_seen, -10.0, delay=50) 
snn.create_synapse(edge(pods_seen), type_unlock, 1.0)                      # pods show up after an early call: re-decide with the veto on
flat_seen = latch()
set_reset(flat_seen, flat_acc, type_reset)
snn.create_synapse(pods_seen, flat_seen, -10.0)

for decision in [single_piston_decision, helicopter_decision, unknown_decision, jet_decision]:
    snn.create_synapse(pods_seen, decision[0], INH)
snn.create_synapse(flat_seen, multi_piston_decision[0], INH)

hover_weight = 0.25
off_path_weight = 0.05                                                                                  # logic only theoretical; nothing to train/test
snn.create_synapse(hover, helicopter_accumulator[0], hover_weight)
snn.create_synapse(off_path, helicopter_accumulator[0], off_path_weight)
for decision in [single_piston_decision, multi_piston_decision, turboprop_decision, jet_decision]:
    snn.create_synapse(is_helicopter, decision[0], INH)

# touch & goes very commonly from flight school (single) so a tiny push that way. Likely remove
touch_go_prior = 1.5
snn.create_synapse(touch_go_decision[0], single_piston_accumulator[0], touch_go_prior)

# aircraft type outputs: learn from the class inputs with STDP, same as landing / takeoff (CSV aircraft column = teacher)
aircraft_names = ["single_piston", "multi_piston", "turboprop", "jet", "helicopter", "unknown"]          # same order as aircraft_decisions
aircraft_outputs = {name: layer for name, (layer, acc, decision, lock, gone) in zip(aircraft_names, aircraft_decisions)}
aircraft_type_decisions = {name: decision for name, (layer, acc, decision, lock, gone) in zip(aircraft_names, aircraft_decisions)}
aircraft_peak = 0.5              # strongest learned synapse after training (see testing), under the layer threshold so rate = evidence
aircraft_synapses = {}            # type -> [(synapse, starting weight)]
for name, layer in aircraft_outputs.items():
    aircraft_synapses[name] = []
    for pre in aircraft_learning_inputs:
        for post in layer:
            w0 = rng.uniform(0.0035, 0.0084)
            aircraft_synapses[name].append((snn.create_synapse(pre, post, weight=w0, stdp_enabled=True), w0))


# Event type: every counted event reports one type, the locked early call or own read
event_pending = latch()
snn.create_synapse(event_any, event_pending, 1.0)
snn.create_synapse(type_unlock, event_pending, -10.0)
event_type_any = gate(0.5)
snn.create_synapse(event_type_any, event_pending, -10.0)
aircraft_event_types = {}
earlier = []
for k, (layer, acc, decision, lock, gone) in enumerate(aircraft_decisions):
    mem = latch()
    set_reset(mem, decision[0], type_unlock)
    for d in earlier:
        snn.create_synapse(d, mem, -10.0)
    earlier.append(decision[0])
    out = gate(1.5, refractory_period=5)
    snn.create_synapse(mem, out, 1.0)
    snn.create_synapse(event_pending, out, 1.0)
    snn.create_synapse(out, event_type_any, 1.0)
    aircraft_event_types[aircraft_names[k]] = [out]

total_neurons = len(snn.neuron_thresholds)
total_synapses = len(snn.synapses)
print()
### TRAINING BELOW #############################################################################
print(f"{total_neurons} neurons initialized, {total_synapses} synapses")
print(f"Training starting . . . {get_time()}")

defined_outputs = {"takeoff": takeoff_layer,
                   "landing": landing_layer,
                   "touch/go": touch_go_layer}

defined_directions = {"away": traffic_away_layer, 
                      "torwards": traffic_torwards_layer}

Apos = [0.0004, 0.0002, 0.0001]                     # determines how fast it learns, tightening synapses
Aneg = [-0.0002, -0.0001, -0.00005]                 # loosening synapses; not used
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

def run_reverse(video, chunk=100):
    cap = cv2.VideoCapture(video)
    end = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    while end > 0:
        start = max(0, end-chunk)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(end-start):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        yield from reversed(frames)
        end = start
    cap.release()

def run_forward(video):
    cap = cv2.VideoCapture(video)
    while True:
        ret, frame = cap.read()
        if not ret:
            return
        yield frame

encoder_stats = {"peak_lit_tiles": 0}     # print only, never goes back into the SNN

event_accs = {"landing": [landing_accumulator[0]], "takeoff": [takeoff_accumulator[0], near_climb_accumulator], "touch/go": [touch_go_accumulator[0]]}
acc_list = [n for accs in event_accs.values() for n in accs]
acc_idx = [n.idx for n in acc_list]
acc_trace = []
type_acc_idx = [acc[0].idx for layer, acc, decision, lock, gone in aircraft_decisions]
type_trace = []

def record_acc(snn, tick, time_steps):
    acc_trace.append(snn._internal_states[acc_idx].copy())
    type_trace.append(snn._internal_states[type_acc_idx].copy())

def run_model(video, reverse_video):
    source = run_reverse(video) if reverse_video else run_forward(video)
    acc_trace.clear()
    type_trace.clear()
    backSub = cv2.createBackgroundSubtractorMOG2()
    backSub_far = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=far2_var, detectShadows=False)

    min_far_area = 10
    max_far_area = 100

    min_near_area = 100
    max_near_area = 10000

    far_diff_min = 4 # min change to count as a change & spike
    far_slope = 0.719

    near_diff_min = 24
    near_slope = 0.0913

    near_y_old = None
    far_y_old = None
    raw_y_old = None
    raw_x_old = None
    old_near_area = None
    old_far_area = None
    near_w_old = None                                                      # classification inputs (width change)
    frame_idx = 0

    pos = [0]                                                              # frames already simulated; add_spike times are relative to it
    def spike(t, n, v, **kw):
        snn.add_spike(t - pos[0], n, v, **kw)

    spike(0, plane_absent, 1.0)                                            # plane_absent starts on, so plane_seen starts off
    spike(0, always_on, 1.0)
    if seed_zones:
        for k in far_seed:
            spike(0, member[k], 1.0)
        for k in near_seed:
            spike(0, near_member[k], 1.0)
    for k in noisy_seed:
        spike(0, noisy_tile[k], 1.0)
    near_tiles, far_tiles = (near_seed, far_seed) if seed_zones else ([], [])
    noisy_tiles = list(noisy_seed)
    encoder_stats["peak_lit_tiles"] = 0

    for frame in source:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = backSub.apply(gray)
        if frame_idx % ZONE_SYNC == 0:                                     # every 1 s: simulate what's queued, read the zone latches
            if frame_idx > pos[0]:
                snn.simulate(time_steps=frame_idx - pos[0], callback=record_acc)
                pos[0] = frame_idx
                near_tiles, far_tiles, noisy_tiles = zone_tiles(snn.spike_train[-1])
            near_see, far_see, raw_see = tracked(near_tiles, far_tiles, noisy_tiles)
            near_zone, far_zone, raw_zone = zone_box(near_see, mask.shape), zone_box(far_see, mask.shape), zone_box(raw_see, mask.shape)
        near_y, near_area, near_x, near_w, near_h = track(mask, near_zone, min_near_area, max_near_area)   # far zone already left out (was: near_mask)
        far_y, far_area, far_x, _, _ = track(mask, far_zone, min_far_area, max_far_area)
        raw_y, raw_area, raw_x, _, _ = track(mask, raw_zone, min_far_area, max_near_area)       # raw: no size split, only for learning zones
        x0, y0, x1, y1 = FAR2_ROI
        far2_mask = np.zeros_like(mask)
        far2_mask[y0:y1, x0:x1] = cv2.morphologyEx((backSub_far.apply(gray[y0:y1, x0:x1]) > 0).astype(np.uint8), cv2.MORPH_CLOSE, far2_kernel)
        _, _, _, far2_w, _ = track(far2_mask, far_zone, far2_min_area, far2_max_area)
        if far2_w is not None and far2_w >= far2_min_w:
            for n in far_width_in:
                spike(frame_idx, n, far2_w * far2_scale)

        # tiles: raw foreground fraction per tile, blind is decided in neurons
        fg = mask > 0
        th, tw = fg.shape[0] // TILE_ROWS, fg.shape[1] // TILE_COLS
        tile_frac = fg[:th * TILE_ROWS, :tw * TILE_COLS].reshape(TILE_ROWS, th, TILE_COLS, tw).mean(axis=(1, 3)).ravel()
        for n, frac in zip(tile_layer, tile_frac):
            if frac > tile_lit_frac:                                        # under threshold can't fire it, skip to save memory
                spike(frame_idx, n, float(frac))
        for n, frac in zip(act_layer, tile_frac):                           # habituation input
            if frac > act_frac:
                spike(frame_idx, n, float(frac))
        if frame_idx >= round(FPS):                                         # skip MOG2 warm-up (whole frame is foreground)
            encoder_stats["peak_lit_tiles"] = max(encoder_stats["peak_lit_tiles"], int((tile_frac > tile_lit_frac).sum()))
        # tiles - spiking centroid's tile
        cx, cy = raw_x, raw_y                                               # raw blob so the runway isn't hidden
        if cy is not None:
            col = int(cx // tw)         # no safeguard b/c not live, will need for other rez in ac_live
            row = int(cy // th)
            spike(frame_idx, tile_in[row * TILE_COLS + col], 2.0)           # neurons decide if the pointer may move here

        # raw presence + motion for the zone teachers
        raw_present = float(raw_y is not None)
        spike(frame_idx, raw_blob_in, raw_present)
        spike(frame_idx, raw_noblob_in, 1.0 - raw_present)
        if raw_y is not None:
            spike(frame_idx, raw_big, raw_area)
        if raw_y is not None and raw_y_old is not None:
            raw_dy = raw_y - raw_y_old                                      # positive = moving down the screen
            spike(frame_idx, moving_v, abs(raw_dy))
            spike(frame_idx, moving_x, abs(raw_x - raw_x_old))
            spike(frame_idx, drift_down, raw_dy)
            spike(frame_idx, drift_up, -raw_dy)
            spike(frame_idx, drift_right, raw_x - raw_x_old)
            spike(frame_idx, drift_left, raw_x_old - raw_x)
            spike(frame_idx, raw_jump, abs(raw_dy))
            spike(frame_idx + 1, raw_down, raw_dy)                          # +1 frame so it lands with raw_jump's veto
            spike(frame_idx + 1, raw_up, -raw_dy)
        raw_y_old, raw_x_old = raw_y, raw_x

        # presence: raw "blob this frame" facts in (through the blind gates), the presence() circuits do the debouncing
        is_blob = float(near_y is not None or far_y is not None)
        spike(frame_idx, plane_blob_in, is_blob)
        spike(frame_idx, plane_noblob_in, 1.0 - is_blob)
        for blob_in, noblob_in, y in ((near_blob_in, near_noblob_in, near_y),
                                      (far_blob_in, far_noblob_in, far_y)):
            present = float(y is not None)
            spike(frame_idx, blob_in, present)
            spike(frame_idx, noblob_in, 1.0 - present)
        if far_y is not None:
            spike(frame_idx, far_big, far_area)
        if near_y is not None:
            spike(frame_idx + 1, near_big, near_area)                      # +1 frame so it lands with the near thermometers

        for y, y_old, scale, descent, ascent in ((near_y, near_y_old, 1.0, "descent_near", "ascent_near"),
                                                 (far_y, far_y_old, far_dy_scale, "descent_far", "ascent_far")):
            if y is not None and y_old is not None:
                value = (y - y_old) * scale                                 # = -dy * scale: positive when moving down the screen
                if descent == "descent_near":
                    for n in down_steps:
                        spike(frame_idx, n, value)
                    for n in up_steps:
                        spike(frame_idx, n, -value)
                spike(frame_idx, veto[descent], value)
                spike(frame_idx, veto[ascent], -value)
                for n in thermometers[descent]:
                    spike(frame_idx + 1, n, value)                  # +1 frame so it lands with its veto
                for n in thermometers[ascent]:
                    spike(frame_idx + 1, n, -value)

        # grow / shrink (left as python for now)
        if near_y is not None and near_y_old is not None:
            if old_near_area is None:
                old_near_area = near_area
            diff_near_area = near_area - old_near_area
            old_near_area = near_area
            if diff_near_area > near_diff_min:
                value = 1 + (diff_near_area - near_diff_min) * near_slope
                for n in grow_layer:
                    spike(frame_idx, n, value, exist="add")
            elif diff_near_area < -near_diff_min:
                value = 1 + (-diff_near_area - near_diff_min) * near_slope
                for n in shrink_layer:
                    spike(frame_idx, n, value, exist="add")

        if far_y is not None and far_y_old is not None:
            if old_far_area is None:
                old_far_area = far_area
            diff_far_area = far_area - old_far_area
            old_far_area = far_area
            if diff_far_area > far_diff_min:
                value = 1 + (diff_far_area - far_diff_min) * far_slope
                for n in grow_layer:
                    spike(frame_idx, n, value, exist='add')
            elif diff_far_area < -far_diff_min:
                value = 1 + (-diff_far_area - far_diff_min) * far_slope
                for n in shrink_layer:
                    spike(frame_idx, n, value, exist='add')

        # aircraft classification inputs: python only sends width + width change, timing / averaging is in neurons
        if near_y is not None:
            spike(frame_idx, row_on[int(near_y // th)], 1.0)
            for n in width_layer:
                spike(frame_idx, n, near_w * wingspan_scale)
            spike(frame_idx, wing_size, near_w * wingspan_scale)
            spike(frame_idx, eng_size, near_w * wingspan_scale)
            offset = wing_offset(mask, near_x, near_y, near_w, near_h)
            if offset is not None and offset < 0:
                for n in wing_high_in:
                    spike(frame_idx + 2, n, -offset * wing_scale)               # +2 frames so it lands with the size gate (width_layer -> too_small)
            elif offset is not None and offset > 0:
                for n in wing_low_in:
                    spike(frame_idx + 2, n, offset * wing_scale)
            left, right = nacelle(mask, near_x, near_y, near_w, near_h)
            if left is not None and right is not None:
                for n in nacelle_left_in:
                    spike(frame_idx + 2, n, (left - 1) * nacelle_scale)
                for n in nacelle_right_in:
                    spike(frame_idx + 2, n, (right - 1) * nacelle_scale)
            if near_w_old is not None:
                value = float(near_w_old - near_w)                              # px lost this frame (POS shrink, NEG grow)
                spike(frame_idx, drift_shrink, value)
                spike(frame_idx, drift_grow, -value)
                spike(frame_idx, shrink_veto, abs(value))
                if value > 0.5:                                                 # under threshold can't fire it, skip to save memory
                    for n in shrink_in:
                        spike(frame_idx + 1, n, value)                          # +1 frame so it lands with its veto
                elif value < -0.5:
                    for n in grow_in:
                        spike(frame_idx + 1, n, -value)
            near_w_old = near_w
        else:
            near_w_old = None

        if near_y is None:
            old_near_area = None
        if far_y is None:
            old_far_area = None

        near_y_old = near_y
        far_y_old = far_y
        frame_idx += 1

    if frame_idx > pos[0]:
        snn.simulate(time_steps=frame_idx - pos[0], callback=record_acc)   # last partial chunk
    return frame_idx
    
# Near
descent_near_ids = []
for n in descent_near_layer:                # SuperNeuroMAT looks at neurons as idx, so need ids for each
    descent_near_ids.append(n.idx)

ascent_near_ids = []
for neuron in ascent_near_layer:
    ascent_near_ids.append(neuron.idx)

# Far
descent_far_ids = []
for neuron in descent_far_layer:
    descent_far_ids.append(neuron.idx)

ascent_far_ids = []
for neuron in ascent_far_layer:
    ascent_far_ids.append(neuron.idx)

# Size (grow/shrink)
grow_ids = []
for neuron in grow_layer:
    grow_ids.append(neuron.idx)

shrink_far_ids = []
for neuron in shrink_layer:
    shrink_far_ids.append(neuron.idx)

# Memory inputs:
vanish_ids = []
for neuron in vanished_layer:
    vanish_ids.append(neuron.idx)

# Outputs
landing_ids = []
for neuron in landing_layer:
    landing_ids.append(neuron.idx)

takeoff_ids = []
for neuron in takeoff_layer:
    takeoff_ids.append(neuron.idx)

touch_go_ids = []
for neuron in touch_go_layer:
    touch_go_ids.append(neuron.idx)

traffic_torwards_ids = []
for neuron in traffic_torwards_layer:
    traffic_torwards_ids.append(neuron.idx)

traffic_away_ids = []
for neuron in traffic_away_layer:
    traffic_away_ids.append(neuron.idx)

# Decision layers:
takeoff_decision_ids = []
for neuron in takeoff_decision:
    takeoff_decision_ids.append(neuron.idx)

landing_decision_ids = []
for neuron in landing_decision:
    landing_decision_ids.append(neuron.idx)

touch_go_decision_ids = []
for neuron in touch_go_decision:
    touch_go_decision_ids.append(neuron.idx)

away_decision_ids = []                              # AWAY/GROW not in ac_init
for neuron in traffic_away_decision:
    away_decision_ids.append(neuron.idx)

torwards_decision_ids = []
for neuron in traffic_torwards_decision:
    torwards_decision_ids.append(neuron.idx)

W = snn.weight_mat()

descent_landing_before = W[np.ix_(descent_near_ids[:11], landing_ids)].mean()
descent_takeoff_before = W[np.ix_(descent_near_ids[:11], takeoff_ids)].mean()

ascent_landing_before = W[np.ix_(ascent_far_ids[:11], landing_ids)].mean()
ascent_takeoff_before = W[np.ix_(ascent_far_ids[:11], takeoff_ids)].mean()

vanish_landing_before = W[np.ix_(vanish_ids, landing_ids)].mean()

frame_idx = run_model(video9, reverse_video=False)    # simulates as it goes (1 s chunks) so zones update during training, stdp + teacher spikes
print(f"Forward training complete . . . {get_time()}")
teach(video2_labels)                                  # 2nd training video: the twin (Seminole) out and back, + a Cessna
frame_idx = run_model(video2, reverse_video=False)
print(f"Video 2 training complete . . . {get_time()}")

# zone check: what the teachers learned on video 9 (a latch that's on spiked on the last step)
on = snn.ispikes[-1]
if troubleshoot == True:
    print("vanish_teach:", snn.ispikes[:, vanish_teach.idx].sum(), " frames:", np.where(snn.ispikes[:, vanish_teach.idx])[0])
    print("roll_teach:", snn.ispikes[:, roll_teach.idx].sum(), " frames:", np.where(snn.ispikes[:, roll_teach.idx])[0])
    print("near_teach:", snn.ispikes[:, near_teach.idx].sum(), " raw_recent frames:", snn.ispikes[:, raw_recent.idx].sum())
print_zones(on)                                                              # GRID: # far zone, + is near zone
if troubleshoot == True:
    far_hits = {(k // TILE_COLS, k % TILE_COLS): int(snn.ispikes[:, hit[k].idx].sum()) for k in interior if snn.ispikes[:, hit[k].idx].sum()}
    print("far tile hits (row, col): count ->", far_hits)
    print("far tiles dropped (3 strikes):", int(sum(snn.ispikes[:, drop[k].idx].sum() for k in interior)))
near_seed, far_seed, noisy_seed = zone_tiles(on)                             # tests start from what training learned (reset() wipes the latches)

if troubleshoot == True:
    labels = []
    with open(video9_labels) as f:
        next(f)
        for row in f:
            if row.strip():
                s, e, area, movement, direction, aircraft = [x.strip() for x in row.split(',')]
                labels.append((int(s), int(e), movement))
    for fr in np.where(snn.ispikes[:, teach_any.idx])[0]:
        inside = [f"{m} {s}-{e}" for s, e, m in labels if s <= fr <= e + frames(3)]
        print(fr, inside[0] if inside else "NOT IN ANY EVENT")

if troubleshoot == True:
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

if troubleshoot == True:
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

print()
### VIDEO TESTING
print(f"Video testing . . . {get_time()}")
snn.stdp_setup(Apos, Aneg, positive_update=False, negative_update=False) # turn off stdp training; now in testing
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
    snn.stdp_setup(Apos, Aneg, positive_update=False, negative_update=False)
    snn.reset()

    if reversed == None:
        reversed = False

    frame_num = run_model(video, reverse_video=reversed)                  # simulates the video itself (1 s chunks)
    snn.simulate(time_steps=frames(45), callback=record_acc)                # 45 s tail so late landings can decide
    rows = snn.ispikes[0 : frame_num + frames(45)]

    landings    = rows[:, landing_decision[0].idx].sum()
    takeoffs    = rows[:, takeoff_decision[0].idx].sum()
    touch_gos   = rows[:, touch_go_decision[0].idx].sum()

    if diagnostic_enabled == True:
        print("frames:", frame_num, " blob_detected:", rows[:, blob_detected_layer[0].idx].sum(),
        " descent_near:", rows[:, descent_near_layer[0].idx].sum(), " ascent_near:", rows[:, ascent_near_layer[0].idx].sum(),
        " descent_far:", rows[:, descent_far_layer[0].idx].sum(), "  ascent_far:", rows[:, ascent_far_layer[0].idx].sum())
        print("BLIND frames:", rows[:, blind.idx].sum(), " peak lit tiles:", encoder_stats["peak_lit_tiles"],
            f"(flood at {flood_tiles})")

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
        print_zones(snn.spike_train[-1])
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

        if troubleshoot == True:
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
            if decided == None:
                decided = 'NONE'
            print(f"  {movement:8} {start}-{end}  labeled {aircraft:13}  decided {decided:13}  {'OK' if decided == aircraft else 'X'}")
            if decided != aircraft:
                print(f"           charges at event: {type_charges[k]}")
        right = sum(decided == aircraft for movement, start, end, aircraft, decided in type_results)
        print(f"  type accuracy {right}/{len(type_results)} = {(right / len(type_results) * 100):.2f}\n")

print(f"VIDEO10 test (reversed) . . . {get_time()}:")
test_video(video10, video10_labels, diagnostic_enabled=troubleshoot, reversed=True)
print(f"VIDEO10 test (fwd) . . . {get_time()}:")
test_video(video10, video10_labels, diagnostic_enabled=troubleshoot, reversed=False)
print(f"VIDEO10 finished . . . {get_time()}")

labeled_videos = [(video1, video1_labels), (video2, video2_labels), (video3, video3_labels), (video4, video4_labels),
                  (video5, video5_labels), (video6, video6_labels), (video7, video7_labels), (video8, video8_labels)]   # hand-checked labels

print(f"Videos 1-8 tests (fwd) at {get_time()}")
idx = 0
for video, labels in labeled_videos:
    print()
    print(f"Video {idx+1}" + (" (training)" if video == video2 else ""))
    test_video(video, labels, diagnostic_enabled=troubleshoot, reversed=False)
    idx += 1

elapsed = time.time() - start_time
full_time_mins = int(elapsed // 60)
full_time_secs = int(elapsed % 60)
print(f"FULL RUN COMPLETE . . . {get_time()}")