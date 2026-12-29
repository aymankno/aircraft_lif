### Ayman Aghel 10/5/2026
from superneuromat import SNN
import cv2
import numpy as np
import time

rng = np.random.default_rng(0)

snn = SNN()

far_return_min_area = 20
vanish_dead_sec = 8
plane_gone_sec = 15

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
Apos = [0.0004, 0.0002, 0.0001]  # determines how fast it learns, tightening synapses
Aneg = [-0.0002, -0.0001, -0.00005]   # loosening synapses; not used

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

def clip(v, c):
    return max(-c, min(c, v))

def retimer(n, restarts):
    c, t = counter(n), gate(0.5)
    snn.create_synapse(c, t, 1.0)
    for r in restarts:
        snn.create_synapse(r, c, 1e3)
        snn.create_synapse(r, t, INH, delay=2)
    return c, t

def pair(a, b, resets=()):
    cancel = []
    for x, y in ((a, b), (b, a)):
        g = gate(0.5)
        snn.create_synapse(x, g, 1.0)
        snn.create_synapse(g, y, snn.neuron_thresholds[x.idx])
        for r in resets:
            snn.create_synapse(r, g, INH, delay=2)
        cancel.append(g)
    snn.create_synapse(cancel[0], cancel[1], INH, delay=2)
    snn.create_synapse(cancel[1], cancel[0], INH, delay=2)

def mirror(n):
    i = n.idx
    m = snn.create_neuron(threshold=snn.neuron_thresholds[i], leak=snn.neuron_leaks[i])
    resets = []
    for a, b, w in list(zip(snn.pre_synaptic_neuron_ids, snn.post_synaptic_neuron_ids, snn.synaptic_weights)):
        if b == i and a != i:
            snn.create_synapse(a, m, w if w >= 1e3 or w <= -1e5 else -w)
            if w >= 1e3:
                resets.append(a)
    pair(n, m, resets)
    return m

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
vanish_trigger = gate(2.5, refractory_period=5)
connect([near_missing, was_descending], vanish_trigger)
set_reset(was_descending, descent_and_seen, vanish_trigger)

# far-box mirror For reverse traffic
cross_leak = 0.3
cross_px = 15
cross_sec = 3
far_dx_veto = gate(3.0)
far_dx_right = [gate((i+1) * 0.5) for i in range(6)]
far_dx_left = [gate((i+1) * 0.5) for i in range(6)]
far_cross = [snn.create_neuron(threshold=cross_px, leak=cross_leak) for i in range(2)]
for n in far_dx_right + far_dx_left:
    snn.create_synapse(far_dx_veto, n, INH)
for n in far_dx_right:
    snn.create_synapse(n, far_cross[0], 0.5)
    snn.create_synapse(n, far_cross[1], -0.5)
for n in far_dx_left:
    snn.create_synapse(n, far_cross[1], 0.5)
    snn.create_synapse(n, far_cross[0], -0.5)
pair(far_cross[0], far_cross[1])
crossing = latch()
cross_timer, cross_out = retimer(frames(cross_sec), far_cross)
snn.create_synapse(crossing, cross_timer, 1.0)
snn.create_synapse(cross_out, crossing, -10.0)
for n in far_cross:
    snn.create_synapse(n, crossing, 1.0)
far_desc_ok = gate(0.5)
snn.create_synapse(descent_far_layer[0], far_desc_ok, 1.0)
snn.create_synapse(crossing, far_desc_ok, INH)

far_descent_count = snn.create_neuron(threshold=5, leak=0.1)
far_recent_descent = latch()
far_recent_timer = counter(frames(10))
snn.create_synapse(far_desc_ok, far_descent_count, weight=1.0)
snn.create_synapse(ascent_far_layer[0], far_descent_count, weight=-1.0)
mirror(far_descent_count)
set_reset(far_recent_descent, far_descent_count, far_recent_timer)
snn.create_synapse(far_recent_descent, far_recent_timer, weight=1.0)
snn.create_synapse(descent_far_layer[0], far_recent_timer, weight=-1.0)
far_was_descending = latch()
far_recent_gdesc = latch()
far_descent_and_seen = gate(1.5)
connect([far_seen, far_recent_gdesc], far_descent_and_seen)
far_vanish_trigger = gate(2.5, refractory_period=5)
connect([far_missing, far_was_descending], far_vanish_trigger)
set_reset(far_was_descending, far_descent_and_seen, far_vanish_trigger)

# vanish timer: 45 latches that hand off to the next one every second (was: frames_since_vanish // fps)
vanish_clock_sec = 60
vanished_layer = [latch() for i in range(vanish_clock_sec)]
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
mirror(far_ascent_count)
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
ret_echo, trig_echo = gate(0.5), gate(0.5)
for r in (near_return, far_return):
    snn.create_synapse(r, ret_echo, 1.0)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, trig_echo, 1.0)
for cell in vanished_layer:
    snn.create_synapse(ret_echo, cell, weight=-10.0)
for cell in vanished_layer[1:]:
    snn.create_synapse(trig_echo, cell, weight=-10.0)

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

event_peak = {"landing": 0.04, "takeoff": 0.075}
event_synapses = {"landing": [], "takeoff": []}
for pre in event_learning_inputs:
    for name, layer in (("landing", landing_layer), ("takeoff", takeoff_layer)):          # touch/go is decided by returned; learned direction weights only added noise
        for post in layer:
            w0 = rng.uniform(0.0035, 0.0084)
            event_synapses[name].append((snn.create_synapse(pre, post, weight=w0, stdp_enabled=True), w0))

for pre in sizing_inputs:
    for post in sizing_outputs:
        snn.create_synapse(pre, post, weight=1.0, stdp_enabled=False)

for pre in vanished_layer:
    for post in landing_layer:
        w0 = rng.uniform(0.0035, 0.0084)
        event_synapses["landing"].append((snn.create_synapse(pre, post, weight=w0, stdp_enabled=True), w0))

for pre in blob_detected_layer:
    for post in aircraft_detected_layer:
        snn.create_synapse(pre, post, weight=1.0, stdp_enabled=False)

# Feature neurons: fixed logic (no STDP, leak=inf so each is a same-frame detector)
# takeoff  = ascent AND NOT returned
# touch/go = returned (came down, left, came back within the window); fires on returned alone
takeoff_feat = snn.create_neuron(threshold=0.5)
touch_go_feat = snn.create_neuron(threshold=1.0)

ascent_any = [ascent_near_layer[0], ascent_far_layer[0]]     # any ascent this frame
far_climb_tk = gate(0.5)
snn.create_synapse(ascent_far_layer[0], far_climb_tk, 1.0)
for pre, d in ((ascent_near_layer[0], 5), (far_climb_tk, 4)):
    snn.create_synapse(pre, takeoff_feat, weight=0.6, delay=d, stdp_enabled=False)    # 1 ascent alone fires takeoff_feat; delay 5 = returned's circuit settles first
for pre in ascent_any:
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
sidestep = gate(0.5)
connect(far_dx_right + far_dx_left, sidestep)
connect(ascent_far_layer + descent_far_layer, sidestep, -1.0)
sideways = snn.create_neuron(threshold=10, leak=0.5)
snn.create_synapse(sidestep, sideways, 1.0)
cross_hold, cross_timer = latch(), counter(frames(1))
set_reset(cross_hold, sideways, cross_timer)
snn.create_synapse(cross_hold, cross_timer, 1.0)
snn.create_synapse(sideways, cross_timer, -(0.5 * frames(1) + 0.25))
snn.create_synapse(cross_hold, takeoff_feat, -0.3)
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

window_prior_sec = 34
window_thr = 0.5 * sum(Apos)
return_teach = gate(0.5)
connect([near_return, far_return], return_teach)
reached = [latch() for k in vanished_layer]
in_window_k = [gate(1.0 + window_thr) for k in vanished_layer]
window_synapses = []
for k, cell in enumerate(vanished_layer):
    snn.create_synapse(cell, reached[k], 1.0)
    for trigger in (vanish_trigger, far_vanish_trigger):
        snn.create_synapse(trigger, reached[k], -10.0)
    snn.create_synapse(return_teach, reached[k], -10.0, delay=2)
    snn.create_synapse(cell, in_window_k[k], 1.0, delay=2)
    snn.create_synapse(return_teach, in_window_k[k], 2.0)
    w0 = 2 * window_thr if vanish_dead_sec <= k <= window_prior_sec else 0.0
    window_synapses.append(snn.create_synapse(reached[k], in_window_k[k], weight=w0, stdp_enabled=True))
    if k > 0:
        snn.create_synapse(reached[k], reached[k - 1], 1.0)
in_window = gate(0.5)
connect(in_window_k, in_window)
snn.create_synapse(return_teach, in_window, INH, delay=2)
window_seen = latch()
snn.create_synapse(in_window, window_seen, 1.0)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, window_seen, -10.0)
snn.create_synapse(return_teach, window_seen, -10.0)
snn.create_synapse(trig_echo, window_seen, -10.0, delay=3)
overdue = gate(1.5)
snn.create_synapse(window_seen, overdue, 1.0)
snn.create_synapse(window_open, overdue, 1.0)
snn.create_synapse(in_window, overdue, INH)
expire_sec = 4
undecided = latch()
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, undecided, 1.0)
snn.create_synapse(return_teach, undecided, -10.0)
expired = gate(1.5)
connect(vanished_layer[-expire_sec:], expired)
snn.create_synapse(undecided, expired, 1.0)
landing_feat = snn.create_neuron(threshold=1.0)
snn.create_synapse(overdue, landing_feat, weight=1.5, stdp_enabled=False)
snn.create_synapse(expired, landing_feat, weight=1.5, stdp_enabled=False)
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

climb_didnt_vanish = gate(0.5)                                          # represent if came_down, then ascend, NO DISAPPEAR
near_climb_ga, far_climb_ga = gate(1.5), gate(1.5)
for ga, r in ((near_climb_ga, near_rising), (far_climb_ga, far_rising)):
    snn.create_synapse(came_down, ga, 1.0)
    snn.create_synapse(edge(r), ga, 1.0)
    snn.create_synapse(ga, climb_didnt_vanish, 1.0)
snn.create_synapse(far_recent_descent, near_climb_ga, INH)

went_around = latch()                                                   # final layer; with set_reset to turn off if gone
set_reset(went_around, climb_didnt_vanish, plane_gone_layer[0])
for d in (near_takeoff_feat, takeoff_feat, landing_feat, touch_go_feat):
    snn.create_synapse(went_around, d, -13.0)
snn.create_synapse(went_around, vanished_layer[0], -13.0)             

go_around_sec = 20
touched_sec = 5
absent_count = counter(frames(touched_sec))
snn.create_synapse(plane_absent, absent_count, 1.0)
touched = latch()
set_reset(touched, absent_count, vanish_trigger)
touched_late_sec = 15
snn.create_synapse(vanished_layer[touched_late_sec], touched, 1.0)
snn.create_synapse(far_vanish_trigger, touched, -10.0)
early_return = gate(0.5)
for r in (near_return, far_return):
    snn.create_synapse(r, early_return, 1.0)
snn.create_synapse(touched, early_return, -10.0)
snn.create_synapse(early_return, went_around, 1.0)
gone_back = gate(1.5)
connect([touched, window_open], gone_back)
snn.create_synapse(gone_back, climb_didnt_vanish, INH)
snn.create_synapse(ret_echo, came_down, -10.0)
low_approach = edge(went_around)          # one pulse per go-around = the count

land_now = gate(1.2)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, land_now, 0.5)
snn.create_synapse(overdue, land_now, 1.0)
snn.create_synapse(expired, land_now, 1.0)
snn.create_synapse(landing_gate[0], land_now, INH)
snn.create_synapse(went_around, land_now, INH)
snn.create_synapse(land_now, landing_accumulator[0], landing_accumulator[0].threshold + 1.0)
snn.create_synapse(land_now, landing_gate[0], -5.0, delay=5)
land_done = latch()
snn.create_synapse(land_now, land_done, 1.0)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, land_done, -10.0)
snn.create_synapse(land_done, land_now, INH)

vanished_b = [latch() for k in vanished_layer]
for k, cell in enumerate(vanished_b):
    tick = counter(round(FPS) - 1)
    snn.create_synapse(cell, tick, weight=1.0)
    snn.create_synapse(tick, cell, weight=-10.0)
    if k + 1 < len(vanished_b):
        snn.create_synapse(tick, vanished_b[k + 1], weight=1.0)
a_gone = latch()
set_reset(a_gone, absent_count, vanish_trigger)
snn.create_synapse(far_vanish_trigger, a_gone, -10.0)
hand = [gate(3.2) for k in vanished_layer]
for k, cell in enumerate(vanished_layer):
    for trigger in (vanish_trigger, far_vanish_trigger):
        snn.create_synapse(trigger, hand[k], 0.5)
    snn.create_synapse(a_gone, hand[k], 1.0)
    snn.create_synapse(undecided, hand[k], 1.0)
    snn.create_synapse(cell, hand[k], 1.0)
    for no in (overdue, expired, went_around):
        snn.create_synapse(no, hand[k], INH)
    snn.create_synapse(hand[k], vanished_b[k], 1.0, delay=3)
hand_any = gate(0.5)
connect(hand, hand_any)
b_run = gate(0.5)
connect(vanished_b, b_run)
for cell in vanished_b:
    snn.create_synapse(hand_any, cell, -10.0)
evict = gate(1.5)
connect([hand_any, b_run], evict)
b_expired = gate(0.5)
connect(vanished_b[-expire_sec:], b_expired)
b_out = edge(b_expired)
for cell in vanished_b:
    snn.create_synapse(b_out, cell, -10.0)
land_b = gate(0.5)
connect([evict, b_out], land_b)
land_b_late = gate(0.5)
snn.create_synapse(land_b, land_b_late, 1.0, delay=5)
snn.create_synapse(land_b, landing_gate[0], -5.0)
snn.create_synapse(land_b, landing_accumulator[0], landing_accumulator[0].threshold + 1.0, delay=2)
snn.create_synapse(land_b_late, landing_gate[0], -5.0)
back = [gate(1.5) for k in vanished_layer]
for k, cell in enumerate(vanished_b):
    snn.create_synapse(ret_echo, back[k], 1.0)
    snn.create_synapse(cell, back[k], 1.0)
    snn.create_synapse(back[k], vanished_layer[k], 1.0)
back_any = gate(0.5)
connect(back, back_any)
for cell in vanished_b:
    snn.create_synapse(back_any, cell, -10.0)
for l in (undecided, a_gone, touched):
    snn.create_synapse(back_any, l, 1.0)
a_decided = gate(0.5)
snn.create_synapse(landing_decision[0], a_decided, 1.0)
snn.create_synapse(land_b, a_decided, INH, delay=4)
snn.create_synapse(land_now, a_decided, INH, delay=3)
snn.create_synapse(a_decided, window_seen, -10.0)
snn.create_synapse(a_decided, undecided, -10.0)

# no takeoff within 20 s of a vanish: a climb that soon is the same plane coming back
soon_after_vanish = gate(0.5)
connect(vanished_layer[:go_around_sec], soon_after_vanish)
snn.create_synapse(soon_after_vanish, takeoff_decision[0], -13.0)     # on the decision, learned ascent -> takeoff weights skip the feature vetoes
far_vanish_hold_sec = 3
far_vanish_recent = latch()
fv_timer, fv_out = retimer(frames(far_vanish_hold_sec), [far_vanish_trigger])
set_reset(far_vanish_recent, far_vanish_trigger, fv_out)
snn.create_synapse(far_vanish_recent, fv_timer, 1.0)
climb_prior_trig = gate(1.5)
connect([far_vanish_recent, near_rising], climb_prior_trig)
climb_prior = latch()
set_reset(climb_prior, climb_prior_trig, near_missing_count)
snn.create_synapse(climb_prior, soon_after_vanish, INH)
tg_climb, departed = latch(), latch()
set_reset(tg_climb, ret_echo, plane_absent)
set_reset(departed, takeoff_decision[0], plane_absent)
snn.create_synapse(tg_climb, takeoff_decision[0], INH)
for r in (near_return, far_return):
    snn.create_synapse(departed, r, INH)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, departed, -10.0)
    snn.create_synapse(trigger, tg_climb, -10.0)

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

near_new_sec = 10
near_quiet_count = counter(frames(near_new_sec))
snn.create_synapse(near_missing, near_quiet_count, 1.0)
near_quiet = latch()
snn.create_synapse(near_quiet_count, near_quiet, 1.0)
snn.create_synapse(near_seen, near_quiet, -10.0, delay=2)
near_new = gate(1.5)
connect([edge(near_seen), near_quiet], near_new)
snn.create_synapse(far_rising, near_new, INH)
tk_unlock_pending = latch()
tk_unlock = gate(1.5)
connect([tk_unlock_pending, far_missing], tk_unlock)
set_reset(tk_unlock_pending, near_new, tk_unlock)
snn.create_synapse(takeoff_decision[0], tk_unlock_pending, -10.0)
snn.create_synapse(plane_gone_layer[0], tk_unlock_pending, -10.0)
snn.create_synapse(tk_unlock, takeoff_gate[0], -5.0)
for trigger in (vanish_trigger, far_vanish_trigger):
    snn.create_synapse(trigger, touch_go_gate[0], -5.0)
snn.create_synapse(came_down, far_climb_tk, -2.0)

def blob_contrast(gray, bg, mask, cx, cy, w, h):
    x0, y0 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
    m = mask[y0:y0 + int(h), x0:x0 + int(w)] > 0
    if not m.any():
        return 0.0
    return float(np.abs(gray[y0:y0 + int(h), x0:x0 + int(w)].astype(np.int16) - bg[y0:y0 + int(h), x0:x0 + int(w)].astype(np.int16))[m].mean())

def track(mask, zone, min_area, max_area):     # zone = (box, keep) from the zone tiles; keep zeroes pixels outside the tiles
    if zone is None:                              # empty zone = nothing to see
        return None, None, None, None, None
    (x, y, w, h), keep = zone
    crop = mask[y:y+h, x:x+w]
    if keep is not None:
        crop = crop * keep
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(crop)
    areas = stats[1:, cv2.CC_STAT_AREA]
    fits = np.where((areas >= min_area) & (areas <= max_area))[0]
    if not len(fits):
        return None, None, None, None, None
    best_i = fits[np.argmax(areas[fits])] + 1
    area = stats[best_i, cv2.CC_STAT_AREA]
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
    act_noisy = gate(1.5)
    connect([act_layer[k], noisy_tile[k]], act_noisy)
    snn.create_synapse(act_noisy, quiet[k], -1.0)                       # ...active frames count down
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
raw_jump = gate(1.0)
raw_drop = gate(1.0)
raw_lift = gate(1.0)
raw_reshape = gate(0.3)
raw_gone = edge(raw_missing)
snn.create_synapse(edge(plane_absent), came_down, -10.0)
raw_big = gate(99.5)                                                        # raw area >= 100 px (min_near_area)

all_tiles = range(TILE_COLS * TILE_ROWS)
zone_drift_px = 6
zone_drift_leak = 0.02
zone_drift_clip = 500
zone_burst_n = 4
zone_bursts = 1
climb_drift, sink_drift = [snn.create_neuron(threshold=zone_drift_px, leak=zone_drift_leak) for i in range(2)]
drift_reset = gate(0.5)
snn.create_synapse(raw_jump, drift_reset, 1.0)
snn.create_synapse(raw_reshape, drift_reset, 1.0)
snn.create_synapse(raw_gone, drift_reset, 1.0)
reshape_busy = snn.create_neuron(threshold=3.5, leak=0.25)
snn.create_synapse(raw_reshape, reshape_busy, 1.0)
teach_block_sec = 2
teach_block = latch()
block_timer = counter(frames(teach_block_sec))
for sw in (raw_drop, reshape_busy):
    snn.create_synapse(sw, teach_block, 1.0)
    snn.create_synapse(sw, block_timer, -1.0)
snn.create_synapse(teach_block, block_timer, 1.0)
snn.create_synapse(block_timer, teach_block, -10.0)
snn.create_synapse(raw_lift, teach_block, -10.0)
zone_teach = gate(0.5)
for d in (climb_drift, sink_drift):
    snn.create_synapse(drift_reset, d, 1e3)
    snn.create_synapse(d, zone_teach, 1.0)
gc, gs = gate(0.5), gate(0.5)
for x, g, y in ((climb_drift, gc, sink_drift), (sink_drift, gs, climb_drift)):
    snn.create_synapse(x, g, 1.0)
    snn.create_synapse(g, y, 1e3)
    snn.create_synapse(drift_reset, g, INH, delay=2)
    snn.create_synapse(g, zone_teach, -1.0, delay=2)
snn.create_synapse(gc, gs, INH, delay=2)
snn.create_synapse(gs, gc, INH, delay=2)
snn.create_synapse(raw_jump, zone_teach, INH)
snn.create_synapse(raw_reshape, zone_teach, INH)
snn.create_synapse(teach_block, zone_teach, INH)
snn.create_synapse(drift_reset, zone_teach, INH, delay=2)
snn.create_synapse(blind, zone_teach, INH)
sway_sec = 2
sway = gate(1.5)
for d in (climb_drift, sink_drift):
    ev = gate(0.5)
    snn.create_synapse(d, ev, 1.0)
    snn.create_synapse(drift_reset, ev, INH, delay=2)
    snn.create_synapse(gs if d is climb_drift else gc, ev, INH, delay=2)
    snn.create_synapse(raw_jump, ev, INH)
    snn.create_synapse(blind, ev, INH)
    rec = latch()
    timer, timer_out = retimer(frames(sway_sec), [ev])
    set_reset(rec, ev, timer_out)
    snn.create_synapse(rec, timer, 1.0)
    snn.create_synapse(rec, sway, 1.0)
snn.create_synapse(sway, zone_teach, INH)
zone_thr = (zone_bursts - 0.5) * sum(Apos)
raw_tile = [gate(1.5) for k in all_tiles]
zone_taught = [gate(1.5) for k in all_tiles]
zone_burst = [snn.create_neuron(threshold=zone_burst_n - 0.5, leak=1 / FPS) for k in all_tiles]
zone_layer = [gate(zone_thr) for k in all_tiles]
zone_pending = [latch() for k in all_tiles]
zone_commit = [counter(frames(1)) for k in all_tiles]
zone_synapses = []
for k in all_tiles:
    snn.create_synapse(raw_tile[k], zone_taught[k], 1.0, delay=2)
    snn.create_synapse(zone_teach, zone_taught[k], 1.0)
    snn.create_synapse(zone_taught[k], zone_burst[k], 1.0)
    snn.create_synapse(zone_burst[k], zone_pending[k], 1.0)
    snn.create_synapse(zone_pending[k], zone_commit[k], 1.0)
    snn.create_synapse(zone_commit[k], zone_pending[k], -10.0)
    snn.create_synapse(sway, zone_pending[k], -10.0)
    snn.create_synapse(zone_commit[k], zone_layer[k], 1.0)
    zone_synapses.append(snn.create_synapse(always_on, zone_layer[k], weight=0.0, stdp_enabled=True))
zone_any = gate(0.5)
connect(zone_layer, zone_any)

slow_px = 8
slow_leak = 0.005
slow_bursts = 2
sky_texture = 1.0
small_jump = [gate(1.0) for k in all_tiles]
small_reset = [gate(0.5) for k in all_tiles]
small_climb = [snn.create_neuron(threshold=slow_px, leak=slow_leak) for k in all_tiles]
small_sink = [snn.create_neuron(threshold=slow_px, leak=slow_leak) for k in all_tiles]
small_teach = [gate(1.5) for k in all_tiles]
slow_burst = [snn.create_neuron(threshold=slow_bursts - 0.5, leak=1 / (10 * FPS)) for k in all_tiles]
rough_in, smooth_in = [gate(sky_texture) for k in all_tiles], [gate(0.0) for k in all_tiles]
smooth = [latch() for k in all_tiles]
sky = [gate(1.1) for k in all_tiles]
for k in all_tiles:
    set_reset(smooth[k], smooth_in[k], rough_in[k])
    snn.create_synapse(smooth[k], sky[k], 1.0)
    r, c = k // TILE_COLS, k % TILE_COLS
    if r == 0:
        snn.create_synapse(always_on, sky[k], 0.2)
    for cc in (c - 1, c, c + 1):
        if r > 0 and 0 <= cc < TILE_COLS:
            snn.create_synapse(sky[(r - 1) * TILE_COLS + cc], sky[k], 0.2)
    snn.create_synapse(sky[k], small_teach[k], 1.0)
shake_leak = 1.0
shake_px = 10
shake_sec = 10
small_shake = [snn.create_neuron(threshold=shake_px, leak=shake_leak) for k in all_tiles]
shaky = [latch() for k in all_tiles]
shaky_timer = [retimer(frames(shake_sec), [small_shake[k]]) for k in all_tiles]
for k in all_tiles:
    snn.create_synapse(small_shake[k], shaky[k], 1.0)
    snn.create_synapse(shaky[k], shaky_timer[k][0], 1.0)
    snn.create_synapse(shaky_timer[k][1], shaky[k], -10.0)
    snn.create_synapse(shaky[k], small_teach[k], INH)
for k in all_tiles:
    snn.create_synapse(small_jump[k], small_reset[k], 1.0)
    for d in (small_climb[k], small_sink[k]):
        snn.create_synapse(small_reset[k], d, 1e3)
        snn.create_synapse(d, small_teach[k], 0.6)
    pair(small_climb[k], small_sink[k], [small_reset[k]])
    snn.create_synapse(small_jump[k], small_teach[k], INH)
    snn.create_synapse(small_reset[k], small_teach[k], INH, delay=2)
    snn.create_synapse(blind, small_teach[k], INH)
    snn.create_synapse(small_teach[k], slow_burst[k], 1.0)
    snn.create_synapse(slow_burst[k], zone_layer[k], 1.0)

near_blob_in, near_noblob_in = presence_inputs(near_present_count, near_missing_count)
far_bridge_n = round(FPS / 2)
far_blob_in, far_noblob_in, plane_blob_in, plane_noblob_in = gate(0.5), gate(0.5), gate(0.5), gate(0.5)
far_echo = [gate(0.5) for i in range(far_bridge_n)]
snn.create_synapse(far_blob_in, far_echo[0], 1.0)
for a, b in zip(far_echo, far_echo[1:]):
    snn.create_synapse(a, b, 1.0)
far_hold = gate(0.5)
connect([far_blob_in] + far_echo, far_hold)
plane_hold = gate(0.5)
connect([plane_blob_in, far_hold], plane_hold)
for blob_in, noblob_in, hold, present_count, missing_count in ((far_blob_in, far_noblob_in, far_hold, far_present_count, far_missing_count),
                                                               (plane_blob_in, plane_noblob_in, plane_hold, plane_present_count, plane_missing_count)):
    snn.create_synapse(blind, blob_in, INH)
    snn.create_synapse(blind, noblob_in, INH)
    gap = gate(0.5)
    snn.create_synapse(noblob_in, gap, 1.0)
    snn.create_synapse(hold, gap, INH)
    snn.create_synapse(hold, present_count, 1.0)
    snn.create_synapse(gap, missing_count, 1.0)

blind_blocks = [n for layer in thermometers.values() for n in layer] + grow_layer + shrink_layer + down_steps + up_steps + [far_big]
for n in blind_blocks:
    snn.create_synapse(blind, n, weight=INH)                                # no dy / size evidence while blind

ZONE_SYNC = round(FPS)            # frames between zone reads (1 s)

def zone_tiles(on):
    return [k for k in all_tiles if on[zone_layer[k].idx]], [k for k in all_tiles if on[noisy_tile[k].idx]]

def tracked(zone_on, noisy):
    low = max((k // TILE_COLS for k in zone_on), default=0)
    look = set(zone_on) | {n for k in zone_on for n in neighbors(k) if n // TILE_COLS < low or n % TILE_COLS == k % TILE_COLS}
    return [k for k in sorted(look) if k not in noisy], [k for k in zone_on if k not in noisy], [k for k in all_tiles if k not in noisy]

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

def far2_box(tiles, shape):
    if not tiles:
        return None
    th, tw = shape[0] // TILE_ROWS, shape[1] // TILE_COLS
    rows, cols = [k // TILE_COLS for k in tiles], [k % TILE_COLS for k in tiles]
    return (max(0, (min(cols) - 1) * tw), max(0, (min(rows) - 1) * th), min(shape[1], (max(cols) + 2) * tw), min(shape[0], (max(rows) + 2) * th))

def zone_grid(on):
    zone_on, noisy = zone_tiles(on)
    return "\n".join("".join("x" if k in noisy else "#" if k in zone_on else "." for k in range(r * TILE_COLS, (r + 1) * TILE_COLS)) for r in range(TILE_ROWS))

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

span_scale = 100
span_step = 0.1
climb_span_in, sink_span_in = thermometer(0.5), thermometer(0.5)
climb_span_layer = []
for k in range(25):
    leak = (k + 1) * span_step * 2 * span_scale / FPS
    lvl = snn.create_neuron(threshold=leak * climb_window, leak=leak)
    cap = int(leak * climb_window + leak)
    connect(climb_span_in[:cap], lvl, 1.0)
    connect(sink_span_in[:cap], lvl, -1.0)
    climb_span_layer.append(lvl)
frac_scale = 200
frac_step = 0.0005
shrink_frac_in, grow_frac_in = thermometer(0.5), thermometer(0.5)
shrink_frac_layer = []
for k in range(25):
    leak = (k + 1) * frac_step * 2 * frac_scale
    lvl = snn.create_neuron(threshold=leak * shrink_window, leak=leak)
    cap = int(leak * shrink_window + leak)
    connect(shrink_frac_in[:cap], lvl, 1.0)
    connect(grow_frac_in[:cap], lvl, -1.0)
    shrink_frac_layer.append(lvl)
for n in climb_span_in + sink_span_in + shrink_frac_in + grow_frac_in:
    snn.create_synapse(plane_absent, n, INH)
    snn.create_synapse(blind, n, INH)
for n in climb_span_in:
    snn.create_synapse(veto["ascent_far"], n, INH)
for n in sink_span_in:
    snn.create_synapse(veto["descent_far"], n, INH)
for n in shrink_frac_in + grow_frac_in:
    snn.create_synapse(shrink_veto, n, INH)
for n in climb_span_layer + shrink_frac_layer:
    mirror(n)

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
pair(wing_high_acc, wing_low_acc)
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
far_width_in = thermometer(0.5)
far_width_band = [gate(0.5) for i in range(25)]
for i in range(25):
    snn.create_synapse(far_width_in[i], far_width_band[i], 1.0)
    if i < 24:
        snn.create_synapse(far_width_in[i + 1], far_width_band[i], -1.0)
for n in far_width_in:
    snn.create_synapse(plane_absent, n, weight=INH)
    snn.create_synapse(blind, n, weight=INH)
    snn.create_synapse(far_noblob_in, n, weight=INH)

# hover (dy / dx)
hover_sec = 3
hover_leak = 0.3
hover_drift = 30
hover_size_leak = 0.1
hover_size_drift = 12
is_hover = gate(1.5)
snn.create_synapse(near_blob_in, is_hover, 1.0)
snn.create_synapse(blind, is_hover, INH)
drift_down, drift_up, drift_right, drift_left = [snn.create_neuron(threshold=hover_drift, leak=hover_leak) for i in range(4)]           # for typical deviations to movement; not perfect still
drift_shrink, drift_grow = [snn.create_neuron(threshold=hover_size_drift, leak=hover_size_leak) for i in range(2)]
for a, b in ((drift_down, drift_up), (drift_right, drift_left), (drift_shrink, drift_grow)):
    pair(a, b)
hover_count, hover_out = retimer(frames(hover_sec), [drift_down, drift_up, drift_right, drift_left, drift_shrink, drift_grow])
snn.create_synapse(is_hover, hover_count, 1.0)
hover = latch()
set_reset(hover, hover_out, near_gone_layer[0])
hover_grow_px = 6
hover_grow_leak = 0.02
grow_slow = snn.create_neuron(threshold=hover_grow_px, leak=hover_grow_leak)
shrink_slow = snn.create_neuron(threshold=hover_grow_px, leak=hover_grow_leak)
pair(grow_slow, shrink_slow)
grow_recent = latch()
grow_timer = counter(frames(hover_sec))
set_reset(grow_recent, grow_slow, grow_timer)
snn.create_synapse(grow_recent, grow_timer, 1.0)
snn.create_synapse(grow_slow, grow_timer, -1.0)
snn.create_synapse(grow_recent, is_hover, INH)
snn.create_synapse(grow_slow, hover, -10.0)

# Slide and float - dx / dy
slide_left = snn.create_neuron(threshold=10, leak=0.01)
slide_right = snn.create_neuron(threshold=10, leak=0.01)
pair(slide_left, slide_right)

float_up = snn.create_neuron(threshold=3, leak=0.01)
float_down = snn.create_neuron(threshold=3, leak=0.01)
pair(float_up, float_down)

slide_float = snn.create_neuron(threshold=1.5, leak=0.01)        # About 20px sliding
snn.create_synapse(slide_left, slide_float, 1.0)
snn.create_synapse(slide_right, slide_float, 1.0)
snn.create_synapse(float_up, slide_float, -1.2)
snn.create_synapse(float_down, slide_float, -1.2)
float_slide = snn.create_neuron(threshold=1.5, leak=0.01)
snn.create_synapse(slide_left, float_slide, -1.0)
snn.create_synapse(slide_right, float_slide, -1.0)
snn.create_synapse(float_up, float_slide, 1.2)
snn.create_synapse(float_down, float_slide, 1.2)
slide_won, float_won = gate(0.5), gate(0.5)
snn.create_synapse(slide_float, slide_won, 1.0)
snn.create_synapse(float_slide, float_won, 1.0)
snn.create_synapse(slide_won, float_slide, 1e3)
snn.create_synapse(float_won, slide_float, 1e3)
snn.create_synapse(slide_won, float_won, INH, delay=2)
snn.create_synapse(float_won, slide_won, INH, delay=2)

is_taxi = latch()
                                                             # ALSO added vetos below assignments (far_desc_ground, far_sink_ground)
sf_timer, sf_out = retimer(frames(2), [slide_won])            # timer for 2s sf is OFF, out fires when done
set_reset(is_taxi, slide_won, sf_out)
snn.create_synapse(is_taxi, sf_timer, 1.0)

# off path; NOT in standard path for aircraft.
off_path_sec = 1
aloft = [gate(0.5) for k in all_tiles]
for k in all_tiles:
    for j in all_tiles:
        if j // TILE_COLS > k // TILE_COLS:
            snn.create_synapse(zone_layer[j], aloft[k], 1.0)
teach_recent = latch()
teach_timer = counter(frames(1))
set_reset(teach_recent, zone_teach, teach_timer)
snn.create_synapse(teach_recent, teach_timer, 1.0)
snn.create_synapse(zone_teach, teach_timer, -1.0)
aspect_edges = [0.35, 0.6, 1.0, 1.6, 2.5, 4.0]
contrast_edges = [10, 15]
plane_thr = 30 * sum(Apos)
plane_teach = gate(0.5)
teach_hold = latch()
teach_hold_timer = counter(frames(2))
for d in (takeoff_decision[0], touch_go_decision[0]):
    snn.create_synapse(d, teach_hold, 1.0)
snn.create_synapse(teach_hold, teach_hold_timer, 1.0)
snn.create_synapse(teach_hold_timer, teach_hold, -10.0)
snn.create_synapse(teach_hold, plane_teach, 1.0)
appearance_synapses = []
def learned_bins(edges, junk_acc, ok_any, pair=False):
    ins = [[gate(0.0)] + [gate(e) for e in edges] for k in range(2 if pair else 1)]
    bins = []
    for i in range(len(edges) + 1):
        b = gate(len(ins) - 0.5)
        for T in ins:
            snn.create_synapse(T[i], b, 1.0)
            if i + 1 < len(T):
                snn.create_synapse(T[i + 1], b, INH)
        bins.append(b)
        occ_acc, occ, occ_timer = snn.create_neuron(threshold=10, leak=0.5), latch(), counter(frames(1))
        snn.create_synapse(b, occ_acc, 1.0)
        snn.create_synapse(occ_acc, occ, 1.0)
        snn.create_synapse(occ, occ_timer, 1.0)
        snn.create_synapse(occ_acc, occ_timer, -(0.5 * frames(1) + 0.25))
        snn.create_synapse(occ_timer, occ, -10.0)
        teach = gate(1.5)
        connect([occ, plane_teach], teach)
        learner = gate(plane_thr)
        snn.create_synapse(teach, learner, plane_thr + 1.0)
        appearance_synapses.append(snn.create_synapse(always_on, learner, weight=0.0, stdp_enabled=True))
        unforced, plane_known = gate(0.5), latch()
        snn.create_synapse(learner, unforced, 1.0)
        snn.create_synapse(teach, unforced, INH, delay=2)
        snn.create_synapse(unforced, plane_known, 1.0)
        veto, ok = gate(0.5), gate(1.5)
        snn.create_synapse(occ, veto, 1.0)
        snn.create_synapse(plane_known, veto, INH)
        connect([occ, plane_known], ok)
        snn.create_synapse(veto, junk_acc, 2.0)
        snn.create_synapse(ok, ok_any, 1.0)
    return ins, bins
def appearance(missing, blocked):
    junk_acc = snn.create_neuron(threshold=10, leak=0.5)
    ok_count = counter(10)
    aspect_ok, contrast_ok, both_ok = gate(0.5), gate(0.5), gate(1.5)
    aspect_in, aspect_bins = learned_bins(aspect_edges, junk_acc, aspect_ok, pair=True)
    contrast_in, _ = learned_bins(contrast_edges, junk_acc, contrast_ok)
    no_shape = gate(0.5)
    snn.create_synapse(always_on, no_shape, 1.0)
    for b in aspect_bins:
        snn.create_synapse(b, no_shape, INH)
    shape_ok = gate(0.5)
    connect([aspect_ok, no_shape], shape_ok)
    connect([shape_ok, contrast_ok], both_ok)
    snn.create_synapse(both_ok, junk_acc, -1.0)
    snn.create_synapse(both_ok, ok_count, 1.0)
    mirror(junk_acc)
    junk = latch()
    snn.create_synapse(junk_acc, junk, 1.0)
    snn.create_synapse(ok_count, junk, -10.0)
    snn.create_synapse(missing, junk, -10.0)
    for n in blocked:
        snn.create_synapse(junk, n, INH)
    return aspect_in, contrast_in[0], junk
near_aspect, near_contrast, near_junk = appearance(near_missing, ascent_near_layer + descent_near_layer + down_steps + up_steps)
far_aspect, far_contrast, far_junk = appearance(far_missing, ascent_far_layer + descent_far_layer)

ground_sec = 4
near_ground = [gate(1.5) for k in all_tiles]
far_ground = [gate(1.5) for k in all_tiles]
for k in all_tiles:
    if k + TILE_COLS in all_tiles:
        snn.create_synapse(aloft[k + TILE_COLS], near_ground[k], INH)
        snn.create_synapse(aloft[k + TILE_COLS], far_ground[k], INH)
on_ground = gate(0.5)
connect(near_ground + far_ground, on_ground)
far_on_ground = gate(0.5)
connect(far_ground, far_on_ground)
far_desc_ground = gate(1.5)
snn.create_synapse(is_taxi, far_desc_ground, INH)
snn.create_synapse(far_desc_ok, far_desc_ground, 1.0)
snn.create_synapse(far_on_ground, far_desc_ground, 1.0, delay=2)
far_gdesc_count, far_gdesc_timer = snn.create_neuron(threshold=5, leak=0.1), counter(frames(10))
snn.create_synapse(far_desc_ground, far_gdesc_count, 1.0)
snn.create_synapse(ascent_far_layer[0], far_gdesc_count, -1.0)
set_reset(far_recent_gdesc, far_gdesc_count, far_gdesc_timer)
snn.create_synapse(far_recent_gdesc, far_gdesc_timer, 1.0)
snn.create_synapse(far_desc_ground, far_gdesc_timer, -1.0)
far_sink_px_s, far_sink_sec = 1.0, 4
far_sink_leak = far_sink_px_s * 2 * far_dy_scale / FPS
far_sink = snn.create_neuron(threshold=far_sink_leak * frames(far_sink_sec), leak=far_sink_leak)
for layer, w in ((descent_far_layer, 1.0), (ascent_far_layer, -1.0)):
    for n in layer:
        step_ok = gate(0.5)
        snn.create_synapse(n, step_ok, 1.0)
        snn.create_synapse(crossing, step_ok, INH)
        snn.create_synapse(step_ok, far_sink, w)
mirror(far_sink)
far_sink_ground = gate(1.5)
snn.create_synapse(is_taxi, far_sink_ground, INH)
snn.create_synapse(far_sink, far_sink_ground, 1.0)
snn.create_synapse(far_on_ground, far_sink_ground, 1.0, delay=3)
snn.create_synapse(crossing, far_sink_ground, INH)
snn.create_synapse(far_sink_ground, far_gdesc_count, 10.0)
mirror(far_gdesc_count)
ground_recent = latch()
ground_timer = counter(frames(ground_sec))
set_reset(ground_recent, on_ground, ground_timer)
snn.create_synapse(ground_recent, ground_timer, 1.0)
snn.create_synapse(on_ground, ground_timer, -1.0)
for trig, missing, was in ((vanish_trigger, near_missing, was_descending), (far_vanish_trigger, far_missing, far_was_descending)):
    snn.create_synapse(ground_recent, trig, 1.0)
    lost_aloft = gate(1.5)
    connect([missing, was], lost_aloft)
    snn.create_synapse(ground_recent, lost_aloft, INH)
    snn.create_synapse(lost_aloft, was, -10.0)
near_tile = [gate(2.5) for k in all_tiles]
for k in all_tiles:
    snn.create_synapse(aloft[k], near_tile[k], 1.0)
near_aloft = gate(0.5)
connect(near_tile, near_aloft)
snn.create_synapse(near_aloft, is_hover, 1.0)
off_tile = {}
for k in all_tiles:
    off_tile[k] = gate(3.5)
    snn.create_synapse(teach_recent, off_tile[k], -10.0)
    snn.create_synapse(teach_block, off_tile[k], -10.0)
    snn.create_synapse(sky[k], off_tile[k], 1.0)
    snn.create_synapse(raw_tile[k], off_tile[k], 1.0)
    snn.create_synapse(raw_big, off_tile[k], 1.0)
    snn.create_synapse(aloft[k], off_tile[k], 1.0)
    snn.create_synapse(zone_layer[k], off_tile[k], -10.0)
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

aircraft_learning_inputs = shrink_frac_layer + climb_span_layer + wingspan_layer + [wing_high, wing_low] + wing_high_in + wing_low_in  + nacelle_left_in + nacelle_right_in + [wing_engines] + span_speed_layer + far_width_band    # what the class outputs learn from (STDP)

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
wipe_timer, wipe_out = retimer(frames(late_wipe_sec), [type_identified])
late_clear = gate(0.5)
snn.create_synapse(landing_clear, wipe_pending, 1.0)
snn.create_synapse(wipe_pending, wipe_timer, 1.0)
snn.create_synapse(wipe_out, late_clear, 1.0)
snn.create_synapse(late_clear, wipe_pending, -10.0)
snn.create_synapse(type_identified, wipe_pending, -10.0)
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

descent_near_ids = [n.idx for n in descent_near_layer]          # SuperNeuroMAT indexes neurons by idx
ascent_near_ids = [n.idx for n in ascent_near_layer]
descent_far_ids = [n.idx for n in descent_far_layer]
ascent_far_ids = [n.idx for n in ascent_far_layer]
vanish_ids = [n.idx for n in vanished_layer]
landing_ids = [n.idx for n in landing_layer]
takeoff_ids = [n.idx for n in takeoff_layer]
touch_go_ids = [n.idx for n in touch_go_layer]
landing_decision_ids = [n.idx for n in landing_decision]
takeoff_decision_ids = [n.idx for n in takeoff_decision]
touch_go_decision_ids = [n.idx for n in touch_go_decision]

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
    backSub_far, far2_roi = None, None

    min_near_area = 100
    min_far_area = 10
    small_min_area = 6
    max_far_area = min_near_area - 1
    max_near_area = 10000

    far_diff_min = 4 # min change to count as a change & spike
    far_slope = 0.719

    near_diff_min = 24
    near_slope = 0.0913

    near_y_old = None
    near_x_old = None
    far_y_old = None
    far_x_old = None
    far_y_seen, far_miss = None, 0
    far_bridge = round(FPS / 2)
    raw_y_old = None
    raw_x_old = None
    raw_a_old = None
    small_old, tile_tex = {}, np.zeros(TILE_COLS * TILE_ROWS)
    old_near_area = None
    old_far_area = None
    near_w_old = None                                                      # classification inputs (width change)
    frame_idx = 0

    pos = [0]                                                              # frames already simulated; add_spike times are relative to it
    def spike(t, n, v, **kw):
        snn.add_spike(t - pos[0], n, v, **kw)

    spike(0, plane_absent, 1.0)                                            # plane_absent starts on, so plane_seen starts off
    spike(0, always_on, 1.0)
    for syn in zone_synapses:
        syn.weight = 0.0
    zone_on, noisy_tiles = [], []
    encoder_stats["peak_lit_tiles"] = 0

    for frame in source:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = backSub.apply(gray)
        if frame_idx % ZONE_SYNC == 0:
            if frame_idx > pos[0]:
                snn.simulate(time_steps=frame_idx - pos[0], callback=record_acc)
                pos[0] = frame_idx
                zone_on, noisy_tiles = zone_tiles(snn.spike_train[-1])
            bg = backSub.getBackgroundImage()
            tile_tex = np.abs(cv2.Laplacian(bg.astype(np.float32), cv2.CV_32F))[:bg.shape[0] // TILE_ROWS * TILE_ROWS, :bg.shape[1] // TILE_COLS * TILE_COLS].reshape(
                TILE_ROWS, bg.shape[0] // TILE_ROWS, TILE_COLS, bg.shape[1] // TILE_COLS).mean(axis=(1, 3)).ravel()
            for k in all_tiles:
                spike(frame_idx, rough_in[k], float(tile_tex[k]))
                spike(frame_idx, smooth_in[k], float(sky_texture - tile_tex[k]))
            near_see, far_see, raw_see = tracked(zone_on, noisy_tiles)
            near_zone, far_zone, raw_zone = zone_box(near_see, mask.shape), zone_box(far_see, mask.shape), zone_box(raw_see, mask.shape)
            roi = far2_box(far_see, mask.shape)
            if roi != far2_roi:
                far2_roi = roi
                backSub_far = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=far2_var, detectShadows=False)
        near_y, near_area, near_x, near_w, near_h = track(mask, near_zone, min_near_area, max_near_area)
        def tile_of(x, y):
            return min(int(y // (mask.shape[0] // TILE_ROWS)), TILE_ROWS - 1) * TILE_COLS + min(int(x // (mask.shape[1] // TILE_COLS)), TILE_COLS - 1)
        if near_y is not None:
            spike(frame_idx, near_tile[tile_of(near_x, near_y)], 2.0)
            spike(frame_idx, near_ground[tile_of(near_x, near_y)], 2.0)
        far_mask = mask
        if near_y is not None:
            far_mask = mask.copy()
            nx0, ny0 = max(0, int(near_x - near_w)), max(0, int(near_y - near_h))
            far_mask[ny0:int(near_y + near_h) + 1, nx0:int(near_x + near_w) + 1] = 0
        far_y, far_area, far_x, far_w, far_h = track(far_mask, far_zone, min_far_area, max_far_area)
        if far_y is not None:
            spike(frame_idx, far_ground[tile_of(far_x, far_y)], 2.0)
            far_c = blob_contrast(gray, bg, mask, far_x, far_y, far_w, far_h)
            for n in far_aspect[0]:
                spike(frame_idx, n, (far_w - 1) / (far_h + 1))
            for n in far_aspect[1]:
                spike(frame_idx, n, (far_w + 1) / max(far_h - 1, 1))
            for n in far_contrast:
                spike(frame_idx, n, far_c)
        if near_y is not None:
            near_c = blob_contrast(gray, bg, mask, near_x, near_y, near_w, near_h)
            for n in near_aspect[0]:
                spike(frame_idx, n, (near_w - 1) / (near_h + 1))
            for n in near_aspect[1]:
                spike(frame_idx, n, (near_w + 1) / max(near_h - 1, 1))
            for n in near_contrast:
                spike(frame_idx, n, near_c)
        raw_y, raw_area, raw_x, _, raw_h = track(mask, raw_zone, min_far_area, max_near_area)   # raw: no size split, only for learning zones
        if far2_roi is not None:
            x0, y0, x1, y1 = far2_roi
            far2_mask = np.zeros_like(mask)
            far2_mask[y0:y1, x0:x1] = cv2.morphologyEx((backSub_far.apply(gray[y0:y1, x0:x1]) > 0).astype(np.uint8), cv2.MORPH_CLOSE, far2_kernel)
            _, _, _, far2_w, _ = track(far2_mask, far_zone, far2_min_area, far2_max_area)
            if far2_w is not None and far2_w >= far2_min_w:
                for n in far_width_in:
                    spike(frame_idx + 1, n, far2_w * far2_scale)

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
        n_cc, _, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_CLOSE, far2_kernel))
        small = {}
        for j in range(1, n_cc):
            a = st[j, cv2.CC_STAT_AREA]
            if small_min_area <= a <= max_far_area:
                k = min(int(cen[j, 1] // th), TILE_ROWS - 1) * TILE_COLS + min(int(cen[j, 0] // tw), TILE_COLS - 1)
                if k not in noisy_tiles and (k not in small or a > small[k][4]):
                    small[k] = (cen[j, 0], cen[j, 1], st[j, cv2.CC_STAT_WIDTH], st[j, cv2.CC_STAT_HEIGHT], a)
        for k in set(small) | set(small_old):
            if k in small and k in small_old:
                (x, y, w, h, _), (xo, yo, wo, ho, _) = small[k], small_old[k]
                spike(frame_idx, small_jump[k], max(abs(y - yo) / max(h, ho), abs(x - xo) / max(w, wo)))
                spike(frame_idx, small_climb[k], clip(yo - y, slow_px))
                spike(frame_idx, small_sink[k], clip(y - yo, slow_px))
                spike(frame_idx, small_shake[k], abs(y - yo))
            else:
                spike(frame_idx, small_jump[k], 2.0)
                spike(frame_idx, small_shake[k], 2.0)
        small_old = small

        # tiles - spiking centroid's tile
        cx, cy = raw_x, raw_y                                               # raw blob so the runway isn't hidden
        if cy is not None:
            col = int(cx // tw)         # no safeguard b/c not live, will need for other rez in ac_live
            row = int(cy // th)
            spike(frame_idx, tile_in[row * TILE_COLS + col], 2.0)           # neurons decide if the pointer may move here
            spike(frame_idx, raw_tile[row * TILE_COLS + col], 2.0)

        # raw presence + motion for the zone teachers
        raw_present = float(raw_y is not None)
        spike(frame_idx, raw_blob_in, raw_present)
        spike(frame_idx, raw_noblob_in, 1.0 - raw_present)
        if raw_y is not None:
            spike(frame_idx, raw_big, raw_area)
        if raw_y is not None and raw_y_old is not None:
            raw_dy = raw_y - raw_y_old                                      # positive = moving down the screen
            spike(frame_idx, climb_drift, clip(-raw_dy, zone_drift_clip))
            spike(frame_idx, sink_drift, clip(raw_dy, zone_drift_clip))
            spike(frame_idx, raw_jump, abs(raw_dy) / raw_h)
            spike(frame_idx, raw_drop, raw_dy / raw_h)
            spike(frame_idx, raw_lift, -raw_dy / raw_h)
            spike(frame_idx, raw_reshape, abs(raw_area - raw_a_old) / max(raw_area, raw_a_old))
        raw_y_old, raw_x_old, raw_a_old = raw_y, raw_x, raw_area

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

        far_y_ref = far_y_seen if far_miss <= far_bridge else None
        for y, y_old, scale, descent, ascent in ((near_y, near_y_old, 1.0, "descent_near", "ascent_near"),
                                                 (far_y, far_y_ref, far_dy_scale, "descent_far", "ascent_far")):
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
                if descent == "descent_far" and far_w:
                    span = (y_old - y) / far_w * span_scale
                    if span > 0.5:
                        for n in climb_span_in:
                            spike(frame_idx + 1, n, span)
                    elif span < -0.5:
                        for n in sink_span_in:
                            spike(frame_idx + 1, n, -span)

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
                spike(frame_idx, drift_shrink, clip(value, hover_size_drift))
                spike(frame_idx, drift_grow, clip(-value, hover_size_drift))
                spike(frame_idx, grow_slow, clip(-value, hover_grow_px))
                spike(frame_idx, shrink_slow, clip(value, hover_grow_px))
                spike(frame_idx, shrink_veto, abs(value))
                if value > 0.5:                                                 # under threshold can't fire it, skip to save memory
                    for n in shrink_in:
                        spike(frame_idx + 1, n, value)                          # +1 frame so it lands with its veto
                elif value < -0.5:
                    for n in grow_in:
                        spike(frame_idx + 1, n, -value)
                frac = value / near_w_old * frac_scale
                if frac > 0.5:
                    for n in shrink_frac_in:
                        spike(frame_idx + 1, n, frac)
                elif frac < -0.5:
                    for n in grow_frac_in:
                        spike(frame_idx + 1, n, -frac)
            near_w_old = near_w
        else:
            near_w_old = None

        if near_y is None:
            old_near_area = None
        if far_y is None:
            old_far_area = None

        if near_y is not None and near_y_old is not None and near_x_old is not None:
            spike(frame_idx, drift_down, clip(near_y - near_y_old, hover_drift))
            spike(frame_idx, drift_up, clip(near_y_old - near_y, hover_drift))
            spike(frame_idx, drift_right, clip(near_x - near_x_old, hover_drift))
            spike(frame_idx, drift_left, clip(near_x_old - near_x, hover_drift))
        near_y_old, near_x_old = near_y, near_x
        if far_y is not None and far_y_old is not None and far_x_old is not None:
            far_dx = far_x - far_x_old
            spike(frame_idx, far_dx_veto, abs(far_dx))
            spike(frame_idx, slide_left, clip(-far_dx, 2))
            spike(frame_idx, slide_right, clip(far_dx, 2))
            far_dy = far_y - far_y_old
            spike(frame_idx, float_up, clip(far_dy, 2))
            spike(frame_idx, float_down, clip(-far_dy, 2))
            if far_dx >= 0.5:
                for n in far_dx_right:
                    spike(frame_idx + 1, n, far_dx)
            elif far_dx <= -0.5:
                for n in far_dx_left:
                    spike(frame_idx + 1, n, -far_dx)
        far_y_old, far_x_old = far_y, far_x
        if far_y is not None:
            far_y_seen, far_miss = far_y, 0
        else:
            far_miss += 1
        frame_idx += 1

    if frame_idx > pos[0]:
        snn.simulate(time_steps=frame_idx - pos[0], callback=record_acc)   # last partial chunk
    return frame_idx