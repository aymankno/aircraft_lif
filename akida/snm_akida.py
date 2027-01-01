import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ac"))
sys.path.append(str(HERE.parent / "videos"))

import ac_init
from ac_init import snn as snm

translating = True
use_akd = True
keep_history = False        # True saves every spike to .npy (lots of memory), only for checking against SuperNeuroMAT
if use_akd:
    import akida

net = None

class snn:
    now = 0
    external = set()      # External is all neurons getting input from raw values; EXTERNAL from network. (input layers)
    pi_spikes = defaultdict(list)
    fired = {}
    spike_train = []      # only the latest frame, unless keep_history

    decisions = {"landing": ac_init.landing_decision[0].idx,
                 "takeoff": ac_init.takeoff_decision[0].idx,
                 "touch_go": ac_init.touch_go_decision[0].idx}
    
    counts = {"landing": 0, "takeoff": 0, "touch_go": 0}

    Apos = [0.0004, 0.0002, 0.0001]                             # Aneg is possible now but not added yet to ensure results identical to the acs 

    def add_spike(t, n, v, exist=None):
        snn.external.add(n.idx)
        snn.pi_spikes[t + snn.now].append((n.idx, v))

    def reset():
        global net
        if net is not None:
            snm.synaptic_weights = net["w"].tolist()      # Keep return window + appearance from past videos (simulated) ****
        net = None
        snn.now = 0
        snn.fired.clear()
        snn.pi_spikes.clear()
        snn.spike_train = []
        snm.spike_train = snn.spike_train
        for name in snn.counts:
            snn.counts[name] = 0


    def classify(external, enable):
        leak, refr = np.array(snm.neuron_leaks, float), np.array(snm.neuron_refractory_periods)
        learns = set(np.array(snm.post_synaptic_neuron_ids)[enable].tolist())
        return {i for i in range(len(leak)) if np.isinf(leak[i]) and refr[i] == 0
                and i not in learns and i not in external}


    def quantize(w, th):
        pos = w[w > 0].sum()
        if pos <= th:
            return None
        c = np.maximum(w, -pos)
        for k in range(7, 0, -1):
            s = k / np.abs(c).max()
            q, T = np.round(c * s), np.floor(th * s + 1e-9)
            if np.allclose(q, c * s):
                return q, T
            if len(w) <= 10:
                combos = (np.arange(2 ** len(w))[:, None] >> np.arange(len(w))) & 1
                if np.array_equal(combos @ w > th, combos @ q > T):
                    return q, T
        return None


    def build_akida(akd, pre, post, w, delay, thr):
        keep = {}
        for i in sorted(akd):
            s = np.flatnonzero(post == i)
            q = snn.quantize(w[s], thr[i]) if len(s) else None
            if q is not None:
                keep[i] = (s, *q)

        ids = np.array(list(keep))
        inputs = sorted({(int(pre[j]), int(delay[j])) for s, _, _ in keep.values() for j in s})
        row = {p: r for r, p in enumerate(inputs)}
        W = np.zeros((1, 1, len(inputs), len(ids)), dtype=np.int8)
        for col, (s, q, T) in enumerate(keep.values()):
            for j, x in zip(s, q):
                W[0, 0, row[(int(pre[j]), int(delay[j]))], col] = x

        model = akida.Model()
        model.add(akida.InputData(input_shape=(1, 1, len(inputs)), input_bits=1))
        model.add(akida.FullyConnected(units=len(ids), weights_bits=4, act_bits=1))
        model.layers[-1].set_variable("weights", W)
        model.layers[-1].set_variable("threshold", np.array([k[2] for k in keep.values()], np.int32))
        if akida.devices():
            model.map(akida.devices()[0], hw_only=True)
        return model, inputs, ids


    def build():
        pre, post = np.array(snm.pre_synaptic_neuron_ids), np.array(snm.post_synaptic_neuron_ids)
        w, enable = np.array(snm.synaptic_weights, float), np.array(snm.enable_stdp, bool)
        thr = np.array(snm.neuron_thresholds, float)

        delay = np.array(snm.synaptic_delays, int)
        delay = np.where(delay < 0, 1, delay)

        n = {
            "pre": pre, "post": post, "w": w, "thr": thr,
            "leak": np.array(snm.neuron_leaks, float),
            "refr": np.array(snm.neuron_refractory_periods, int),
            "V": np.zeros(len(thr)),
            "left": np.zeros(len(thr), int),
            "learn": np.flatnonzero(enable),
            "on_pi": np.ones(len(thr), bool),
            "groups": {int(d): np.flatnonzero(delay == d) for d in np.unique(delay)},
            "keep": max(int(delay.max()), len(ac_init.Apos)) + 1,
            "model": None,
        }
        akd = snn.classify(snn.external, enable)
        if use_akd:
            n["model"], n["akd_in"], n["akd_ids"] = snn.build_akida(akd, pre, post, w, delay, thr)
            n["on_pi"][n["akd_ids"]] = False
        print(f"Pi: {n["on_pi"].sum()}, AKD1500: {len(n["akd_ids"])}")
        return n


    def simulate(time_steps=1, callback=None, **kw):
        global net
        if net is None:
            net = snn.build()
        n, size = net, len(net["thr"])

        for tick in range(time_steps):
            t = snn.now
            ago = lambda d: snn.fired.get(t - d, np.zeros(size, bool))

            total = np.zeros(size)
            for d, idx in n["groups"].items():
                hit = idx[ago(d)[n["pre"][idx]]]
                total += np.bincount(n["post"][hit], weights=n["w"][hit], minlength=size)
            for i, v in snn.pi_spikes.pop(t, []):
                total[i] += v
                n["on_pi"][i] = True

            V = np.sign(n["V"]) * np.maximum(np.abs(n["V"]) - n["leak"], 0) + total       # LEAK
            out = (V > n["thr"]) & (n["left"] == 0) & n["on_pi"]
            n["left"] = np.where(out, n["refr"], np.maximum(n["left"] - 1, 0))
            V[out] = 0
            n["V"] = V

            if n["model"] is not None:              # This means I could add refractory to the AKD; not FULLY in yet.
                x = np.array([ago(d)[p] for p, d in n["akd_in"]], np.uint8).reshape(1, 1, 1, -1)
                result = n["model"].forward(x)[0, 0, 0] > 0
                use = ~n["on_pi"][n["akd_ids"]]
                out[n["akd_ids"][use]] = result[use]

            L = n["learn"][out[n["post"][n["learn"]]]]
            for i, a in enumerate(ac_init.Apos):
                n["w"][L[ago(i + 1)[n["pre"][L]]]] += a

            snn.fired[t] = out
            snn.fired.pop(t - n["keep"], None)
            snn.spike_train.append(out)
            for name, i in snn.decisions.items():
                snn.counts[name] += int(out[i])
            if not keep_history:
                del snn.spike_train[:-1]
            snm._internal_states = V
            if callback:
                callback(snm, tick, time_steps)
            snn.now += 1

if translating:                     # using SUPERNEUROMAT as reference for which neurons
    snm.reset = snn.reset
    snm.add_spike = snn.add_spike
    snm.simulate = snn.simulate
    snm.spike_train = snn.spike_train

trained = np.load(HERE.parent / "trained_network.npz")
snm.synaptic_weights[:] = trained["weights"].tolist()
snm.enable_stdp[:] = [False] * len(snm.enable_stdp)
for syn in ac_init.zone_synapses + ac_init.window_synapses + ac_init.appearance_synapses:
    snm.enable_stdp[syn.idx] = True

snm.stdp_setup(ac_init.Apos, ac_init.Aneg, positive_update=True, negative_update=False)

video11 = str(HERE.parent / "videos" / "video11.MP4")
video12 = str(HERE.parent / "videos" / "video12.MP4")
video13 = str(HERE.parent / "videos" / "video13.MP4")
video14 = str(HERE.parent / "videos" / "video14.MP4")
video15 = str(HERE.parent / "videos" / "video15.MP4")
video16 = str(HERE.parent / "videos" / "video16.MP4")

videos = video11, video12, video13, video14, video15, video16

idx = 11
for video in videos:
    print(f"\nvideo{idx}:")
    snm.reset()

    ac_init.run_model(video, False)
    (snn if translating else snm).simulate(time_steps=ac_init.frames(45), callback=ac_init.record_acc) # 45 seconds lag

    counts = snn.counts if translating else {name: int(snm.ispikes[:, i].sum()) for name, i in snn.decisions.items()}
    landings, takeoffs, touch_gos = counts["landing"], counts["takeoff"], counts["touch_go"]

    print("Landings:", landings)
    print("Takeoffs:", takeoffs)
    print("Touch & goes:", touch_gos)
    print("FAA:", landings + takeoffs + 2 * touch_gos)      # Operations according to FAA (2 * touch & go)

    ### and will add aircraft classification here once I fix it in the acs

    if keep_history:
        name = "translated" if translating else "snm"
        np.save(HERE / f"{name}_{idx}.npy", np.array(snm.spike_train, dtype=bool))
    idx += 1