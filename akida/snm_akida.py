import akida
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ac"))

import ac_init
from ac_init import snn as snm

translating = True
use_akd = False
video = str(HERE.parent / "video1.MP4")
net = None

class snn:
    now = 0
    external = set()      # External is all neurons getting input from raw values; EXTERNAL from network. input layers
    pi_spikes = defaultdict(list)
    fired = {}

    def add_spike(t, n, v, exist=None):
        snn.external.add(n.idx)
        snn.pi_spikes[t + snn.now].append((n.idx, v))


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
        import akida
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
            model.map(akida.devices()[0])
        return model, inputs, ids


    def build():
        pre, post = np.array(snm.pre_synaptic_neuron_ids), np.array(snm.post_synaptic_neuron_ids)
        w, enable = np.array(snm.synaptic_weights, float), np.array(snm.enable_stdp, bool)
        thr = np.array(snm.neuron_thresholds, float)

        delay = np.array(snm.synaptic_delays, int)

        n = {
            "pre": pre, "post": post, "w": w, "thr": thr,
            "leak": np.array(snm.neuron_leaks, float),
            "refr": np.array(snm.neuron_refractory_periods, int),
            "V": np.zeros(len(thr)),
            "cool": np.zeros(len(thr), int),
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
        print("AKD candidates:", len(akd), "of", len(thr), "| on Pi now:", n["on_pi"].sum())
        return n


    def simulate(time_steps=1, callback=None, **kw):
        print("frame", snn.now, flush=True)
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
            out = (V > n["thr"]) & (n["cool"] == 0) & n["on_pi"]
            n["cool"] = np.where(out, n["refr"], np.maximum(n["cool"] - 1, 0))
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
            snm.spike_train.append(out)
            snm._internal_states = V
            if callback:
                callback(snm, tick, time_steps)
            snn.now += 1

if translating:
    snm.add_spike = snn.add_spike
    snm.simulate = snn.simulate

ac_init.run_model(video, False)
np.save(HERE / ("translated.npy" if translating else "snm.npy"), np.array(snm.spike_train, dtype=bool))