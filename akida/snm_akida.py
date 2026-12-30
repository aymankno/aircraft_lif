import akida
import numpy as np
from superneuromat import SNN

snm = SNN()

class snn:
    neurons = {}

    akida_neurons = {}
    akida_neuron_specs = {}
    akida_synapses = []
    akida_syn_specs = []

    pi_neurons = {}
    pi_neuron_specs = {}
    pi_synapses = []
    pi_syn_specs = []

    cross_synapses = []
    cross_syn_specs = []

    def akida_neuron(n, threshold=1.0):
        spec = {"idx": n.idx, "threshold": float(threshold)}
        snn.akida_neuron_specs[n.idx] = spec
        return spec

    def akida_synapse(a, b, weight):
        spec = {"pre": a.idx, "post": b.idx, "weight": float(weight)}
        snn.akida_syn_specs.append(spec)
        return spec

    def step_akida(model, pre, post, spiking):
        x = np.zeros((1, 1, 1, len(pre)), dtype=np.uint8)
        for idx in spiking:
            if idx in pre:
                x[0, 0, 0, pre.index(idx)] = 1

        out = model.forward(x)
        return [post[i] for i in np.flatnonzero(out[0, 0, 0] > 0)]

    def step_pi(pi, spiking, external=()):
        V, reset = pi["V"], pi["reset"]

        d = V - reset                       # LEAK
        V[:] = reset + np.sign(d) * np.maximum(np.abs(d) - pi["leak"], 0)

        rows = [pi["row"][i] for i in spiking if i in pi["row"]]        # weighted input:
        if rows:
            V += pi["W"][rows].sum(axis=0)
        for idx, v in external:
            V[pi["col"][idx]] += v

        resting = pi["cooldown"] > 0
        V[resting] = reset[resting]
        fired = ~resting & (V > pi["threshold"])
        V[fired] = reset[fired]
        pi["cooldown"][resting] -= 1
        pi["cooldown"][fired] = pi["refractory"][fired]

        return [pi["post"][i] for i in np.flatnonzero(fired)]

    def pi_neuron(n, threshold, leak, reset_state, refractory_period, refractory_state, initial_state):
        spec = {"idx": n.idx, "threshold": float(threshold), "leak": float(leak), "reset_state": float(reset_state), "refractory_period": refractory_period, "refractory_state": refractory_state, "initial_state": initial_state}
        snn.pi_neuron_specs[n.idx] = spec
        return spec

    def pi_synapse(a, b, weight):
        spec = {"pre": a.idx, "post": b.idx, "weight": float(weight)}
        snn.pi_syn_specs.append(spec)
        return spec

    def cross_synapse(a, b, weight):
        spec = {"pre": a.idx, "post": b.idx, "weight": float(weight)}
        snn.cross_syn_specs.append(spec)

    @staticmethod
    def create_neuron(threshold, leak=1e6, reset_state=0.0,
                    refractory_period=None, refractory_state=None,
                    initial_state=0.0):
        
        n = snm.create_neuron(
            threshold=threshold,
            leak=np.inf if leak is None else leak,
            reset_state=reset_state,
            refractory_period=refractory_period or 0,
            refractory_state=refractory_state or 0,
            initial_state=initial_state,
        )

        is_lif = any(x is not None for x in (leak, refractory_period, refractory_state))

        if not is_lif:
            snn.akida_neuron(n, threshold)
        if is_lif:
            snn.pi_neuron(n, threshold, np.inf if leak is None else leak, reset_state, refractory_period or 0, refractory_state or 0, initial_state)

        snn.neurons[n.idx] = n
        (snn.pi_neurons if is_lif else snn.akida_neurons)[n.idx] = n
        return n
    
    @staticmethod
    def create_synapse(a, b, weight, stdp=False):
        syn_invalid = a.idx not in snn.neurons or b.idx not in snn.neurons
        if syn_invalid:
            raise ValueError("1 or more neurons is invalid. Did you input a synapse?")
        
        syn = snm.create_synapse(a, b, weight)

        akida_syn = a.idx in snn.akida_neurons and b.idx in snn.akida_neurons
        pi_syn = a.idx in snn.pi_neurons and b.idx in snn.pi_neurons
        cross_syn = akida_syn is False and pi_syn is False


        if akida_syn == True:
            snn.akida_synapse(a, b, weight)             # not sure about how to implement STDP yet
            snn.akida_synapses.append(syn)
        if pi_syn == True:
            snn.pi_synapse(a, b, weight)
            snn.pi_synapses.append(syn)
        if cross_syn == True:
            snn.cross_synapse(a, b, weight)
            snn.cross_synapses.append(syn)

        return syn

    akd_spikes = []
    pi_spikes = []

    def add_spike(t, n, v):
        snm.add_spike(t, n, v)

        if n.idx in snn.akida_neurons:              # This means I could add refractory to the AKD; not FULLY in yet. 
            spike = {"time": t, "neuron": n.idx, "voltage": v}
            snn.akd_spikes.append(spike)
        elif n.idx in snn.pi_neurons:
            spike = {"time": t, "neuron": n.idx, "voltage": v}
            snn.pi_spikes.append(spike)

    pi_fired = []
    akd_last = {}

    def run_akida_step(t, model, pre, post):
        recent = snn.akida_spikes + snn.pi_fired
        on = {s["neuron"] for s in recent if 0 <= t - s["time"] <= 1}
        fired = [i for i in snn.step_akida(model, pre, post, on)
                if i not in snn.akd_last or t - snn.akd_last[i] >= 2]
        for i in fired:
            snn.akd_last[i] = t
        return fired


def build_akida():
    pre  = sorted({s["pre"] for s in snn.akida_syn_specs})
    post = sorted({s["post"] for s in snn.akida_syn_specs})
    if set(pre) & set(post):
        raise ValueError("Neuron is both pre and post")

    w = np.zeros((1, 1, len(pre), len(post)))   # (x, y, inputs, neurons); x y ALWAYS 1, 1
    for s in snn.akida_syn_specs:
        w[0, 0, pre.index(s["pre"]), post.index(s["post"])] = s["weight"]

    scale = 7 / max(np.abs(w).max(), 1e-9)      # -7 to 7 for akd
    th = np.array([snn.akida_neuron_specs[i]["threshold"] for i in post])

    model = akida.Model()
    model.add(akida.InputData(input_shape=(1, 1, len(pre)), input_bits=1))
    model.add(akida.FullyConnected(units=len(post), weights_bits=4, act_bits=1))

    fc = model.layers[-1]
    fc.set_variable("weights", np.round(w * scale).astype(np.int8))
    fc.set_variable("threshold", np.round(th * scale).astype(np.int32))
    return model, pre, post

def build_pi():
    post = sorted(snn.pi_neurons)
    pre = sorted({s["pre"] for s in snn.pi_syn_specs})
    row = {idx: i for i, idx in enumerate(pre)}
    col = {idx: i for i, idx in enumerate(post)}

    W = np.zeros((len(pre), len(post)))
    for s in snn.pi_syn_specs: 
        W[row[s["pre"]], col[s["post"]]] = s["weight"]

    ns = [snn.neurons[i] for i in post]
    reset = np.array([n.reset_state for n in ns], dtype=float)

    specs = [snn.pi_neuron_specs[i] for i in post]
    return {
        "W": W, "row": row, "col": col, "post": post,
        "V": np.array([s["initial_state"] for s in specs], dtype=float),
        "reset": np.array([s["reset_state"] for s in specs], dtype=float),
        "threshold": np.array([s["threshold"] for s in specs], dtype=float),
        "leak": np.array([s["leak"] for s in specs], dtype=float),
        "refractory": np.array([s["refractory_period"] for s in specs], dtype=int),
        "cooldown": np.array([s["refractory_state"] for s in specs], dtype=int),
    }

build_akida()
build_pi()