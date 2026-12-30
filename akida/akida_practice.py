# import akida
from superneuromat import SNN

snn = SNN()

class akd:
    @staticmethod
    def create_neuron(thresh):           # NO LIF for AKD1500. Only thresh, will have LIF running on Pi
        return snn.create_neuron(threshold=thresh, leak=1e6)

akd.create_neuron(thresh=1.0)

print("SuperNeuroMAT:", len(snn.neuron_thresholds))