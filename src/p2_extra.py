import os, itertools
os.environ["PERIOD"] = "2"
import extra_baselines as E
from dataset import STATIONS
E.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_p2", "extra")
os.makedirs(E.OUT, exist_ok=True)
for u in itertools.product(STATIONS.Station, [3, 6, 12], [1, 3, 6]):
    E.unit(u)
print("p2 extra done")
