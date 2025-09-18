import numpy as np
# import mne
# import pandas as pd
# import matplotlib.pyplot as plt

# from pathlib import Path
# import mne
# mne.viz.set_browser_backend("matplotlib")


# DATA_DIR = Path("data_r4")
# DATA_DIR.mkdir(parents=True, exist_ok=True)

# from eegdash.dataset import EEGChallengeDataset

# dataset_ccd = EEGChallengeDataset(
#     task="contrastChangeDetection",
#     release="R4", cache_dir=DATA_DIR,
#     mini=True
#     )


# dataset_ccd.datasets[2].raw.plot()



from pathlib import Path
from torch.utils.data import ConcatDataset
from joblib import Parallel, delayed
all_data = []
releases = [
    "R1" ,
    "R2" ,
    "R3" ,
    "R4" ,
    # "R5" ,
    "R6" ,
      "R7" , "R8" , "R9" , "R10" , "R11"
]
l = []
for release in releases:   

    print(f"Processing release: {release}")
    DATA_DIR = Path(f"data/data_{release}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    from eegdash.dataset import EEGChallengeDataset

    dataset_ccd = EEGChallengeDataset(
        task="contrastChangeDetection",
        release=release, cache_dir=DATA_DIR,
        mini=False
        )

    # raws = Parallel(n_jobs=-1)(
    # delayed(lambda d: d.raw)(d) for d in dataset_ccd.datasets
    # )

    import gc
    for d in dataset_ccd.datasets:
        try:
            dataset = d.raw
        except Exception as e:
            print(f"Error loading dataset: {e}")
            continue
        del dataset
        gc.collect()

    def load_dataset(d):
        try:
            data = d.raw
            del data
            return 1
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return 0


    results = Parallel(n_jobs=-1)(
        delayed(load_dataset)(d) for d in dataset_ccd.datasets
    )
    l.append(sum(results)/len(results))
    print(f"Loaded {sum(results)} out of {len(results)} datasets successfully.")

print(l)


        
