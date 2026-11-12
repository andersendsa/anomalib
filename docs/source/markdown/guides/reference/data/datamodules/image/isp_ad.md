# ISP-AD

The [ISP-AD dataset](https://doi.org/10.5281/zenodo.14911043) contains industrial screen-printing images from three imaging modalities: `LSM_1`, `LSM_2`, and `ASM`. The `ISPAD` datamodule and `ISPADDataset` load the official unsupervised PNG splits and anomaly masks using Anomalib's folder loader.

`prepare_data()` downloads and extracts `unsupervised.zip` into `root` when the selected modality is missing. For manual installation, extract the archive without changing its structure:

```text
ISPAD/
└── unsupervised/
    ├── LSM_1/
    │   ├── train/
    │   │   ├── good/
    │   │   └── good_reduced/
    │   ├── test/
    │   │   ├── good/
    │   │   ├── area/
    │   │   └── points/
    │   └── ground_truth/
    │       ├── area/
    │       └── points/
    ├── LSM_2/
    └── ASM/
```

Set `root` to `ISPAD`, the directory **containing** `unsupervised`. Both defect groups are loaded, with masks matched to image filenames. Normal images receive zero masks. Training uses only `train/good`; set `train_good_reduced=True` to select `LSM_1/train/good_reduced` instead. The other modalities always use `train/good`.

```python
from anomalib.data import ISPAD

datamodule = ISPAD(root="./datasets/ISPAD", category="LSM_1", train_good_reduced=True)
datamodule.prepare_data()
datamodule.setup()
```

The default validation mode, `same_as_test`, preserves the complete official test split and shares it with validation. Use `from_test` to derive a separate validation split with `val_split_ratio` and `seed`. There is no official validation directory. The supervised HDF5 archives and additional training data are outside this datamodule's scope.

The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [paper](https://doi.org/10.1007/s10845-025-02778-z) for the benchmark protocol.

```{eval-rst}
.. automodule:: anomalib.data.datamodules.image.isp_ad
   :members:
   :undoc-members:
   :show-inheritance:
```
