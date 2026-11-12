# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ISP-AD dataset for the official unsupervised image splits.

License:
    CC BY-NC-SA 4.0. https://doi.org/10.5281/zenodo.14911043

Reference:
    Krassnig and Gruber (2026). ISP-AD: a large-scale real-world dataset for
    advancing industrial anomaly detection with synthetic and real defects.
    https://doi.org/10.1007/s10845-025-02778-z
"""

from pathlib import Path

from torchvision.transforms.v2 import Transform

from anomalib.data.datasets.image.folder import FolderDataset
from anomalib.data.utils import Split, validate_path

CATEGORIES = ("LSM_1", "LSM_2", "ASM")


class ISPADDataset(FolderDataset):
    """Load an official ISP-AD image split and its masks.

    Args:
        root: Directory containing the ``unsupervised`` directory.
        category: Imaging modality: ``LSM_1``, ``LSM_2``, or ``ASM``.
        train_good_reduced: Use the reduced LSM_1 training subset.
        augmentations: Optional image and mask transforms.
        split: Split to load, or ``None`` for all samples.
    """

    def __init__(
        self,
        root: str | Path = "./datasets/ISPAD",
        category: str = "LSM_1",
        train_good_reduced: bool = False,
        augmentations: Transform | None = None,
        split: str | Split | None = None,
    ) -> None:
        if category not in CATEGORIES:
            msg = f"Unknown ISP-AD category {category!r}. Available categories: {CATEGORIES}."
            raise ValueError(msg)
        category_dir = Path("unsupervised") / category
        train_dir = "good_reduced" if category == "LSM_1" and train_good_reduced else "good"
        super().__init__(
            name="ISPAD",
            root=root,
            normal_dir=category_dir / "train" / train_dir,
            normal_test_dir=category_dir / "test" / "good",
            abnormal_dir=[category_dir / "test" / group for group in ("area", "points")],
            mask_dir=[category_dir / "ground_truth" / group for group in ("area", "points")],
            extensions=(".png",),
            augmentations=augmentations,
            split=split,
        )
        self.category = category
        for column in ("image_path", "mask_path"):
            for path in self.samples[column]:
                if path:
                    validate_path(path, base_dir=root)
