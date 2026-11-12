# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ISP-AD datamodule for the official unsupervised image splits.

The Industrial Screen Printing Anomaly Detection dataset provides three imaging
modalities: ``LSM_1``, ``LSM_2``, and ``ASM``. The image directories and anomaly
masks follow the folder format, which is loaded by ``ISPADDataset``.
The supervised HDF5 archives and additional training data are not loaded.

License:
    The dataset is licensed under Creative Commons
    Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).
    https://creativecommons.org/licenses/by-nc-sa/4.0/
    Dataset source: https://doi.org/10.5281/zenodo.14911043

Reference:
    Krassnig, P. J., and Gruber, D. P. (2026).
    ISP-AD: a large-scale real-world dataset for advancing industrial anomaly
    detection with synthetic and real defects. Journal of Intelligent Manufacturing.
    https://doi.org/10.1007/s10845-025-02778-z
"""

from pathlib import Path

from torchvision.transforms.v2 import Transform

from anomalib.data.datamodules.base.image import AnomalibDataModule
from anomalib.data.datasets.image.isp_ad import CATEGORIES, ISPADDataset
from anomalib.data.utils import DownloadInfo, Split, TestSplitMode, ValSplitMode, download_and_extract, validate_path
from anomalib.utils.path import resolve_dataset_root

DOWNLOAD_INFO = DownloadInfo(
    name="ISPAD",
    url="https://zenodo.org/records/14911043/files/unsupervised.zip",
    hashsum="79ccb202c034d972a1e73a55ec286ac1d689766b94eb0ea35f7b61f6c9f8ad3e",
)


class ISPAD(AnomalibDataModule):
    """Load ISP-AD images and pixel-level anomaly masks.

    Args:
        root (Path | str | None): Directory containing the extracted
            ``unsupervised`` directory. Defaults to ``"./datasets/ISPAD"``.
            If ``None``, uses the Anomalib dataset cache.
        category (str): Imaging modality, one of ``LSM_1``, ``LSM_2``, or ``ASM``.
            Defaults to ``"LSM_1"``.
        train_good_reduced (bool): Use the official 500-image ``good_reduced``
            training subset for ``LSM_1``. Other modalities always use ``good``.
            Defaults to ``False``.
        train_batch_size (int): Training batch size. Defaults to ``32``.
        eval_batch_size (int): Evaluation batch size. Defaults to ``32``.
        num_workers (int): Number of data loader workers. Defaults to ``8``.
        train_augmentations (Transform | None): Training augmentations.
            Defaults to ``None``.
        val_augmentations (Transform | None): Validation augmentations.
            Defaults to ``None``.
        test_augmentations (Transform | None): Test augmentations.
            Defaults to ``None``.
        augmentations (Transform | None): Augmentations used when stage-specific
            augmentations are absent. Defaults to ``None``.
        test_split_mode (TestSplitMode | str): Test split strategy.
            Defaults to ``TestSplitMode.FROM_DIR`` to retain the official test set.
        test_split_ratio (float): Fraction held out if a test split is needed.
            Defaults to ``0.2``.
        val_split_mode (ValSplitMode | str): Validation split strategy.
            Defaults to ``ValSplitMode.SAME_AS_TEST`` to retain the official splits.
            ``FROM_DIR`` is unsupported because ISP-AD has no validation directory.
        val_split_ratio (float): Fraction held out when deriving validation data.
            Defaults to ``0.5``.
        seed (int | None): Random seed for derived splits. Defaults to ``None``.

    Example:
        >>> from anomalib.data import ISPAD
        >>> datamodule = ISPAD(root="./datasets/ISPAD", category="LSM_1")
        >>> datamodule.prepare_data()
        >>> datamodule.setup()

    Raises:
        ValueError: If the category is unknown or validation uses ``FROM_DIR``.
    """

    def __init__(
        self,
        root: Path | str | None = "./datasets/ISPAD",
        category: str = "LSM_1",
        train_good_reduced: bool = False,
        train_batch_size: int = 32,
        eval_batch_size: int = 32,
        num_workers: int = 8,
        train_augmentations: Transform | None = None,
        val_augmentations: Transform | None = None,
        test_augmentations: Transform | None = None,
        augmentations: Transform | None = None,
        test_split_mode: TestSplitMode | str = TestSplitMode.FROM_DIR,
        test_split_ratio: float = 0.2,
        val_split_mode: ValSplitMode | str = ValSplitMode.SAME_AS_TEST,
        val_split_ratio: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if category not in CATEGORIES:
            msg = f"Unknown ISP-AD category {category!r}. Available categories: {CATEGORIES}."
            raise ValueError(msg)
        if ValSplitMode(val_split_mode) == ValSplitMode.FROM_DIR:
            msg = "ISP-AD has no validation directory. Use same_as_test or a derived validation split."
            raise ValueError(msg)

        self.root: Path = resolve_dataset_root(root, "ISPAD")
        super().__init__(
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            train_augmentations=train_augmentations,
            val_augmentations=val_augmentations,
            test_augmentations=test_augmentations,
            augmentations=augmentations,
            test_split_mode=test_split_mode,
            test_split_ratio=test_split_ratio,
            val_split_mode=val_split_mode,
            val_split_ratio=val_split_ratio,
            seed=seed,
        )
        self.category = category
        self.train_good_reduced = train_good_reduced

    def _setup(self, _stage: str | None = None) -> None:
        """Load the official train and test splits."""
        self.train_data = ISPADDataset(self.root, self.category, self.train_good_reduced, split=Split.TRAIN)
        self.test_data = ISPADDataset(self.root, self.category, self.train_good_reduced, split=Split.TEST)

    def prepare_data(self) -> None:
        """Download the official unsupervised archive if the modality is missing."""
        category_dir = validate_path(
            self.root / "unsupervised" / self.category,
            base_dir=self.root,
            should_exist=False,
        )
        if not all((category_dir / split).is_dir() for split in ("train", "test", "ground_truth")):
            download_and_extract(self.root, DOWNLOAD_INFO)
