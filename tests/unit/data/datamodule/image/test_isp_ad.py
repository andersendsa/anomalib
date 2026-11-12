# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ISP-AD folder datamodule."""

from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torchvision.transforms.v2 import Resize

from anomalib.data import ISPAD, ISPADDataset
from anomalib.data.datamodules.image.isp_ad import CATEGORIES, DOWNLOAD_INFO
from anomalib.data.errors import MisMatchError
from anomalib.data.utils import LabelName, ValSplitMode
from anomalib.data.utils.image import read_mask
from tests.helpers.data import DummyImageGenerator
from tests.unit.data.datamodule.base.image import _TestAnomalibImageDatamodule


@pytest.fixture()
def isp_ad_root(tmp_path: Path) -> Path:
    """Generate the official layout, including duplicate filenames across defect groups."""
    generator = DummyImageGenerator(image_shape=(64, 64))
    for category in CATEGORIES:
        root = tmp_path / "unsupervised" / category
        for directory, count in (("train/good", 6), ("test/good", 4)):
            for index in range(count):
                generator.generate_image(LabelName.NORMAL, root / directory / f"{index:03}.png")
        if category == "LSM_1":
            for index in range(4):
                generator.generate_image(LabelName.NORMAL, root / "train/good_reduced" / f"{index:03}.png")
        for group in ("area", "points"):
            for index in range(4):
                generator.generate_image(
                    LabelName.ABNORMAL,
                    root / "test" / group / f"{index:03}.png",
                    root / "ground_truth" / group / f"{index:03}.png",
                )
    return tmp_path


class TestISPAD(_TestAnomalibImageDatamodule):
    """Exercise shared datamodule behavior for every modality and validation strategy."""

    @pytest.fixture(params=CATEGORIES)
    @staticmethod
    def category(request: pytest.FixtureRequest) -> str:
        """Return an official imaging modality."""
        return request.param

    @pytest.fixture(params=[ValSplitMode.SAME_AS_TEST, ValSplitMode.FROM_TEST])
    @staticmethod
    def datamodule(isp_ad_root: Path, category: str, request: pytest.FixtureRequest) -> ISPAD:
        """Create a datamodule backed by generated images and masks."""
        datamodule = ISPAD(
            root=isp_ad_root,
            category=category,
            train_batch_size=4,
            eval_batch_size=4,
            num_workers=0,
            augmentations=Resize((256, 256)),
            val_split_mode=request.param,
            seed=42,
        )
        datamodule.prepare_data()
        datamodule.setup()
        return datamodule

    @pytest.fixture()
    @staticmethod
    def fxt_data_config_path() -> str:
        """Return the public CLI configuration."""
        return "examples/configs/data/isp_ad.yaml"


@pytest.mark.parametrize("category", CATEGORIES)
@pytest.mark.parametrize("reduced", [False, True])
def test_official_splits_and_masks(isp_ad_root: Path, category: str, reduced: bool) -> None:
    """Preserve the official test set and select exactly one normal training directory."""
    datamodule = ISPAD(root=isp_ad_root, category=category, train_good_reduced=reduced, num_workers=0)
    datamodule.setup()
    train_dir = "good_reduced" if category == "LSM_1" and reduced else "good"
    assert len(datamodule.train_data) == (4 if train_dir == "good_reduced" else 6)
    assert len(datamodule.test_data) == 12
    assert datamodule.name == "ISPAD"
    assert datamodule.category == category
    assert datamodule.train_data.category == category
    assert datamodule.train_data.task == "segmentation"
    assert set(datamodule.train_data.samples.label_index) == {LabelName.NORMAL}
    assert {Path(path).parent.name for path in datamodule.train_data.samples.image_path} == {train_dir}
    assert set(datamodule.train_data.samples.mask_path) == {""}
    assert not set(datamodule.train_data.samples.image_path) & set(datamodule.test_data.samples.image_path)
    assert set(datamodule.val_data.samples.image_path) == set(datamodule.test_data.samples.image_path)

    for index, sample in datamodule.test_data.samples.iterrows():
        item = datamodule.test_data[index]
        assert item.image.shape == (3, 64, 64)
        if sample.label_index == LabelName.NORMAL:
            assert sample.mask_path == ""
            assert not item.gt_mask.any()
        else:
            image_path, mask_path = Path(sample.image_path), Path(sample.mask_path)
            assert image_path.name == mask_path.name
            assert image_path.parent.name == mask_path.parent.name
            assert torch.equal(item.gt_mask, read_mask(mask_path, as_tensor=True))


def test_shared_dummy_dataset(make_dummy_dataset: Callable[[str], Path], dataset_path: Path) -> None:
    """The registered format generates data usable by the public dataset class."""
    make_dummy_dataset("isp_ad")
    dataset = ISPADDataset(root=dataset_path / "isp_ad", split="test")
    assert len(dataset) == 15
    assert dataset.task == "segmentation"


@pytest.mark.parametrize("category", ["unknown", "../LSM_1", "/outside/LSM_1"])
def test_invalid_category(category: str, tmp_path: Path) -> None:
    """Reject unknown categories and traversal before constructing paths."""
    with pytest.raises(ValueError, match="Available categories"):
        ISPAD(root=tmp_path, category=category)


def test_no_validation_directory() -> None:
    """Reject a validation strategy unsupported by the official archive."""
    with pytest.raises(ValueError, match="no validation directory"):
        ISPAD(val_split_mode="from_dir")


@pytest.mark.parametrize("existing", [False, True])
def test_download_missing_modality(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool) -> None:
    """Download even if root exists but the selected modality is incomplete."""
    if existing:
        (tmp_path / "unsupervised/LSM_1/train").mkdir(parents=True)
    download = MagicMock()
    monkeypatch.setattr("anomalib.data.datamodules.image.isp_ad.download_and_extract", download)
    ISPAD(root=tmp_path).prepare_data()
    download.assert_called_once_with(tmp_path, DOWNLOAD_INFO)


def test_skip_download(isp_ad_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep an existing dataset untouched."""
    download = MagicMock()
    monkeypatch.setattr("anomalib.data.datamodules.image.isp_ad.download_and_extract", download)
    ISPAD(root=isp_ad_root).prepare_data()
    download.assert_not_called()


def test_missing_mask(isp_ad_root: Path) -> None:
    """Fail during setup rather than silently dropping an unannotated anomaly."""
    (isp_ad_root / "unsupervised/LSM_1/ground_truth/area/000.png").unlink()
    with pytest.raises(ValueError, match=r"value|length"):
        ISPAD(root=isp_ad_root).setup()


def test_mismatched_mask(isp_ad_root: Path) -> None:
    """Reject masks whose filenames do not match their corresponding images."""
    mask = isp_ad_root / "unsupervised/LSM_1/ground_truth/area/000.png"
    mask.rename(mask.with_name("wrong.png"))
    with pytest.raises(MisMatchError, match="Mismatch"):
        ISPAD(root=isp_ad_root).setup()


@pytest.mark.parametrize("directory", ["train/good", "ground_truth/area"])
def test_symlink_outside_root(isp_ad_root: Path, tmp_path: Path, directory: str) -> None:
    """Reject image and mask symlinks that resolve outside the dataset root."""
    path = isp_ad_root / "unsupervised/LSM_1" / directory / "000.png"
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    try:
        path.symlink_to(outside)
    except OSError:
        outside.unlink()
        pytest.skip("Creating symlinks requires additional privileges on this platform")
    try:
        with pytest.raises(ValueError, match="outside the allowed directory"):
            ISPAD(root=isp_ad_root).setup()
    finally:
        outside.unlink()
