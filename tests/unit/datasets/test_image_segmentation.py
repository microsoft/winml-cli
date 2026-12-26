# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Check image and mask selection for offline segmentation calibration."""

from unittest.mock import patch

import numpy as np
import pytest
from datasets import Dataset, Features, Image
from PIL import Image as PILImage

from winml.modelkit.datasets import ImageSegmentationDataset


@pytest.mark.parametrize(
    "column,error", [("mask", "No suitable image column"), ("image", "No mask/annotation column")]
)
def test_single_image_feature_cannot_fill_both_roles(column, error):
    source = Dataset.from_dict(
        {column: [PILImage.new("L", (3, 2))]}, features=Features({column: Image()})
    )
    with (
        patch("winml.modelkit.datasets.image_segmentation.load_dataset", return_value=source),
        patch("transformers.AutoImageProcessor.from_pretrained") as load_processor,
        pytest.raises(ValueError, match=error),
    ):
        ImageSegmentationDataset("offline")
    load_processor.assert_not_called()


@pytest.mark.parametrize(
    "image_col, mask_col, mask_first",
    [("image", "mask", True), ("frame", "classes", False), ("target_photo", "mask", True)],
)
def test_processor_receives_distinct_image_and_mask(image_col, mask_col, mask_first):
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    mask = np.arange(6, dtype=np.uint8).reshape(2, 3)
    columns = {image_col: [PILImage.fromarray(image)], mask_col: [PILImage.fromarray(mask)]}
    if mask_first:
        columns = dict(reversed(columns.items()))
    source = Dataset.from_dict(columns, features=Features({name: Image() for name in columns}))

    def process(*, images, segmentation_maps, **kwargs):
        return {"pixels": np.asarray(images), "classes_out": np.asarray(segmentation_maps)}

    with (
        patch("winml.modelkit.datasets.image_segmentation.load_dataset", return_value=source),
        patch("transformers.AutoImageProcessor.from_pretrained", return_value=process),
    ):
        dataset = ImageSegmentationDataset("offline")

    assert dataset.image_col == image_col
    assert dataset.mask_col == mask_col
    np.testing.assert_array_equal(dataset[0]["pixels"], image)
    np.testing.assert_array_equal(dataset[0]["classes_out"], mask)
