from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from squidpy.read import nanostring


@pytest.mark.parametrize(("folder", "kind"), [("CellComposite", "hires"), ("CellLabels", "segmentation")])
def test_nanostring_skips_images_for_unknown_fovs(tmp_path, folder, kind):
    (tmp_path / "counts.csv").write_text("cell_ID,fov,GeneA\n1,1,3\n")
    (tmp_path / "meta.csv").write_text(
        "cell_ID,fov,CenterX_local_px,CenterY_local_px,CenterX_global_px,CenterY_global_px\n1,1,2,3,4,5\n"
    )
    images = tmp_path / folder
    images.mkdir()
    Image.new("L", (2, 2), color=17).save(images / "slide_F001.png")
    # This file cannot be decoded, but its FOV isn't in the metadata.
    (images / "slide_F002.png").write_bytes(b"")

    adata = nanostring(tmp_path, counts_file="counts.csv", meta_file="meta.csv")

    assert set(adata.uns["spatial"]) == {"1"}
    np.testing.assert_array_equal(adata.uns["spatial"]["1"]["images"][kind], np.full((2, 2), 17))
