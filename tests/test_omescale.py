import math
import numpy as np
import pytest
import tifffile
from probe_atlas.omescale import parse_ome_scale, read_scale_info

NS = "http://www.openmicroscopy.org/Schemas/OME/2015-01"


def pixels(i, ux, uy, nx, ny, unit="µm", prefix="OME:"):
    return (f'<{prefix}Image ID="Image:{i}" Name="x"><{prefix}Pixels ID="Pixels:{i}" SizeX="{nx}" SizeY="{ny}" '
            f'PhysicalSizeX="{ux}" PhysicalSizeXUnit="{unit}" PhysicalSizeY="{uy}" PhysicalSizeYUnit="{unit}"/></{prefix}Image>')


def doc(*images):
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="no"?><OME xmlns="{NS}" xmlns:OME="{NS}">'
            + "".join(images) + "</OME>")


def test_multi_level_olympus_style():
    xml = doc(pixels(2, 10.400466626417119, 10.402562071696689, 271, 124),
              pixels(0, 0.32501458207553496, 0.32508006474052153, 8695, 3976),
              pixels(1, 0.65002916415106993, 0.65016012948104307, 4347, 1988))
    r = parse_ome_scale(xml)
    assert abs(r["um_per_px"] - 0.325047) < 1e-4
    assert [lv["size_x"] for lv in r["levels"]] == [8695, 4347, 271]
    assert r["xy_mismatch"] < 1e-3


def test_single_level_without_prefix():
    xml = doc(pixels(0, 0.32503165540786022, 0.32505685249436284, 2443, 2822, prefix=""))
    assert abs(parse_ome_scale(xml)["um_per_px"] - 0.325044) < 1e-4


def test_no_physical_size_gives_nan():
    xml = f'<OME xmlns="{NS}"><Image><Pixels SizeX="5" SizeY="5"/></Image></OME>'
    r = parse_ome_scale(xml)
    assert math.isnan(r["um_per_px"]) and r["levels"] == []


def test_nanometres_are_converted():
    r = parse_ome_scale(doc(pixels(0, 325.03, 325.06, 100, 100, unit="nm")))
    assert abs(r["um_per_px"] - 0.32505) < 1e-4


def test_unknown_unit_raises():
    with pytest.raises(ValueError):
        parse_ome_scale(doc(pixels(0, 1, 1, 10, 10, unit="parsec")))


def test_real_ome_tiff_roundtrip(tmp_path):
    img = (np.random.default_rng(0).random((60, 80)) * 65535).astype(np.uint16)
    p = tmp_path / "o.tif"
    tifffile.imwrite(p, img, ome=True, photometric="minisblack",
                     metadata={"axes": "YX", "PhysicalSizeX": 0.325, "PhysicalSizeY": 0.325,
                               "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})
    f = read_scale_info(p)
    assert f["source"] == "ome" and abs(f["um_per_px"] - 0.325) < 1e-6


def test_plain_tiff_returns_none_and_nan(tmp_path):
    p = tmp_path / "plain.tif"
    tifffile.imwrite(p, np.zeros((20, 20), np.uint16))
    f = read_scale_info(p)
    assert f["source"] == "none" and math.isnan(f["um_per_px"])


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_scale_info(tmp_path / "missing.tif")