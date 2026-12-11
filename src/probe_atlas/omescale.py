import math
import xml.etree.ElementTree as ET
from pathlib import Path

import tifffile

_TO_UM = {"µm": 1.0, "um": 1.0, "μm": 1.0, "nm": 1e-3, "mm": 1e3, "cm": 1e4, "m": 1e6, "Å": 1e-4}


def parse_ome_scale(xml: str) -> dict:
    """Parse OME-XML text. Returns {"um_per_px": float or nan, "xy_mismatch": float, "levels": [...]}.

    levels: one dict per <Pixels> entry that has a physical size, finest first:
    {"um_per_px", "size_x", "size_y"}. um_per_px is the mean of X and Y. The first level is the
    full-resolution scan (largest pixel count). xy_mismatch = |X - Y| / mean for that level.
    """
    out = {"um_per_px": math.nan, "xy_mismatch": math.nan, "levels": []}
    if not xml:
        return out
    root = ET.fromstring(xml.encode("utf-8"))
    found = []
    for el in root.iter():
        if el.tag.split("}")[-1] != "Pixels":
            continue
        a = el.attrib
        if "PhysicalSizeX" not in a or "PhysicalSizeY" not in a:
            continue
        ux = a.get("PhysicalSizeXUnit", "µm")
        uy = a.get("PhysicalSizeYUnit", "µm")
        if ux not in _TO_UM or uy not in _TO_UM:
            raise ValueError(f"unknown physical size unit: {ux!r}/{uy!r}")
        sx = float(a["PhysicalSizeX"]) * _TO_UM[ux]
        sy = float(a["PhysicalSizeY"]) * _TO_UM[uy]
        found.append({"um_x": sx, "um_y": sy, "um_per_px": (sx + sy) / 2.0,
                      "size_x": int(a["SizeX"]), "size_y": int(a["SizeY"])})
    if not found:
        return out
    found.sort(key=lambda d: d["size_x"] * d["size_y"], reverse=True)
    first = found[0]
    out["um_per_px"] = first["um_per_px"]
    out["xy_mismatch"] = abs(first["um_x"] - first["um_y"]) / first["um_per_px"]
    out["levels"] = [{"um_per_px": d["um_per_px"], "size_x": d["size_x"], "size_y": d["size_y"]} for d in found]
    return out


def read_scale_info(path: Path) -> dict:
    """Read the physical pixel size from a TIFF's OME metadata.

    Returns {"source": "ome" or "none", "um_per_px", "xy_mismatch", "levels", "model"}.
    source is "none" (um_per_px NaN) when the file has no OME physical size; nothing is guessed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    info = {"source": "none", "um_per_px": math.nan, "xy_mismatch": math.nan, "levels": [], "model": ""}
    if path.suffix.lower() not in (".tif", ".tiff"):
        return info
    with tifffile.TiffFile(path) as t:
        xml = t.ome_metadata if t.is_ome else None
    if not xml:
        return info
    parsed = parse_ome_scale(xml)
    if not parsed["levels"]:
        return info
    info.update(parsed)
    info["source"] = "ome"
    for el in ET.fromstring(xml.encode("utf-8")).iter():
        if el.tag.split("}")[-1] == "Microscope":
            info["model"] = (el.attrib.get("Manufacturer", "") + " " + el.attrib.get("Model", "")).strip()
            break
    return info