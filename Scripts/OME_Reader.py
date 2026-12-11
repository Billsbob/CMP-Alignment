import tifffile
import re
from pathlib import Path
p = Path(r"/Users/billsbob/PycharmProjects/CMP-Alignment/Data/raw/8252_11_EAK_20x_03_E.tif")
with tifffile.TiffFile(p) as t:
    xml = t.ome_metadata or ""
for m in re.finditer(r"<OME:Image\b.*?</OME:Image>", xml, flags=re.S):
    block = m.group(0)
    name = re.search(r'Name="([^"]*)"', block)
    px = re.search(r"<OME:Pixels\b[^>]*>", block)
    print("Image:", name.group(1) if name else "?")
    print("  ", px.group(0)[:600] if px else "no Pixels tag")