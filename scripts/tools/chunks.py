import struct, sys
from pathlib import Path
NAMES = {1: "CTRL", 2: "PATCH", 3: "TEXTURE", 4: "SKIN", 5: "EXPR", 6: "MATERIAL",
         7: "SPRING", 8: "META", 9: "STENCIL"}
d = Path(sys.argv[1]).read_bytes()
off = 20
print("size_bytes", len(d))
while off + 12 <= len(d):
    ctype, clen = struct.unpack("<II", d[off:off + 8])
    print(f"{NAMES.get(ctype, ctype):8s} {clen:9d} B  (header+crc {clen + 12})")
    off += 12 + clen
