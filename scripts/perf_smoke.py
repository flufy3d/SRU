import argparse
import sys
import time

sys.path.insert(0, ".")
from sru.raster import Camera, look_at
from sru.scenes import teapot, torus
from sru import quantize


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--limit", type=float, default=8.0)
    args = ap.parse_args()

    cam = Camera(width=args.width, height=args.height,
                 view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
    for name, scene in [("torus", torus()), ("teapot", teapot())]:
        t0 = time.time()
        quantize.render_scene(scene, cam, rate=1.0)
        dt = time.time() - t0
        print(f"{name} {dt:.3f}s {args.width}x{args.height}", flush=True)
        if dt >= args.limit:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
