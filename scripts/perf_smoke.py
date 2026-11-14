import sys, time
sys.path.insert(0, ".")
from sru.raster import Camera, look_at
from sru.scenes import teapot, torus
from sru import quantize

cam = Camera(width=800, height=600, view=look_at((0.0, 2.2, 4.0), (0, 0, 0)))
for name, scene in [("torus", torus()), ("teapot", teapot())]:
    t0 = time.time()
    frame = quantize.render_scene(scene, cam, rate=1.0)
    dt = time.time() - t0
    print(name, dt, flush=True)
    assert dt < 8.0, (name, dt)
