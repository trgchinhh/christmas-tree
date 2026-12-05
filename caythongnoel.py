"""
Voxel Christmas tree - GPU instanced OpenGL renderer.

Install:
    py -m pip install numpy moderngl glfw pygame

Run:
    py caythongnoel.py

Controls:
    F11             Toggle fullscreen
    Left mouse drag Orbit the camera
    Mouse wheel     Zoom
    SPACE           Pause animation
    R               Replay build-up
    M               Pause/resume background music
    ESC             Exit fullscreen / quit
"""
import math
import time
import numpy as np
import glfw
import moderngl
import pygame

W, H = 1000, 800
TREE_H = 2.8
BASE_Y = -1.35
TREE_R = 1.12

# Tên file nhạc nền. Đặt file mp3 cùng thư mục với script này,
# hoặc sửa thành đường dẫn đầy đủ, ví dụ: "D:/ThuGian_Python/nhac_giang_sinh.mp3"
MUSIC_FILE = "nhac_giang_sinh.mp3"
MUSIC_VOLUME = 0.6  # 0.0 - 1.0

# One cube is drawn many times using GPU instancing.
CUBE_VERTICES = np.array([
    # front (+z)
    [-.5,-.5,.5, 0,0,1], [.5,-.5,.5, 0,0,1], [.5,.5,.5, 0,0,1],
    [-.5,-.5,.5, 0,0,1], [.5,.5,.5, 0,0,1], [-.5,.5,.5, 0,0,1],
    # back (-z)
    [.5,-.5,-.5, 0,0,-1], [-.5,-.5,-.5, 0,0,-1], [-.5,.5,-.5, 0,0,-1],
    [.5,-.5,-.5, 0,0,-1], [-.5,.5,-.5, 0,0,-1], [.5,.5,-.5, 0,0,-1],
    # right (+x)
    [.5,-.5,.5, 1,0,0], [.5,-.5,-.5, 1,0,0], [.5,.5,-.5, 1,0,0],
    [.5,-.5,.5, 1,0,0], [.5,.5,-.5, 1,0,0], [.5,.5,.5, 1,0,0],
    # left (-x)
    [-.5,-.5,-.5, -1,0,0], [-.5,-.5,.5, -1,0,0], [-.5,.5,.5, -1,0,0],
    [-.5,-.5,-.5, -1,0,0], [-.5,.5,.5, -1,0,0], [-.5,.5,-.5, -1,0,0],
    # top (+y)
    [-.5,.5,.5, 0,1,0], [.5,.5,.5, 0,1,0], [.5,.5,-.5, 0,1,0],
    [-.5,.5,.5, 0,1,0], [.5,.5,-.5, 0,1,0], [-.5,.5,-.5, 0,1,0],
    # bottom (-y)
    [-.5,-.5,-.5, 0,-1,0], [.5,-.5,-.5, 0,-1,0], [.5,-.5,.5, 0,-1,0],
    [-.5,-.5,-.5, 0,-1,0], [.5,-.5,.5, 0,-1,0], [-.5,-.5,.5, 0,-1,0],
], dtype="f4")


class VoxelScene:
    def __init__(self):
        self.items = []

    def cube(self, pos, size, color, appear=0.0,
             orbit=0.0, phase=0.0, kind=0):
        self.items.append((
            pos[0], pos[1], pos[2],
            size[0], size[1], size[2],
            color[0]/255.0, color[1]/255.0, color[2]/255.0,
            appear, orbit, phase, kind
        ))

    def block_model(self, blocks, center, orbit_radius, phase):
        for pos, size, color in blocks:
            self.cube((center[0]+pos[0], center[1]+pos[1], center[2]+pos[2]),
                      size, color, 5.0, orbit_radius, phase, 1)

    def finish(self):
        return np.asarray(self.items, dtype="f4")


def build_scene():
    rng = np.random.default_rng(2026)
    s = VoxelScene()

    CUBE = 0.03  # fine voxel size for the detailed models

    def shade(color, amount=7):
        return tuple(int(max(0, min(255, c + rng.integers(-amount, amount + 1))))
                     for c in color)

    # ---- Starry night sky -------------------------------------------------
    star_colors = [(120, 155, 225), (205, 222, 255),
                   (255, 224, 150), (255, 255, 255)]
    for _ in range(2000):
        x = rng.uniform(-15.0, 15.0)
        y = 0.3 + 7.5 * rng.random()
        z = rng.uniform(-19.0, -6.0)
        q = rng.choice([.03, .04, .05, .065, .085])
        c = star_colors[int(rng.integers(0, len(star_colors)))]
        s.cube((x, y, z), (q, q, q), c, 0, 0, rng.uniform(0, math.tau), 3)

    # A denser diagonal "milky way" band.
    for _ in range(650):
        x = rng.uniform(-15.0, 15.0)
        y = 2.5 + 0.30 * x + rng.normal(0, 1.0)
        z = rng.uniform(-19.0, -7.0)
        if y < 0.3:
            continue
        q = rng.choice([.02, .028, .036, .045])
        s.cube((x, y, z), (q, q, q), (170, 190, 235), 0, 0,
               rng.uniform(0, math.tau), 3)

    # A handful of larger, bright stars.
    for _ in range(60):
        x = rng.uniform(-13, 13)
        y = rng.uniform(1.0, 6.0)
        z = rng.uniform(-18, -8)
        q = rng.uniform(.08, .12)
        s.cube((x, y, z), (q, q, q), (255, 245, 210), 0, 0,
               rng.uniform(0, math.tau), 3)

    # Gentle crescent moon, fixed in the sky.
    mx, my, mz, mr = -4.4, 3.3, -11.0, 0.62
    mstep = .08
    ext = int(mr / mstep) + 1
    for ix in range(-ext, ext + 1):
        for iy in range(-ext, ext + 1):
            x, y = ix * mstep, iy * mstep
            if math.hypot(x, y) > mr:
                continue
            if math.hypot(x + mr * .55, y - mr * .28) < mr * .85:
                continue
            s.cube((mx + x, my + y, mz),
                   (mstep * .92, mstep * .92, .10),
                   (232, 238, 250), 0, 0, 0, 5)

    # ---- Smooth green grass field ----------------------------------------
    GY = BASE_Y - .04  # top surface of the lawn
    # Endless lawn: a grid of flat tiles whose far end the shader fades into
    # the night sky, so the field never shows a visible edge.
    ground_col = (52, 132, 54)
    tile = 8.0
    gx = -76.0
    while gx <= 76.0:
        gz = -90.0
        while gz <= 44.0:
            s.cube((gx, BASE_Y - .09, gz), (tile, .10, tile),
                   ground_col, 0.0, 0, 0, 7)
            gz += tile
        gx += tile
    # Wide, flat colour patches give a natural mottled lawn without bumps.
    patch_greens = [(46, 122, 50), (60, 142, 58), (50, 128, 52),
                    (66, 150, 62), (44, 116, 48), (56, 136, 56)]
    for _ in range(150):
        a = rng.random() * math.tau
        r = 8.0 * math.sqrt(rng.random())
        x, z = r * math.cos(a), r * math.sin(a)
        w = rng.uniform(.7, 2.4)
        d = rng.uniform(.7, 2.4)
        col = patch_greens[int(rng.integers(0, len(patch_greens)))]
        y = BASE_Y - .05 + rng.uniform(0.0, .02)
        s.cube((x, y, z), (w, .06, d), col, 0.0)
    # Dense little grass tufts for a more believable lawn.
    tuft_greens = [(38, 108, 44), (48, 128, 52), (30, 96, 40), (58, 138, 58)]
    for _ in range(520):
        a = rng.random() * math.tau
        r = rng.uniform(1.5, 8.5)
        x, z = r * math.cos(a), r * math.sin(a)
        h = rng.uniform(.03, .12)
        col = tuft_greens[int(rng.integers(0, len(tuft_greens)))]
        s.cube((x, GY + h * .5, z), (.024, h, .024), col, .15)
    # Tiny wild flowers scattered among the grass.
    flower_cols = [(250, 246, 230), (255, 224, 120),
                   (240, 150, 190), (190, 170, 240)]
    for _ in range(220):
        a = rng.random() * math.tau
        r = rng.uniform(1.6, 8.5)
        x, z = r * math.cos(a), r * math.sin(a)
        fh = rng.uniform(.06, .13)
        col = flower_cols[int(rng.integers(0, len(flower_cols)))]
        s.cube((x, GY + fh * .5, z), (.016, fh, .016), (54, 124, 50), .8)
        s.cube((x, GY + fh, z), (.036, .036, .036), col, .8)
    # A few rounded bushes.
    for _ in range(34):
        a = rng.random() * math.tau
        r = rng.uniform(2.2, 7.4)
        x, z = r * math.cos(a), r * math.sin(a)
        s.cube((x, GY + .09, z), (.16, .18, .16), (34, 120, 50), .9)
        s.cube((x, GY + .19, z), (.10, .06, .10), (46, 140, 58), .9)

    # ---- Trunk ------------------------------------------------------------
    for iy in range(4):
        for ix in range(-1, 2):
            for iz in range(-1, 2):
                s.cube((ix * .105, BASE_Y + iy * .105 + .02, iz * .105),
                       (.105, .105, .105), shade((105, 65, 35), 6), .15)

    # ---- Tree canopy (smooth, snow-dusted) --------------------------------
    def tree_radius(h):
        tier = .5 + .5 * math.cos(h * math.tau * 4.5)
        return TREE_R * (1.0 - h) ** 1.05 * (.82 + .18 * tier)

    layers = 36
    step = .092
    for layer in range(layers):
        h = layer / (layers - 1)
        y = BASE_Y + .14 + h * (TREE_H - .16)
        radius = max(.06, tree_radius(h))
        extent = int(radius / step)
        for ix in range(-extent, extent + 1):
            for iz in range(-extent, extent + 1):
                x, z = ix * step, iz * step
                rr = math.hypot(x, z)
                if rr > radius:
                    continue
                n = rng.random()
                g = int(120 + 45 * h + (18 if rr > radius * .72 else -16))
                g = max(70, min(178, g))
                if n < .10:
                    color = (20, 92, 40)
                elif n < .24:
                    color = (34, 138, 52)
                else:
                    color = (24, g, 44)
                # dusting of snow on the outer branches
                if rr > radius * .80 and rng.random() < .16:
                    color = (214, 232, 246)
                s.cube((x, y, z), (step * 1.02, .12, step * 1.02), color,
                       .35 + h * 2.4)

    # ---- Red bead garland -------------------------------------------------
    for i in range(220):
        h = .04 + i / 220 * .90
        a = h * 6.5 * math.tau
        r = tree_radius(h) * 1.02
        s.cube((r * math.cos(a), BASE_Y + .14 + h * (TREE_H - .16),
                r * math.sin(a)), (.06, .06, .06), (196, 30, 36),
               2.9 + h * 2.2)

    # ---- Warm fairy lights ------------------------------------------------
    light_cols = [(255, 214, 110), (255, 236, 170),
                  (255, 190, 90), (180, 220, 255)]
    for i in range(150):
        h = .06 + i / 150 * .86
        a = h * 5.0 * math.tau + 1.9
        r = tree_radius(h) * 1.05
        ph = rng.uniform(0, math.tau)
        col = light_cols[int(rng.integers(0, len(light_cols)))]
        s.cube((r * math.cos(a), BASE_Y + .14 + h * (TREE_H - .16),
                r * math.sin(a)), (.045, .045, .045), col,
               3.0 + h * 2.0, 0, ph, 4)

    # ---- Ornaments --------------------------------------------------------
    ornament_colors = [(238, 52, 52), (255, 206, 64), (58, 132, 244),
                       (255, 120, 172), (255, 142, 40), (168, 90, 232),
                       (245, 245, 245), (60, 200, 160)]
    for i in range(34):
        h = rng.uniform(.08, .90)
        a = rng.uniform(0, math.tau)
        r = tree_radius(h) * (.90 + rng.uniform(0, .06))
        rad = rng.uniform(.07, .13)
        c = (r * math.cos(a), BASE_Y + .14 + h * (TREE_H - .16),
             r * math.sin(a))
        col = ornament_colors[i % len(ornament_colors)]
        s.cube(c, (rad, rad, rad), col, 3.9 + i * .03)
        # tiny gold hanger
        s.cube((c[0], c[1] + rad * .62, c[2]),
               (rad * .3, rad * .32, rad * .3), (255, 210, 90),
               3.9 + i * .03)

    # ---- Five-point star topper ------------------------------------------
    star_y = BASE_Y + TREE_H + .18

    def star_bound(ang):
        sector = math.tau / 5.0
        t = ang % sector
        if t > sector * .5:
            t = sector - t
        ri = .42
        bx = ri * math.cos(sector * .5)
        by = ri * math.sin(sector * .5)
        den = math.cos(t) * by - math.sin(t) * (bx - 1.0)
        if abs(den) < 1e-6:
            return 1.0
        return by / den

    sstep = .042
    SR = .22
    sext = int(SR / sstep) + 1
    for ix in range(-sext, sext + 1):
        for iy in range(-sext, sext + 1):
            x, y = ix * sstep, iy * sstep
            rr = math.hypot(x, y)
            ang = math.atan2(y, x) - math.pi / 2
            if rr > star_bound(ang) * SR:
                continue
            col = (255, 250, 205) if rr < SR * .45 else (255, 214, 85)
            s.cube((x, star_y + y, 0), (sstep, sstep, sstep * .8),
                   col, 4.0, 0, rng.uniform(0, math.tau), 4)
            s.cube((0, star_y + y, x), (sstep * .8, sstep, sstep),
                   col, 4.1, 0, rng.uniform(0, math.tau), 4)
    s.cube((0, star_y, 0), (.14, .14, .14), (255, 252, 220), 4.0, 0, 0, 4)

    # ---- Gift boxes -------------------------------------------------------
    gifts = [
        (-.95, BASE_Y + .15, .65, (.42, .35, .38), (160, 90, 205), (255, 210, 75)),
        (.88, BASE_Y + .15, .65, (.38, .32, .36), (45, 115, 220), (235, 50, 55)),
        (.0, BASE_Y + .15, -.95, (.46, .38, .40), (210, 55, 55), (255, 215, 75)),
        (1.0, BASE_Y + .14, -.3, (.34, .29, .34), (55, 155, 85), (255, 215, 75)),
    ]
    for x, y, z, size, boxc, ribc in gifts:
        sx, sy, sz = size
        nx, ny, nz = max(2, int(sx / .11)), max(2, int(sy / .11)), max(2, int(sz / .11))
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    px = x + (ix - (nx - 1) / 2) * .105
                    py = y + (iy - (ny - 1) / 2) * .105
                    pz = z + (iz - (nz - 1) / 2) * .105
                    is_ribbon = ix == nx // 2 or iz == nz // 2
                    s.cube((px, py, pz), (.105, .105, .105),
                           ribc if is_ribbon else boxc, 5.0)

    # ---- European Christmas village --------------------------------------
    def vblock(cx, cz, rot, lx, ly, lz, sx, sy, sz, color,
               kind=0, appear=2.0, phase=0.0, jitter=4):
        q = int(round(rot / (math.pi / 2))) % 4
        if q == 0:
            ox, oz = lx, lz
        elif q == 1:
            ox, oz = -lz, lx
        elif q == 2:
            ox, oz = -lx, -lz
        else:
            ox, oz = lz, -lx
        if q % 2 == 1:
            sx, sz = sz, sx
        s.cube((cx + ox, GY + ly, cz + oz), (sx, sy, sz),
               shade(color, jitter), appear, 0, phase, kind)

    def gable_roof(cx, cz, rot, w, d, base_ly, roof, appear):
        n = 5
        rh = max(.24, d * .62)
        sy = rh / n
        for i in range(n):
            t = i / (n - 1)
            zsize = (d + .16) * (1.0 - .84 * t)
            col = (232, 238, 246) if i >= n - 2 else roof
            vblock(cx, cz, rot, 0, base_ly + (i + .5) * sy, 0,
                   w + .16, sy * 1.02, zsize, col,
                   appear=appear, jitter=3)

    wall_palette = [(238, 232, 216), (244, 238, 224), (228, 214, 196),
                    (222, 226, 232), (240, 220, 210), (232, 228, 200)]
    roof_palette = [(150, 52, 46), (120, 44, 40), (92, 70, 62),
                    (70, 78, 96), (96, 60, 52), (60, 92, 70)]

    def house(cx, cz, rot, w, d, h, wall, roof, appear):
        vblock(cx, cz, rot, 0, h * .5, 0, w, h, d, wall, appear=appear)
        vblock(cx, cz, rot, 0, .05, 0, w * 1.04, .10, d * 1.04,
               (112, 112, 122), appear=appear)
        gable_roof(cx, cz, rot, w, d, h, roof, appear)
        # door on the front face
        vblock(cx, cz, rot, 0, .17, d * .5 + .012, .14, .30, .035,
               (92, 60, 38), appear=appear)
        # glowing windows front and back
        for sx_ in (-1, 1):
            vblock(cx, cz, rot, sx_ * w * .27, h * .60, d * .5 + .012,
                   .115, .15, .03, (255, 214, 130), kind=6,
                   appear=appear, phase=rng.uniform(0, math.tau), jitter=0)
            vblock(cx, cz, rot, sx_ * w * .27, h * .60, -d * .5 - .012,
                   .115, .15, .03, (255, 214, 130), kind=6,
                   appear=appear, phase=rng.uniform(0, math.tau), jitter=0)
        # chimney poking above the ridge, capped with snow
        vblock(cx, cz, rot, w * .28, h + .30, d * .18,
               .10, .46, .10, (120, 78, 62), appear=appear)
        vblock(cx, cz, rot, w * .28, h + .53, d * .18,
               .12, .04, .12, (236, 240, 248), appear=appear, jitter=1)

    def church(cx, cz, rot, appear):
        wall = (236, 232, 220)
        roof = (64, 72, 96)
        w, d, h = 1.05, .72, .85
        vblock(cx, cz, rot, 0, h * .5, 0, w, h, d, wall, appear=appear)
        vblock(cx, cz, rot, 0, .05, 0, w * 1.03, .10, d * 1.03,
               (118, 118, 128), appear=appear)
        gable_roof(cx, cz, rot, w, d, h, roof, appear)
        # tall lit windows
        for sx_ in (-1, 1):
            for sz_ in (-1, 1):
                vblock(cx, cz, rot, sx_ * w * .30, h * .55,
                       sz_ * (d * .5 + .012), .12, .34, .03,
                       (255, 210, 120), kind=6, appear=appear,
                       phase=rng.uniform(0, math.tau), jitter=0)
        # rose window on the front gable
        vblock(cx, cz, rot, 0, h * .78, d * .5 + .02, .18, .18, .035,
               (255, 205, 120), kind=6, appear=appear, jitter=0)
        # bell tower at one end
        tx = -w * .5
        tw = .28
        th = h + .95
        vblock(cx, cz, rot, tx, th * .5, 0, tw, th, tw, wall,
               appear=appear)
        vblock(cx, cz, rot, tx, .06, 0, tw * 1.08, .12, tw * 1.08,
               (118, 118, 128), appear=appear)
        for sx_ in (-1, 1):
            for sz_ in (-1, 1):
                vblock(cx, cz, rot, tx + sx_ * tw * .5, th - .22,
                       sz_ * tw * .5, .09, .18, .03,
                       (255, 214, 130), kind=6, appear=appear, jitter=0)
        # steeple
        st_n = 5
        st_h = .5
        for i in range(st_n):
            t = i / (st_n - 1)
            ss = tw * (1.0 - .8 * t) + .02
            col = (232, 238, 246) if i >= st_n - 2 else roof
            vblock(cx, cz, rot, tx, th + (i + .5) * (st_h / st_n), 0,
                   ss, (st_h / st_n) * 1.02, ss, col,
                   appear=appear, jitter=3)
        # golden cross
        top = th + st_h + .04
        vblock(cx, cz, rot, tx, top + .10, 0, .035, .26, .035,
               (248, 216, 120), kind=6, appear=appear, jitter=0)
        vblock(cx, cz, rot, tx, top + .15, 0, .17, .035, .035,
               (248, 216, 120), kind=6, appear=appear, jitter=0)

    def mini_tree(cx, cz, scale, appear):
        vblock(cx, cz, 0.0, 0, .10 * scale, 0,
               .06 * scale, .20 * scale, .06 * scale,
               (96, 62, 36), appear=appear)
        tiers = 4
        sy = .22 * scale
        top_ly = .16 * scale
        for i in range(tiers):
            t = i / (tiers - 1)
            ww = (.34 * scale) * (1.0 - .72 * t) + .04
            ly = .16 * scale + i * sy * .78 + sy * .5
            top_ly = ly
            col = (34, 130, 58) if i == tiers - 1 else (30, 116, 52)
            vblock(cx, cz, 0.0, 0, ly, 0, ww, sy, ww, col,
                   appear=appear, jitter=6)
        vblock(cx, cz, 0.0, 0, top_ly + sy * .5 + .02, 0,
               .16 * scale, .03, .16 * scale,
               (226, 236, 246), appear=appear, jitter=1)

    def lamp(cx, cz, appear):
        vblock(cx, cz, 0.0, 0, .32, 0, .028, .64, .028,
               (44, 44, 50), appear=appear, jitter=2)
        vblock(cx, cz, 0.0, 0, .66, 0, .075, .10, .075,
               (255, 206, 120), kind=6, appear=appear, jitter=0)
        vblock(cx, cz, 0.0, 0, .72, 0, .11, .03, .11,
               (60, 58, 64), appear=appear, jitter=2)

    # Landmark churches
    church(5.7 * math.cos(.7), 5.7 * math.sin(.7), math.pi / 2,
           1.8 + rng.uniform(0, .4))
    church(5.5 * math.cos(3.7), 5.5 * math.sin(3.7), -math.pi / 2,
           1.8 + rng.uniform(0, .4))
    church(6.1 * math.cos(2.15), 6.1 * math.sin(2.15), math.pi,
           1.7 + rng.uniform(0, .3))

    # Rings of cosy cottages spreading out towards the horizon
    house_rings = ((24, 3.8, 5.2), (22, 6.3, 7.8),
                   (30, 8.6, 10.6), (40, 11.6, 14.0),
                   (50, 15.0, 18.0), (58, 19.0, 23.0),
                   (64, 24.0, 29.0))
    for ring, (n_houses, r_lo, r_hi) in enumerate(house_rings):
        jr = .3 if ring < 2 else .16
        for i in range(n_houses):
            a = ((i + rng.uniform(-jr, jr) + ring * .5) / n_houses
                 * math.tau)
            r = rng.uniform(r_lo, r_hi)
            cx, cz = r * math.cos(a), r * math.sin(a)
            rot = (math.pi / 2) * int(rng.integers(0, 4))
            w = rng.uniform(.46, .82)
            d = rng.uniform(.42, .72)
            h = rng.uniform(.42, .82)
            wall = wall_palette[int(rng.integers(0, len(wall_palette)))]
            roof = roof_palette[int(rng.integers(0, len(roof_palette)))]
            house(cx, cz, rot, w, d, h, wall, roof,
                  1.6 + rng.uniform(0, 1.8))

    # Evergreen trees tucked between the houses
    for _ in range(32):
        a = rng.uniform(0, math.tau)
        r = rng.uniform(3.4, 8.2)
        mini_tree(r * math.cos(a), r * math.sin(a),
                  rng.uniform(.7, 1.35), 1.4 + rng.uniform(0, 1.6))

    # Scattered trees out in the wider valley
    for _ in range(55):
        a = rng.uniform(0, math.tau)
        r = rng.uniform(9.0, 28.0)
        mini_tree(r * math.cos(a), r * math.sin(a),
                  rng.uniform(.8, 1.5), 1.6 + rng.uniform(0, 1.5))

    # A ring of warm street lamps
    for i in range(18):
        a = (i + .5) / 18 * math.tau
        r = rng.uniform(3.25, 3.7)
        lamp(r * math.cos(a), r * math.sin(a), 1.2 + rng.uniform(0, .8))

    # ---- Patchy snow streaks and snowmen on the lawn --------------------
    def snow_ball(cx, cy, cz, r, color, appear, step=.035):
        n = int(math.ceil(r / step))
        for ix in range(-n, n + 1):
            px = cx + ix * step
            fx = ((px - cx) / r) ** 2
            if fx > 1.0:
                continue
            for iy in range(-n, n + 1):
                py = cy + iy * step
                fy = ((py - cy) / r) ** 2
                if fx + fy > 1.0:
                    continue
                for iz in range(-n, n + 1):
                    pz = cz + iz * step
                    if fx + fy + ((pz - cz) / r) ** 2 > 1.0:
                        continue
                    s.cube((px, py, pz), (step, step, step),
                           shade(color, 3), appear)

    def snow_drift(cx, cz, length, width, height, angle, appear):
        ca, sa = math.cos(angle), math.sin(angle)
        ph1 = rng.uniform(0, math.tau)
        ph2 = rng.uniform(0, math.tau)
        cell = .12
        hx, hz = length * .5, width * .5
        nx = int(math.ceil(hx / cell))
        nz = int(math.ceil(hz / cell))
        for ix in range(-nx, nx + 1):
            lx = ix * cell
            for iz in range(-nz, nz + 1):
                lz = iz * cell
                e = (lx / hx) ** 2 + (lz / hz) ** 2
                if e >= 1.0:
                    continue
                base = 1.0 - e
                lump = .70 + .30 * (0.5 + 0.5 * math.sin(lx * 7.0 + ph1)
                                    * math.cos(lz * 5.3 + ph2))
                h = height * (base ** .5) * lump
                layers = int(round(h / cell))
                if layers < 1:
                    continue
                px = cx + ca * lx - sa * lz
                pz = cz + sa * lx + ca * lz
                for k in range(layers):
                    s.cube((px, GY + cell * (k + .5), pz),
                           (cell, cell, cell),
                           shade((236, 241, 250), 4), appear)

    snow_spots = [
        (2.4, -0.7, 1.7, .85, .34), (3.1, 1.9, 2.2, .95, .42),
        (4.2, -2.2, 1.9, .75, .30), (2.2, 2.6, 1.3, .60, .28),
        (5.4, 0.4, 2.4, .90, .40), (3.6, -3.4, 1.6, .70, .30),
        (6.2, 2.5, 2.2, 1.00, .44), (4.8, -4.8, 2.0, .85, .36),
        (7.0, -1.0, 2.5, .95, .40), (5.0, 5.0, 1.9, .80, .34),
    ]
    for r, a, ln, wd, ht in snow_spots:
        snow_drift(r * math.cos(a), r * math.sin(a), ln, wd, ht,
                   a + math.pi * .5 + rng.uniform(-.5, .5),
                   .55 + rng.uniform(0, .25))

    # A handful of heaped drifts for shape.
    for _ in range(12):
        a = rng.uniform(0, math.tau)
        r = rng.uniform(2.0, 8.4)
        maxln = max(.8, min(2.6, (r - 1.4) * 2.0))
        ln = rng.uniform(.8, maxln)
        wd = rng.uniform(.45, 1.15)
        ht = rng.uniform(.16, .42)
        snow_drift(r * math.cos(a), r * math.sin(a), ln, wd, ht,
                   rng.uniform(0, math.tau), .55 + rng.uniform(0, .3))

    # Thin dusting spread evenly across the whole lawn.
    dstep = .5
    dspan = 15.0
    dgrid = int(dspan / dstep)
    for gx in range(-dgrid, dgrid + 1):
        for gz in range(-dgrid, dgrid + 1):
            px = gx * dstep + rng.uniform(-.18, .18)
            pz = gz * dstep + rng.uniform(-.18, .18)
            rr = math.hypot(px, pz)
            if rr < 1.45 or rr > dspan:
                continue
            if rng.random() > (.85 if rr < 9.5 else .55):
                continue
            scl = 1.0 if rr < 10.0 else .8
            sw = rng.uniform(.18, .34) * scl
            sd = rng.uniform(.18, .34) * scl
            ap = .6 + rng.uniform(0, .35)
            s.cube((px, GY + .03, pz), (sw, .045, sd),
                   shade((238, 243, 252), 5), ap)
            if rng.random() < .16:
                s.cube((px, GY + .075, pz), (sw * .8, .045, sd * .8),
                       shade((242, 246, 253), 4), ap)

    # Coarser dusting reaching out towards the foggy horizon.
    ostep = 1.1
    ospan = 30.0
    ogrid = int(ospan / ostep)
    for gx in range(-ogrid, ogrid + 1):
        for gz in range(-ogrid, ogrid + 1):
            px = gx * ostep + rng.uniform(-.4, .4)
            pz = gz * ostep + rng.uniform(-.4, .4)
            rr = math.hypot(px, pz)
            if rr < 15.0 or rr > ospan or rng.random() > .6:
                continue
            sw = rng.uniform(.35, .72)
            sd = rng.uniform(.35, .72)
            s.cube((px, GY + .03, pz), (sw, .045, sd),
                   shade((238, 243, 252), 5), .6 + rng.uniform(0, .35))

    def snowman(cx, cz, sc, face, appear):
        rb, rm, rh = .105 * sc, .078 * sc, .058 * sc
        yb = GY + rb
        ym = yb + rb + rm - .02 * sc
        yh = ym + rm + rh - .015 * sc
        snow = (238, 243, 252)
        snow_ball(cx, yb, cz, rb, snow, appear)
        snow_ball(cx, ym, cz, rm, snow, appear)
        snow_ball(cx, yh, cz, rh, snow, appear)
        fx, fz = math.cos(face), math.sin(face)
        # Eyes
        for sgn in (-1, 1):
            s.cube((cx + fx * rh * .8 - fz * rh * .30 * sgn,
                    yh + rh * .20,
                    cz + fz * rh * .8 + fx * rh * .30 * sgn),
                   (.016, .016, .016), (32, 32, 38), appear)
        # Carrot nose
        for k in range(4):
            d = rh * .85 + k * rh * .38
            sz = (.020 - k * .003) * sc
            s.cube((cx + fx * d, yh + rh * .02 - k * .004 * sc,
                    cz + fz * d), (sz, sz, sz),
                   (242, 132, 40), appear)
        # Buttons
        for k in range(3):
            s.cube((cx + fx * rm * .86,
                    ym + (k - 1) * rm * .36,
                    cz + fz * rm * .86),
                   (.018 * sc, .018 * sc, .018 * sc),
                   (40, 40, 48), appear)
        # Twig arms
        for sgn in (-1, 1):
            for k in range(4):
                t = k / 3.0
                ax = cx - fz * sgn * (rm * .85 + t * rm * .85)
                az = cz + fx * sgn * (rm * .85 + t * rm * .85)
                ay = ym + rm * .10 + t * rm * .75
                s.cube((ax, ay, az),
                       (.018 * sc, .018 * sc, .018 * sc),
                       (104, 68, 42), appear)

    snowmen = [(2.5, .5, 1.0, 2.1), (3.0, 3.4, .92, 0.4),
               (2.3, 4.4, 1.05, 4.2), (2.8, 1.9, .95, 5.3),
               (2.1, 5.7, .88, 3.0)]
    for r, a, sc, face in snowmen:
        cx, cz = r * math.cos(a), r * math.sin(a)
        snow_drift(cx, cz, .95 * sc, .95 * sc, .14 * sc, face, 1.0)
        snowman(cx, cz, sc, face, 1.1)

    # ---- Santa's sleigh, reindeer and a detailed jolly Santa -------------
    blocks = []

    def B(pos, size, color):
        blocks.append((pos, size, color))

    def ellipsoid(cx, cy, cz, rx, ry, rz, color, step=CUBE,
                  keep=None, jitter=7, inner=.72):
        nx = int(math.ceil(rx / step))
        ny = int(math.ceil(ry / step))
        nz = int(math.ceil(rz / step))
        for ix in range(-nx, nx + 1):
            px = cx + ix * step
            fx = ((px - cx) / rx) ** 2
            if fx > 1.0:
                continue
            for iy in range(-ny, ny + 1):
                py = cy + iy * step
                fy = ((py - cy) / ry) ** 2
                if fx + fy > 1.0:
                    continue
                for iz in range(-nz, nz + 1):
                    pz = cz + iz * step
                    rz2 = ((pz - cz) / rz) ** 2
                    r2 = fx + fy + rz2
                    if r2 > 1.0:
                        continue
                    if inner is not None and r2 < inner * inner:
                        continue
                    if keep is not None and not keep(px, py, pz):
                        continue
                    B((px, py, pz), (step, step, step), shade(color, jitter))

    def box(cx, cy, cz, sx, sy, sz, color, jitter=6):
        B((cx, cy, cz), (sx, sy, sz), shade(color, jitter))

    def limb(p0, p1, r0, r1, color, step=CUBE, jitter=6):
        x0, y0, z0 = p0
        x1, y1, z1 = p1
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        seg2 = dx * dx + dy * dy + dz * dz
        if seg2 < 1e-9:
            return
        rmax = max(r0, r1)
        xmin, xmax = min(x0, x1) - rmax, max(x0, x1) + rmax
        ymin, ymax = min(y0, y1) - rmax, max(y0, y1) + rmax
        zmin, zmax = min(z0, z1) - rmax, max(z0, z1) + rmax
        for ix in range(int(math.floor(xmin / step)), int(math.ceil(xmax / step)) + 1):
            px = ix * step
            for iy in range(int(math.floor(ymin / step)), int(math.ceil(ymax / step)) + 1):
                py = iy * step
                for iz in range(int(math.floor(zmin / step)), int(math.ceil(zmax / step)) + 1):
                    pz = iz * step
                    t = ((px - x0) * dx + (py - y0) * dy + (pz - z0) * dz) / seg2
                    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                    qx, qy, qz = x0 + dx * t, y0 + dy * t, z0 + dz * t
                    if ((px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2
                            > (r0 + (r1 - r0) * t) ** 2):
                        continue
                    B((px, py, pz), (step, step, step), shade(color, jitter))

    RED = (188, 28, 40)
    RED_D = (150, 20, 32)
    GOLD = (248, 190, 60)
    WOOD = (128, 80, 44)
    FUR = (245, 244, 236)
    SKIN = (236, 176, 128)
    BLACK = (38, 32, 30)

    # Sleigh body
    box(-0.62, 0.05, 0.0, 0.74, 0.10, 0.46, RED)
    box(-0.62, 0.115, 0.0, 0.70, 0.035, 0.42, GOLD)
    for zc in (-0.225, 0.225):
        box(-0.62, 0.10, zc, 0.74, 0.16, 0.05, RED_D)
        box(-0.62, 0.185, zc, 0.78, 0.03, 0.06, GOLD)
    box(-0.965, 0.20, 0.0, 0.07, 0.30, 0.48, RED)
    box(-0.965, 0.355, 0.0, 0.09, 0.035, 0.52, GOLD)
    box(-0.26, 0.17, 0.0, 0.05, 0.20, 0.44, RED)
    box(-0.26, 0.275, 0.0, 0.075, 0.035, 0.46, GOLD)
    # Seat cushion under Santa
    box(-0.66, 0.145, 0.0, 0.34, 0.035, 0.36, (215, 40, 50))

    # Curved runners and supports
    runner = [(-1.02, -0.20), (-0.70, -0.225), (0.25, -0.225),
              (0.60, -0.20), (0.80, -0.11), (0.90, 0.04)]
    for zc in (-0.27, 0.27):
        for i in range(len(runner) - 1):
            limb((runner[i][0], runner[i][1], zc),
                 (runner[i + 1][0], runner[i + 1][1], zc),
                 0.024, 0.024, (232, 196, 96), step=.028)
        for x in (-0.85, -0.35, 0.42):
            box(x, -0.105, zc, 0.028, 0.20, 0.028, GOLD, jitter=4)

    # ---- Santa (local coords: +x forward, +y up) -------------------------
    SX, SY = -0.66, 0.14

    def se(x, y, z, rx, ry, rz, color, **kw):
        ellipsoid(SX + x, SY + y, z, rx, ry, rz, color, **kw)

    def sb(x, y, z, sx, sy, sz, color, **kw):
        box(SX + x, SY + y, z, sx, sy, sz, color, **kw)

    def sl(p0, p1, r0, r1, color, **kw):
        limb((SX + p0[0], SY + p0[1], p0[2]),
             (SX + p1[0], SY + p1[1], p1[2]), r0, r1, color, **kw)

    # Legs and rounded boots
    for zc in (-0.105, 0.105):
        sl((-0.02, 0.10, zc), (0.14, 0.02, zc * 1.15), 0.075, 0.062, RED)
        se(0.20, -0.005, zc * 1.15, 0.11, 0.06, 0.065, BLACK, inner=None)
        sb(0.285, -0.01, zc * 1.15, 0.06, 0.05, 0.13, BLACK)

    # Round belly and chest
    se(0.015, 0.21, 0.0, 0.195, 0.205, 0.225, RED)
    se(0.0, 0.33, 0.0, 0.155, 0.13, 0.185, RED)

    # White coat hem and collar
    se(0.015, 0.02, 0.0, 0.19, 0.045, 0.22, FUR, inner=None)
    se(0.0, 0.395, 0.0, 0.15, 0.045, 0.18, FUR, inner=.4)

    # Belt, buckle and front fur strip
    se(0.015, 0.10, 0.0, 0.205, 0.05, 0.238, BLACK, inner=None, jitter=3)
    sb(0.205, 0.10, 0.0, 0.03, 0.075, 0.085, GOLD)
    sb(0.218, 0.10, 0.0, 0.014, 0.04, 0.05, (120, 80, 25))
    for i in range(7):
        sb(0.185 - i * 0.004, 0.14 + i * 0.035, 0.0,
           0.03, 0.045, 0.075, FUR)

    # Head, ears and face
    se(0.02, 0.50, 0.0, 0.115, 0.115, 0.105, SKIN, inner=None)
    for zc in (-0.11, 0.11):
        se(0.0, 0.49, zc, 0.04, 0.05, 0.035, SKIN, inner=None)
    se(0.132, 0.495, 0.0, 0.036, 0.033, 0.033, (228, 148, 118), inner=None)
    for zc in (-0.048, 0.048):
        sb(0.115, 0.535, zc, 0.022, 0.028, 0.024, (35, 30, 28), jitter=2)
        sb(0.128, 0.545, zc, 0.01, 0.012, 0.012, (250, 250, 250), jitter=0)
    for zc in (-0.052, 0.052):
        sb(0.112, 0.568, zc, 0.025, 0.018, 0.045, FUR, jitter=3)
    for zc in (-0.075, 0.075):
        se(0.108, 0.462, zc, 0.03, 0.025, 0.028,
           (238, 150, 138), inner=None)

    # Layered beard (kept away from the face) + moustache
    beard_keep = lambda px, py, pz: not ((px - SX) > 0.065 and (py - SY) > 0.455)
    ellipsoid(SX + 0.05, SY + 0.40, 0.0, 0.135, 0.115, 0.125, FUR,
              inner=None, keep=beard_keep, jitter=4)
    for zc in (-0.045, 0.045):
        sb(0.135, 0.47, zc, 0.03, 0.03, 0.05, FUR, jitter=3)

    # Hat: fur brim, leaning cone, pom-pom
    se(0.01, 0.585, 0.0, 0.128, 0.038, 0.118, FUR, inner=None)
    for i in range(10):
        t = i / 9.0
        hy = 0.60 + t * 0.145
        hx = 0.01 - 0.06 * t
        rr = 0.115 * (1.0 - t) ** 0.85 + 0.012
        se(hx, hy, 0.0, rr, 0.022, rr * 0.96, RED, inner=None, jitter=5)
    se(0.01 - 0.06, 0.60 + 0.145 + 0.02, 0.0,
       0.042, 0.042, 0.042, FUR, inner=None)

    # Arms reaching forward to the reins
    for zc in (-1, 1):
        zz = 0.165 * zc
        sl((0.0, 0.36, zz), (0.10, 0.30, zz * 1.25), 0.062, 0.052, RED)
        sl((0.10, 0.30, zz * 1.25), (0.19, 0.255, zz), 0.052, 0.048, RED)
        se(0.195, 0.255, zz, 0.055, 0.05, 0.055, FUR, inner=None)
        se(0.235, 0.245, zz * 0.95, 0.05, 0.045, 0.05, BLACK, inner=None)
        limb((SX + 0.25, SY + 0.245, zz * 0.95),
             (0.86, 0.50, zc * 0.16), 0.012, 0.012,
             (92, 58, 30), step=.03)

    # Sack of presents behind Santa
    ellipsoid(-0.92, 0.17, 0.0, 0.13, 0.15, 0.14,
              (140, 92, 52), inner=.6, jitter=9)
    box(-0.92, 0.30, 0.0, 0.06, 0.03, 0.10, GOLD)
    box(-0.90, 0.34, 0.02, 0.05, 0.05, 0.05, (200, 50, 50))

    # ---- Two reindeer -----------------------------------------------------
    def reindeer(zc):
        ellipsoid(0.55, 0.30, zc, 0.26, 0.135, 0.115,
                  (128, 80, 44), inner=.6, jitter=7)
        limb((0.74, 0.34, zc), (0.85, 0.50, zc), 0.07, 0.055, WOOD)
        ellipsoid(0.89, 0.55, zc, 0.115, 0.09, 0.08,
                  (138, 88, 48), inner=None, jitter=7)
        ellipsoid(0.99, 0.515, zc, 0.065, 0.05, 0.05,
                  (158, 105, 60), inner=None)
        ellipsoid(1.025, 0.515, zc, 0.032, 0.03, 0.03,
                  (225, 40, 42), inner=None, jitter=3)
        for ez in (-0.035, 0.035):
            box(0.93, 0.585, zc + ez, 0.022, 0.022, 0.022,
                (30, 25, 22), jitter=2)
        for ez in (-0.065, 0.065):
            ellipsoid(0.84, 0.63, zc + ez, 0.035, 0.05, 0.028,
                      (120, 74, 40), inner=None)
        # Antlers
        for ez in (-0.045, 0.045):
            limb((0.85, 0.63, zc + ez), (0.83, 0.80, zc + ez * 1.4),
                 0.022, 0.016, (220, 202, 158), step=.028)
            limb((0.83, 0.74, zc + ez * 1.4), (0.74, 0.86, zc + ez * 1.7),
                 0.016, 0.012, (220, 202, 158), step=.028)
            limb((0.83, 0.72, zc + ez * 1.4), (0.93, 0.84, zc + ez * 1.7),
                 0.016, 0.012, (220, 202, 158), step=.028)
        # Four legs with hooves
        for lx, ldir in ((0.70, 0.10), (0.42, -0.10)):
            for ez in (-0.06, 0.06):
                limb((lx, 0.24, zc + ez), (lx + ldir, 0.03, zc + ez),
                     0.032, 0.026, (120, 74, 40), step=.028)
                box(lx + ldir, 0.015, zc + ez,
                    0.05, 0.035, 0.045, (40, 33, 28))
        # Tail
        ellipsoid(0.30, 0.31, zc, 0.04, 0.05, 0.04,
                  (110, 68, 38), inner=None)
        # Harness
        box(0.62, 0.33, zc, 0.05, 0.16, 0.24, (200, 40, 45), jitter=4)
        box(0.62, 0.40, zc, 0.06, 0.03, 0.25, GOLD)

    reindeer(-0.20)
    reindeer(0.20)

    # Poles linking the sleigh to the reindeer
    for zc in (-0.20, 0.20):
        limb((-0.20, 0.10, zc), (0.34, 0.28, zc), 0.022, 0.022,
             (232, 196, 96), step=.03)

    s.block_model(blocks, (0, 1.0, 0), 2.75, .0)

    # ---- Light falling snow ----------------------------------------------
    for _ in range(260):
        x = rng.uniform(-4.5, 4.5)
        y = rng.uniform(-1.0, 4.5)
        z = rng.uniform(-3.4, 3.4)
        q = rng.choice([.022, .03, .038])
        speed = rng.uniform(.25, .7)
        ph = rng.uniform(0, math.tau)
        s.cube((x, y, z), (q, q, q), (226, 238, 255), 0, speed, ph, 2)

    return s.finish()


VERTEX_SHADER = """
#version 330
in vec3 in_vertex;
in vec3 in_normal;
in vec3 i_center;
in vec3 i_size;
in vec3 i_color;
in float i_appear;
in float i_orbit;
in float i_phase;
in float i_kind;

uniform float u_time;
uniform float u_angle;
uniform float u_pitch;
uniform float u_distance;
uniform float u_aspect;

out vec3 v_color;
out float v_visible;
out float v_twinkle;
out float v_light;
out float v_depth;

void main() {
    // Per-instance size jitter (~0.6%) to eliminate Z-fighting
    float hsh = fract(sin(float(gl_InstanceID) * 12.9898) * 43758.5453);
    vec3 local = in_vertex * i_size * (1.0 + (hsh - 0.5) * 0.006);
    vec3 world = i_center + local;

    bool isStar = i_kind > 2.5 && i_kind < 3.5;
    bool isLight = i_kind > 3.5 && i_kind < 4.5;
    bool isMoon = i_kind > 4.5 && i_kind < 5.5;
    bool isGlow = i_kind > 5.5 && i_kind < 6.5;
    bool isGround = i_kind > 6.5 && i_kind < 7.5;

    // Ground tiles only need their lit top faces; dropping the other faces
    // removes any vertical seams between neighbouring tiles.
    if (isGround && in_normal.y < 0.5) {
        gl_Position=vec4(0.0,0.0,2.0,1.0);
        return;
    }

    if (i_kind > 0.5 && i_kind < 1.5) {
        float a = u_time * 0.72 + i_phase;
        float c = cos(a), s = sin(a);
        vec2 rotated = vec2(world.x*c + world.z*s,
                            -world.x*s + world.z*c);
        world.x = i_orbit*c + rotated.x;
        world.z = i_orbit*s + rotated.y;
        world.y += 0.20 + sin(a*2.0)*0.10;
    } else if (i_kind > 1.5 && i_kind < 2.5) {
        world.y = mod(i_center.y - i_orbit* u_time + 1.35, 5.0) - 1.35;
        world.x += sin(u_time*1.2+i_phase)*0.18;
    }

    vec3 p;
    if (isStar || isMoon || isGround) {
        // Distant sky and the endless lawn stay fixed while the scene spins.
        p = world;
    } else {
        float c = cos(u_angle), s = sin(u_angle);
        p = vec3(world.x*c + world.z*s,
                 world.y,
                -world.x*s + world.z*c);
    }

    float ct=cos(u_pitch), st=sin(u_pitch);
    float y=p.y*ct-p.z*st;
    float z=p.y*st+p.z*ct;
    float depth=u_distance-z;

    vec2 projected=vec2(p.x,y)*(5.3/depth);
    projected.x/=u_aspect;
    float ndc_depth=clamp((depth-1.0)/60.0,0.0,1.0)*2.0-1.0;
    // w=depth lets the GPU clip geometry that passes behind the camera,
    // which matters for the wide ground tiles when zoomed in close.
    gl_Position=vec4(projected*depth,ndc_depth*depth,depth);
    v_depth=(isStar || isMoon) ? -1.0 : depth;

    v_color=i_color;
    v_visible=step(i_appear,u_time);

    if (isStar) {
        v_twinkle=0.45+0.55*(0.5+0.5*sin(u_time*1.7+i_phase*3.1));
    } else if (isLight) {
        v_twinkle=0.55+0.45*(0.5+0.5*sin(u_time*4.0+i_phase*7.0));
    } else if (isMoon) {
        v_twinkle=0.95+0.05*sin(u_time*0.7);
    } else if (isGlow) {
        v_twinkle=0.90+0.10*sin(u_time*1.3+i_phase*4.0);
    } else if (isGround) {
        v_twinkle=1.0;
    } else {
        v_twinkle=0.94+0.06*sin(u_time*2.8+i_phase*9.0);
    }

    vec3 light_dir=normalize(vec3(-0.45,0.85,0.55));
    if (isStar || isLight || isMoon || isGlow) {
        v_light=1.0;
    } else {
        v_light=0.62+0.38*max(dot(normalize(in_normal),light_dir),0.0);
    }
}
"""

FRAGMENT_SHADER = """
#version 330
in vec3 v_color;
in float v_visible;
in float v_twinkle;
in float v_light;
in float v_depth;
out vec4 fragColor;

void main() {
    if (v_visible < 0.5) discard;
    // Distance fog matching the night sky: the lawn melts into the horizon
    // instead of ending in a visible edge, so it reads as endless.
    const vec3 FOG=vec3(8.0/255.0,12.0/255.0,32.0/255.0);
    float fog=smoothstep(23.0,37.0,v_depth);
    vec3 col=mix(v_color*v_twinkle*v_light,FOG,fog);
    fragColor=vec4(col,1.0);
}
"""


def start_music():
    """Khoi tao pygame mixer va phat nhac nen (lap vo han)."""
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(MUSIC_FILE)
        pygame.mixer.music.set_volume(MUSIC_VOLUME)
        pygame.mixer.music.play(-1)  # -1 = lap vo han
    except pygame.error as ex:
        print(f"Khong phat duoc nhac ('{MUSIC_FILE}'):", ex)


def main():
    if not glfw.init():
        raise RuntimeError("Khong khoi tao duoc GLFW. Hay kiem tra driver Intel Iris Xe.")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR,3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR,3)
    glfw.window_hint(glfw.OPENGL_PROFILE,glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT,True)
    glfw.window_hint(glfw.SAMPLES,4)  # MSAA 4x
    window=glfw.create_window(W,H,"Voxel Christmas - GPU OpenGL",None,None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Khong tao duoc cua so OpenGL 3.3. Hay cap nhat driver GPU.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)  # V-Sync
    ctx=moderngl.create_context()
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.enable(moderngl.CULL_FACE)
    # MULTISAMPLE bật mặc định khi framebuffer có SAMPLES; mọi pixel đều đục
    # nên không cần BLEND.

    start_music()

    scene=build_scene()
    cube_vbo=ctx.buffer(CUBE_VERTICES.tobytes())
    instance_vbo=ctx.buffer(scene.tobytes())
    program=ctx.program(vertex_shader=VERTEX_SHADER,fragment_shader=FRAGMENT_SHADER)
    vao=ctx.vertex_array(program,[
        (cube_vbo,"3f 3f","in_vertex","in_normal"),
        (instance_vbo,"3f 3f 3f 1f 1f 1f 1f /i",
         "i_center","i_size","i_color","i_appear","i_orbit","i_phase","i_kind")
    ])

    paused=False
    scene_time=0.0
    angle=0.0
    pitch=.12
    camera_distance=17.0
    previous=time.perf_counter()
    dragging=False
    last_x=last_y=0.0
    sensitivity=.008
    is_fullscreen=False
    windowed=[100,100,W,H]

    def toggle_fullscreen():
        nonlocal is_fullscreen,windowed
        if not is_fullscreen:
            windowed=[*glfw.get_window_pos(window),*glfw.get_window_size(window)]
            monitor=glfw.get_primary_monitor()
            mode=glfw.get_video_mode(monitor)
            glfw.set_window_monitor(window,monitor,0,0,
                mode.size.width,mode.size.height,mode.refresh_rate)
            is_fullscreen=True
        else:
            x,y,w,h=windowed
            glfw.set_window_monitor(window,None,x,y,w,h,0)
            is_fullscreen=False

    def key_callback(win,key,scancode,action,mods):
        nonlocal paused,scene_time
        if action==glfw.PRESS:
            if key==glfw.KEY_ESCAPE:
                if is_fullscreen:
                    toggle_fullscreen()
                else:
                    glfw.set_window_should_close(win,True)
            elif key==glfw.KEY_F11:
                toggle_fullscreen()
            elif key==glfw.KEY_SPACE:
                paused=not paused
            elif key==glfw.KEY_R:
                scene_time=0.0
            elif key==glfw.KEY_M:
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.pause()
                else:
                    pygame.mixer.music.unpause()

    def mouse_button_callback(win,button,action,mods):
        nonlocal dragging,last_x,last_y
        if button==glfw.MOUSE_BUTTON_LEFT:
            dragging=(action==glfw.PRESS)
            if dragging:
                last_x,last_y=glfw.get_cursor_pos(win)

    def cursor_callback(win,x,y):
        nonlocal angle,pitch,last_x,last_y
        if dragging:
            angle+=(x-last_x)*sensitivity
            pitch=max(-1.5,min(1.5,pitch+(y-last_y)*sensitivity))
        last_x,last_y=x,y

    def scroll_callback(win,xoffset,yoffset):
        nonlocal camera_distance
        camera_distance=max(6.0,min(30.0,camera_distance-yoffset*.9))

    glfw.set_key_callback(window,key_callback)
    glfw.set_mouse_button_callback(window,mouse_button_callback)
    glfw.set_cursor_pos_callback(window,cursor_callback)
    glfw.set_scroll_callback(window,scroll_callback)

    try:
        while not glfw.window_should_close(window):
            now=time.perf_counter()
            dt=min(now-previous,.05)
            previous=now
            if not paused:
                scene_time+=dt
                angle+=dt*.12

            fw,fh=glfw.get_framebuffer_size(window)
            ctx.viewport=(0,0,fw,fh)
            ctx.clear(8/255,12/255,32/255,1.0,depth=1.0)  # deep night blue
            program["u_time"].value=scene_time
            program["u_angle"].value=angle
            program["u_pitch"].value=pitch
            program["u_distance"].value=camera_distance
            program["u_aspect"].value=fw/max(fh,1)
            vao.render(mode=moderngl.TRIANGLES,vertices=36,instances=len(scene))
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        vao.release()
        instance_vbo.release()
        cube_vbo.release()
        program.release()
        ctx.release()
        glfw.destroy_window(window)
        glfw.terminate()
        pygame.mixer.music.stop()
        pygame.mixer.quit()


if __name__=="__main__":
    main()
