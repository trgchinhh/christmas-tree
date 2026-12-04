"""
Voxel Christmas tree - GPU instanced OpenGL renderer.

Install:
    py -m pip install numpy moderngl glfw pygame

Run:
    py christmas_tree_gpu.py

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

    # Deep navy starry sky. Stars are placed behind the tree.
    for _ in range(260):
        x = rng.uniform(-5.8, 5.8)
        y = rng.uniform(-0.2, 5.2)
        z = rng.uniform(-4.8, -3.6)
        q = rng.choice([.025, .035, .045, .06])
        c = rng.choice([0, 1, 2])
        colors = [(115,150,220), (205,220,255), (255,220,145)]
        s.cube((x,y,z), (q,q,q), colors[c], 0)
    # A few larger twinkling-looking star clusters.
    for x, y in [(-2.8,2.6), (2.9,3.4), (-1.9,4.1), (1.8,2.8), (0.2,4.6)]:
        s.cube((x,y,-3.4), (.09,.09,.09), (255,225,155), 0)
        s.cube((x+.12,y,-3.4), (.035,.035,.035), (140,180,255), 0)

    # Snowy ground, made of chunky voxels.
    for _ in range(650):
        a = rng.random()*math.tau
        r = 1.7*math.sqrt(rng.random())
        x, z = r*math.cos(a), r*math.sin(a)
        q = rng.uniform(.045,.09)
        shade = int(rng.integers(190,246))
        s.cube((x,BASE_Y-.07,z), (q,q*.55,q),
               (shade-10,shade, min(255,shade+8)), .1)

    # Brown voxel trunk.
    for iy in range(4):
        for ix in range(-1,2):
            for iz in range(-1,2):
                s.cube((ix*.105, BASE_Y+iy*.105+.05, iz*.105),
                       (.105,.105,.105), (105,65,35), .15)

    # Layered, stepped voxel tree canopy.
    layers = 25
    for layer in range(layers):
        h = layer/(layers-1)
        y = BASE_Y + .16 + h*(TREE_H-.18)
        tier_phase = (h*5.0) % 1.0
        radius = TREE_R*(1-h)*(.70 + .30*(1-tier_phase))
        radius = max(.075, radius)
        step = .115
        extent = int(radius/step)
        for ix in range(-extent, extent+1):
            for iz in range(-extent, extent+1):
                x, z = ix*step, iz*step
                if x*x+z*z <= radius*radius:
                    noise = rng.random()
                    if noise < .12:
                        color = (22,105,42)
                    elif noise < .30:
                        color = (35,145,53)
                    else:
                        color = (25,122,43)
                    # No overlap -> no Z-fighting (tiny 1% overlap hides gaps,
                    # the shader hash jitter resolves the rest).
                    s.cube((x,y,z), (step*1.01,.13,step*1.01), color, .35+h*2.4)

    # Pixelated spiral garland.
    for i in range(180):
        h = .08 + i/180*.84
        a = h*5.5*math.tau
        r = TREE_R*(1-h)*(.70+.30*(1-((h*5)%1)))*1.015
        s.cube((r*math.cos(a), BASE_Y+.16+h*(TREE_H-.18), r*math.sin(a)),
               (.075,.075,.075), (220,45,48), 3.1+(h-.08)*2.0)

    # Square ornaments.
    ornament_colors = [(240,55,55),(255,205,65),(65,135,245),
                       (255,125,175),(255,145,45),(175,95,235)]
    for i in range(24):
        h = rng.uniform(.10,.88)
        a = rng.uniform(0,math.tau)
        r = TREE_R*(1-h)*(.70+.30*(1-((h*5)%1)))*.93
        c = (r*math.cos(a), BASE_Y+.16+h*(TREE_H-.18), r*math.sin(a))
        s.cube(c, (.12,.12,.12), ornament_colors[i%len(ornament_colors)], 4.1+i*.035)

    # Pixel star on top.
    star_y = BASE_Y+TREE_H+.16
    star_shape = [
        (0,.25), (0,.16), (0,.07), (0,-.02),
        (-.09,.08), (.09,.08), (-.18,-.01), (.18,-.01),
        (-.13,-.12), (.13,-.12), (-.07,-.21), (.07,-.21)
    ]
    for x,y in star_shape:
        s.cube((x,star_y+y,0), (.105,.105,.105), (255,215,75), 4.0)
    s.cube((0,star_y,0), (.14,.14,.14), (255,245,165), 4.0)

    # Gift boxes built as little voxel stacks.
    gifts = [
        (-.95,BASE_Y+.15,.65,(.42,.35,.38),(160,90,205),(255,210,75)),
        (.88,BASE_Y+.15,.65,(.38,.32,.36),(45,115,220),(235,50,55)),
        (.0,BASE_Y+.15,-.95,(.46,.38,.40),(210,55,55),(255,215,75)),
        (1.0,BASE_Y+.14,-.3,(.34,.29,.34),(55,155,85),(255,215,75)),
    ]
    for x,y,z,size,boxc,ribc in gifts:
        sx,sy,sz=size
        nx,ny,nz=max(2,int(sx/.11)),max(2,int(sy/.11)),max(2,int(sz/.11))
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    px=x+(ix-(nx-1)/2)*.105
                    py=y+(iy-(ny-1)/2)*.105
                    pz=z+(iz-(nz-1)/2)*.105
                    is_ribbon = ix==nx//2 or iz==nz//2
                    s.cube((px,py,pz),(.105,.105,.105),ribc if is_ribbon else boxc,5.0)

    # --- Santa's flying sleigh and two voxel reindeer ---
    orbit_r = 2.75
    phase = .0
    blocks = []

    def B(pos, size, color):
        blocks.append((pos,size,color))

    red = (190,25,35)
    gold = (250,185,45)
    for z in (-.22,.22):
        B((-.72,-.13,z),(.92,.055,.055),gold)
        B((-.92,-.06,z),(.07,.19,.055),gold)
        B((-.35,-.06,z),(.07,.19,.055),gold)
    B((-.65,.00,0),(.75,.12,.48),red)
    B((-.72,.10,0),(.65,.09,.42),gold)
    B((-.93,.19,0),(.10,.24,.44),red)
    B((-.45,.20,0),(.12,.25,.42),red)
    # Santa body, face, beard, hat and white trim.
    B((-.70,.39,0),(.27,.35,.30),(190,25,35))
    B((-.70,.58,0),(.30,.08,.32),(245,240,225))
    B((-.70,.67,0),(.22,.22,.24),(235,175,125))
    B((-.70,.59,.13),(.18,.10,.06),(245,245,235))
    B((-.70,.82,0),(.24,.09,.26),(190,25,35))
    B((-.70,.91,0),(.13,.12,.15),(190,25,35))
    B((-.70,.76,0),(.27,.055,.29),(250,245,230))
    # Hai mat doi xung hai ben mat (truoc chi co 1 khoi lech 1 phia).
    for ez in (-.065,.065):
        B((-.695,.705,ez),(.045,.045,.03),(35,30,25))
    # Mui o giua, nhoi ra phia truoc nhieu hon mat mot chut.
    B((-.68,.665,0),(.07,.06,.07),(225,140,110))
    # Hai ma hong, lui ve sau mat mot chut cho tu nhien.
    for cz in (-.10,.10):
        B((-.695,.645,cz),(.065,.05,.03),(240,150,140))

    for rz in (-.19,.19):
        B((.38,.26,rz),(.50,.24,.23),(125,75,40))
        B((.62,.40,rz),(.16,.34,.17),(135,82,42))
        B((.72,.59,rz),(.25,.24,.22),(145,90,48))
        B((.84,.54,rz+.015),(.07,.07,.07),(35,25,20))
        B((.86,.48,rz+.12),(.07,.07,.06),(210,35,35))
        for lx in (.20,.55):
            for lz in (-.07,.07):
                B((lx,.08,rz+lz),(.075,.23,.075),(105,65,35))
                B((lx,.015,rz+lz),(.10,.045,.09),(45,35,28))
        B((.68,.77,rz-.045),(.055,.22,.055),(225,205,155))
        B((.61,.84,rz-.045),(.18,.055,.055),(225,205,155))
        B((.57,.91,rz-.045),(.055,.13,.055),(225,205,155))
        B((.76,.84,rz-.045),(.16,.055,.055),(225,205,155))
        B((.82,.91,rz-.045),(.055,.13,.055),(225,205,155))
        B((.12,.30,rz),(.08,.07,.27),(190,35,35))

    s.block_model(blocks, (0,.20,0), orbit_r, phase)

    # Falling snow as tiny cubes; shader animates them.
    for _ in range(520):
        x = rng.uniform(-4.5,4.5)
        y = rng.uniform(-1.0,4.5)
        z = rng.uniform(-3.4,3.4)
        q = rng.choice([.035,.045,.055])
        speed = rng.uniform(.3,.85)
        phase_s = rng.uniform(0,math.tau)
        s.cube((x,y,z),(q,q,q),(225,238,255),0, speed, phase_s, 2)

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

void main() {
    // Per-instance size jitter (~0.6%) to eliminate Z-fighting
    float hsh = fract(sin(float(gl_InstanceID) * 12.9898) * 43758.5453);
    vec3 local = in_vertex * i_size * (1.0 + (hsh - 0.5) * 0.006);
    vec3 world = i_center + local;

    if (i_kind > 0.5 && i_kind < 1.5) {
        float a = u_time * 0.72 + i_phase;
        float c = cos(a), s = sin(a);
        vec2 rotated = vec2(world.x*c + world.z*s,
                            -world.x*s + world.z*c);
        world.x = i_orbit*c + rotated.x;
        world.z = i_orbit*s + rotated.y;
        world.y += 0.20 + sin(a*2.0)*0.10;
    } else if (i_kind > 1.5) {
        world.y = mod(i_center.y - i_orbit* u_time + 1.35, 5.0) - 1.35;
        world.x += sin(u_time*1.2+i_phase)*0.18;
    }

    float c = cos(u_angle), s = sin(u_angle);
    vec3 p = vec3(world.x*c + world.z*s,
                  world.y,
                 -world.x*s + world.z*c);

    float ct=cos(u_pitch), st=sin(u_pitch);
    float y=p.y*ct-p.z*st;
    float z=p.y*st+p.z*ct;
    float depth=u_distance-z;

    vec2 projected=vec2(p.x,y)*(5.3/depth);
    projected.x/=u_aspect;
    float ndc_depth=clamp((depth-1.0)/60.0,0.0,1.0)*2.0-1.0;
    gl_Position=vec4(projected,ndc_depth,1.0);
    v_color=i_color;
    v_visible=step(i_appear,u_time);
    v_twinkle=0.94+0.06*sin(u_time*2.8+i_phase*9.0);
    vec3 light_dir=normalize(vec3(-0.45,0.85,0.55));
    v_light=0.62+0.38*max(dot(normalize(in_normal),light_dir),0.0);
}
"""

FRAGMENT_SHADER = """
#version 330
in vec3 v_color;
in float v_visible;
in float v_twinkle;
in float v_light;
out vec4 fragColor;

void main() {
    if (v_visible < 0.5) discard;
    fragColor=vec4(v_color*v_twinkle*v_light,1.0);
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
    pitch=.18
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
            ctx.clear(31/255,31/255,31/255,1.0,depth=1.0)  # #1f1f1f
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