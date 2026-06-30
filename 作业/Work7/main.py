import taichi as ti


try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)


N = 20
MASS = 1.0
DT = 5e-4
SPRING_K = 10000.0
DAMPING_K = 1.0
GRAVITY = ti.Vector([0.0, -9.8, 0.0])
MAX_VELOCITY = 50.0

POINT_COUNT = N * N
MAX_SPRINGS = N * N * 4

x = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
v = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
force = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
is_fixed = ti.field(dtype=ti.i32, shape=POINT_COUNT)

x_next = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
v_next = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)
force_next = ti.Vector.field(3, dtype=ti.f32, shape=POINT_COUNT)

spring_indices = ti.field(dtype=ti.i32, shape=MAX_SPRINGS * 2)
spring_pairs = ti.Vector.field(2, dtype=ti.i32, shape=MAX_SPRINGS)
spring_lengths = ti.field(dtype=ti.f32, shape=MAX_SPRINGS)
num_springs = ti.field(dtype=ti.i32, shape=())


@ti.kernel
def init_positions():
    for i, j in ti.ndrange(N, N):
        idx = i * N + j
        x[idx] = ti.Vector([i * 0.05 - 0.5, 0.8, j * 0.05 - 0.5])
        v[idx] = ti.Vector([0.0, 0.0, 0.0])
        force[idx] = ti.Vector([0.0, 0.0, 0.0])
        if j == 0 and (i == 0 or i == N - 1):
            is_fixed[idx] = 1
        else:
            is_fixed[idx] = 0


@ti.kernel
def init_springs():
    for i, j in ti.ndrange(N, N):
        idx = i * N + j
        if i < N - 1:
            idx_right = (i + 1) * N + j
            c = ti.atomic_add(num_springs[None], 1)
            spring_pairs[c] = ti.Vector([idx, idx_right])
            spring_lengths[c] = (x[idx] - x[idx_right]).norm()
        if j < N - 1:
            idx_down = i * N + (j + 1)
            c = ti.atomic_add(num_springs[None], 1)
            spring_pairs[c] = ti.Vector([idx, idx_down])
            spring_lengths[c] = (x[idx] - x[idx_down]).norm()


@ti.kernel
def init_spring_indices():
    for i in range(num_springs[None]):
        spring_indices[i * 2] = spring_pairs[i][0]
        spring_indices[i * 2 + 1] = spring_pairs[i][1]


def init_cloth():
    num_springs[None] = 0
    init_positions()
    init_springs()
    init_spring_indices()


@ti.func
def compute_forces_on(pos: ti.template(), vel: ti.template(), out_force: ti.template()):
    for i in range(POINT_COUNT):
        out_force[i] = GRAVITY * MASS - DAMPING_K * vel[i]

    for i in range(num_springs[None]):
        idx_a = spring_pairs[i][0]
        idx_b = spring_pairs[i][1]
        pos_a = pos[idx_a]
        pos_b = pos[idx_b]
        delta = pos_a - pos_b
        dist = delta.norm()
        if dist > 1e-6:
            direction = delta / dist
            spring_force = -SPRING_K * (dist - spring_lengths[i]) * direction
            ti.atomic_add(out_force[idx_a], spring_force)
            ti.atomic_add(out_force[idx_b], -spring_force)


@ti.func
def clamp_velocity(vel: ti.template(), idx: ti.i32):
    speed = vel[idx].norm()
    if speed > MAX_VELOCITY:
        vel[idx] = vel[idx] / speed * MAX_VELOCITY


@ti.kernel
def step_explicit():
    compute_forces_on(x, v, force)
    for i in range(POINT_COUNT):
        if is_fixed[i] == 0:
            x[i] += v[i] * DT
            v[i] += force[i] / MASS * DT
            clamp_velocity(v, i)


@ti.kernel
def step_semi_implicit():
    compute_forces_on(x, v, force)
    for i in range(POINT_COUNT):
        if is_fixed[i] == 0:
            v[i] += force[i] / MASS * DT
            clamp_velocity(v, i)
            x[i] += v[i] * DT


@ti.kernel
def step_implicit_iter():
    for i in range(POINT_COUNT):
        v_next[i] = v[i]
        x_next[i] = x[i]

    for _ in ti.static(range(3)):
        compute_forces_on(x_next, v_next, force_next)
        for i in range(POINT_COUNT):
            if is_fixed[i] == 0:
                v_next[i] = v[i] + force_next[i] / MASS * DT
                clamp_velocity(v_next, i)
                x_next[i] = x[i] + v_next[i] * DT

    for i in range(POINT_COUNT):
        v[i] = v_next[i]
        x[i] = x_next[i]


def main():
    init_cloth()

    window = ti.ui.Window("Work7: Mass Spring Cloth", (800, 800))
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()
    camera.position(0.0, 0.5, 2.0)
    camera.lookat(0.0, 0.0, 0.0)

    current_method = 1
    paused = False

    while window.running:
        window.GUI.begin("Control Panel", 0.02, 0.02, 0.38, 0.36)
        window.GUI.text("Integration Method:")

        prefix_explicit = "[*] " if current_method == 0 else "[ ] "
        prefix_semi = "[*] " if current_method == 1 else "[ ] "
        prefix_implicit = "[*] " if current_method == 2 else "[ ] "

        if window.GUI.button(prefix_explicit + "Explicit Euler (Explosive)"):
            current_method = 0
            init_cloth()
        if window.GUI.button(prefix_semi + "Semi-Implicit Euler (Stable)"):
            current_method = 1
            init_cloth()
        if window.GUI.button(prefix_implicit + "Implicit Euler (Damped)"):
            current_method = 2
            init_cloth()

        window.GUI.text("")
        if window.GUI.button("Resume Simulation" if paused else "Pause Simulation"):
            paused = not paused
        if window.GUI.button("Reset Cloth"):
            init_cloth()
        window.GUI.end()

        if not paused:
            for _ in range(40):
                if current_method == 0:
                    step_explicit()
                elif current_method == 1:
                    step_semi_implicit()
                else:
                    step_implicit_iter()

        camera.track_user_inputs(window, movement_speed=0.03, hold_key=ti.ui.RMB)
        scene.set_camera(camera)
        scene.ambient_light((0.5, 0.5, 0.5))
        scene.point_light(pos=(0.5, 1.5, 1.5), color=(1.0, 1.0, 1.0))
        scene.particles(x, radius=0.015, color=(0.2, 0.6, 1.0))
        scene.lines(x, indices=spring_indices, width=1.5, color=(0.8, 0.8, 0.8))
        canvas.scene(scene)
        window.show()


if __name__ == "__main__":
    main()
