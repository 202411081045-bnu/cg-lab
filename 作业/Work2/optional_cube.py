import math

import taichi as ti


ti.init(arch=ti.cpu)

WINDOW_SIZE = 700
CUBE_VERTEX_COUNT = 8

vertices = ti.Vector.field(3, dtype=ti.f32, shape=CUBE_VERTEX_COUNT)
screen_start = ti.Vector.field(2, dtype=ti.f32, shape=CUBE_VERTEX_COUNT)
screen_target = ti.Vector.field(2, dtype=ti.f32, shape=CUBE_VERTEX_COUNT)
screen_current = ti.Vector.field(2, dtype=ti.f32, shape=CUBE_VERTEX_COUNT)

EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]

EDGE_COLORS = [
    0xE63946,
    0xF77F00,
    0xFEC601,
    0x90BE6D,
    0x43AA8B,
    0x4D96FF,
    0x7B2CBF,
    0xB5179E,
    0x577590,
    0x277DA1,
    0xF94144,
    0xF9C74F,
]


def init_cube():
    cube_vertices = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
    for i, vertex in enumerate(cube_vertices):
        vertices[i] = vertex


@ti.func
def rotation_x(angle: ti.f32):
    c = ti.cos(angle)
    s = ti.sin(angle)
    return ti.Matrix(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@ti.func
def rotation_y(angle: ti.f32):
    c = ti.cos(angle)
    s = ti.sin(angle)
    return ti.Matrix(
        [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@ti.func
def rotation_z(angle: ti.f32):
    c = ti.cos(angle)
    s = ti.sin(angle)
    return ti.Matrix(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@ti.func
def get_model_matrix(pose_t: ti.f32, spin: ti.f32):
    smooth_t = pose_t * pose_t * (3.0 - 2.0 * pose_t)
    start_x = -0.35
    start_y = 0.25
    start_z = 0.05
    target_x = 0.85
    target_y = 2.25
    target_z = 0.58

    angle_x = start_x * (1.0 - smooth_t) + target_x * smooth_t
    angle_y = start_y * (1.0 - smooth_t) + target_y * smooth_t + spin
    angle_z = start_z * (1.0 - smooth_t) + target_z * smooth_t
    return rotation_z(angle_z) @ rotation_y(angle_y) @ rotation_x(angle_x)


@ti.func
def get_view_matrix(eye_pos):
    return ti.Matrix(
        [
            [1.0, 0.0, 0.0, -eye_pos[0]],
            [0.0, 1.0, 0.0, -eye_pos[1]],
            [0.0, 0.0, 1.0, -eye_pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@ti.func
def get_projection_matrix(eye_fov: ti.f32, aspect_ratio: ti.f32, z_near: ti.f32, z_far: ti.f32):
    n = -z_near
    f = -z_far
    fov_rad = eye_fov * math.pi / 180.0
    t = ti.tan(fov_rad * 0.5) * ti.abs(n)
    b = -t
    r = aspect_ratio * t
    l = -r

    persp_to_ortho = ti.Matrix(
        [
            [n, 0.0, 0.0, 0.0],
            [0.0, n, 0.0, 0.0],
            [0.0, 0.0, n + f, -n * f],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    ortho_scale = ti.Matrix(
        [
            [2.0 / (r - l), 0.0, 0.0, 0.0],
            [0.0, 2.0 / (t - b), 0.0, 0.0],
            [0.0, 0.0, 2.0 / (n - f), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    ortho_translate = ti.Matrix(
        [
            [1.0, 0.0, 0.0, -(r + l) * 0.5],
            [0.0, 1.0, 0.0, -(t + b) * 0.5],
            [0.0, 0.0, 1.0, -(n + f) * 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    return ortho_scale @ ortho_translate @ persp_to_ortho


@ti.func
def project_vertex(vertex, mvp):
    v4 = ti.Vector([vertex[0], vertex[1], vertex[2], 1.0])
    clip = mvp @ v4
    ndc = clip / clip[3]
    return ti.Vector([(ndc[0] + 1.0) * 0.5, (ndc[1] + 1.0) * 0.5])


@ti.kernel
def compute_cube_transforms(pose_t: ti.f32, spin: ti.f32):
    eye_pos = ti.Vector([0.0, 0.0, 5.0])
    view = get_view_matrix(eye_pos)
    projection = get_projection_matrix(45.0, 1.0, 0.1, 50.0)

    start_mvp = projection @ view @ get_model_matrix(0.0, 0.0)
    target_mvp = projection @ view @ get_model_matrix(1.0, 0.0)
    current_mvp = projection @ view @ get_model_matrix(pose_t, spin)

    for i in range(CUBE_VERTEX_COUNT):
        screen_start[i] = project_vertex(vertices[i], start_mvp)
        screen_target[i] = project_vertex(vertices[i], target_mvp)
        screen_current[i] = project_vertex(vertices[i], current_mvp)


def draw_cube(gui, coords, radius, colors):
    for edge_id, (a, b) in enumerate(EDGES):
        gui.line(coords[a], coords[b], radius=radius, color=colors[edge_id % len(colors)])


def main():
    init_cube()
    gui = ti.GUI("Work2 Optional: Cube Interpolation", res=(WINDOW_SIZE, WINDOW_SIZE))

    pose_t = 0.0
    direction = 1.0
    spin = 0.0
    auto_play = True
    show_reference = True

    while gui.running:
        for event in gui.get_events(ti.GUI.PRESS):
            if event.key == ti.GUI.ESCAPE:
                gui.running = False
            elif event.key == "p":
                auto_play = not auto_play
            elif event.key == "r":
                pose_t = 0.0
                direction = 1.0
                spin = 0.0
            elif event.key == "h":
                show_reference = not show_reference
            elif event.key == "a":
                spin -= 0.12
            elif event.key == "d":
                spin += 0.12

        if auto_play:
            pose_t += direction * 0.012
            if pose_t >= 1.0:
                pose_t = 1.0
                direction = -1.0
            elif pose_t <= 0.0:
                pose_t = 0.0
                direction = 1.0
            spin += 0.006

        compute_cube_transforms(pose_t, spin)

        gui.clear(0x101015)
        if show_reference:
            draw_cube(gui, screen_start, 1, [0x505060])
            draw_cube(gui, screen_target, 1, [0x32405A])
        draw_cube(gui, screen_current, 3, EDGE_COLORS)

        gui.text("P: play/pause  A/D: spin  H: reference  R: reset", pos=(0.02, 0.96), color=0xD8E1FF)
        gui.text(f"interpolation t = {pose_t:.2f}", pos=(0.02, 0.91), color=0xD8E1FF)
        gui.show()


if __name__ == "__main__":
    main()
