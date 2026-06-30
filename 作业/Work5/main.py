import taichi as ti


try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)


RES_X, RES_Y = 800, 600
MAX_SAMPLES = 4

pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES_X, RES_Y))

light_pos_x = ti.field(ti.f32, shape=())
light_pos_y = ti.field(ti.f32, shape=())
light_pos_z = ti.field(ti.f32, shape=())
max_bounces = ti.field(ti.i32, shape=())
aa_samples = ti.field(ti.i32, shape=())
glass_enabled = ti.field(ti.i32, shape=())
glass_ior = ti.field(ti.f32, shape=())

MAT_DIFFUSE = 0
MAT_MIRROR = 1
MAT_GLASS = 2

EPS = 1e-4


@ti.func
def normalize(v):
    return v / ti.max(v.norm(), 1e-5)


@ti.func
def reflect(direction, normal):
    return normalize(direction - 2.0 * direction.dot(normal) * normal)


@ti.func
def refract(direction, normal, ior):
    n = normal
    eta = 1.0 / ior
    cos_i = -direction.dot(n)
    if cos_i < 0.0:
        n = -normal
        eta = ior
        cos_i = -direction.dot(n)

    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    refracted = ti.Vector([0.0, 0.0, 0.0])
    total_internal_reflection = 0
    if k < 0.0:
        total_internal_reflection = 1
    else:
        refracted = normalize(eta * direction + (eta * cos_i - ti.sqrt(k)) * n)
    return refracted, total_internal_reflection


@ti.func
def intersect_sphere(ro, rd, center, radius):
    t = -1.0
    normal = ti.Vector([0.0, 0.0, 0.0])
    oc = ro - center
    b = 2.0 * oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    delta = b * b - 4.0 * c
    if delta > 0.0:
        root = ti.sqrt(delta)
        t1 = (-b - root) * 0.5
        t2 = (-b + root) * 0.5
        if t1 > EPS:
            t = t1
        elif t2 > EPS:
            t = t2
        if t > 0.0:
            p = ro + rd * t
            normal = normalize(p - center)
    return t, normal


@ti.func
def intersect_plane(ro, rd, plane_y):
    t = -1.0
    normal = ti.Vector([0.0, 1.0, 0.0])
    if ti.abs(rd.y) > 1e-5:
        t1 = (plane_y - ro.y) / rd.y
        if t1 > EPS:
            t = t1
    return t, normal


@ti.func
def scene_intersect(ro, rd):
    min_t = 1e10
    hit_n = ti.Vector([0.0, 0.0, 0.0])
    hit_c = ti.Vector([0.0, 0.0, 0.0])
    hit_mat = MAT_DIFFUSE

    t, n = intersect_sphere(ro, rd, ti.Vector([-1.2, 0.0, 0.0]), 1.0)
    if 0.0 < t < min_t:
        min_t = t
        hit_n = n
        hit_c = ti.Vector([0.9, 0.12, 0.08])
        hit_mat = MAT_GLASS

    t, n = intersect_sphere(ro, rd, ti.Vector([1.2, 0.0, 0.0]), 1.0)
    if 0.0 < t < min_t:
        min_t = t
        hit_n = n
        hit_c = ti.Vector([0.92, 0.92, 0.92])
        hit_mat = MAT_MIRROR

    t, n = intersect_plane(ro, rd, -1.0)
    if 0.0 < t < min_t:
        min_t = t
        hit_n = n
        hit_mat = MAT_DIFFUSE
        p = ro + rd * t
        grid_scale = 2.0
        ix = ti.floor(p.x * grid_scale)
        iz = ti.floor(p.z * grid_scale)
        if (ix + iz) % 2.0 == 0.0:
            hit_c = ti.Vector([0.30, 0.30, 0.30])
        else:
            hit_c = ti.Vector([0.82, 0.82, 0.82])

    return min_t, hit_n, hit_c, hit_mat


@ti.func
def background(rd):
    t = 0.5 * (rd.y + 1.0)
    return (1.0 - t) * ti.Vector([0.05, 0.15, 0.22]) + t * ti.Vector([0.36, 0.50, 0.72])


@ti.func
def direct_light(p, normal, obj_color, light_pos):
    light_dir = normalize(light_pos - p)
    dist_to_light = (light_pos - p).norm()

    shadow_origin = p + normal * EPS
    shadow_t, _, _, shadow_mat = scene_intersect(shadow_origin, light_dir)
    visibility = 1.0
    if shadow_t > 0.0 and shadow_t < dist_to_light:
        visibility = 0.0
        if glass_enabled[None] == 1 and shadow_mat == MAT_GLASS:
            visibility = 0.35

    ambient = 0.20 * obj_color
    diffuse = ti.Vector([0.0, 0.0, 0.0])
    if visibility > 0.0:
        diff = ti.max(0.0, normal.dot(light_dir))
        diffuse = visibility * 0.82 * diff * obj_color
    return ambient + diffuse


@ti.func
def trace_ray(ro, rd, light_pos):
    final_color = ti.Vector([0.0, 0.0, 0.0])
    throughput = ti.Vector([1.0, 1.0, 1.0])
    ray_origin = ro
    ray_dir = rd

    for _ in range(max_bounces[None]):
        t, normal, obj_color, mat_id = scene_intersect(ray_origin, ray_dir)

        if t > 1e9:
            final_color += throughput * background(ray_dir)
            break

        p = ray_origin + ray_dir * t

        if mat_id == MAT_MIRROR:
            ray_origin = p + normal * EPS
            ray_dir = reflect(ray_dir, normal)
            throughput *= 0.82 * obj_color
        elif mat_id == MAT_GLASS and glass_enabled[None] == 1:
            refracted, tir = refract(ray_dir, normal, glass_ior[None])
            final_color += throughput * 0.04 * direct_light(p, normal, obj_color, light_pos)
            if tir == 1:
                ray_dir = reflect(ray_dir, normal)
            else:
                ray_dir = refracted
            ray_origin = p + ray_dir * EPS
            throughput *= 0.90 * obj_color + ti.Vector([0.12, 0.12, 0.12])
        else:
            final_color += throughput * direct_light(p, normal, obj_color, light_pos)
            break

    return final_color


@ti.kernel
def render():
    light_pos = ti.Vector([light_pos_x[None], light_pos_y[None], light_pos_z[None]])

    for i, j in pixels:
        color = ti.Vector([0.0, 0.0, 0.0])
        sample_count = ti.max(1, ti.min(aa_samples[None], MAX_SAMPLES))

        for sample_id in ti.static(range(MAX_SAMPLES)):
            if sample_id < sample_count:
                offset = ti.Vector([0.5, 0.5])
                if sample_count > 1:
                    offset = ti.Vector(
                        [
                            0.25 + 0.5 * ti.cast(sample_id % 2, ti.f32),
                            0.25 + 0.5 * ti.cast(sample_id // 2, ti.f32),
                        ]
                    )

                u = (ti.cast(i, ti.f32) + offset.x - RES_X * 0.5) / RES_Y * 2.0
                v = (ti.cast(j, ti.f32) + offset.y - RES_Y * 0.5) / RES_Y * 2.0

                ro = ti.Vector([0.0, 1.0, 5.0])
                rd = normalize(ti.Vector([u, v - 0.2, -1.0]))
                color += trace_ray(ro, rd, light_pos)

        color /= ti.cast(sample_count, ti.f32)
        pixels[i, j] = ti.math.clamp(color, 0.0, 1.0)


def initialize_controls():
    light_pos_x[None] = 2.0
    light_pos_y[None] = 4.0
    light_pos_z[None] = 3.0
    max_bounces[None] = 4
    aa_samples[None] = MAX_SAMPLES
    glass_enabled[None] = 1
    glass_ior[None] = 1.5


def main():
    initialize_controls()

    window = ti.ui.Window("Work5: Whitted Ray Tracing", (RES_X, RES_Y))
    canvas = window.get_canvas()
    gui = window.get_gui()

    while window.running:
        render()
        canvas.set_image(pixels)

        with gui.sub_window("Controls", 0.72, 0.04, 0.26, 0.28):
            light_pos_x[None] = gui.slider_float("Light X", light_pos_x[None], -5.0, 5.0)
            light_pos_y[None] = gui.slider_float("Light Y", light_pos_y[None], 1.0, 8.0)
            light_pos_z[None] = gui.slider_float("Light Z", light_pos_z[None], -5.0, 5.0)
            max_bounces[None] = gui.slider_int("Max Bounces", max_bounces[None], 1, 6)
            aa_samples[None] = gui.slider_int("MSAA Samples", aa_samples[None], 1, MAX_SAMPLES)
            glass_enabled[None] = gui.slider_int("Glass Ball", glass_enabled[None], 0, 1)
            glass_ior[None] = gui.slider_float("Glass IOR", glass_ior[None], 1.05, 2.20)

        window.show()


if __name__ == "__main__":
    main()
