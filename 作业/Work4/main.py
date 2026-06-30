import taichi as ti


try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)


RES_X, RES_Y = 800, 600
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES_X, RES_Y))

ka = ti.field(ti.f32, shape=())
kd = ti.field(ti.f32, shape=())
ks = ti.field(ti.f32, shape=())
shininess = ti.field(ti.f32, shape=())
light_pos_x = ti.field(ti.f32, shape=())
light_pos_y = ti.field(ti.f32, shape=())
light_pos_z = ti.field(ti.f32, shape=())
use_blinn_phong = ti.field(ti.i32, shape=())
enable_shadow = ti.field(ti.i32, shape=())

EPS = 1e-4


@ti.func
def normalize(v):
    return v / ti.max(v.norm(), 1e-5)


@ti.func
def reflect(direction, normal):
    return direction - 2.0 * direction.dot(normal) * normal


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
def intersect_cone(ro, rd, apex, base_y, radius):
    t = -1.0
    normal = ti.Vector([0.0, 0.0, 0.0])
    height = apex.y - base_y
    k = (radius / height) ** 2
    ro_local = ro - apex

    a = rd.x * rd.x + rd.z * rd.z - k * rd.y * rd.y
    b = 2.0 * (ro_local.x * rd.x + ro_local.z * rd.z - k * ro_local.y * rd.y)
    c = ro_local.x * ro_local.x + ro_local.z * ro_local.z - k * ro_local.y * ro_local.y

    if ti.abs(a) > 1e-5:
        delta = b * b - 4.0 * a * c
        if delta > 0.0:
            root = ti.sqrt(delta)
            t1 = (-b - root) / (2.0 * a)
            t2 = (-b + root) / (2.0 * a)
            t_first = t1
            t_second = t2
            if t1 > t2:
                t_first = t2
                t_second = t1

            y1 = ro_local.y + t_first * rd.y
            if t_first > EPS and -height <= y1 <= 0.0:
                t = t_first
            else:
                y2 = ro_local.y + t_second * rd.y
                if t_second > EPS and -height <= y2 <= 0.0:
                    t = t_second

            if t > 0.0:
                p_local = ro_local + rd * t
                normal = normalize(ti.Vector([p_local.x, -k * p_local.y, p_local.z]))

    return t, normal


@ti.func
def intersect_cone_cap(ro, rd, center, radius):
    t = -1.0
    normal = ti.Vector([0.0, -1.0, 0.0])
    if ti.abs(rd.y) > 1e-5:
        t1 = (center.y - ro.y) / rd.y
        p = ro + rd * t1
        d = p - center
        if t1 > EPS and d.x * d.x + d.z * d.z <= radius * radius:
            t = t1
    return t, normal


@ti.func
def scene_intersect(ro, rd):
    min_t = 1e10
    hit_normal = ti.Vector([0.0, 0.0, 0.0])
    hit_color = ti.Vector([0.0, 0.0, 0.0])

    t_sphere, n_sphere = intersect_sphere(ro, rd, ti.Vector([-1.20, -0.20, 0.0]), 1.18)
    if 0.0 < t_sphere < min_t:
        min_t = t_sphere
        hit_normal = n_sphere
        hit_color = ti.Vector([0.82, 0.10, 0.08])

    cone_apex = ti.Vector([1.20, 1.22, 0.0])
    cone_base_y = -1.38
    cone_radius = 1.18
    t_cone, n_cone = intersect_cone(ro, rd, cone_apex, cone_base_y, cone_radius)
    if 0.0 < t_cone < min_t:
        min_t = t_cone
        hit_normal = n_cone
        hit_color = ti.Vector([0.58, 0.22, 0.84])

    t_cap, n_cap = intersect_cone_cap(ro, rd, ti.Vector([1.20, cone_base_y, 0.0]), cone_radius)
    if 0.0 < t_cap < min_t:
        min_t = t_cap
        hit_normal = n_cap
        hit_color = ti.Vector([0.48, 0.16, 0.72])

    return min_t, hit_normal, hit_color


@ti.func
def phong_color(point, normal, base_color, camera_pos, light_pos):
    light_color = ti.Vector([1.0, 0.95, 0.88])
    l = normalize(light_pos - point)
    v = normalize(camera_pos - point)

    ambient = ka[None] * light_color * base_color
    diffuse_strength = ti.max(0.0, normal.dot(l))
    diffuse = kd[None] * diffuse_strength * light_color * base_color

    specular_strength = 0.0
    if use_blinn_phong[None] == 1:
        half_vec = normalize(l + v)
        specular_strength = ti.pow(ti.max(0.0, normal.dot(half_vec)), shininess[None])
    else:
        reflected = normalize(reflect(-l, normal))
        specular_strength = ti.pow(ti.max(0.0, reflected.dot(v)), shininess[None])
    specular = ks[None] * specular_strength * light_color

    visibility = 1.0
    if enable_shadow[None] == 1:
        shadow_origin = point + normal * EPS * 8.0
        shadow_dir = l
        shadow_t, _, _ = scene_intersect(shadow_origin, shadow_dir)
        light_distance = (light_pos - point).norm()
        if shadow_t > 0.0 and shadow_t < light_distance:
            visibility = 0.0

    return ambient + visibility * (diffuse + specular)


@ti.func
def background(rd):
    t = 0.5 * (rd.y + 1.0)
    return (1.0 - t) * ti.Vector([0.04, 0.11, 0.13]) + t * ti.Vector([0.18, 0.27, 0.34])


@ti.kernel
def render():
    camera_pos = ti.Vector([0.0, 0.0, 5.0])
    light_pos = ti.Vector([light_pos_x[None], light_pos_y[None], light_pos_z[None]])

    for i, j in pixels:
        u = (ti.cast(i, ti.f32) - RES_X * 0.5) / RES_Y * 2.0
        v = (ti.cast(j, ti.f32) - RES_Y * 0.5) / RES_Y * 2.0
        ro = camera_pos
        rd = normalize(ti.Vector([u, v, -1.0]))

        t, normal, obj_color = scene_intersect(ro, rd)
        color = background(rd)
        if t < 1e9:
            p = ro + rd * t
            color = phong_color(p, normal, obj_color, camera_pos, light_pos)

        pixels[i, j] = ti.math.clamp(color, 0.0, 1.0)


def initialize_controls():
    ka[None] = 0.20
    kd[None] = 0.72
    ks[None] = 0.55
    shininess[None] = 32.0
    light_pos_x[None] = 2.0
    light_pos_y[None] = 3.0
    light_pos_z[None] = 4.0
    use_blinn_phong[None] = 1
    enable_shadow[None] = 1


def main():
    initialize_controls()
    window = ti.ui.Window("Work4: Phong and Blinn-Phong Shading", (RES_X, RES_Y))
    canvas = window.get_canvas()
    gui = window.get_gui()

    while window.running:
        render()
        canvas.set_image(pixels)

        with gui.sub_window("Material Parameters", 0.68, 0.04, 0.30, 0.34):
            ka[None] = gui.slider_float("Ka Ambient", ka[None], 0.0, 1.0)
            kd[None] = gui.slider_float("Kd Diffuse", kd[None], 0.0, 1.0)
            ks[None] = gui.slider_float("Ks Specular", ks[None], 0.0, 1.0)
            shininess[None] = gui.slider_float("Shininess", shininess[None], 1.0, 128.0)
            light_pos_x[None] = gui.slider_float("Light X", light_pos_x[None], -5.0, 5.0)
            light_pos_y[None] = gui.slider_float("Light Y", light_pos_y[None], 0.5, 8.0)
            light_pos_z[None] = gui.slider_float("Light Z", light_pos_z[None], -2.0, 8.0)
            use_blinn_phong[None] = gui.slider_int("Blinn-Phong", use_blinn_phong[None], 0, 1)
            enable_shadow[None] = gui.slider_int("Hard Shadow", enable_shadow[None], 0, 1)

        window.show()


if __name__ == "__main__":
    main()
