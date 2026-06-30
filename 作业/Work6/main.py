import math

import taichi as ti


ti.init(arch=ti.cpu)

RES = 256
TARGET_LIGHT = [0.8, 0.8, 0.2]

target_pixels = ti.field(dtype=ti.f32, shape=(RES, RES))
display_pixels = ti.field(dtype=ti.f32, shape=(RES * 2, RES))

loss = ti.field(dtype=ti.f32, shape=(), needs_grad=True)
light_pos = ti.Vector.field(3, dtype=ti.f32, shape=(), needs_grad=True)

sphere_center = ti.Vector([0.5, 0.5, 0.5])
sphere_radius = 0.3


@ti.kernel
def generate_target():
    for i, j in target_pixels:
        x = (i + 0.5) / RES
        y = (j + 0.5) / RES
        dx = x - sphere_center[0]
        dy = y - sphere_center[1]
        dist_sq = dx * dx + dy * dy

        if dist_sq < sphere_radius * sphere_radius:
            dz = ti.sqrt(sphere_radius * sphere_radius - dist_sq)
            z = sphere_center[2] - dz
            p = ti.Vector([x, y, z])
            normal = (p - sphere_center).normalized()
            target_light = ti.Vector(TARGET_LIGHT)
            light_dir = (target_light - p).normalized()
            target_pixels[i, j] = ti.max(0.0, ti.min(1.0, normal.dot(light_dir)))
        else:
            target_pixels[i, j] = 0.0


@ti.kernel
def render_and_compute_loss():
    for i, j in target_pixels:
        x = (i + 0.5) / RES
        y = (j + 0.5) / RES
        dx = x - sphere_center[0]
        dy = y - sphere_center[1]
        dist_sq = dx * dx + dy * dy

        intensity = 0.0
        if dist_sq < sphere_radius * sphere_radius:
            dz = ti.sqrt(sphere_radius * sphere_radius - dist_sq)
            z = sphere_center[2] - dz
            p = ti.Vector([x, y, z])
            normal = (p - sphere_center).normalized()
            light_dir = (light_pos[None] - p).normalized()

            dot_val = normal.dot(light_dir)
            intensity = ti.max(0.1 * dot_val, dot_val)

        diff = intensity - target_pixels[i, j]
        loss[None] += (diff * diff) / (RES * RES)

        display_pixels[i, j] = target_pixels[i, j]
        display_pixels[i + RES, j] = ti.max(0.0, ti.min(1.0, intensity))


def adam_update(iteration, m, v, lr=0.02, beta1=0.9, beta2=0.999, eps=1e-8):
    grad = light_pos.grad[None]
    pos = light_pos[None]
    for c in range(3):
        m[c] = beta1 * m[c] + (1.0 - beta1) * grad[c]
        v[c] = beta2 * v[c] + (1.0 - beta2) * grad[c] * grad[c]
        m_hat = m[c] / (1.0 - beta1**iteration)
        v_hat = v[c] / (1.0 - beta2**iteration)
        pos[c] -= lr * m_hat / (math.sqrt(v_hat) + eps)
    light_pos[None] = pos


def main():
    generate_target()
    light_pos[None] = [0.2, 0.2, 0.8]

    m = [0.0, 0.0, 0.0]
    v = [0.0, 0.0, 0.0]

    gui = ti.GUI("Work6: Differentiable Rendering", res=(RES * 2, RES))

    print(f"Target Light Position: {TARGET_LIGHT}")
    print(f"Initial Light Position: [{light_pos[None][0]:.3f}, {light_pos[None][1]:.3f}, {light_pos[None][2]:.3f}]")
    print("-" * 40)

    iteration = 1
    while gui.running and iteration <= 300:
        for event in gui.get_events(ti.GUI.PRESS):
            if event.key == ti.GUI.ESCAPE:
                gui.running = False

        loss[None] = 0.0
        with ti.ad.Tape(loss=loss):
            render_and_compute_loss()

        adam_update(iteration, m, v)

        if iteration % 10 == 0 or iteration == 1:
            pos = light_pos[None]
            print(
                f"Iter {iteration:03d} | Loss: {loss[None]:.6f} | "
                f"Light Pos: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]"
            )

        gui.set_image(display_pixels)
        gui.show()
        iteration += 1

    while gui.running:
        for event in gui.get_events(ti.GUI.PRESS):
            if event.key == ti.GUI.ESCAPE:
                gui.running = False
        gui.set_image(display_pixels)
        gui.show()


if __name__ == "__main__":
    main()
