"""Pick-and-place scene of the JEV model card's robot-arm protocol (MuJoCo), without any model call.

Copied from vl/demos/robot_arm.py of https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B
(commit b63f651, Apache-2.0, (c) AutoTrust), the code behind the "robot arm" results of the JEV-9B and
JEV-27B-VL model cards. Kept unchanged: the scene XML, Env (seeded scene generation, mocap gripper,
simplified grasp, success test), the zoom crop, the bisection servo and the two-phase episode. Changed:
the HTTP request to the model is replaced by an `ask(images, question, options) -> (probs, seconds)`
callable (it also gets the env, which only the scripted oracle reads), the renderers are closed after each episode, and MUJOCO_GL defaults to egl (headless nodes).

Two protocols:
  servo   (card's v2, "75% of 20 scenes" for JEV-27B-VL): per step two binary questions on the top camera
          (target left/right and above/below the reference); the arm moves by an adaptive bisection step;
          descent, grasp, lift and release are scripted.
  direct  (card's v1, "0 of 10" for JEV-27B-VL): one choice among 8 motor actions per step from the front
          and top cameras, the gripper state and the last 3 actions; at most 45 steps.
"""
import os
import random

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ACTIONS = ["move left", "move right", "move forward (away from the front camera)",
           "move backward (toward the front camera)", "lower the gripper", "raise the gripper",
           "close the gripper (grasp)", "open the gripper (release)"]
COLORS = {"red": "0.85 0.15 0.15 1", "green": "0.15 0.65 0.25 1", "blue": "0.15 0.3 0.85 1"}
STEP, ZSTEP, ZTOP, ZLOW, HALF = 0.04, 0.05, 0.25, 0.05, 0.02
MAX_STEPS = 45
ZCARRY = 0.15


def xml(cubes, tray):
    cube_xml = "".join(f'<body name="{n}" pos="{x} {y} {HALF + 0.001}"><freejoint name="j_{n}"/>'
                       f'<geom type="box" size="{HALF} {HALF} {HALF}" rgba="{COLORS[n]}" mass="0.05" friction="1 0.01 0.001"/></body>'
                       for n, (x, y) in cubes.items())
    tx, ty = tray
    return f"""<mujoco><option timestep="0.002"/>
<visual><headlight ambient=".3 .3 .3" diffuse=".3 .3 .3"/><global offwidth="640" offheight="480"/><quality shadowsize="2048"/></visual>
<asset><texture name="g" type="2d" builtin="checker" rgb1=".72 .70 .66" rgb2=".62 .60 .56" width="256" height="256"/>
<material name="g" texture="g" texrepeat="6 6"/></asset>
<worldbody>
<light pos="0 0 1.6" dir="0 0 -1" diffuse=".45 .45 .45" castshadow="false"/>
<geom type="plane" size=".45 .45 .01" material="g"/>
<geom type="box" size=".012 .012 .22" pos="-.42 .42 .22" rgba=".35 .35 .4 1" group="2"/><geom type="box" size=".012 .012 .22" pos=".42 .42 .22" rgba=".35 .35 .4 1" group="2"/>
<geom type="box" size=".43 .012 .012" pos="0 .42 .44" rgba=".35 .35 .4 1" group="2"/>
<body name="tray" pos="{tx} {ty} 0">
  <geom type="box" size=".065 .065 .003" pos="0 0 .003" rgba=".95 .8 .1 1"/>
  <geom type="box" size=".065 .004 .02" pos="0 .061 .02" rgba=".95 .8 .1 1"/><geom type="box" size=".065 .004 .02" pos="0 -.061 .02" rgba=".95 .8 .1 1"/>
  <geom type="box" size=".004 .065 .02" pos=".061 0 .02" rgba=".95 .8 .1 1"/><geom type="box" size=".004 .065 .02" pos="-.061 0 .02" rgba=".95 .8 .1 1"/>
</body>
{cube_xml}
<body name="dot" mocap="true" pos="0 0 .0015"><geom type="cylinder" size=".012 .001" rgba="0 0 0 0.85" contype="0" conaffinity="0"/></body>
<body name="arm" mocap="true" pos="0 0 {ZTOP}">
  <geom type="cylinder" size=".012 .2" pos="0 0 .23" rgba=".55 .55 .6 1" contype="0" conaffinity="0" group="2"/>
  <geom type="box" size=".035 .02 .015" rgba=".25 .25 .3 1" contype="0" conaffinity="0" group="2"/>
  <camera name="wrist" pos="0 0 -0.02" xyaxes="1 0 0 0 1 0" fovy="70"/>
</body>
<body name="fl" mocap="true" pos="-.03 0 {ZTOP - .035}"><geom type="box" size=".005 .015 .03" rgba=".15 .15 .15 1" contype="0" conaffinity="0" group="2"/></body>
<body name="fr" mocap="true" pos=".03 0 {ZTOP - .035}"><geom type="box" size=".005 .015 .03" rgba=".15 .15 .15 1" contype="0" conaffinity="0" group="2"/></body>
<camera name="front" pos="0 -0.78 0.62" xyaxes="1 0 0 0 0.62 0.78"/>
<camera name="top" pos="0 0 1.05" xyaxes="1 0 0 0 1 0"/>
</worldbody></mujoco>"""


class Env:
    def __init__(self, seed):
        r = random.Random(seed)
        while True:  # cubes and tray apart from each other, inside reach
            pts = [(round(r.uniform(-.3, .3), 3), round(r.uniform(-.25, .25), 3)) for _ in range(4)]
            if all(np.hypot(a[0] - b[0], a[1] - b[1]) > .12 for i, a in enumerate(pts) for b in pts[i + 1:]):
                break
        self.cubes = dict(zip(COLORS, pts[:3]))
        self.tray = pts[3]
        self.target = r.choice(list(COLORS))
        self.m = mujoco.MjModel.from_xml_string(xml(self.cubes, self.tray))
        self.d = mujoco.MjData(self.m)
        self.g = np.array([round(r.uniform(-.2, .2), 2), round(r.uniform(-.2, .2), 2), ZTOP])
        self.closed = False
        self.held = None
        self.ren = mujoco.Renderer(self.m, 300, 400)
        self.ren_top = mujoco.Renderer(self.m, 300, 300)
        self._pose()
        self.settle(200)

    def close(self):
        for r in (self.ren, self.ren_top):
            try:
                r.close()
            except Exception:  # EGL teardown errors are harmless
                pass

    def mocap(self, name):
        return self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)]

    def cube_q(self, n):
        return self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"j_{n}")]

    def cube_pos(self, n):
        a = self.cube_q(n)
        return self.d.qpos[a:a + 3].copy()

    def _pose(self):
        x, y, z = self.g
        w = 0.022 if self.closed else 0.03
        self.d.mocap_pos[self.mocap("arm")] = [x, y, z]
        self.d.mocap_pos[self.mocap("dot")] = [x, y, .0015]
        self.d.mocap_pos[self.mocap("fl")] = [x - w, y, z - .035]
        self.d.mocap_pos[self.mocap("fr")] = [x + w, y, z - .035]
        if self.held:
            a = self.cube_q(self.held)
            self.d.qpos[a:a + 3] = [x, y, z - .045]
            self.d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
            va = self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"j_{self.held}")]
            self.d.qvel[va:va + 6] = 0

    def settle(self, n=300):
        for _ in range(n):
            self._pose()
            mujoco.mj_step(self.m, self.d)

    def step(self, a):
        x, y, z = self.g
        if a == 0:
            x -= STEP
        elif a == 1:
            x += STEP
        elif a == 2:
            y += STEP
        elif a == 3:
            y -= STEP
        elif a == 4:
            z = max(ZLOW, z - ZSTEP)
        elif a == 5:
            z = min(ZTOP, z + ZSTEP)
        elif a == 6:
            self.closed = True
            if self.held is None and z <= ZLOW + 1e-6:
                near = [n for n in COLORS
                        if np.hypot(*(self.cube_pos(n)[:2] - [x, y])) < 0.03 and self.cube_pos(n)[2] < .06]
                self.held = near[0] if near else None
        elif a == 7:
            self.closed = False
            self.held = None
        self.g = np.clip([x, y, z], [-.38, -.32, ZLOW], [.38, .36, ZTOP])
        self.settle()

    def done(self):
        p = self.cube_pos(self.target)
        return (self.held is None and abs(p[0] - self.tray[0]) < .06 and abs(p[1] - self.tray[1]) < .06
                and p[2] < .06)

    def images(self):
        self.ren.update_scene(self.d, camera="front")
        f = Image.fromarray(self.ren.render())
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 0  # hide gantry and arm column from above
        self.ren_top.update_scene(self.d, camera="top", scene_option=opt)
        t = Image.fromarray(self.ren_top.render())
        return f, t


def zoom(env, t, half=60):
    """Crop of the top image centred on the black dot (projected position), upscaled 2.5x."""
    f = (t.height / 2) / np.tan(np.radians(45 / 2))
    u = t.width / 2 + f * env.g[0] / 1.05
    v = t.height / 2 - f * env.g[1] / 1.05
    u, v = int(np.clip(u, half, t.width - half)), int(np.clip(v, half, t.height - half))
    return t.crop((u - half, v - half, u + half, v + half)).resize((300, 300), Image.BICUBIC)


# ---------------------------------------------------------------- servo protocol (card's v2)

def servo(env, ask, what, ref, log, frames, phase, max_iter=36):
    """Move the gripper over `what` by an adaptive bisection on each axis, driven only by two decisions per step:
    is `what` left or right of `ref`, and above or below it, in the top camera image (plus a zoomed view of the
    area around the gripper once the steps are small). A flipped answer halves that axis' step; three equal
    answers in a row double it."""
    step, hist = {"x": 0.08, "y": 0.08}, {"x": [], "y": []}
    for _ in range(max_iter):
        f, t = env.images()
        imgs = [("Top camera image:", t)]
        if max(step.values()) <= 0.04:
            imgs.append(("Zoomed top view around the black dot (2.5x):", zoom(env, t)))
        q_lr = f"In the top camera view, is the {what} to the left or to the right of the {ref}?"
        q_ud = f"In the top camera view, is the {what} above or below the {ref}?"
        plr, l1 = ask(imgs, q_lr, ["left", "right"], env=env)
        pud, l2 = ask(imgs, q_ud, ["above", "below"], env=env)
        sx = -1 if plr[0] > plr[1] else 1
        sy = 1 if pud[0] > pud[1] else -1
        for ax, sgn in (("x", sx), ("y", sy)):
            h = hist[ax]
            if h and sgn != h[-1]:
                step[ax] /= 2
            elif len(h) >= 2 and h[-1] == h[-2] == sgn:
                step[ax] = min(0.08, step[ax] * 2)
            h.append(sgn)
        log["decisions"] += 2
        log["lat"] += [l1, l2]
        log["steps"].append({"phase": phase, "gripper": [round(float(v), 4) for v in env.g],
                             "p_left_right": plr, "p_above_below": pud, "zoom": len(imgs) > 1})
        if frames is not None:
            frames.append((f, t, f"{phase} | left {plr[0]:.2f} right {plr[1]:.2f} | above {pud[0]:.2f} below {pud[1]:.2f}"))
        if step["x"] < 0.012 and step["y"] < 0.012:
            return
        env.g = np.clip(env.g + [sx * step["x"], sy * step["y"], 0], [-.38, -.32, ZLOW], [.38, .36, ZTOP])
        env.settle(150)


def episode_servo(seed, ask, frames=None):
    env = Env(seed)
    log = {"decisions": 0, "lat": [], "steps": []}
    try:
        servo(env, ask, f"{env.target} cube", "black dot", log, frames, "1 move over the cube")
        c = env.cube_pos(env.target)
        log["err_cube_cm"] = round(100 * float(np.hypot(c[0] - env.g[0], c[1] - env.g[1])), 1)
        env.g[2] = ZLOW
        env.settle()
        env.step(6)  # lower and grasp
        grasped = env.held == env.target
        env.g[2] = ZCARRY
        env.settle()
        servo(env, ask, "yellow tray", f"{env.target} cube held by the gripper", log, frames, "2 carry it over the tray")
        log["err_tray_cm"] = round(100 * float(np.hypot(env.tray[0] - env.g[0], env.tray[1] - env.g[1])), 1)
        env.step(7)
        env.settle(600)  # release
        ok = env.done()
        if frames is not None:
            f, t = env.images()
            frames.append((f, t, "done" if ok else "missed"))
    finally:
        env.close()
    return {"seed": seed, "protocol": "servo", "target": env.target, "grasped": bool(grasped), "success": bool(ok),
            "decisions": log["decisions"], "latency_s": log["lat"], "err_cube_cm": log.get("err_cube_cm"),
            "err_tray_cm": log.get("err_tray_cm"), "steps": log["steps"]}


# ---------------------------------------------------------------- direct protocol (card's v1)

def episode_direct(seed, ask, frames=None):
    env = Env(seed)
    hist, lat, steps, ok = [], [], [], False
    try:
        for _ in range(MAX_STEPS):
            f, t = env.images()
            grip = (("closed, holding the " + env.held + " cube") if env.held
                    else ("closed, holding nothing" if env.closed else "open"))
            height = ("raised" if env.g[2] >= ZTOP - 1e-6
                      else ("lowest (at cube height)" if env.g[2] <= ZLOW + 1e-6 else "in between"))
            imgs = [("Front camera:", f),
                    ("Top camera (the black dot is directly under the gripper; up in this image is forward):", t)]
            context = (f"Task: pick up the {env.target} cube and put it in the yellow tray.\nGripper: {grip}.\n"
                       f"Gripper height: {height}.\nLast actions: {'; '.join(hist[-3:]) if hist else 'none'}\n")
            p, s = ask(imgs, context + "Which action should the robot take next?", ACTIONS, env=env)
            lat.append(s)
            a = int(np.argmax(p))
            steps.append({"gripper": [round(float(v), 4) for v in env.g], "probs": p, "action": ACTIONS[a]})
            if frames is not None:
                frames.append((f, t, f"step {len(hist) + 1}: {ACTIONS[a].split(' (')[0]} ({p[a]:.2f})"))
            env.step(a)
            hist.append(ACTIONS[a].split(" (")[0])
            if env.done():
                ok = True
                break
    finally:
        env.close()
    return {"seed": seed, "protocol": "direct", "target": env.target, "success": ok, "decisions": len(hist),
            "actions": hist, "latency_s": lat, "steps": steps}
