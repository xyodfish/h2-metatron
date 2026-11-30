import os, json, sys, subprocess, math
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
from h2_metatron.asset_audit import resolve_asset_root

sys.path.insert(0, str(resolve_asset_root(None) / "rl_training/mjlab"))
from src.tasks.supermimic.robot_h2 import JOINT_NAMES, robot_spec
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

d = Path("runs/h2_metatron_p5_initial_pelvis_seed42/tracking_video")
d = d / "seven_straights"
scene = mj.MjSpec()
for name in ["robot", "ghost"]:
    s = robot_spec()
    if name == "ghost":
        for g in s.geoms:
            g.material = ""
            g.rgba = (0.70, 0.32, 0.99, 0.24)
    scene.attach(child=s, prefix=name + "_", frame=scene.worldbody.add_frame())
scene.worldbody.add_geom(
    type=mj.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1), rgba=(0.28, 0.33, 0.39, 1)
)
origin = np.zeros(2)
for axis in range(2):
    for offset in np.arange(-4, 4.1, 0.5):
        pos = [*origin, 0.001]
        pos[axis] += offset
        size = [4, 4, 0.001]
        size[axis] = 0.008 if offset == 0 else 0.003
        scene.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=(0.55, 0.62, 0.66, 1),
            contype=0,
            conaffinity=0,
        )
scene.worldbody.add_light(
    pos=(0, 0, 5), dir=(0, 0, -1), type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
)
model = scene.compile()
model.vis.global_.offwidth = 960
model.vis.global_.offheight = 540
model.vis.headlight.ambient[:] = 0.6
data = mj.MjData(model)
idx = []
for prefix in ["robot_", "ghost_"]:
    base = int(model.joint(prefix + "floating_base_joint").qposadr[0])
    idx.append(
        list(range(base, base + 7))
        + [int(model.joint(prefix + n).qposadr[0]) for n in JOINT_NAMES]
    )
cam = mj.MjvCamera()
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22)


def geom(sc, typ, size, pos, color):
    g = sc.geoms[sc.ngeom]
    mj.mjv_initGeom(
        g,
        typ,
        np.asarray(size, float),
        np.asarray(pos, float),
        np.eye(3).ravel(),
        np.array(color, np.float32),
    )
    sc.ngeom += 1
    return g


w, h = 544, 396
H = 520
out = d / "seven_straights_comparison.mp4"
proc = subprocess.Popen(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{3 * w}x{H}",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ],
    stdin=subprocess.PIPE,
)
small = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18)
summary = []
with mj.Renderer(model, h, w) as ren:
    for n, file in enumerate(sorted(d.glob("[0-9]*.json"))):
        rec = json.loads(file.read_text())
        actors = rec["actors"]
        r = max((a["frames"] for a in actors.values()), key=len)
        ref = np.array([v["reference"][:2] for v in r])
        delta = ref[-1] - ref[0]
        cam.lookat[:] = [*((ref.min(0) + ref.max(0)) / 2), 0.88]
        cam.azimuth = math.degrees(math.atan2(delta[1], delta[0])) + 80
        cam.elevation = -10
        cam.distance = max(3.0, 2.2 + np.linalg.norm(delta) * 0.8)
        contacts = np.asarray(rec["reference_contacts"], bool)
        events = {}
        step = 0
        for t, feet in enumerate(contacts[1:] & ~contacts[:-1]):
            if feet.any():
                step += 1
                events[t] = (
                    step,
                    "双脚" if feet.all() else ("左脚" if feet[0] else "右脚"),
                )
        caches = {}
        switch = "起始支撑"
        stats = {}
        for a, v in actors.items():
            frames = v["frames"]
            errors = np.asarray(
                [
                    np.linalg.norm(
                        np.array(row["actual_xyz"])[3:, :2]
                        - np.array(row["reference_xyz"])[3:, :2],
                        axis=1,
                    )
                    * 100
                    for row in frames
                ]
            )
            first = None
            for i in range(len(errors) - 4):
                hit = (errors[i : i + 5] >= 10).all(0)
                if hit.any():
                    first = (i, "双" if hit.all() else ("左" if hit[0] else "右"))
                    break
            stats[a] = (len(frames) / 50, first)
        summary.append((rec["case"], rec["start_frame"], stats, events))
        for tick in range(150 + 12):
            i = min(tick, 149)
            if i in events:
                num, foot = events[i]
                switch = f"参考第 {num} 次落脚 · {foot}"
            sheet = Image.new("RGB", (3 * w, H), "#edf2f5")
            draw = ImageDraw.Draw(sheet)
            for col, (a, title) in enumerate(
                [
                    ("teacher", "老师"),
                    ("9000", "五点学生 · 9k"),
                    ("12820", "五点学生 · 12.82k"),
                ]
            ):
                rows = actors[a]["frames"]
                k = min(i, len(rows) - 1)
                row = rows[k]
                xy = np.asarray(row["actual_xyz"])
                tar = np.asarray(row["reference_xyz"])
                if caches.get(a, (-1,))[0] != k:
                    for ind, key in zip(idx, ["robot", "reference"]):
                        data.qpos[ind] = row[key]
                    mj.mj_forward(model, data)
                    ren.update_scene(data, camera=cam)
                    sc = ren.scene
                    for pts, key, c in [
                        (tar, "reference_xyz", (1, 0.12, 0.08, 1)),
                        (xy, "actual_xyz", (0.05, 0.9, 1, 1)),
                    ]:
                        for pt in pts:
                            geom(sc, mj.mjtGeom.mjGEOM_SPHERE, [0.021] * 3, pt, c)
                        for t in range(k, max(0, k - 16), -3):
                            for u, v in zip(
                                np.asarray(rows[t][key])[3:],
                                np.asarray(rows[max(t - 3, 0)][key])[3:],
                            ):
                                if np.linalg.norm(u - v) > 0.001:
                                    g = geom(
                                        sc,
                                        mj.mjtGeom.mjGEOM_CAPSULE,
                                        [0] * 3,
                                        [0] * 3,
                                        c,
                                    )
                                    mj.mjv_connector(
                                        g, mj.mjtGeom.mjGEOM_CAPSULE, 0.005, u, v
                                    )
                    caches[a] = (k, Image.fromarray(ren.render()))
                x = col * w
                sheet.paste(caches[a][1], (x, 39))
                end = k == len(rows) - 1
                failed = actors[a]["result"]["first_failure_s"] is not None
                state = ("提前结束 · 定格" if failed else "完成") if end else "跟踪中"
                draw.text(
                    (x + 10, 3),
                    f"{rec['case']}   |   {title}   {row['t']:.2f} s   {state}",
                    font=font,
                    fill="#192935",
                )
                e = np.linalg.norm(xy[3:, :2] - tar[3:, :2], axis=1) * 100
                draw.text(
                    (x + 10, 438),
                    f"脚踝水平偏差   左 {e[0]:.1f} cm   右 {e[1]:.1f} cm",
                    font=small,
                    fill="#243948",
                )
                first = stats[a][1]
                if first and k >= first[0]:
                    draw.text(
                        (x + 10, 463),
                        f"{first[1]}踝首次持续偏离 10 cm：{(first[0] + 1) / 50:.2f} s",
                        font=small,
                        fill="#8a381c",
                    )
            draw.text(
                (10, 490),
                f"{n + 1}/7    {switch}    |    红：参考    青：实际    紫：参考鬼影    |    半速回放    地格 0.5 m",
                font=small,
                fill="#233542",
            )
            proc.stdin.write(sheet.tobytes())
proc.stdin.close()
assert proc.wait() == 0
(d / "walk_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
