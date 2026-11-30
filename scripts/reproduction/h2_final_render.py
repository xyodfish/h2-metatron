import os, json, sys, subprocess, math
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"
from h2_metatron.asset_audit import resolve_asset_root

sys.path.insert(0, str(resolve_asset_root(None) / "rl_training/mjlab"))
from src.tasks.supermimic.robot_h2 import JOINT_NAMES, robot_spec
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from h2curate import data as candidates

out = Path("runs/reproduction/final_showcase")
out.mkdir(parents=True, exist_ok=True)
order = [
    "直线行走",
    "站立饮水",
    "左手伸出并保持",
    "右手伸出并保持",
    "晃动手臂",
    "手势表达",
    "伸展",
    "直行起步",
    "弧线行走",
    "向左转步",
]
chosen = [
    min(
        (
            v
            for v in candidates
            if v["title"] == name
            and v["time"] >= 3
            and v["end"] in ("clip_end", "window_end")
        ),
        key=lambda v: v["mean"],
    )
    for name in order
]
scene = mj.MjSpec()
for name in ["robot", "ghost"]:
    s = robot_spec()
    for g in s.geoms:
        if g.group == 0:
            g.group = 3  # Hide collision shapes in the presentation scene.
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
model.vis.global_.offheight = 720
model.vis.headlight.ambient[:] = 0.24
model.vis.headlight.diffuse[:] = 0.48
model.vis.headlight.specular[:] = 0.52
model.light_dir[-1] = (-0.48, -0.40, -0.78)
model.light_diffuse[-1] = (0.74, 0.78, 0.84)
model.light_specular[-1] = (0.94, 0.97, 1.0)

# The replay model is used only for drawing archived/simulated poses.
shell_colors = {}
for geom_id in range(model.ngeom):
    body = model.body(model.geom_bodyid[geom_id]).name
    if model.geom_group[geom_id] != 1 or model.geom_type[geom_id] != mj.mjtGeom.mjGEOM_MESH:
        continue
    if not body.startswith("robot_"):
        continue
    dark = body.endswith(("head_yaw_link", "hip_pitch_link", "wrist_yaw_link", "ankle_pitch_link"))
    shell_colors[geom_id] = (0.18, 0.21, 0.25, 1) if dark else (0.70, 0.75, 0.80, 1)
data = mj.MjData(model)
idx = []
for prefix in ["robot_", "ghost_"]:
    base = int(model.joint(prefix + "floating_base_joint").qposadr[0])
    idx.append(
        list(range(base, base + 7))
        + [int(model.joint(prefix + n).qposadr[0]) for n in JOINT_NAMES]
    )
cam = mj.MjvCamera()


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


W, H = 800, 682
path = out / "H2_Metatron_五点跟踪_最终展示.mp4"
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
        "1600x900",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ],
    stdin=subprocess.PIPE,
)


def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Medium" if bold else "Regular")
        + ".ttc",
        size,
    )


titleF, subF, labelF, bodyF = font(38, True), font(20), font(24, True), font(22)
paper = "#f3f5f3"
ink = "#172b32"
cumulative = 0
manifest = []
with mj.Renderer(model, H, W) as ren:
    for ix, rec in enumerate(chosen):
        rows = rec["frames"]
        ref = np.array([v["reference"][:2] for v in rows])
        delta = ref[-1] - ref[0]
        mobile = ix in (0, 7, 8, 9)
        qw, qx, qy, qz = rows[0]["reference"][3:7]
        yaw = math.degrees(
            math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        )
        cam.azimuth = (
            math.degrees(math.atan2(delta[1], delta[0])) + 78 if mobile else yaw + 155
        )
        cam.elevation = -9 if mobile else -8
        cam.distance = 3.4 if mobile else 3.22
        center = (ref.max(0) + ref.min(0)) / 2
        frames = 0
        for i in range(0, len(rows), 2):
            row = rows[i]
            cam.lookat[:] = [
                *(0.75 * ref[i] + 0.25 * center if mobile else center),
                0.90,
            ]
            sheet = Image.new("RGB", (1600, 900), paper)
            draw = ImageDraw.Draw(sheet)
            draw.text((33, 8), rec["title"], font=titleF, fill=ink)
            draw.text(
                (1568, 24),
                "H2 METATRON   /   五点笛卡尔跟踪",
                font=labelF,
                fill=ink,
                anchor="rt",
            )
            for col in (0, 1):
                for ind, key in zip(idx, ["robot", "reference"]):
                    mpos = row[key]
                    data.qpos[ind] = mpos
                if col == 0:
                    data.qpos[idx[1][0]] += 1000
                mj.mj_forward(model, data)
                ren.update_scene(data, camera=cam)
                for surface in ren.scene.geoms[:ren.scene.ngeom]:
                    if surface.objtype == mj.mjtObj.mjOBJ_GEOM and surface.objid in shell_colors:
                        surface.rgba[:] = shell_colors[surface.objid]
                        surface.specular = 0.86
                        surface.shininess = 0.58
                if col:
                    for key, c in [
                        ("reference_xyz", (1, 0.13, 0.10, 1)),
                        ("actual_xyz", (0.05, 0.93, 1, 1)),
                    ]:
                        for pt in row[key]:
                            geom(
                                ren.scene, mj.mjtGeom.mjGEOM_SPHERE, [0.020] * 3, pt, c
                            )
                        for k in range(i, max(0, i - 17), -4):
                            for u, v in zip(
                                np.asarray(rows[k][key]),
                                np.asarray(rows[max(k - 4, 0)][key]),
                            ):
                                if np.linalg.norm(u - v) > 0.001:
                                    g = geom(
                                        ren.scene,
                                        mj.mjtGeom.mjGEOM_CAPSULE,
                                        [0] * 3,
                                        [0] * 3,
                                        c,
                                    )
                                    mj.mjv_connector(
                                        g, mj.mjtGeom.mjGEOM_CAPSULE, 0.0038, u, v
                                    )
                sheet.paste(Image.fromarray(ren.render()), (col * W, 110))
            draw.text((33, 69), "机器人实际动作", font=labelF, fill=ink)
            draw.text((W + 33, 69), "五点跟踪对照", font=labelF, fill=ink)
            draw.line((W, 110, W, 791), fill=paper, width=3)
            draw.text(
                (33, 808),
                f"五点学生  ·  9,000 轮      /      MJLab 仿真      /      原速",
                font=bodyF,
                fill=ink,
            )
            for x, color, label in [
                (834, "#9351bf", "全身参考"),
                (1060, "#e94e44", "目标位置"),
                (1295, "#1197ae", "实际位置"),
            ]:
                draw.ellipse((x, 825, x + 13, 838), fill=color)
                draw.text((x + 23, 811), label, font=bodyF, fill=ink)
            draw.text(
                (34, 854),
                f"{ix + 1:02d} / {len(chosen)}      {row['t']:.2f} s",
                font=subF,
                fill="#47636b",
            )
            draw.text(
                (1567, 854),
                f"本段五点平均误差   {rec['mean']:.1f} cm",
                font=subF,
                fill="#47636b",
                anchor="rt",
            )
            proc.stdin.write(sheet.tobytes())
            frames += 1
        manifest.append(
            {k: rec[k] for k in ("title", "clip", "start", "time", "end", "mean")}
            | {"video_start_s": cumulative / 25}
        )
        cumulative += frames
proc.stdin.close()
assert proc.wait() == 0
(out / "showcase_cases.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2)
)
