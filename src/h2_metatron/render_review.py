"""Render the optional real-MJLab evaluation traces side by side."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .asset_audit import resolve_asset_root
from .evaluate import CASES


def render(directory, *, p6=False):
    sys.path.insert(0, str(resolve_asset_root(None) / "rl_training/mjlab"))
    from src.tasks.supermimic.robot_h2 import JOINT_NAMES, robot_spec

    scene = mujoco.MjSpec()
    for prefix in ("robot_", "ref_"):
        spec = robot_spec()
        if prefix == "ref_":
            for geom in spec.geoms:
                geom.material = ""
                geom.rgba = (.73, .34, .98, .26)
        scene.attach(child=spec, prefix=prefix, frame=scene.worldbody.add_frame())
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, .1), rgba=(.25,.30,.35,1))
    scene.worldbody.add_light(pos=(0,0,5), dir=(0,0,-1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    model = scene.compile()
    model.vis.headlight.ambient[:] = .6
    model.vis.headlight.diffuse[:] = .7
    data = mujoco.MjData(model)
    targets = []
    for prefix in ("robot_", "ref_"):
        base = int(model.joint(prefix+"floating_base_joint").qposadr[0])
        targets.append(list(range(base, base+7)) + [int(model.joint(prefix+n).qposadr[0]) for n in JOINT_NAMES])
    width, height = 448, 350
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 19)
    small = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.15, 130, -12
    if p6:
        cases = [("train_stand_hands", "训练集 · 站立手部"), ("train_side", "训练集 · 横移"),
                 ("train_change_speed", "训练集 · 步跑转换"), ("heldout_stand_body", "留出 · 站立手势"),
                 ("heldout_straight", "留出 · 直行"), ("heldout_turn", "留出 · 转向")]
        actors = ("teacher", "11000_31", "12820_31")
        labels = ("教师", "五点学生 · 11k", "五点学生 · 12.82k")
        source = directory / "traces"
    else:
        cases = list(zip(CASES, ("站立","直行","转向")))
        actors = ("teacher","posterior","prior")
        labels = ("教师","学生 · 完整参考","学生 · 五点输入")
        source = directory
    dest = directory / ("p6_cartesian.mp4" if p6 else "full_five.mp4")
    command = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1344x460",
               "-r","25","-i","-","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(dest)]
    with mujoco.Renderer(model, height, width) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for case, title in cases:
            traces = [json.loads((source / f"{case}_{actor}.json").read_text()) for actor in actors]
            last = max(len(t["frames"]) for t in traces)-1
            cache = {}
            for tick in range(last+1+25):
                sheet = Image.new("RGB", (1344,460), "#e9edf1")
                draw = ImageDraw.Draw(sheet)
                for col, (trace, actor) in enumerate(zip(traces, labels)):
                    k = min(tick,len(trace["frames"])-1)
                    row = trace["frames"][k]
                    ids = trace["five"]
                    pos = np.asarray(row["actual_xyz"])[ids]
                    ref = np.asarray(row["reference_xyz"])[ids]
                    if cache.get(col, (-1,))[0] != k:
                        for index, key in zip(targets, ("robot","reference")):
                            data.qpos[index] = row[key]
                        mujoco.mj_forward(model,data)
                        cam.lookat[:] = (*row["reference"][:2], .91)
                        renderer.update_scene(data,camera=cam)
                        for points,color in ((ref,(1,.1,.1,1)),(pos,(.05,.85,.95,1))):
                            for point in points:
                                sc = renderer.scene
                                mujoco.mjv_initGeom(sc.geoms[sc.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                                   np.full(3,.028),point,np.eye(3).ravel(),np.array(color,np.float32))
                                sc.ngeom += 1
                        if case == "stand" and actor == "教师" and row["t"] >= .12:
                            sc = renderer.scene
                            geom = sc.geoms[sc.ngeom]
                            mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),
                                               np.zeros(3),np.eye(3).ravel(),np.array((1,.8,.05,1),np.float32))
                            mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,.012,pos[4],ref[4])
                            sc.ngeom += 1
                        if p6:
                            sc = renderer.scene
                            for key, color in (("reference_xyz",(1,.12,.08,.85)),("actual_xyz",(.03,.85,.95,.85))):
                                indices = list(range(k, max(-1,k-21), -4))
                                for first, second in zip(indices,indices[1:]):
                                    start = np.asarray(trace["frames"][first][key])[ids]
                                    end = np.asarray(trace["frames"][second][key])[ids]
                                    for p, q in zip(start,end):
                                        if np.linalg.norm(p-q) < .0001:
                                            continue
                                        geom = sc.geoms[sc.ngeom]
                                        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),
                                                           np.zeros(3),np.eye(3).ravel(),np.array(color,np.float32))
                                        mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,.006,p,q)
                                        sc.ngeom += 1
                        cache[col] = k,Image.fromarray(renderer.render())
                    x = col*width
                    sheet.paste(cache[col][1], (x,35))
                    draw.text((x+8,3),f"{title}  |  {actor}",font=font,fill="#17212b")
                    ended = k == len(trace["frames"])-1
                    status = ("失败定格" if trace["result"]["first_failure_s"] else "完成") if ended else "跟踪中"
                    draw.text((x+8,386),f'{row["t"]:.2f} s  {status}   五点均误差 {np.linalg.norm(pos-ref,axis=1).mean()*100:.1f} cm',
                              font=small,fill="#17212b")
                draw.text((8,421),"紫色：全身参考     红点：同帧参考位置     青点：实际位置     半速播放",font=small,fill="#31475b")
                if case == "stand":
                    draw.text((720,421),"黄线：教师右踝与参考右踝的偏差",font=small,fill="#31475b")
                encoder.stdin.write(sheet.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("video encoding failed")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--p6",action="store_true")
    args = parser.parse_args()
    print(render(args.directory,p6=args.p6))
