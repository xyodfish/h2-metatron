import os,json,sys,subprocess,math
from pathlib import Path
os.environ['MUJOCO_GL']='egl'
from h2_metatron.asset_audit import resolve_asset_root
sys.path.insert(0,str(resolve_asset_root(None)/'rl_training/mjlab'))
from src.tasks.supermimic.robot_h2 import JOINT_NAMES,robot_spec
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont
d=Path('runs/h2_metatron_p5_initial_pelvis_seed42/tracking_video')
r=json.loads((d/'traces/forward_9000.json').read_text())['frames']
scene=mj.MjSpec()
for name in ['robot','ghost']:
 s=robot_spec()
 if name=='ghost':
  for g in s.geoms:g.material='';g.rgba=(.70,.32,.99,.24)
 scene.attach(child=s,prefix=name+'_',frame=scene.worldbody.add_frame())
scene.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE,size=(0,0,.1),rgba=(.28,.33,.39,1))
origin=np.array(r[0]['reference'][:2]);end=np.array(r[-1]['reference'][:2]);center=(origin+end)/2
for axis in range(2):
 for offset in np.arange(-4,4.1,.5):
  pos=[*origin,.001];pos[axis]+=offset
  size=[4,4,.001];size[axis]=.008 if offset==0 else .003
  scene.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX,pos=pos,size=size,rgba=(.55,.62,.66,1),contype=0,conaffinity=0)
scene.worldbody.add_light(pos=(0,0,5),dir=(0,0,-1),type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
model=scene.compile();model.vis.global_.offwidth=960;model.vis.global_.offheight=540;model.vis.headlight.ambient[:]=.6
data=mj.MjData(model);idx=[]
for prefix in ['robot_','ghost_']:
 base=int(model.joint(prefix+'floating_base_joint').qposadr[0]);idx.append(list(range(base,base+7))+[int(model.joint(prefix+n).qposadr[0]) for n in JOINT_NAMES])
cam=mj.MjvCamera();cam.lookat[:]=[*center,.87];delta=end-origin
cam.azimuth=math.degrees(math.atan2(delta[1],delta[0]))+83
cam.elevation=-10;cam.distance=max(3.4,1.9+np.linalg.norm(delta)*.8)
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
def geom(sc,typ,size,pos,color):
 g=sc.geoms[sc.ngeom];mj.mjv_initGeom(g,typ,np.asarray(size,float),np.asarray(pos,float),np.eye(3).ravel(),np.array(color,np.float32));sc.ngeom+=1;return g
out=d/'forward_walking_9000.mp4'
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x616','-r','25','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
with mj.Renderer(model,540,960) as ren:
 for step,label in [(2,'原速'),(1,'半速回放')]:
  for i in range(0,len(r),step):
   row=r[i]
   for ind,key in zip(idx,['robot','reference']):data.qpos[ind]=row[key]
   mj.mj_forward(model,data);ren.update_scene(data,camera=cam)
   for key,c in [('reference_xyz',(1,.10,.08,1)),('actual_xyz',(.05,.9,1,1))]:
    pts=np.asarray(row[key]);sc=ren.scene
    for pt in pts:geom(sc,mj.mjtGeom.mjGEOM_SPHERE,[.023]*3,pt,c)
    for k in range(i,max(0,i-18),-3):
     for a,b in zip(np.asarray(r[k][key]),np.asarray(r[max(k-3,0)][key])):
      if np.linalg.norm(a-b)>.001:
       g=geom(sc,mj.mjtGeom.mjGEOM_CAPSULE,[0]*3,[0]*3,c);mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.004,a,b)
   img=Image.new('RGB',(960,616),'#edf2f5');img.paste(Image.fromarray(ren.render()),(0,38));draw=ImageDraw.Draw(img);draw.text((12,2),f'H2 五点学生 9,000 轮   |   向前行走   |   {label}   {row["t"]:.2f} s',font=font,fill='#14232d')
   draw.text((12,579),'紫色鬼影：参考动作     红：目标     青：实际     地面每格 0.5 m',font=font,fill='#14232d')
   proc.stdin.write(img.tobytes())
proc.stdin.close();assert proc.wait()==0
