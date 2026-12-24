"""把要用的扫描图转成内存映射的小 npy（2048/1024/512/256），合成时不占内存、不用反复解码。"""
import os as _os; ROOT_DIR = _os.environ.get('HOMETOWN_ROOT') or _os.path.abspath(__file__).rsplit('/scene/', 1)[0]      # 仓库根目录
import cv2, numpy as np, os, sys
R=ROOT_DIR; SRC=R+'/scene/work/ground/src'; PH=R+'/assets/ph/tex'; O=SRC+'/npy'; os.makedirs(O,exist_ok=True); cv2.setNumThreads(2)
N='forest_ground_04 brown_mud_dry grass_path_3 dirt forest_ground_06 farm_soil concrete_floor_02 scuffed_cement granular_concrete dirty_concrete concrete_floor_worn_02 concrete_moss brown_mud_leaves_01'.split()
for n in (sys.argv[1:] or N):
    for k in ('diff','disp'):
        if os.path.exists(f'{O}/{n}_{k}_256.npy'): continue
        p=next((f'{d}/{n}/{k}.{e}' for d in (SRC,PH) for e in ('jpg','png') if os.path.exists(f'{d}/{n}/{k}.{e}')),None)
        if p is None: print('缺',n,k); continue
        im=cv2.imread(p,cv2.IMREAD_UNCHANGED if k=='disp' else (cv2.IMREAD_REDUCED_COLOR_2 if '/src/' in p else cv2.IMREAD_COLOR))
        if k=='disp':
            if im.ndim==3: im=im[...,0]
            im=cv2.resize(im,(2048,2048),interpolation=cv2.INTER_AREA) if im.shape[0]>2048 else im
            f=im.astype('f4'); f=(f-f.mean())/(f.std()+1e-6); im=np.clip(f*4000+32768,0,65535).astype('u2')      # 标准差=4000
        else: im=im[...,::-1].copy(); im=cv2.resize(im,(2048,2048),interpolation=cv2.INTER_AREA) if im.shape[0]!=2048 else im
        for s in (2048,1024,512,256):
            np.save(f'{O}/{n}_{k}_{s}.npy', im if s==2048 else cv2.resize(im,(s,s),interpolation=cv2.INTER_AREA))
        print(n,k,p[-40:],flush=True)
