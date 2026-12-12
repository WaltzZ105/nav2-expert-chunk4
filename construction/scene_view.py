import os
from pathlib import Path
import ctypes as C
import re
import numpy as np

ROOT=Path(os.environ['NAV2_SCENES'])
LIB=C.CDLL(str(Path(__file__).with_name('visibility.so')))
ptr=np.ctypeslib.ndpointer
LIB.load_mesh.argtypes=[ptr(np.float32,flags='C_CONTIGUOUS'),ptr(np.int32,flags='C_CONTIGUOUS'),ptr(np.int32,flags='C_CONTIGUOUS'),C.c_int]
LIB.load_mesh.restype=None
LIB.view.argtypes=[C.c_float]*4+[C.c_int]*2+[ptr(np.int32,flags='C_CONTIGUOUS'),ptr(np.float32,flags='C_CONTIGUOUS')]
LIB.view.restype=None

def load(scene):
    base=ROOT/scene;cats={};objects={}
    for line in base.with_suffix('.house').read_text().splitlines():
        v=line.split()
        if v and v[0]=='C':cats[int(v[1])]=v[3].replace('#',' ').replace('_',' ').lower()
        if v and v[0]=='O':objects[int(v[1])]=(int(v[3]),int(v[2]),list(map(float,v[4:7])))
    with base.with_name(base.stem+'_semantic.ply').open('rb') as f:
        lines=[]
        while True:
            line=f.readline().decode().strip();lines.append(line)
            if line=='end_header':break
        n=int(next(x.split()[-1] for x in lines if x.startswith('element vertex')))
        nf=int(next(x.split()[-1] for x in lines if x.startswith('element face')))
        assert 'format binary_little_endian 1.0' in lines and 'property int object_id' in lines
        vertex=np.fromfile(f,dtype=[('p','<f4',3),('rgb','u1',3)],count=n)
        faces=np.fromfile(f,dtype=[('n','u1'),('v','<i4',3),('id','<i4')],count=nf)
        assert len(faces)==nf and np.all(faces['n']==3) and faces['v'].min()>=0 and faces['v'].max()<n
        LIB.load_mesh(np.ascontiguousarray(vertex['p']),np.ascontiguousarray(faces['v']),np.ascontiguousarray(faces['id']),nf)
    return {i:(cats.get(k,''),reg,xyz) for i,(k,reg,xyz) in objects.items()}

def render(pos,yaw,height,w=80,h=60):
    ids=np.empty((h,w),np.int32);depth=np.empty((h,w),np.float32)
    LIB.view(pos[0],pos[1]+height,pos[2],yaw,w,h,ids,depth)
    return ids,depth
