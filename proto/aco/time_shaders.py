# time_shaders.py LIB DIR [N]: times ps4aco_compile over shaders dumped with BCPS_SHC_DUMP=DIR and prints a digest of all code words (the same digest = the same code)
import ctypes as C,sys,glob,time,hashlib,os
lib=C.CDLL(sys.argv[1]); fs=sorted(glob.glob(sys.argv[2]+'/*-ps-*.spv')); n=int(sys.argv[3]) if len(sys.argv)>3 else 60
fs=fs[::max(1,len(fs)//n)][:n]
class Out(C.Structure): _fields_=[('code',C.POINTER(C.c_uint32)),('code_dw',C.c_uint32),('txt',C.c_char_p),('disasm',C.c_char_p),('pad',C.c_uint64*16)]
h=hashlib.sha256(); ts=[]; bad=0; dw=0
for rnd in range(int(os.environ.get('R','1'))):
  for f in fs:
    b=open(f,'rb').read(); a=(C.c_uint32*(len(b)//4)).from_buffer_copy(b); o=Out(); e=C.create_string_buffer(512)
    t=time.time(); r=lib.ps4aco_compile(a,C.c_size_t(len(b)//4),b'psms',C.c_uint32(0x4),C.byref(o),e,C.c_size_t(512)); ts.append(time.time()-t)
    if r: bad+=1; continue
    c=C.string_at(o.code,o.code_dw*4); h.update(c); dw+=o.code_dw
ts.sort(); print('disasm',len(o.disasm or b''),(o.disasm or b'')[:80]); print('n',len(ts),'bad',bad,'mean %.1f med %.1f max %.1f ms'%(sum(ts)/len(ts)*1e3,ts[len(ts)//2]*1e3,ts[-1]*1e3),'dw',dw,h.hexdigest()[:16])
