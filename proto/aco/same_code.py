# same_code.py OLD.so NEW.so DIR.. : do two builds of the compiler make the same code of every dumped shader (NAME-STAGE*.spv)?
# On the processor only, every shader, one process a core and library. Exit 0: the same.
import ctypes as C, glob, hashlib, os, re, subprocess, sys
if sys.argv[1] == '-one':
    lib = C.CDLL(sys.argv[2]); i, n = int(sys.argv[3]), int(sys.argv[4])
    class Out(C.Structure): _fields_ = [('code', C.POINTER(C.c_uint32)), ('code_dw', C.c_uint32), ('txt', C.c_char_p), ('disasm', C.c_char_p), ('pad', C.c_uint64 * 16)]
    for f in sorted(x for d in sys.argv[5:] for x in glob.glob(d + '/*.spv'))[i::n]:
        st = re.match(r'[0-9a-f]+-([a-z]+)', os.path.basename(f))
        st = st and st.group(1)
        if st not in ('cs', 'vs', 'ps'): continue
        b = open(f, 'rb').read(); a = (C.c_uint32 * (len(b) // 4)).from_buffer_copy(b); o = Out(); e = C.create_string_buffer(512)
        r = lib.ps4aco_compile(a, C.c_size_t(len(b) // 4), st.encode(), C.c_uint32(4), C.byref(o), e, C.c_size_t(512))
        print(os.path.basename(f), 'refused' if r else hashlib.sha256(C.string_at(o.code, o.code_dw * 4) + (o.txt or b'')).hexdigest()[:20])
    sys.exit()
n = 7; run = lambda so: [subprocess.Popen([sys.executable, '-I', __file__, '-one', so, str(i), str(n)] + sys.argv[3:], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for i in range(n)]
got = [sorted(l for p in ps for l in p.communicate()[0].splitlines()) for ps in (run(sys.argv[1]), run(sys.argv[2]))]
diff = sorted(set(got[0]) ^ set(got[1]))
print(len(got[0]), len(got[1]), 'shaders,', sum('refused' in l for l in got[1]), 'refused,', len(diff), 'lines differ'); print('\n'.join(diff[:12]))
sys.exit(bool(diff) or not got[0])
