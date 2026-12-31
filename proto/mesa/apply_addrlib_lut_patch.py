#!/usr/bin/env python3
"""Mesa's addrlib builds the address tables of a swizzle mode anew for every CPU copy of a texture, evaluating the whole
equation for each entry. This makes that several times cheaper with the same tables. Argument: the Mesa tree.
Check: tex_copy_test.c gives the same hashes with the old and the new libps4aco.so."""
import sys
p = sys.argv[1] + '/src/amd/addrlib/src/core/addrswizzler.cpp'
s=open(p).read()
if 'BCPS: linear' in s: sys.exit(print('already'))
for c,args in (('x','x, 0, 0, 0'),('y','0, y, 0, 0'),('z','0, 0, z, 0'),('s','0, 0, 0, s')):
    C=c.upper(); old=f"m_p{C}Lut[{c}] = EvalEquation({args});"
    assert s.count(old)==1
    s=s.replace(old,f"m_p{C}Lut[{c}] = (linear && ({c} & ({c} - 1))) ? m_p{C}Lut[{c} & ({c} - 1)] ^ m_p{C}Lut[{c} & (0u - {c})]\n{'    ' if c=='x' else '        '}                                              : EvalEquation({args});")
old='''    UINT_32 curOffset = 0;
    m_pXLut = &m_lutData[0];
'''
assert s.count(old)==1
s=s.replace(old,'''    // BCPS: linear. The equation only XORs coordinate bits, so an entry is the XOR of the entries of its bits; the full
    // evaluation of every entry took longer than most copies. Not if bits without a source lie inside the equation:
    // EvalEquation stops at them.
    bool linear = true, seen = false, hole = false;
    for (UINT_32 i = 0; i < ADDR_MAX_EQUATION_BIT; i++)
    {
        if (m_bit[i].value == 0)
        {
            hole = seen;
        }
        else
        {
            linear = linear && !hole;
            seen = true;
        }
    }

'''+old)
open(p,'w').write(s); print('patched')
