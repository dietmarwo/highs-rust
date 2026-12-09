"""Per call site of highsLogDev/printf in a function of libhighs.so: the
format string and the byte loads (movsb/movzb) and pushes since the
previous call, to see how promoted int8/bool arguments reach a %ld."""
import re, subprocess, sys
lib, func = sys.argv[1], sys.argv[2]
sec = subprocess.run(['readelf', '-SW', lib], capture_output=True, text=True).stdout
ro = None
for line in sec.splitlines():
    m = re.search(r'\]\s+\.rodata\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', line)
    if m:
        ro = tuple(int(x, 16) for x in m.groups())
data = open(lib, 'rb').read()
def cstr(addr):
    va, off, size = ro
    if not (va <= addr < va + size):
        return None
    o = off + addr - va
    e = data.index(b'\0', o)
    return data[o:e].decode('latin1')
dis = subprocess.run(['objdump', '-d', '--no-show-raw-insn', '-C', lib, '--disassemble=' + func], capture_output=True, text=True).stdout
lines = [l for l in dis.splitlines() if re.match(r'\s+[0-9a-f]+:', l)]
block = []
for l in lines:
    block.append(l)
    if re.search(r'call.*(highsLogDev|printf|highsLogUser)', l):
        fmt = None
        for b in block:
            m = re.search(r'lea\s+0x[0-9a-f]+\(%rip\),%(rdx|rdi|rsi)\s+#\s+([0-9a-f]+)', b)
            if m:
                s = cstr(int(m.group(2), 16))
                if s and '%' in s:
                    fmt = s
        ext = [b.split(':', 1)[1].strip() for b in block if re.search(r'movsb|movzb|push|movsbl|cbw|cwtl|cltq|movslq', b)]
        print('CALL', l.split(':')[0].strip(), repr(fmt)[:110])
        for e in ext:
            print('     ', e)
        block = []
