import struct,numpy as np
p='/tmp/rs-mellum-vk02-tiny-cli.gguf';d=open(p,'rb').read();nt,nk=struct.unpack_from('<QQ',d,8);o=24
U=lambda n:struct.pack('<I',n)
Q=lambda n:struct.pack('<Q',n)
def getstr():
 global o
 n=struct.unpack_from('<Q',d,o)[0];o+=8;s=d[o:o+n];o+=n;return s
def skip(t):
 global o
 sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
 if t in sizes:o+=sizes[t]
 elif t==8:getstr()
 elif t==9:
  v,n=struct.unpack_from('<IQ',d,o);o+=12
  for _ in range(n):skip(v)
 else:raise ValueError(t)
for _ in range(nk):getstr();t=struct.unpack_from('<I',d,o)[0];o+=4;skip(t)
meta=d[:o];ts=[]
for _ in range(nt):
 name=getstr();nd=struct.unpack_from('<I',d,o)[0];o+=4;dims=struct.unpack_from('<'+'Q'*nd,d,o);o+=8*nd;t,off=struct.unpack_from('<IQ',d,o);o+=12;ts.append((name,dims,t,off))
base=(o+31)//32*32;info=b'';payload=bytearray()
for name,dims,t,off in ts:
 payload.extend(bytes((-len(payload))%32));ptr=len(payload);count=np.prod(dims,dtype=np.int64).item()
 if t==30:
  v=np.frombuffer(d,dtype='<u2',count=count,offset=base+off).astype('<u4')<<16;buf=v.astype('<u4').tobytes();t=0
 elif t==0:buf=d[base+off:base+off+count*4]
 else:raise ValueError((name,t))
 payload.extend(buf);info+=Q(len(name))+name+U(len(dims))+b''.join(Q(x) for x in dims)+U(t)+Q(ptr)
header=meta+info;header+=bytes((-len(header))%32)
open('/tmp/rs-mellum-vk02-tiny-f32.gguf','wb').write(header+payload)
