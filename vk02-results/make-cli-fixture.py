import struct
p='/tmp/rs-mellum-vk02-tiny.gguf'; data=open(p,'rb').read(); assert data[:4]==b'GGUF'; nt,nk=struct.unpack_from('<QQ',data,8); off=24
u32=lambda n:struct.pack('<I',n)
u64=lambda n:struct.pack('<Q',n)
def string(s):
 b=s.encode('utf-8'); return u64(len(b))+b
def skipstr():
 global off
 n=struct.unpack_from('<Q',data,off)[0];off+=8+n
def skipval(t):
 global off
 sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
 if t in sizes: off+=sizes[t]
 elif t==8: skipstr()
 elif t==9:
  sub=struct.unpack_from('<I',data,off)[0];n=struct.unpack_from('<Q',data,off+4)[0];off+=12
  for _ in range(n): skipval(sub)
 else: raise ValueError(t)
for _ in range(nk):
 skipstr();t=struct.unpack_from('<I',data,off)[0];off+=4;skipval(t)
meta_end=off
for _ in range(nt):
 skipstr();dims=struct.unpack_from('<I',data,off)[0];off+=4+8*dims+4+8
info_end=off; start=(off+31)//32*32
bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=list(bs); extra=0
for b in range(256):
 if b not in bs: bs.append(b);cs.append(256+extra);extra+=1
vocab=[chr(c) for c in cs]
def kv(k,t,v):return string(k)+u32(t)+v
def arr(t,values):return u32(t)+u64(len(values))+b''.join(values)
more=[kv('tokenizer.ggml.model',8,string('gpt2')),kv('tokenizer.ggml.pre',8,string('mellum2')),kv('tokenizer.ggml.tokens',9,arr(8,[string(x) for x in vocab])),kv('tokenizer.ggml.merges',9,arr(8,[])),kv('tokenizer.ggml.token_type',9,arr(5,[struct.pack('<i',1)]*256)),kv('tokenizer.ggml.eos_token_id',4,u32(0)),kv('tokenizer.ggml.add_bos_token',7,b'\0')]
header=data[:16]+u64(nk+len(more))+data[24:meta_end]+b''.join(more)+data[meta_end:info_end];header+=bytes((-len(header))%32)
open('/tmp/rs-mellum-vk02-tiny-cli.gguf','wb').write(header+data[start:])
