#!/usr/bin/env python3
"""graft_draft.py 1.1.0 (2027-01-02): gives a Qwen3.5-shaped GGUF without a draft layer the draft layer of another file of the same shape (the last block, nextn).
Drafts only propose words, the model checks every one: the answers do not change, only the speed. graft_draft.py MODEL.gguf DONOR.gguf OUT.gguf
It needs the gguf package: pip install gguf, or PYTHONPATH=llama.cpp/gguf-py
1.1.0: lists with an entry a block (recurrent_layers, in newer files) get one for the new block too: llama.cpp refused the file"""
import sys
import gguf
from gguf import GGUFReader,GGUFWriter,GGUFValueType as V
a,d,o=sys.argv[1:4]; A,D=GGUFReader(a),GGUFReader(d); ar=A.fields['general.architecture'].contents()
na,nd=(R.fields[f'{ar}.block_count'].contents() for R in (A,D)); assert nd==na+1 and D.fields['general.architecture'].contents()==ar,(na,nd)
w=GGUFWriter(o,ar); seen=set()
def put(k,f,val=None):
    t=f.types[0]; v=f.contents() if val is None else val
    if k.startswith('GGUF.') or k=='general.architecture': return
    w.add_key_value(k,v,t,f.types[-1] if t==V.ARRAY else None); seen.add(k)
def longer(k,f):   # a list with an entry a block: the new block's is the donor's, or none (0, false: the draft layer has plain attention)
    if not k.startswith(ar+'.') or f.types[0]!=V.ARRAY or len(f.contents())!=na: return None
    g=D.fields.get(k); x=g.contents()[-1] if g and len(g.contents())==nd else type(f.contents()[0])(0); print('one entry more:',k,x); return f.contents()+[x]
for k,f in A.fields.items(): put(k,f,nd if k==f'{ar}.block_count' else longer(k,f))
for k,f in D.fields.items():
    if k not in seen and k.startswith(ar+'.') : print('from the donor:',k,f.contents()); put(k,f)
new=[t for t in D.tensors if t.name.startswith(f'blk.{na}.')]; print(len(A.tensors),'+',len(new),'tensors'); assert new
for t in list(A.tensors)+new: w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close(); print('written',o)
