#!/usr/bin/env python3
"""cache_sim.py 1.0.0 - prompt tokens that recorded requests make the engine read, under other ways to keep conversations; no card.
Pages of P tokens shared by prompts with the same start, states of the recurrent layers (33.3 MB a card) at some positions. Numbers only.

cache_sim.py REQUESTS.ndjson.gz [GB_A_CARD ...]"""
import gzip,json,hashlib,collections,sys
if len(sys.argv)<2: sys.exit(__doc__)
KB=14.76e3; ST=33.3e6; P=512
Q=[]; ans={}
try:
    with gzip.open(sys.argv[1],'rt') as f:
        for l in f:
            try: d=json.loads(l)
            except Exception: continue
            if d['event']=='request' and 'body' in d: Q.append(d)
            if d['event']=='answer': ans[d['id']]=d
except EOFError: pass
def ser(b):
    s=json.dumps(b.get('tools') or [],ensure_ascii=False)
    if 'messages' in b: s+=''.join('\x01'+x.get('role','')+'\x02'+(x.get('content') if isinstance(x.get('content'),str) else json.dumps(x.get('content'),ensure_ascii=False))+json.dumps(x.get('tool_calls') or [],ensure_ascii=False) for x in b['messages'])
    else: s+='\x03'+str(b.get('system') or '')+'\x04'+str(b.get('prompt') or '')
    return s
D=[]
for d in Q:
    n=((ans.get(d['id']) or {}).get('metrics') or {}).get('prompt_eval_count')
    if n: D.append((ser(d['body']),n))
cpt=sum(len(s) for s,n in D)/sum(n for s,n in D); pc=int(P*cpt)
print(len(D),'requests,',sum(n for s,n in D),'prompt tokens, %.2f characters a token'%cpt)
def keys(s):
    h=hashlib.sha1(); o=[]
    for i in range(0,len(s)-pc+1,pc): h.update(s[i:i+pc].encode()); o.append(h.digest()[:10])
    return o
K=[keys(s) for s,n in D]
def sim(gb,every,branch,share=True):
    lru=collections.OrderedDict(); used=0; read=0; seen=set()   # key of the page -> [bytes of the page, has a state]
    for (s,n),k in zip(D,K):
        hit=0; com=0
        for i,x in enumerate(k):
            if x not in lru: break
            com=i+1
            if lru[x][1]: hit=i+1
        full=k[-1] if k else None
        kept=min(n-1,hit*P); 
        if k and hit==len(k): kept=max(kept,min(n-1,int(len(k)*pc/len(s)*n)))
        read+=n-kept
        marks=set(j for j in range(len(k)) if every and (j+1)%(every//P)==0) | ({len(k)-1} if k else set())
        if branch and com: marks.add(com-1)
        for i,x in enumerate(k):
            if x in lru: 
                lru.move_to_end(x)
                if i in marks and not lru[x][1]: lru[x][1]=1; used+=ST
            else: lru[x]=[P*KB,1 if i in marks else 0]; used+=P*KB+(ST if i in marks else 0)
        for x in reversed(k): lru.move_to_end(x)      # the start of a prompt is the last to go
        while used>gb*1e9 and lru:
            x,(b,st)=lru.popitem(last=False); used-=b+ST*st
    return read
for gb in [float(x) for x in sys.argv[2:]] or (4,8.6,12,16):
    print(f'{gb} GB a card:',' '.join(f'[every {e or "-"}{" +branch" if b else ""}] {sim(gb,e,b)/1e6:.3f} M' for e,b in ((0,0),(0,1),(16384,1),(8192,0),(8192,1),(4096,0),(4096,1),(2048,1))))
