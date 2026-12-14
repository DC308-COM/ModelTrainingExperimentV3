import json, random, hashlib, os
SRC='/NAS/Dropbox/Training Corpora/Qwen4-35B-2026-12-13/combined_qwen4_corpus.jsonl'
REPLAY='/NAS/Dropbox/Training Corpora/Qwen3.8-27B-2026-11-12/combined_corpus.jsonl'
OUT=os.path.expanduser('~/corpus-work/v3-subset'); os.makedirs(OUT,exist_ok=True)
HOLD={'satellite','2600'}
rows=[]
for line in open(SRC):
    try: o=json.loads(line)
    except Exception: continue
    if o.get('source') in HOLD: continue
    rows.append(line)
random.seed(42); random.shuffle(rows)
val=rows[:2000]; train=rows[2000:42000]
rep=[line for line in open(REPLAY)]
random.seed(42); random.shuffle(rep); rep=rep[:8000]
for name,data in [('train',train),('val',val),('replay',rep)]:
    p=f'{OUT}/v3_{name}.jsonl'
    open(p,'w').writelines(data)
    print(name, len(data), hashlib.sha256(open(p,'rb').read()).hexdigest()[:16], flush=True)
print('SUBSET_DONE', flush=True)
