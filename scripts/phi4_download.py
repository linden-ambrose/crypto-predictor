#!/usr/bin/env python3
"""Download one pinned official Phi-4 checkpoint directly, without HF cache copies."""
import argparse, hashlib, json, time, urllib.request, os
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path
REVISION='2db69c1c3e91a05d2c64a3185acfbaf36f744e25'
SIZES=[4933656472,4954690712,4902241352,4771169120,4771169120,4986116216]

def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--xet',action='store_true');p.add_argument('--shards',default='1,2,3,4,5,6');a=p.parse_args();root=Path(a.directory);root.mkdir(parents=True,exist_ok=True)
    selected={int(i) for i in a.shards.split(',')};files=[('config.json',802),('model.safetensors.index.json',20364)]+[(f'model-{i+1:05d}-of-00006.safetensors',s) for i,s in enumerate(SIZES) if i+1 in selected]
    meta=json.load(urllib.request.urlopen('https://huggingface.co/api/models/microsoft/phi-4/revision/'+REVISION+'?blobs=true',timeout=60))
    expected={f['rfilename']:f.get('lfs',{}).get('sha256') for f in meta['siblings']}
    manifest={'repo':'microsoft/phi-4','revision':REVISION,'expected_weight_bytes':sum(SIZES),'files':[]}
    mutex=threading.Lock()
    def transfer(item):
        name,size=item
        if name.endswith('.safetensors') and not expected.get(name):raise RuntimeError(f'Missing official LFS SHA256 for {name}')
        final=root/name;partial=root/(name+'.partial');offset=partial.stat().st_size if partial.exists() else 0
        if not final.exists() and a.xet:
            if partial.exists():raise RuntimeError(f'{name} has a useful HTTP .partial; resume it without --xet to avoid duplicate bytes')
            os.environ.setdefault('HF_HOME',str(root/'.hf-meta'))
            os.environ.setdefault('HF_XET_CHUNK_CACHE_SIZE_BYTES','0')
            os.environ.setdefault('HF_XET_NUM_CONCURRENT_RANGE_GETS','4')
            os.environ.setdefault('RAYON_NUM_THREADS','1')
            from huggingface_hub import hf_hub_download
            hf_hub_download('microsoft/phi-4',name,revision=REVISION,local_dir=root)
        if not final.exists():
            request=urllib.request.Request(f'https://huggingface.co/microsoft/phi-4/resolve/{REVISION}/{name}',headers={'Range':f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(request,timeout=120) as response:
                if offset and response.status!=206:raise RuntimeError('Server ignored resume range; refusing duplicate bytes')
                with partial.open('ab' if offset else 'wb') as output:
                    last=time.monotonic()
                    while True:
                        chunk=response.read(8*1024*1024)
                        if not chunk:break
                        output.write(chunk);offset+=len(chunk)
                        if time.monotonic()-last>30:
                            print(json.dumps({'file':name,'downloaded':offset,'expected':size}),flush=True);last=time.monotonic()
            if partial.stat().st_size!=size:raise RuntimeError(f'{name} size mismatch')
            partial.rename(final)
        if final.stat().st_size!=size:raise RuntimeError('Existing pinned file wrong size')
        sha=hashlib.file_digest(final.open('rb'),'sha256').hexdigest()
        if expected.get(name) and sha!=expected[name]:raise RuntimeError(f'{name} SHA256 mismatch')
        with mutex:
            manifest['files'].append({'name':name,'bytes':size,'sha256':sha,'official_lfs_sha256':expected.get(name)})
            (root/('download-manifest.json' if selected==set(range(1,7)) else 'download-manifest-'+a.shards.replace(',','-')+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps({'verified':name,'bytes':size}),flush=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(transfer,files))
if __name__=='__main__':main()
