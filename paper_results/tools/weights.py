#!/usr/bin/env python3
"""Content-addressed GitHub Release archive and verified selective download."""
import argparse, hashlib, json, os, re, shutil, subprocess, tempfile
from pathlib import Path, PurePosixPath
TAG='core-ssod-v2-paper-weights'
REPO='MahdiKhSh/Semi-Supervised-Object-Detection'
EXT={'.pth','.pt','.ckpt','.safetensors','.bin'}
PART=1800*1024**2  # strictly under GitHub's 2 GiB per-asset limit

def gh(*args): return subprocess.check_output(['gh',*args],text=True,stderr=None)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()
def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); tmp.replace(path)
def upload(a):
    root=a.source.resolve()/'runs'; meta=a.snapshot.resolve()/'metadata'; selected=json.loads((meta/'selected_checkpoints.json').read_text()); best={r['path'] for r in selected if r['available']}; manifest=meta/'weights_manifest.json'
    inventory=[]
    prev=meta/'previous_weights_manifest.json'
    prior={}
    if prev.is_file():
        try: prior={r['path']:r for r in json.loads(prev.read_text()).get('files',[]) if r.get('status')=='uploaded'}
        except (OSError,ValueError,KeyError): pass
    def preserved(r):
        old=prior.get(r['path'],{})
        if old.get('bytes')==r['bytes'] and old.get('mtime_ns')==r['mtime_ns'] and old.get('sha256') and old.get('assets'):
            r.update({k:old[k] for k in ('sha256','assets','status')}); return True
        return False
    import csv
    with (a.snapshot/'tables'/'final_metrics_percent.csv').open() as f:
        for row in csv.DictReader(f):
            g,m=row['group'],row['method']; base=root/g/m
            if not (base/'paper_complete.json').is_file(): continue
            for p in sorted(base.rglob('*')):
                if not p.is_file() or p.is_symlink() or p.suffix.lower() not in EXT: continue
                rel=p.relative_to(root).as_posix(); inventory.append({'path':rel,'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'selected':rel in best,'status':'pending','assets':[]})
    inventory.sort(key=lambda r:(not r['selected'],r['path']))
    data={'repository':a.repo,'tag':TAG,'policy':a.mode,'selection':'highest final AP by method and fraction, completed runs only','files':inventory,'errors':[]}
    atomic_json(manifest,data)
    if a.mode=='none':
        for r in inventory:
            if not preserved(r): r['status']='not_requested'
        atomic_json(manifest,data); return
    try:
        gh('api','repos/'+a.repo)
        try: gh('api','repos/'+a.repo+'/releases/tags/'+TAG)
        except subprocess.CalledProcessError:
            gh('release','create',TAG,'--repo',a.repo,'--target',a.branch,'--title','CoRe-SSOD v2 research checkpoints','--notes','Content-addressed checkpoints from completed experiments. See paper/v2-results/paper_results/metadata/weights_manifest.json for exact files and checksums. Work in progress; respect dataset and institutional policies.')
        release=json.loads(gh('api','repos/'+a.repo+'/releases/tags/'+TAG))
        remote={name:int(size) for name,size in (line.split('\t') for line in gh('api','--paginate','repos/'+a.repo+'/releases/'+str(release['id'])+'/assets','--jq','.[] | [.name,.size] | @tsv').splitlines() if line)}
    except (subprocess.CalledProcessError,OSError,KeyError,ValueError) as e:
        data['errors'].append('Release setup failed: '+str(e)); atomic_json(manifest,data); raise SystemExit('Release setup failed; results can still be pushed.')
    def one(local,name,size,staged=False):
        if name in remote:
            if remote[name]!=size: raise RuntimeError('Existing asset size mismatch (not overwritten): '+name)
            return
        if len(remote)>=1000: raise RuntimeError('Release asset limit reached')
        if staged: path=local
        else:
            path=Path(tmp)/name
            try: os.link(local,path)
            except OSError: shutil.copyfile(local,path)
        try: gh('release','upload',TAG,str(path),'--repo',a.repo); remote[name]=size
        finally:
            if path.exists(): path.unlink()
    failure=False
    with tempfile.TemporaryDirectory(prefix='core-ssod-weights-',dir=a.temp_dir) as tmp:
        for r in inventory:
            if a.mode=='best' and not r['selected']:
                if not preserved(r): r['status']='not_requested'
                continue
            if failure and not r['selected']:
                if not preserved(r): r['status']='deferred_after_upload_error'
                continue
            p=root/r['path']; print('Archive:',r['path'],f"({r['bytes']/1024**2:.1f} MiB)",flush=True)
            try:
                stat=p.stat(); digest=sha(p); r['sha256']=digest
                safe=re.sub(r'[^A-Za-z0-9._-]','_',r['path'].replace('/','__')); prefix=f'{safe[:120]}--{digest}'
                if stat.st_size==0: raise RuntimeError('Empty checkpoint')
                if stat.st_size<=PART:
                    name=prefix+'.asset'; one(p,name,stat.st_size); r['assets']=[{'name':name,'bytes':stat.st_size}]
                else:
                    with p.open('rb') as f:
                        remaining=stat.st_size; i=0
                        while remaining:
                            i+=1; count=min(PART,remaining); name=f'{prefix}.part{i:04d}'; part=Path(tmp)/name
                            with part.open('wb') as out:
                                left=count
                                while left:
                                    b=f.read(min(left,8*1024**2))
                                    if not b: raise RuntimeError('Checkpoint truncated during copy')
                                    out.write(b); left-=len(b)
                            one(part,name,count,True)
                            if part.exists(): part.unlink()
                            r['assets'].append({'name':name,'bytes':count}); remaining-=count
                after=p.stat()
                if stat.st_size!=after.st_size or stat.st_mtime_ns!=after.st_mtime_ns: raise RuntimeError('Checkpoint changed during archive; rerun after completion')
                r['status']='uploaded'
            except (OSError,subprocess.CalledProcessError,RuntimeError) as e:
                r['status']='failed'; r['error']=str(e); data['errors'].append(r['path']+': '+str(e)); failure=True
            finally: atomic_json(manifest,data)
    atomic_json(manifest,data)
    print('Weight files uploaded:',sum(r['status']=='uploaded' for r in inventory),'/',len(inventory),flush=True)
    if data['errors']: raise SystemExit('Some weights were not archived; inspect manifest. Selected checkpoints were prioritized.')

def download(a):
    data=json.loads(a.manifest.read_text()); root=a.destination.resolve(); root.mkdir(parents=True,exist_ok=True)
    chosen=[r for r in data['files'] if (a.all or r['selected']) and (not a.core_only or '/core_ssod/' in r['path']) and (not a.fraction or r['path'].startswith(f'{a.fraction:02d}pct_'))]
    if not chosen: raise SystemExit('No selected checkpoints in manifest for this filter.')
    unavailable=[]
    for r in chosen:
        if r['status']!='uploaded': unavailable.append(r['path']); continue
        rel=PurePosixPath(r['path'])
        if rel.is_absolute() or '..' in rel.parts: raise SystemExit('Invalid manifest path')
        dest=root.joinpath(*rel.parts); dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and dest.stat().st_size==r['bytes'] and sha(dest)==r['sha256']: print('Verified, already present:',dest); continue
        if dest.exists(): raise SystemExit('Existing file differs; move it before downloading: '+str(dest))
        partial=dest.with_suffix(dest.suffix+'.download')
        try:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, partial.open('wb') as out:
                for part in r['assets']:
                    name=part['name']
                    if not re.fullmatch(r'[A-Za-z0-9._-]+',name): raise SystemExit('Invalid asset name')
                    gh('release','download',data['tag'],'--repo',data['repository'],'--dir',tmp,'--pattern',name)
                    local=Path(tmp)/name
                    if local.stat().st_size!=part['bytes']: raise RuntimeError('Asset size mismatch')
                    with local.open('rb') as inp: shutil.copyfileobj(inp,out,8*1024**2)
                    local.unlink()
            if partial.stat().st_size!=r['bytes'] or sha(partial)!=r['sha256']: raise RuntimeError('Checkpoint SHA-256 or size mismatch')
            partial.replace(dest); print('Verified:',dest,flush=True)
        finally:
            if partial.exists(): partial.unlink()
    if unavailable: raise SystemExit('Not yet uploaded: '+', '.join(unavailable))

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True)
    u=s.add_parser('upload'); u.add_argument('--source',type=Path,required=True); u.add_argument('--snapshot',type=Path,required=True); u.add_argument('--repo',default=REPO); u.add_argument('--branch',default='paper/v2-results'); u.add_argument('--mode',choices=['all','best','none'],default='all'); u.add_argument('--temp-dir',type=Path); u.set_defaults(func=upload)
    d=s.add_parser('download'); d.add_argument('--manifest',type=Path,required=True); d.add_argument('--destination',type=Path,required=True); d.add_argument('--core-only',action='store_true'); d.add_argument('--all',action='store_true'); d.add_argument('--fraction',type=int,choices=[5,10]); d.set_defaults(func=download)
    a=p.parse_args(); a.func(a)
if __name__=='__main__': main()
