"""Persist public result JSON incrementally, without restoring old dashboard artifacts."""
import argparse,json,os,re,subprocess,tempfile,time,urllib.request
from pathlib import Path
REF="refs/heads/results-store"
MANIFEST=Path(__file__).with_name("results-manifest.json")
MAX_BYTES=95*1024*1024
def git(*args,env=None,check=True):
    p=subprocess.run(["git",*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
    if check and p.returncode:raise RuntimeError(f"git {args[0]}: {p.stderr.decode(errors='replace')}")
    return p
def tip():
    p=git("ls-remote","--exit-code","origin",REF,check=False)
    if p.returncode==2:return None
    if p.returncode:raise RuntimeError(p.stderr.decode())
    git("config","remote.origin.promisor","true")
    git("config","remote.origin.partialclonefilter","blob:none")
    git("fetch","--no-tags","--depth=1","--filter=blob:none","origin",REF)
    return git("rev-parse","FETCH_HEAD").stdout.decode().strip()
def names_at(base):
    return set(git("ls-tree","--name-only",base).stdout.decode().splitlines()) if base else set()
def valid_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json",name):raise ValueError(name)
    return name
def validate(p):
    valid_name(p.name)
    if not p.is_file() or not 0<p.stat().st_size<MAX_BYTES:raise ValueError(f"Missing/oversized: {p}")
    with p.open() as f:r=json.load(f)
    if not isinstance(r,(dict,list)):raise ValueError(f"Invalid JSON shape: {p}")
def write(paths,only_missing=False):
    paths=[Path(p) for p in paths]
    if not paths:return
    for p in paths:validate(p)
    for attempt in range(4):
        base=tip();existing=names_at(base) if only_missing else set()
        selected=[p for p in paths if p.name not in existing]
        if not selected:print("Already stored");return
        with tempfile.TemporaryDirectory() as td:
            env={**os.environ,"GIT_INDEX_FILE":str(Path(td)/"index"),"GIT_AUTHOR_NAME":"krykry-results","GIT_AUTHOR_EMAIL":"41898282+github-actions[bot]@users.noreply.github.com","GIT_COMMITTER_NAME":"krykry-results","GIT_COMMITTER_EMAIL":"41898282+github-actions[bot]@users.noreply.github.com"}
            git("read-tree",base if base else "--empty",env=env)
            for p in selected:
                blob=git("hash-object","-w",str(p.resolve())).stdout.decode().strip()
                git("update-index","--add","--cacheinfo",f"100644,{blob},{p.name}",env=env)
            tree=git("write-tree","--missing-ok",env=env).stdout.decode().strip()
            if base and tree==git("rev-parse",base+"^{tree}").stdout.decode().strip():
                print("Identical; zero push");return
            args=["commit-tree",tree]+(["-p",base] if base else [])
            commit=git(*args,"-m","Results from "+os.environ.get("GITHUB_SHA","local")[:12]+" run "+os.environ.get("GITHUB_RUN_ID","local"),env=env).stdout.decode().strip()
            p=git("push","origin",f"{commit}:{REF}",check=False)
            if p.returncode==0:print("Stored",len(selected),"files at",commit);return
            print("Non-force push failed; retry:",p.stderr.decode()[-500:])
        time.sleep(attempt+1)
    raise RuntimeError("Could not persist results")
def read(names):
    base=tip()
    if not base:raise RuntimeError("Result store not initialized")
    for name in names:
        valid_name(name);p=Path("site")/name
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            temp=p.with_suffix(".tmp");temp.write_bytes(git("show",base+":"+name).stdout);temp.replace(p)
        validate(p);print("Read required dependency",name)
def verify():
    required=set(json.loads(MANIFEST.read_text()));missing=required-names_at(tip())
    if missing:raise RuntimeError("Incomplete migration; previous Pages retained. Missing: "+", ".join(sorted(missing)))
    print("Persistent results complete:",len(required))
def bootstrap(url):
    required=json.loads(MANIFEST.read_text());present=names_at(tip());missing=[n for n in required if n not in present]
    print("Bootstrap:",len(present),"stored,",len(missing),"missing")
    if not missing:return
    with tempfile.TemporaryDirectory() as td:
        paths=[]
        for name in missing:
            valid_name(name);p=Path(td)/name
            try:
                with urllib.request.urlopen(url.rstrip("/")+"/"+name,timeout=60) as r,p.open("wb") as out:
                    size=0
                    while chunk:=r.read(1024*1024):
                        size+=len(chunk)
                        if size>=MAX_BYTES:raise ValueError("Git object size limit")
                        out.write(chunk)
                validate(p);paths.append(p);print("Recovered",name,size,"bytes",flush=True)
            except Exception as exc:print("Migration failure",name,str(exc),flush=True)
        if paths:write(paths,only_missing=True)
    verify()
def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["write","read","bootstrap","verify"]);p.add_argument("args",nargs="*");a=p.parse_args()
    if a.command=="write":
        if not a.args:p.error("write needs explicit paths")
        write(a.args)
    elif a.command=="read":read(a.args)
    elif a.command=="bootstrap":bootstrap(a.args[0])
    else:verify()
if __name__=="__main__":main()
