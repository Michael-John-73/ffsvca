"""We validate the input partition and store completed batches of generated images."""
from engine import *
import subprocess
import datetime as dt
from contextlib import contextmanager

RUN=HOME/"run"
INPUT=HOME/"inputs"
PHASES=RUN/"parts"
B=10
def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")

def save(path,b):
    path.parent.mkdir(exist_ok=True,parents=True)
    t=path.with_name(path.name+".partial")
    with t.open('wb') as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(t,path)

def encode(o):
    return (json.dumps(o,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2)+"\n").encode()

def csvdata(fields,rows):
    stream=io.StringIO()
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(fields.split(','))
    writer.writerows(rows)
    return stream.getvalue().encode("utf8")

def fixed(path,data):
    if path.exists():
        check(path.read_bytes()==data, "Input or runtime mismatch in "+str(path))
    else:
        check(not (RUN/"sealed.json").exists(), "Missing sealed input "+str(path))
        save(path,data)

def lock():
    packages={p.metadata['Name'].lower().replace("_","-"):p.version for p in importlib.metadata.distributions() if p.metadata['Name']}
    env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages=packages,
        gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
        deterministic_cudnn=torch.backends.cudnn.deterministic,benchmark=torch.backends.cudnn.benchmark,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32)
    fixed(RUN/"runtime.json",encode(env))
    fixed(RUN/"requirements.lock",("# Python "+platform.python_version()+"\n"+''.join(k+'=='+v+'\n' for k,v in sorted(packages.items()))).encode())
    return env

def plan():
    with (INPUT/"prompts.csv").open(encoding="utf8") as f:
        p={int(row["prompt_id"]):row["prompt"] for row in csv.DictReader(f)}
    check(set(p)==set(range(1000)) and len(set(p.values()))==1000,"Prompt bank")
    perm=np.random.default_rng(42).permutation(1000)
    ids=sorted(range(1000),key=str)
    cal=set(ids[j] for j in perm[:500])
    test=sorted(set(ids)-cal)
    check(sorted(cal)==json.loads((INPUT/"calibration_ids.json").read_text()),"Unexpected split")
    rows=[(s,i,'cal' if i in cal else 'test',latent_seed(s,i),attack_seed(s,i)) for s in range(5) for i in range(1000)]
    fixed(RUN/"plan.csv",csvdata("seed,prompt_id,split,latent_seed,attack_seed",rows))
    regen=[(s,i,y,w,r,regen_seed(s,i,y,k,r)) for s in range(3) for i in test[:200] for y in (0,1)
            for k,w in enumerate((0.2,0.3,0.5)) for r in (0,1)]
    fixed(RUN/"regen_plan.csv",csvdata("seed,prompt_id,label,strength,rep,noise_seed",regen))
    coco=sorted(COCO.glob("*.jpg"))
    check(len(coco)==5000,"COCO val2017 size")
    random.Random(0).shuffle(coco)
    coco=coco[:1000]
    check([f.stem for f in coco]==json.loads((INPUT/"coco_ids.json").read_text()),"COCO sample mismatch")
    fixed(RUN/"coco_plan.csv",csvdata("image_id,noise_base,sha256",[(f.stem,30000000+j,sha(f)) for j,f in enumerate(coco)]))
    streams=[{row[3] for row in rows},{row[4] for row in rows},{row[-1] for row in regen},set(range(30000000,30001000)),{1000003}]
    check([len(v) for v in streams]==[5000,5000,7200,1000,1] and len(set.union(*streams))==18201,"Seed collision")
    check(not ({row[3] for row in rows if row[2]=="cal"} & {row[3] for row in rows if row[2]=="test"}),"Cross-split seed overlap")
    return p,cal,test,rows,coco

def init():
    env=lock()
    p,cal,test,rows,coco=plan()
    data={str(x.relative_to(HOME)):sha(x) for x in INPUT.iterdir() if x.is_file()}
    data.update({str(x.relative_to(HOME)):sha(x) for x in [RUN/s for s in ["runtime.json","requirements.lock","plan.csv","regen_plan.csv","coco_plan.csv"]]})
    data.update({"src/"+f:sha(HOME/"src"/f) for f in ("engine.py","generate.py")})
    data.update({"robin/"+f:sha(ROBIN/f) for f in ("stable_diffusion_robin.py","inverse_stable_diffusion.py","optim_utils.py","ckpts/optimized_r5_15_step10.pt")})
    data.update({"sd21/"+str(x.relative_to(MODEL)):sha(x) for x in MODEL.rglob("*") if x.is_file()})
    data.update({"snapshot":MODEL.name,"generation_batch":B})
    full=[(s,i,split,k,fingerprint(draw(k))) for s,i,split,k,_ in rows]
    check(len({v[-1] for v in full})==5000,"Duplicate latent tensor")
    fixed(RUN/"latent_hashes.csv",csvdata("seed,prompt_id,split,latent_seed,latent_sha256",full))
    data["latent_hashes"]=sha(RUN/"latent_hashes.csv")
    fixed(RUN/"sealed.json",encode(data))
    key=sha(RUN/"sealed.json")
    print(now(),"runtime",env['gpu'],sys.version.split()[0],"sealed",key,"unique latent tensors=5000; cal/test overlap=0",flush=True)
    return key,p,cal,test,coco,{(s,i):h for s,i,_,_,h in full}

def report(stage,index,n,started=None,count=0):
    info=dict(time=now(),pid=os.getpid(),stage=stage,completed=index,total=n,elapsed_seconds=0)
    if started and count:
        seconds=time.monotonic()-started
        info.update(elapsed_seconds=round(seconds,2),eta_minutes=round((n-index)*seconds/count/60,1))
    save(RUN/"progress.json",encode(info))
    print(now(),stage,index,"/",n,info.get("eta_minutes"),"min remaining in stage",flush=True)
    if (HOME/"PAUSE").exists():
        raise SystemExit("Paused at verified checkpoint")

def image_path(s,i,kind):
    return RUN/"images"/f"seed_{s}"/kind/f"{i:06}.jpg"

def part(s,kind,j):
    return PHASES/"generation"/f"{s}_{kind}_{j:04}.json"

def verify_gen(key,s,kind,ids,record):
    check(record["seal"]==key and record["seed"]==s and record["kind"]==kind and
          record["ids"]==ids and len(record["sha256"])==len(ids),"Generation identity")
    for i,h in zip(ids,record["sha256"]):
        check(sha(image_path(s,i,kind))==h,"JPEG changed or missing")
    return record["sha256"]

def generate(e,ctx,s,kind,verify_only=False):
    key,p,cal,test,coco,hashes=ctx
    started=time.monotonic()
    made=0
    out=[]
    for j in range(0,1000,B):
        ids=list(range(j,j+B))
        path=part(s,kind,j)
        if not path.exists():
            check(not verify_only,"Missing image batch "+str(path))
            z=torch.cat([draw(latent_seed(s,i)) for i in ids])
            check(all(fingerprint(x)==hashes[s,i] for i,x in zip(ids,z)),"Latent fingerprint changed")
            ims=e.generate([p[i] for i in ids],z,kind)
            files=[]
            for i,im in zip(ids,ims):
                stream=io.BytesIO()
                im.save(stream,format="JPEG",quality=75)
                dst=image_path(s,i,kind)
                save(dst,stream.getvalue())
                files.append(sha(dst))
            save(path,encode(dict(seal=key,seed=s,kind=kind,ids=ids,sha256=files,time=now())))
            made+=len(ids)
        out+=verify_gen(key,s,kind,ids,json.loads(path.read_text()))
        if not verify_only:
            report("generate_"+kind+f"_{s}",j+B,1000,started,made)
    check(len(set(out))==1000,"Duplicate JPEG content within block")
    return out

@contextmanager
def exclusive():
    import msvcrt
    RUN.mkdir(exist_ok=True)
    with (RUN/"run.guard").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try: yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

if __name__=="__main__":
    with exclusive():
        ctx=init()
        e=Engine()
        generate(e,ctx,0,"clean")
        print(now(),"FIRST BLOCK COMPLETE",flush=True)
