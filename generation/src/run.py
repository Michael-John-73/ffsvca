"""We generate new images and score each batch in one resumable sequence."""
from generate import *
import traceback
from contextlib import contextmanager, ExitStack
import errno
import external as ext

Q=20
SRC=HOME/'src'
FIELDS="seed,prompt_id,attack_id,label,score_z"
METHODS={'main':(FIELDS,170000),'tree':(FIELDS,102000),
         'probe':('seed,prompt_id,attack_id,rb15,tr15,rb50,tr50',51000),
         'bridge':(FIELDS,10000),'regen':('seed,prompt_id,label,strength,rep,noise_seed,score_z',7200),
         'coco':('image_id,attack_id,score_z',6000),'s0_clean':(FIELDS,1000)}
A={v['id']:v['stages'] for v in json.loads((INPUT/'attacks.json').read_text())['attacks']}
check(set(A)==set(ext.CONDITIONS) and len(A)==17,"Unexpected main grid")
A['noise+blurring']=A['noise+blurring+jpeg'][:2]
check(A['noise+blurring']==A['blurring+noise'][::-1],"Order contrast does not match")
def digest(b):
    return hashlib.sha256(b).hexdigest()

@contextmanager
def wait_for_device():
    with ExitStack() as stack:
        announced=False
        while True:
            try:
                stack.enter_context(exclusive())
                break
            except OSError as err:
                if err.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):
                    raise
                if not announced:
                    print(now(),'Waiting for exclusive experiment lock',flush=True)
                    announced=True
                time.sleep(15)
        yield

def frozen(key):
    d={'generation':key,'code':{n:sha(SRC/n) for n in ('run.py','external.py','analyse_main.py','early.py')},
       'score_batch':Q,'regeneration_batch':B,'conditions':A,'schema':METHODS}
    path=RUN/'study.json'
    if not path.exists():
        check(not (PHASES/'measured').exists(),'Study descriptor missing')
        save(path,encode(d))
    check(path.read_bytes()==encode(d),'Study changed')
    return sha(path)

@torch.inference_mode()
def four_scores(e,imgs):
    # We evaluate both keys at two depths along the same inversion trajectory.
    x=e.encode(imgs)
    text=e.null.expand(len(imgs),-1,-1)
    p=e.pipe
    sc=p.scheduler
    sc.set_timesteps(50)
    grid=sc.timesteps.flip(0).to('cuda')
    out=[]
    for j,t in enumerate(reversed(sc.timesteps.tolist())):
        noise=p.unet(sc.scale_model_input(x,grid[j]),grid[j],encoder_hidden_states=text).sample
        prev=t-sc.config.num_train_timesteps//50
        a=sc.alphas_cumprod[prev] if prev>=0 else sc.final_alpha_cumprod
        x=backward_ddim(x,a,sc.alphas_cumprod[t],noise)
        if j in (14,49):
            out.extend([distance(x,e.key,e.mask),distance(x,e.tr,e.disk)])
    z=torch.stack(out,1).float().cpu().numpy()
    check(np.isfinite(z).all() and (z<=0).all(),"Invalid cross scores")
    return z

def loadrgb(path,expected):
    raw=path.read_bytes()
    check(digest(raw)==expected,'Changed source '+str(path))
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert('RGB')

def cmd(name,*args):
    return [sys.executable,'-s','-B','-X','utf8','-u',str(SRC/(name+'.py')),'--root',str(RUN),*args]

def execute(name,*args):
    print(now(),'Run',name,*args,flush=True)
    subprocess.run(cmd(name,*args),cwd=HOME,check=True)

class Study:
    def __init__(self,ctx,e):
        self.ctx=ctx
        self.key=frozen(ctx[0])
        self.e=e
        self.out={k:[] for k in METHODS}
        self.stamps={}
        self.images={}
        self.ids=set()
        self.photo=[r['sha256'] for r in csv.DictReader((RUN/'coco_plan.csv').open())]
        self.events={}

    def generated(self,s,kind):
        dig=generate(self.e,self.ctx,s,kind)
        check(not self.ids.intersection(dig),'Unexpected duplicate generated JPEG')
        self.ids.update(dig)
        self.images[s,kind]=dig

    def transform(self,s,kind,ids,a):
        if kind=='coco':
            return [apply(loadrgb(self.ctx[4][i],self.photo[i]),A[a],30000000+i) for i in ids]
        return [apply(loadrgb(image_path(s,i,kind),self.images[s,kind][i]),A[a],attack_seed(s,i)) for i in ids]

    def block(self,stage,n,expected,make):
        check(n%Q==0,'Incomplete score batch')
        start=time.monotonic()
        made=0
        for j in range(0,n,Q):
            path=PHASES/'measured'/stage/f"{j:04}.json"
            key=digest(encode([self.key,stage,j,expected(j)]))
            if not path.exists():
                result=make(j)
                save(path,encode(dict(key=key,values=result,sha256=digest(encode(result)))))
                made+=Q
            record=json.loads(path.read_bytes())
            v=record['values']
            check(record['key']==key and record['sha256']==digest(encode(v)),'Corrupt block '+str(path))
            self.stamps[path]=sha(path)
            yield j,v
            if (j+Q)%100==0 or j+Q==n:
                report(stage,j+Q,n,start,made)

    def score(self,s,kind,a):
        quad=kind=='clean' and s<3 and a!='noise+blurring'
        is_tree=kind=='tree'
        y=int(kind in ('robin','tree'))
        stage=f'score_{kind}_{s}_{a}'
        files=self.photo if kind=='coco' else self.images[s,kind]
        def make(j):
            ims=self.transform(s,kind,range(j,j+Q),a)
            if quad:
                z=four_scores(self.e,ims)
                if j==0 and s==0 and a=='none':
                    ref=self.e.score(ims,tree=True,reference=True)
                    cut=self.e.score(ims)
                    np.testing.assert_array_equal(z[:,[0,3]],ref)
                    np.testing.assert_array_equal(z[:,0],cut)
                    save(RUN/'trajectory_check.json',encode(dict(seal=self.key,batch=Q,max_difference=0,
                          test='seed 0 first clean block, ROBIN shortcut and both native keys vs full reference')))
            elif is_tree:
                z=self.e.score(ims,tree=True)[:,1,None]
            else:
                z=self.e.score(ims)[:,None]
            return z.tolist()
        for j,v in self.block(stage,1000,lambda j:files[j:j+Q],make):
            arr=np.asarray(v)
            check(arr.shape==(Q,4 if quad else 1) and np.isfinite(arr).all() and (arr<=0).all(),'Bad score')
            for i,t in enumerate(v,j):
                if kind=='coco':
                    self.out['coco'].append((self.ctx[4][i].stem,a,t[0]))
                    continue
                row=(s,i,a,y,t[0])
                if a=='noise+blurring':
                    self.out['bridge'].append(row)
                elif is_tree:
                    self.out['tree'].append(row)
                else:
                    self.out['main'].append(row)
                    if s==0 and a=='none' and not y:
                        self.out['s0_clean'].append(row)
                    if quad:
                        self.out['probe'].append((s,i,a,*t))
                        self.out['tree'].append((s,i,a,0,t[3]))

    def regen(self,s,kind):
        y=int(kind=='robin')
        test=self.ctx[3][:200]
        for k,w in enumerate(ext.STRENGTHS):
            for rep in (0,1):
                def keys(j):
                    return [(i,regen_seed(s,i,y,k,rep),self.images[s,kind][i]) for i in test[j:j+Q]]
                def make(j):
                    ids=test[j:j+Q]
                    ims=self.transform(s,kind,ids,'none')
                    regen=[]
                    for u in range(0,Q,B):
                        ps=[self.ctx[1][i] for i in ids[u:u+B]]
                        ns=[r[1] for r in keys(j)[u:u+B]]
                        regen.extend(self.e.regenerate(ims[u:u+B],ps,w,ns))
                    z=self.e.score(regen)
                    return [(float(g),digest(im.tobytes())) for g,im in zip(z,regen)]
                name=f'regenerate_{s}_{kind}_{k}_{rep}'
                for j,v in self.block(name,200,keys,make):
                    check(len(v)==Q and all(math.isfinite(g) and g<=0 and len(h)==64 for g,h in v),'Bad regen')
                    for (i,ns,_),(g,h) in zip(keys(j),v):
                        self.out['regen'].append((s,i,y,w,rep,ns,g))
                        self.events[ns]=h

    def export(self,name):
        rows=self.out[name]
        header,n=METHODS[name]
        check(len(rows)==n==len({r[:(3 if name=='probe' else 5 if name=='regen' else len(r)-1)] for r in rows}),'Grid '+name)
        dest=RUN/(name+'.csv')
        data=csvdata(header,rows)
        if dest.exists():
            check(dest.read_bytes()==data,'Stale table '+name)
        else:
            save(dest,data)
        print(now(),name,'verified',n,sha(dest),flush=True)

    def run(self):
        self.generated(0,'clean')
        e9log=open(HOME/'logs'/('e9_'+str(os.getpid())+'.log'),'ab')
        e9=subprocess.Popen(cmd('external','--score-e9'),cwd=HOME,stdout=e9log,stderr=subprocess.STDOUT)
        try:
            self.score(0,'clean','none')
            self.export('s0_clean')
            for a in ext.COCO:
                self.score(0,'coco',a)
            self.export('coco')
            execute('early','--e7-only')
        finally:
            rc=e9.wait()
            e9log.close()
        if rc:
            print('E9 failed; retry pending after GPU stages',flush=True)
        else:
            execute('early','--e9-only')
        for s in range(5):
            if s:
                self.generated(s,'clean')
            self.generated(s,'robin')
            # We process paired controls and regeneration before the other conditions.
            if s:
                self.score(s,'clean','none')
            self.score(s,'robin','none')
            if s<3:
                self.regen(s,'clean')
                self.regen(s,'robin')
            order=['noise_s003','noise_s005','noise_s008','blurring+noise','rotation','jpeg+cropping','cropping+jpeg']
            for a in order+[a for a in A if a not in order and a!='none']:
                for k in ('clean','robin'):
                    self.score(s,k,a)
            rows=[r for r in self.out['main'] if r[0]==s]
            check(len(rows)==34000,'Seed grid missing')
            save(RUN/f'main_seed{s}.csv',csvdata(FIELDS,rows))
        self.export('main')
        self.export('bridge')
        self.export('regen')
        self.export('probe')
        check(len(self.events)==7200,'Regeneration ID count')
        save(RUN/'regenerated_hashes.csv',csvdata('noise_seed,image_sha256',sorted(self.events.items())))
        if rc:
            execute('external','--score-e9')
            execute('early','--e9-only')
        execute('analyse_main')
        for s in range(3):
            self.generated(s,'tree')
            for a in ext.CONDITIONS:
                self.score(s,'tree',a)
        self.export('tree')
        check(len(self.ids)==13000,'Generated input count')
        check(frozen(init()[0])==self.key,'Inputs changed')
        for (s,k),h in self.images.items():
            check(generate(None,self.ctx,s,k,True)==h,'Generated image changed')
        check(all(sha(path)==h for path,h in self.stamps.items()),'A checkpoint changed')
        for name in METHODS:
            self.export(name)
        execute('external')
        execute('secondary')
        execute('mechanism')
        names=[name+'.csv' for name in METHODS]+['e9.csv','e9_meta.json','regenerated_hashes.csv','trajectory_check.json']
        d=dict(time=now(),study=self.key,files={f:sha(RUN/f) for f in names},batches=len(self.stamps),
               programs={f.name:sha(f) for f in SRC.glob('*.py')})
        save(RUN/'verified.json',encode(d))
        report('COMPLETE',1,1)

if __name__=='__main__':
    with wait_for_device():
        if (HOME/'PAUSE').exists():
            raise SystemExit('Paused')
        print(now(),'Study worker started',os.getpid(),flush=True)
        try:
            ctx=init()
            Study(ctx,Engine()).run()
        except Exception:
            save(RUN/('error_'+str(os.getpid())+'.txt'),traceback.format_exc().encode())
            raise
