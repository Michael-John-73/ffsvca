"""We use one local diffusion checkpoint and deterministic inputs for all runs."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import csv, sys, time, hashlib, json, random, importlib.metadata, platform, io, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from diffusers import DPMSolverMultistepScheduler

HOME = Path(__file__).resolve().parents[1]
ROBIN = Path(os.environ["P3_ROBIN"])
MODEL = Path(os.environ.get("P3_MODEL", HOME / "model"))
COCO = Path(os.environ.get("P3_COCO", HOME / "val2017"))
CKPT = ROBIN/"ckpts/optimized_r5_15_step10.pt"
sys.path.insert(0,str(ROBIN))
Path("logs").mkdir(exist_ok=True)
from inverse_stable_diffusion import InversableStableDiffusionPipeline, backward_ddim
from optim_utils import get_watermarking_mask, transform_img, inject_watermark
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.set_num_threads(4)
wmargs=SimpleNamespace(w_channel=3,w_mask_shape="circle",w_up_radius=15,w_low_radius=5,
    w_injection="complex",w_measurement="l1_complex",w_pattern_const=0,w_seed=999999)
def check(ok,description):
    if not ok:
        raise ValueError(description)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def latent_seed(s,i):
    check(0<=s<5 and 0<=i<1000,'bad generation ID')
    return 100_000_000 + 1_000_000*s + i

def attack_seed(s,i):
    return 10_000_000 + 1_000_000*s + i

def regen_seed(s,i,y,k,r):
    return 200_000_000 + (((s*1000+i)*2+y)*3+k)*2+r

def draw(seed):
    return torch.randn((1,4,64,64),generator=torch.Generator(device="cuda").manual_seed(int(seed)),
                       device="cuda",dtype=torch.float16)

def fingerprint(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()

def apply(img,stages,seed):
    for stage in stages:
        op=stage["op"]
        if op=="jpeg":
            b=io.BytesIO()
            img.save(b,format="JPEG",quality=stage["quality"])
            img=Image.open(b).convert('RGB')
        elif op=="rotation":
            img=transforms.functional.rotate(img,stage["degrees"])
        elif op=="cropping":
            torch.manual_seed(seed)
            ratio=stage["ratio"]
            img=transforms.RandomResizedCrop(img.size,scale=(ratio,ratio),ratio=(ratio,ratio))(img)
        elif op=="blurring":
            img=img.filter(ImageFilter.GaussianBlur(radius=stage['sigma']))
        elif op=="noise":
            x=np.asarray(img,dtype=np.float32)
            error=np.random.RandomState(seed+3).normal(0,stage["sigma"],x.shape)*255
            img=Image.fromarray(np.clip(x+error,0,255).astype(np.uint8))
        else:
            raise ValueError(op)
    return img

def trkey():
    # We use 999999 + 4 as the Tree-Ring key seed.
    patch=torch.fft.fftshift(torch.fft.fft2(draw(1000003).float()),dim=(-1,-2))
    template=patch.clone()
    y,x=np.ogrid[:64,:64]
    radius2=(x-32)**2+(y[::-1]-32)**2
    mask=torch.zeros_like(patch,dtype=torch.bool)
    mask[:,3]=torch.tensor(radius2<=100,device='cuda')
    for i in range(10,0,-1):
        patch[:,:,torch.tensor(radius2<=i*i,device='cuda')]=template[:,:,0,i,None]
    return patch,mask

def distance(lat,patch,mask):
    fourier=torch.fft.fftshift(torch.fft.fft2(lat.float()),dim=(-1,-2))
    return -(fourier[:,mask[0]]-patch[0,mask[0]]).abs().mean(1)

class Engine:
    def __init__(self):
        scheduler=DPMSolverMultistepScheduler.from_pretrained(MODEL,subfolder="scheduler",local_files_only=True)
        if not hasattr(scheduler,"final_alpha_cumprod"):
            scheduler.final_alpha_cumprod=torch.tensor(1.0)
        check(scheduler.config.prediction_type=="epsilon" and scheduler.init_noise_sigma==1,"Scheduler mismatch")
        pipe=InversableStableDiffusionPipeline.from_pretrained(MODEL,torch_dtype=torch.float16,variant="fp16",
            scheduler=scheduler,safety_checker=None,local_files_only=True).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_vae_slicing()
        self.pipe=pipe
        self.null=pipe.get_text_embedding("")
        ckpt=torch.load(CKPT,weights_only=True,map_location="cpu")
        self.key=ckpt["opt_wm"].to("cuda",dtype=torch.complex64)
        self.acond=ckpt["opt_acond"].to("cuda",dtype=torch.float16)
        self.mask=get_watermarking_mask(self.key,wmargs,"cuda")
        self.tr,self.disk=trkey()

    @torch.inference_mode()
    def generate(self,prompts,z,kind):
        b=len(prompts)
        kw={}
        z=z.clone()
        if kind=="tree":
            z=inject_watermark(z,self.disk.expand_as(z),self.tr.expand_as(z),wmargs)
        elif kind=="robin":
            kw=dict(watermarking_mask=self.mask.expand_as(z),watermarking_steps=35,args=wmargs,
                 gt_patch=self.key.expand_as(z).clone(),lguidance=7.5,
                 opt_acond=self.acond.expand(b,-1,-1).clone())
        elif kind!="clean":
            raise ValueError(kind)
        out=self.pipe(prompts,num_images_per_prompt=1,guidance_scale=7.5,num_inference_steps=50,
                     height=512,width=512,latents=z,**kw).images
        for im in out:
            x=np.asarray(im)
            check(im.size==(512,512) and im.mode=="RGB" and x.std()>1 and x.mean()>=2,"Degenerate generated image")
        return out

    def encode(self,imgs):
        x=torch.stack([transform_img(img) for img in imgs]).to('cuda',dtype=torch.float16)
        return self.pipe.get_image_latents(x,sample=False)

    @torch.inference_mode()
    def score(self,imgs,tree=False,reference=False):
        b=len(imgs)
        x=self.encode(imgs)
        text=self.null.expand(b,-1,-1)
        p=self.pipe
        if reference:
            _,buf,_=p.forward_diffusion(latents=x,text_embeddings=text,guidance_scale=1.0,
                             num_inference_steps=50,latents_b=[x])
            rb=buf[35]
            final=buf[0]
        else:
            # We retain the 50-step schedule and stop the ROBIN readout after 15 updates.
            sc=p.scheduler
            sc.set_timesteps(50)
            steps=list(reversed(sc.timesteps.tolist()))
            grid=sc.timesteps.flip(0).to('cuda')
            for j,t in enumerate(steps[:50 if tree else 15]):
                noise=p.unet(sc.scale_model_input(x,grid[j]),grid[j],encoder_hidden_states=text).sample
                prev=t-sc.config.num_train_timesteps//50
                a=sc.alphas_cumprod[prev] if prev>=0 else sc.final_alpha_cumprod
                x=backward_ddim(x,a,sc.alphas_cumprod[t],noise)
                if j==14:
                    rb=x
            final=x
        z=distance(rb,self.key,self.mask)
        zt=distance(final,self.tr,self.disk) if tree else None
        if tree:
            z=torch.stack([z,zt],1)
        v=z.float().cpu().numpy()
        check(np.isfinite(v).all() and (v<=0).all(),"Invalid detection score")
        return v

    @torch.inference_mode()
    def regenerate(self,imgs,prompts,strength,noise_seeds):
        pipe=self.pipe
        sc=pipe.scheduler
        sc.set_timesteps(50)
        times=sc.timesteps[50-int(50*strength):]
        x=self.encode(imgs)
        noise=torch.cat([draw(s) for s in noise_seeds])
        x=sc.add_noise(x,noise,times[:1])
        cond=pipe.get_text_embedding(prompts)
        text=torch.cat([self.null.expand(len(imgs),-1,-1),cond])
        for t in times:
            pair=sc.scale_model_input(torch.cat([x,x]),t)
            u,c=pipe.unet(pair,t,encoder_hidden_states=text).sample.chunk(2)
            x=sc.step(u+7.5*(c-u),t,x).prev_sample
        batch=pipe.numpy_to_pil(pipe.torch_to_numpy(pipe.decode_image(x)))
        check(all(np.asarray(im).std()>1 for im in batch),"Degenerate regeneration")
        return batch
