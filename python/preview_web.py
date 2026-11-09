"""Renders one frame of the app's neural web (same geometry/colours as NeuralWeb.kt) from real GPT-2 activations."""
import numpy as np, glob, os, colorsys, sys
from safetensors.numpy import load_file
from PIL import Image, ImageDraw, ImageFilter, ImageFont
R=load_file("out/references.safetensors")
W=load_file(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a*/model.safetensors"))[0])
NL,NN,K,SEG=12,3072,48,10; pos=10; px=2.6
acts=[R[f"p0.blocks.{L}.mlp.hook_post"][pos] for L in range(NL)]
P=np.zeros((NL,NN,3))
for L in range(NL):
    n=np.arange(NN); i=(n*1543)%NN; y=1-2*(i+0.5)/NN; r=np.sqrt(1-y*y); phi=i*2.399963+L*0.9
    h=(((n.astype(np.int64)*2654435761+L*97)>>7)&1023)/1023; rad=(0.14+0.86*(L+1)/NL)*(0.93+0.14*h)
    P[L,:,0]=np.cos(phi)*r*rad; P[L,:,1]=y*rad; P[L,:,2]=np.sin(phi)*r*rad
active=[np.argsort(-acts[L])[:K] for L in range(NL)]
edges=[]
for L in range(NL-1):
    a,b=active[L],active[L+1]
    w=(W[f"h.{L}.mlp.c_proj.weight"][a]*W[f"h.{L+1}.ln_2.weight"])@W[f"h.{L+1}.mlp.c_fc.weight"][:,b]
    c=acts[L][a][:,None]*w; c/=np.abs(c).max()
    for j in range(K):
        for i in np.argsort(-np.abs(c[:,j]))[:3]:
            if abs(c[i,j])>=0.08: edges.append((L,a[i],b[j],c[i,j]))
Wd,Hd=1000,1050; S=min(Wd,Hd)*0.40; ya=0.6; pit=0.35; camD=3.2
def proj(p):
    x,y,z=p[...,0],p[...,1],p[...,2]
    x1=x*np.cos(ya)+z*np.sin(ya); z1=-x*np.sin(ya)+z*np.cos(ya)
    y2=y*np.cos(pit)-z1*np.sin(pit); z2=y*np.sin(pit)+z1*np.cos(pit); f=camD/(camD-z2)
    return np.stack([Wd/2+x1*f*S,Hd/2+y2*f*S,z2],-1)
Q=proj(P)
yy,xx=np.mgrid[0:Hd,0:Wd]; t=np.clip(np.hypot(xx-Wd/2,yy-Hd/2)/(max(Wd,Hd)*0.8),0,1)[...,None]
base=Image.fromarray(((1-t)*np.array([12,22,48])+t*np.array([2,3,10])).astype(np.uint8)).convert("RGBA")
lay=Image.new("RGBA",(Wd,Hd)); d=ImageDraw.Draw(lay); rng=np.random.default_rng(7)
for _ in range(35):
    cxy=rng.random(2); sp=0.02+0.05*rng.random()
    for _ in range(20):
        x,yv=np.clip(cxy+rng.normal(0,sp,2),0,1); d.point((x*Wd,yv*Hd),fill=(110,210,255,int(rng.choice([40,90,150]))))
for L in range(NL):
    for n in range(NN):
        x,y,z=Q[L,n]; a=acts[L][n]
        c=(255,170,90,200) if a>0.3 else ((170,200,255,105) if z>0 else (120,150,255,50))
        d.ellipse([x-1.3,y-1.3,x+1.3,y+1.3],fill=c)
RGB=[(70,60,200),(40,110,255),(40,200,220),(255,145,45),(255,70,45)]; AL=[45,75,130,200,240]
def bucket(w): return 0 if w<0 else 1 if w<0.3 else 2 if w<0.55 else 3 if w<0.8 else 4
glow=Image.new("RGBA",(Wd,Hd)); gd=ImageDraw.Draw(glow); fib=Image.new("RGBA",(Wd,Hd)); fd=ImageDraw.Draw(fib)
for e,(L,fa,tb,w) in enumerate(edges):
    A=P[L,fa]; B=P[L+1,tb]; M=(A+B)/2; ln=np.linalg.norm(B-A); ml=max(np.linalg.norm(M),1e-4)
    h1=((e*2654435761)>>9&1023)/1023; h2=((e*40503+7)>>3&1023)/1023; h3=(((e*97+13)*2246822519)>>11&1023)/1023
    C=M+M/ml*(0.25+0.55*h1)*ln+np.array([h2-0.5,h3-0.5,h1-0.5])*0.5*ln
    ts=np.linspace(0,1,SEG+1)[:,None]; pp=proj((1-ts)**2*A+2*(1-ts)*ts*C+ts**2*B)
    b=bucket(w); col=RGB[b]
    gd.line([tuple(q[:2]) for q in pp],fill=col+(AL[b]//5,),width=int((3+b)*px))
    fd.line([tuple(q[:2]) for q in pp],fill=col+(AL[b],),width=max(1,int((0.55+0.3*b)*px)))
base=Image.alpha_composite(Image.alpha_composite(Image.alpha_composite(base,lay),glow.filter(ImageFilter.GaussianBlur(3))),fib)
nd=Image.new("RGBA",(Wd,Hd)); dd=ImageDraw.Draw(nd)
for L in range(NL):
    col=tuple(int(255*x) for x in colorsys.hsv_to_rgb(((275-L*23)%360)/360,0.7,1))
    for n in active[L]:
        x,y,z=Q[L,n]; v=np.clip(acts[L][n]/3,0,1); f=camD/(camD-z); r=(1.6+3.6*np.sqrt(v))*f*px*0.75
        dd.ellipse([x-2.4*r,y-2.4*r,x+2.4*r,y+2.4*r],fill=col+(int(14+22*v),))
        if v>0.5: dd.ellipse([x-1.5*r,y-1.5*r,x+1.5*r,y+1.5*r],outline=col+(170,),width=2)
        dd.ellipse([x-.55*r,y-.55*r,x+.55*r,y+.55*r],fill=(255,255,255,int(110+145*v)))
base=Image.alpha_composite(base,nd); d=ImageDraw.Draw(base)
fnt=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",26); big=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",32)
placed=[]
for L,n in sorted([(L,n) for L in range(NL) for n in active[L]],key=lambda t:-acts[t[0]][t[1]])[:7]:
    sx,sy,_=Q[L,n]; lab=f"L{L}·N{n}  {acts[L][n]:.2f}"; w=d.textlength(lab,font=fnt)+8*px
    x0=sx+30*px if sx>=Wd/2 else sx-30*px-w; x0=min(max(x0,6*px),Wd-w-6*px); y0=min(max(sy-26*px,72*px),Hd-52*px)
    box=(x0-3*px,y0-3*px,x0+w+3*px,y0+17*px)
    if any(a[0]<box[2] and box[0]<a[2] and a[1]<box[3] and box[1]<a[3] for a in placed): continue
    placed.append(box); ax=x0 if x0>sx else x0+w
    d.line([sx,sy,ax,y0+7*px],fill=(60,210,225,170),width=2); d.rectangle([x0,y0,x0+w,y0+14*px],fill=(47,190,205,225)); d.text((x0+4*px,y0+1*px),lab,fill=(4,20,26),font=fnt)
d.text((18*px,10*px),"NEURAL NETWORK",fill=(235,245,255),font=big)
d.text((18*px,36*px),'" of"  (token 10)',fill=(70,205,220),font=fnt)
d.text((18*px,52*px),f"36864 NEURONS · {NL*K} ACTIVE · {len(edges)} LINKS",fill=(200,215,235),font=fnt)
base.convert("RGB").resize((760,798)).save(sys.argv[1])
