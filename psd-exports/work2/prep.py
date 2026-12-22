import cv2, numpy as np
from PIL import Image
im=cv2.imread('original.png'); H,W=im.shape[:2]
hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); v=hsv[...,2].astype(int)
mask=np.zeros((H,W),np.uint8)
def bright(x0,y0,x1,y1,t):
    r=(v[y0:y1,x0:x1]>t).astype(np.uint8)*255; mask[y0:y1,x0:x1]=np.maximum(mask[y0:y1,x0:x1],r)
bright(190,222,1040,292,140)   # headline 1 + lines
bright(110,292,1110,408,150)   # headline 2
bright(220,405,1000,482,130)   # subtext
for r in [(510,10,710,210),(210,497,1024,628),(252,636,977,694),(328,703,890,764),(998,812,1194,1068)]:
    cv2.rectangle(mask,r[:2],r[2:],255,-1)
mask=cv2.dilate(mask,np.ones((7,7),np.uint8))
clean=cv2.inpaint(im,mask,9,cv2.INPAINT_TELEA)
blur=cv2.GaussianBlur(clean,(0,0),12)
m=cv2.GaussianBlur((mask>0).astype(np.float32),(0,0),6)[...,None]
clean=(clean*(1-m)+blur*m).astype(np.uint8)
clean[1146:,:]=(0x00,0x12,0x2f)  # bottom bar area -> flat bar colour (BGR)
cv2.imwrite('bg_clean.png',clean)
def save_full(rgba,x,y,name):
    c=Image.new('RGBA',(W,H),(0,0,0,0)); c.alpha_composite(Image.fromarray(rgba),(x,y)); c.save(name+'_full.png'); Image.fromarray(rgba).save(name+'.png')
# logo
x0,y0,x1,y1=510,10,710,210
crop=im[y0:y1,x0:x1].astype(np.float32); bgc=clean[y0:y1,x0:x1].astype(np.float32)
alpha=np.clip((np.sqrt(((crop-bgc)**2).sum(-1))-28)/40,0,1)
a8=cv2.morphologyEx((alpha>0.5).astype(np.uint8)*255,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
ff=a8.copy(); h,w=ff.shape; cv2.floodFill(ff,np.zeros((h+2,w+2),np.uint8),(0,0),128)
inside=cv2.erode((ff!=128).astype(np.float32),np.ones((3,3),np.uint8)); inside[100:,:]=0
alpha=cv2.GaussianBlur(np.maximum(alpha,inside),(3,3),0)
save_full(np.dstack([im[y0:y1,x0:x1][...,::-1],(alpha*255).astype(np.uint8)]),x0,y0,'logo')
# icons (cream on dark, inside circles) - keep only inner area so circle stroke excluded
for name,(cx,cy) in {'icon_cup':(302,561),'icon_chart':(683,561)}.items():
    r=36; c=im[cy-r:cy+r,cx-r:cx+r]; vv=cv2.cvtColor(c,cv2.COLOR_BGR2HSV)[...,2].astype(float)
    a=np.clip((vv-90)/90,0,1); yy,xx=np.mgrid[-r:r,-r:r]; a[(xx**2+yy**2)>(34**2)]=0
    rgba=np.zeros((2*r,2*r,4),np.uint8); rgba[...,0]=253; rgba[...,1]=223; rgba[...,2]=169; rgba[...,3]=(a*255).astype(np.uint8)
    save_full(rgba,cx-r,cy-r,name)
print('ok')
