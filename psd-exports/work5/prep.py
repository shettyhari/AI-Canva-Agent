import cv2, numpy as np
from PIL import Image
im=cv2.imread('original.png'); H,W=im.shape[:2]
v=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,2].astype(int)
mask=np.zeros((H,W),np.uint8)
def bright(x0,y0,x1,y1,t):
    r=(v[y0:y1,x0:x1]>t).astype(np.uint8)*255; mask[y0:y1,x0:x1]=np.maximum(mask[y0:y1,x0:x1],r)
bright(40,28,610,100,140)     # logo, divider, tagline
bright(50,128,680,325,140)    # headlines
bright(55,340,490,450,140)    # sub caps + small line
bright(960,610,1228,845,140)  # features + line
for r in [(872,62,1202,246),(88,940,1166,1103),(250,1108,1004,1165),(450,1168,804,1242)]:
    cv2.rectangle(mask,r[:2],r[2:],255,-1)
mask=cv2.dilate(mask,np.ones((7,7),np.uint8))
clean=cv2.inpaint(im,mask,11,cv2.INPAINT_TELEA)
blur=cv2.GaussianBlur(clean,(0,0),16)
m=cv2.GaussianBlur((mask>0).astype(np.float32),(0,0),5)[...,None]
clean=(clean*(1-m)+blur*m).astype(np.uint8)
cv2.imwrite('bg_clean.png',clean)
def save_full(rgba,x,y,name):
    c=Image.new('RGBA',(W,H),(0,0,0,0)); c.alpha_composite(Image.fromarray(rgba),(x,y)); c.save(name+'_full.png'); Image.fromarray(rgba).save(name+'.png')
def cut(name,box,lo,hi,col,usebg=True):
    x0,y0,x1,y1=box
    if usebg:
        d=np.sqrt(((im[y0:y1,x0:x1].astype(float)-clean[y0:y1,x0:x1].astype(float))**2).sum(-1)); a=np.clip((d-lo)/(hi-lo),0,1)
    else:
        a=np.clip((v[y0:y1,x0:x1]-lo)/(hi-lo),0,1)
    rgba=np.zeros((y1-y0,x1-x0,4),np.uint8); rgba[...,:3]=col; rgba[...,3]=(a*255).astype(np.uint8)
    save_full(rgba,x0,y0,name)
cut('logo_daewoo',(44,30,378,98),60,160,(255,255,255))
cut('icon_chip',(966,612,1036,712),50,150,(92,200,240))
cut('icon_store',(968,758,1054,838),50,150,(92,200,240))
# laurels: inside badge, compare against badge fill colour
for name,box in {'laurel_left':(906,114,956,210),'laurel_right':(1122,114,1170,210)}.items():
    x0,y0,x1,y1=box; vv=v[y0:y1,x0:x1].astype(float); a=np.clip((vv-90)/110,0,1)
    rgba=np.zeros((y1-y0,x1-x0,4),np.uint8); rgba[...,:3]=(110,215,240); rgba[...,3]=(a*255).astype(np.uint8); save_full(rgba,x0,y0,name)
print('ok')
