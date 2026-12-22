import cv2, numpy as np
from PIL import Image
im=cv2.imread('original.png'); H,W=im.shape[:2]
v=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,2].astype(int)
mask=np.zeros((H,W),np.uint8)
# whole panel (rounded rect) except where the fridge overlaps
cv2.rectangle(mask,(470,124),(1232,700),255,-1)
mask[548:,:634]=0
def bright(x0,y0,x1,y1,t):
    r=(v[y0:y1,x0:x1]>t).astype(np.uint8)*255; mask[y0:y1,x0:x1]=np.maximum(mask[y0:y1,x0:x1],r)
bright(880,28,1232,108,150)    # logo
bright(125,1078,1150,1215,120)  # bottom texts + divider
mask=cv2.dilate(mask,np.ones((7,7),np.uint8)); mask[548:700,:628]=np.where(v[548:700,:628]>0,mask[548:700,:628]*0,0)
clean=cv2.inpaint(im,mask,15,cv2.INPAINT_TELEA)
blur=cv2.GaussianBlur(clean,(0,0),25)
m=cv2.GaussianBlur((mask>0).astype(np.float32),(0,0),5)[...,None]
# bottom text region: lighter blur, keep band look
clean=(clean*(1-m)+blur*m).astype(np.uint8)
cv2.imwrite('bg_clean.png',clean)
def save_full(rgba,x,y,name):
    c=Image.new('RGBA',(W,H),(0,0,0,0)); c.alpha_composite(Image.fromarray(rgba),(x,y)); c.save(name+'_full.png'); Image.fromarray(rgba).save(name+'.png')
def cut(name,box,lo,hi,col):
    x0,y0,x1,y1=box; vv=v[y0:y1,x0:x1].astype(float)
    a=np.clip((vv-lo)/(hi-lo),0,1)
    rgba=np.zeros((y1-y0,x1-x0,4),np.uint8); rgba[...,:3]=col; rgba[...,3]=(a*255).astype(np.uint8)
    save_full(rgba,x0,y0,name)
cut('logo_daewoo',(886,30,1228,106),120,230,(255,255,255))
cut('icon_chip',(566,434,640,516),110,220,(136,223,249))
cut('icon_store',(878,438,960,512),110,220,(136,223,249))
print('ok')
