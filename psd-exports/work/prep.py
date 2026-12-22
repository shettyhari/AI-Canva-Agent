import cv2, numpy as np
from PIL import Image
im = cv2.imread('original.png')
H,W = im.shape[:2]
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
v = hsv[...,2].astype(int); s = hsv[...,1].astype(int)
mask = np.zeros((H,W), np.uint8)
# panel region: anything bright (text, borders, icons)
pr = (slice(215,730), slice(135,1120))
sub = ((v[pr] > 120)).astype(np.uint8)*255
mask[pr] = sub
# ribbon (full), button, deco lines, logo
cv2.rectangle(mask,(180,660),(1075,730),255,-1)
cv2.rectangle(mask,(390,738),(865,840),255,-1)
for (x0,y0,x1,y1) in [(318,750,370,820),(885,750,940,820)]:
    r=(v[y0:y1,x0:x1]>150).astype(np.uint8)*255; mask[y0:y1,x0:x1]=np.maximum(mask[y0:y1,x0:x1],r)
cv2.rectangle(mask,(535,10,),(705,212),255,-1)
mask = cv2.dilate(mask, np.ones((7,7),np.uint8))
# only inside panel-ish bounding area + specific rects (keep outside panel untouched)
clean = cv2.inpaint(im, mask, 9, cv2.INPAINT_TELEA)
# soften inpaint smear in panel area
blur = cv2.GaussianBlur(clean,(0,0),14)
m = cv2.GaussianBlur((mask>0).astype(np.float32),(0,0),6)[...,None]
clean = (clean*(1-m)+blur*m).astype(np.uint8)
cv2.imwrite('work/bg_clean.png', clean)
cv2.imwrite('work/mask.png', mask)
# logo cutout: crop and key out dark-brown background
x0,y0,x1,y1 = 535,8,710,214
crop = im[y0:y1,x0:x1]
c = crop.astype(np.float32)
# background estimate = border median colour + blurred inpainted bg
bgc = clean[y0:y1,x0:x1].astype(np.float32)
diff = np.sqrt(((c-bgc)**2).sum(-1))
alpha = np.clip((diff-28)/40,0,1)
# fill holes: black outlines inside logo — use morphological close and flood fill from border
a8=(alpha>0.5).astype(np.uint8)*255
a8=cv2.morphologyEx(a8,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
ff=a8.copy(); h,w=ff.shape; m2=np.zeros((h+2,w+2),np.uint8)
cv2.floodFill(ff,m2,(0,0),128)
inside=(ff!=128).astype(np.float32)  # not reachable from border => logo (incl. holes)
inside=cv2.erode(inside,np.ones((3,3),np.uint8)); inside[112:,:]=0
alpha=np.maximum(alpha,inside)
alpha=cv2.GaussianBlur(alpha,(3,3),0)
rgba=np.dstack([crop[...,::-1],(alpha*255).astype(np.uint8)])
Image.fromarray(rgba).save('work/logo.png')
print('ok', alpha.mean())
