import cv2, numpy as np
from PIL import Image
W,H=1080,1920
src=cv2.imread('../work2/bg_clean.png')[:1146]
s=1.3; ph=cv2.resize(src,(int(src.shape[1]*s),int(src.shape[0]*s)),interpolation=cv2.INTER_CUBIC)
ox,oy=-252,90
canvas=np.zeros((H,W,3),np.uint8)
crop=ph[:, -ox:-ox+W]
h=min(crop.shape[0],H-oy); canvas[oy:oy+h]=crop[:h]
# top extension: reflect top strip, blur, blend
top=crop[:oy][::-1]; top=cv2.GaussianBlur(top,(0,0),18)
canvas[:oy]=top
band=24; a=np.linspace(0,1,band)[:,None,None]
canvas[oy:oy+band]=(top[-1:]*(1-a)+canvas[oy:oy+band]*a).astype(np.uint8)
canvas[oy+h:]=(0x00,0x12,0x2f)
cv2.imwrite('bg_story.png',canvas)
def pad(name,x,y):
    c=Image.new('RGBA',(W,H),(0,0,0,0)); c.alpha_composite(Image.open('../work2/'+name+'.png'),(x,y)); c.save(name+'_story.png')
pad('logo',440,190); pad('icon_cup',int(224.5-36),776-36); pad('icon_chart',int(605.5-36),776-36)
Image.open('bg_story.png').resize((540,960)).save('bg_prev.png')
