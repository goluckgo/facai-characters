import mediapipe as mp, numpy as np, math, glob
from PIL import Image, ImageDraw
def measure(path,hcm):
    im=Image.open(path).convert('RGB'); w,h=im.size; arr=np.array(im)
    lm=mp.solutions.pose.Pose(static_image_mode=True).process(arr).pose_landmarks.landmark
    def pt(i): return (lm[i].x*w,lm[i].y*h)
    top=pt(0)[1]-abs(pt(0)[1]-pt(11)[1])*.9; bottom=max(pt(27)[1],pt(28)[1])+20; s=hcm/(bottom-top)
    mask=mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1).process(arr).segmentation_mask>0.5
    # subtract arm capsules
    arm=Image.new('L',(w,h),0); d=ImageDraw.Draw(arm)
    for a,b,c in [(11,13,15),(12,14,16)]:
        d.line([pt(a),pt(b)],fill=255,width=int(0.055*h)); d.line([pt(b),pt(c)],fill=255,width=int(0.045*h))
    mask=mask & (np.array(arm)==0)
    shy=(pt(11)[1]+pt(12)[1])/2; hipy=(pt(23)[1]+pt(24)[1])/2; cx=(pt(11)[0]+pt(12)[0])/2; torso=hipy-shy
    def width(y):
        row=mask[int(y)]
        if not row[int(cx)]: return 0
        l=int(cx)
        while l>0 and row[l-1]: l-=1
        r=int(cx)
        while r<len(row)-1 and row[r+1]: r+=1
        return round((r-l)*s,1)
    cw,ww,hw=width(shy+torso*.35),width(shy+torso*.8),width(hipy+torso*.1)
    circ=lambda x:round(x*math.pi*0.84,1)
    return cw,ww,hw,circ(cw),circ(ww),circ(hw)
for name,hcm,label in [('ye-zhen-body',167,'88/61/90'),('su-tan-body',168,'92/63/94'),('jiang-yao-body',165,'85/58/86'),('gu-lan-body',170,'92/64/95')]:
    print(name,label,measure(f'/home/hatch/workspace/imagine_media/{name}.webp',hcm))
