"""End-to-end edge refinements, including physical canvas borders and small inputs."""
import unittest
import numpy as np
from PIL import Image, ImageDraw
from atelier_fourier.detail import detail_side, refine
from atelier_fourier.planner import plan
from atelier_fourier.render import render
from atelier_fourier.vision import resized


class DetailTests(unittest.TestCase):
    def test_working_scale_is_not_a_fixed_long_edge(self):
        self.assertEqual(detail_side((1080,1927),1927,'fine'),1927)
        self.assertEqual(detail_side((1080,1927),1000,'fine'),1000)
        self.assertEqual(detail_side((8192,64),8192,'fine'),8192)
        self.assertLessEqual(detail_side((8000,8000),8192,'fine')**2,8_000_000)
        self.assertEqual(detail_side((23,31),4000,'standard'),31)

    def test_crossing_frame_is_repainted_on_both_sides(self):
        w,h=288,176; im=Image.new('RGB',(w,h),'white'); d=ImageDraw.Draw(im)
        for x in range(-70,w+90,13):
            d.line((x,0,x+70,h-1),fill=(18,43,117),width=2)
        for y in range(-8,h+20,29):
            d.line((0,y,w-1,y+23),fill=(205,55,29),width=1)
        d.line((0,0,w-1,0),fill=(38,68,31),width=1)
        progress=lambda *_:None; doc=plan(resized(im,130),im.size,'fine',5,progress)
        initial=render(doc,w).astype('int16'); ref=np.asarray(im,dtype='int16')
        refine(doc,im,w,'fine',5,progress); fixed=render(doc,w).astype('int16')
        err0=np.abs(ref-initial).mean(2); err1=np.abs(ref-fixed).mean(2)
        yy,xx=np.indices((h,w)); sides=(xx<12,xx>=w-12,yy<9,yy>=h-9)
        self.assertGreater(doc['plan']['detail_strokes'],0)
        for mask in (*sides,np.any(ref<180,axis=2)):
            self.assertLess(err1[mask].mean(),.83*err0[mask].mean())
        self.assertTrue(all(s['b']=='liner' and 1<=len(s['g'])<=3 for s in doc['strokes'] if s['p']>=5))

    def test_draft_skips_costly_detail_layer(self):
        im=Image.new('RGB',(3,7),'white'); doc=plan(im,im.size,'draft',1,lambda *_:None)
        self.assertIs(refine(doc,im,48,'draft',1,lambda *_:None),doc)
        self.assertNotIn('detail_size',doc['plan'])
