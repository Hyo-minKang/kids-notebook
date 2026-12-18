import numpy as np, json, base64
from sklearn.neural_network import MLPClassifier
def ld(n): d=np.load(n); return d['X'].astype(np.float32)/255, d['y']
X1,y1=ld('tpl.npz'); X2,y2=ld('font.npz'); X=np.concatenate([X1,X2]); y=np.concatenate([y1,y2])
m=MLPClassifier((256,128),max_iter=25,batch_size=256,alpha=1e-4,early_stopping=False,random_state=0,verbose=False).fit(X,y)
for n in ['testtpl.npz','testfont.npz']:
    Xt,yt=ld(n); print(n, (m.predict(Xt)==yt).mean())
L=[]
for W,b in zip(m.coefs_,m.intercepts_):
    L.append({'in':W.shape[0],'out':W.shape[1],'W':base64.b64encode(W.T.astype('<f2').tobytes()).decode(),'b':base64.b64encode(b.astype('<f2').tobytes()).decode()})
json.dump({'version':'L1.0','labels':'abcdefghijklmnopqrstuvwxyz','layers':L},open('letters.json','w'))
