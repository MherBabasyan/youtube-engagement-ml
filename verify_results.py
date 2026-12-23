import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score,accuracy_score,confusion_matrix,balanced_accuracy_score,f1_score
p=Path(__file__).resolve().parent/'results'
def check(p):
    def read(s):return pd.read_csv(p/(s+'.csv'),float_precision='round_trip')
    q=read('binary_predictions'); m=read('binary_metrics')
    t=read('topic_predictions');u=read('topic_metrics')
    g=read('fixed_split')
    assert set(q.video_id)==set(g.video_id) and set(t.video_id).issubset(set(g.video_id))
    assert not set(g.handle[g.split=='test'])&set(g.handle[g.split=='train'])
    errs=[]
    for s in m.itertuples():
        xs=q[q.split==s.split];scores=xs[s.model].to_numpy();a=xs.actual
        cm=confusion_matrix(a,scores>=.5).ravel()
        assert np.array_equal(cm,[s.TN,s.FP,s.FN,s.TP]),(s.model,cm)
        assert np.isclose(accuracy_score(a,scores>=.5),s.accuracy)
        errs.append([s.model,s.split,abs(roc_auc_score(a,scores)-s.auc)])
    labs=sorted(t.topic.unique())
    tc=read('topic_confusions')
    for s in u.itertuples():
        xs=t[t.split==s.split]
        a=xs.topic
        scores=xs[[s.model+'__'+l for l in labs]].to_numpy()
        preds=np.array(labs)[scores.argmax(axis=1)]
        cm=confusion_matrix(a,preds,labels=labs)
        stored=tc[(tc.model==s.model)&(tc.split==s.split)]['count'].values
        assert np.array_equal(cm.ravel(),stored),(s.model,s.split)
        assert np.isclose(accuracy_score(a,preds),s.accuracy)
        assert np.isclose(f1_score(a,preds,average='macro'),s.macro_F1)
        errs.append([s.model,s.split,abs(roc_auc_score(a,scores,multi_class='ovr')-s.macro_auc)])
    print(len(errs),'metric rows verified. Differences >1e-6:',[x for x in errs if x[-1]>1e-6])
    assert max(v[-1] for v in errs)<1e-6
if __name__=='__main__':check(p)
