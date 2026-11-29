from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score
from src.models.bilstm import BiLSTMAttentionPool, encode_texts

def mf1(y,p): return float(f1_score(y,p,average='macro',labels=[0,1],zero_division=0))
def main():
    ap=argparse.ArgumentParser(description='Evaluate BiLSTM on semantic challenge pairs')
    ap.add_argument('--input',required=True); 
    ap.add_argument('--protocol',default='standard_text_grouped'); 
    ap.add_argument('--model-dir',default='results/bilstm'); 
    ap.add_argument('--output-dir',default='results/robustness/semantic_bilstm'); 
    ap.add_argument('--batch-size',type=int,default=256); 
    ap.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto'); 
    ap.add_argument('--include-ai-reviewed',action='store_true'); a=ap.parse_args()
    md=Path(a.model_dir)/a.protocol; ck=torch.load(md/'bilstm_model.pt',map_location='cpu',weights_only=False); vocab=json.loads((md/'vocab.json').read_text()); cfg=ck['model_config']
    if a.device=='auto': dev=torch.device('cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu'))
    else: dev=torch.device(a.device)
    df=pd.read_csv(a.input)
    req=['original_text','transformed_text','original_label','transformed_label','transformation_type','validation_status']
    missing=[c for c in req if c not in df]
    if missing: raise ValueError(f'Missing columns: {missing}')
    status=df.validation_status.fillna('').astype(str).str.lower().str.strip(); keep=status.isin(['human_validated','validated'])
    if a.include_ai_reviewed and 'ai_review_status' in df: keep=keep | df.ai_review_status.fillna('').astype(str).str.lower().eq('ai_accepted')
    df=df[keep].copy()
    if df.empty: raise ValueError('No eligible rows. Default is human-validated only; --include-ai-reviewed adds AI-screened rows.')
    for c in ['original_label','transformed_label']: df[c]=pd.to_numeric(df[c],errors='raise').astype(int)
    texts=df.original_text.fillna('').astype(str).tolist()+df.transformed_text.fillna('').astype(str).tolist(); x=encode_texts(texts,vocab,cfg['max_length'])
    model=BiLSTMAttentionPool(cfg['vocab_size'],cfg['embedding_dim'],cfg['hidden_dim'],cfg['dropout']); model.load_state_dict(ck['state_dict']); model.to(dev).eval(); probs=[]
    with torch.no_grad():
        for i in range(0,len(x),a.batch_size):
            xb=torch.from_numpy(x[i:i+a.batch_size].astype(np.int64)).to(dev); probs.extend(torch.softmax(model(xb),1)[:,1].cpu().numpy())
    probs=np.asarray(probs); n=len(df); p0=(probs[:n]>=.5).astype(int); p1=(probs[n:]>=.5).astype(int)
    df['original_prediction']=p0; df['transformed_prediction']=p1; df['prediction_consistent']=p0==p1; df['original_correct']=p0==df.original_label.to_numpy(); df['transformed_correct']=p1==df.transformed_label.to_numpy()
    by={}
    for kind,g in df.groupby('transformation_type'):
        kind=str(kind).lower(); y0=g.original_label.to_numpy(); y1=g.transformed_label.to_numpy(); q0=g.original_prediction.to_numpy(); q1=g.transformed_prediction.to_numpy(); same=q0==q1
        item={'n_pairs':len(g),'original_accuracy':float(accuracy_score(y0,q0)),'transformed_accuracy':float(accuracy_score(y1,q1)),'original_macro_f1':mf1(y0,q0),'transformed_macro_f1':mf1(y1,q1),'prediction_consistency':float(same.mean())}
        if kind=='paraphrase': item['semantic_consistency_rate']=float(same.mean()); ok=q0==y0; item['conditional_consistency_given_original_correct']=float(same[ok].mean()) if ok.any() else None
        elif kind=='counterfactual': item['prediction_flip_rate']=float((q0!=q1).mean()); item['counterfactual_target_accuracy']=float((q1==y1).mean()); item['target_directed_counterfactual_success']=float(((q0==y0)&(q1==y1)).mean())
        by[kind]=item
    summary={'model':'BiLSTM','protocol':a.protocol,'n_pairs':len(df),'annotation_basis':'includes_ai_screened' if a.include_ai_reviewed else 'human_validated_only','metrics_by_transformation_type':by}
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); (out/f'{a.protocol}_bilstm_semantic_metrics.json').write_text(json.dumps(summary,indent=2)); df.to_csv(out/f'{a.protocol}_bilstm_semantic_predictions.csv',index=False); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
