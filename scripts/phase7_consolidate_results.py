#!/usr/bin/env python3
"""Consolidate Phase 1-6 artifacts into paper tables and a missing-artifact audit."""
import argparse, json
from pathlib import Path
import pandas as pd

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]
MODELS = {"TF-IDF + Logistic Regression": "baseline", "BiLSTM": "bilstm", "DistilBERT": "distilbert"}

def load_json(p):
    try:
        x=json.loads(p.read_text(encoding="utf-8"))
        return x if isinstance(x,dict) else {}
    except Exception:
        return {}

def num(d,*keys):
    for k in keys:
        v=d.get(k)
        if isinstance(v,(int,float)) and not isinstance(v,bool): return v
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",default=".")
    ap.add_argument("--output-dir",default="results/final_paper")
    a=ap.parse_args()
    root=Path(a.project_root).resolve()
    out=(root/a.output_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)

    # Clean test metrics
    rows=[]
    for model,folder in MODELS.items():
        for protocol in PROTOCOLS:
            d=root/"results"/folder/protocol
            candidates=[d/"test_metrics.json",d/"metrics.json"]
            candidates += list(d.glob("*metrics*.json")) if d.exists() else []
            p=next((x for x in candidates if x.is_file()),None)
            if p:
                m=load_json(p)
                rows.append({
                    "model":model,"protocol":m.get("protocol",protocol),
                    "source_file":str(p.relative_to(root)),
                    "accuracy":num(m,"accuracy","test_accuracy"),
                    "macro_f1":num(m,"macro_f1","test_macro_f1"),
                    "weighted_f1":num(m,"weighted_f1"),
                    "negative_precision":num(m,"negative_precision"),
                    "negative_recall":num(m,"negative_recall"),
                    "negative_f1":num(m,"negative_f1"),
                    "positive_precision":num(m,"positive_precision"),
                    "positive_recall":num(m,"positive_recall"),
                    "positive_f1":num(m,"positive_f1"),
                    "loss":num(m,"loss","test_loss"),
                    "selected_epochs":num(m,"selected_epochs"),
                })
    pd.DataFrame(rows).to_csv(out/"model_performance_comparison.csv",index=False)

    # Dataset and split counts
    stats=[]
    processed=root/"data/processed/reviews.parquet"
    if processed.exists():
        try:
            df=pd.read_parquet(processed)
            stats.append({"dataset":"processed_reviews","split":"all","rows":len(df),
                          "negative":int((df.label==0).sum()) if "label" in df else None,
                          "positive":int((df.label==1).sum()) if "label" in df else None,
                          "positive_rate":float((df.label==1).mean()) if "label" in df else None,
                          "source_file":str(processed.relative_to(root))})
        except Exception as e: stats.append({"dataset":"processed_reviews","error":str(e)})
    for protocol in PROTOCOLS:
        for split in ["train","validation","test"]:
            p=root/"data/splits"/protocol/f"{split}.parquet"
            if p.exists():
                try:
                    df=pd.read_parquet(p,columns=["label"])
                    pos=int((df.label==1).sum()); neg=int((df.label==0).sum())
                    stats.append({"dataset":protocol,"split":split,"rows":len(df),
                                  "negative":neg,"positive":pos,
                                  "positive_rate":pos/len(df) if len(df) else None,
                                  "source_file":str(p.relative_to(root))})
                except Exception as e: stats.append({"dataset":protocol,"split":split,"error":str(e)})
    pd.DataFrame(stats).to_csv(out/"dataset_statistics.csv",index=False)

    # Flexible collection of typo/semantic JSON outputs; preserve scalar fields.
    def collect_json(kind):
        result=[]
        for base in [root/"results",root/"data/challenge"]:
            if not base.exists(): continue
            for p in base.rglob("*.json"):
                label=(p.name+" "+str(p.parent)).lower()
                if kind not in label and not (kind=="typo" and "robust" in label) and not (kind=="semantic" and "counterfactual" in label):
                    continue
                d=load_json(p)
                row={"source_file":str(p.relative_to(root))}
                row.update({k:v for k,v in d.items() if isinstance(v,(str,int,float,bool)) or v is None})
                records=d.get("results") or d.get("rates") or d.get("by_rate")
                if isinstance(records,list):
                    for r in records:
                        if isinstance(r,dict): result.append({**row,**r})
                else: result.append(row)
        return pd.DataFrame(result)
    collect_json("typo").to_csv(out/"typo_robustness_comparison.csv",index=False)
    collect_json("semantic").to_csv(out/"semantic_consistency_comparison.csv",index=False)

    # Inventory prediction CSVs and training configs
    inv=[]
    results=root/"results"
    if results.exists():
        for p in results.rglob("*.csv"):
            if "prediction" in p.name.lower():
                try:
                    df=pd.read_csv(p)
                    inv.append({"file":str(p.relative_to(root)),"rows":len(df),"columns":";".join(df.columns.astype(str))})
                except Exception as e: inv.append({"file":str(p.relative_to(root)),"error":str(e)})
    pd.DataFrame(inv).to_csv(out/"prediction_artifact_inventory.csv",index=False)

    configs=[]
    if results.exists():
        for p in results.rglob("selected_config.json"):
            configs.append({"file":str(p.relative_to(root)),**load_json(p)})
    (out/"experiment_configuration.json").write_text(json.dumps(configs,indent=2),encoding="utf-8")

    # Artifact audit
    checks=[]
    def check(category,rel,required=True):
        p=root/rel
        checks.append({"category":category,"artifact":rel,
                       "status":"present" if p.exists() else "missing",
                       "required_for_paper":required})
    check("dataset","data/processed/reviews.parquet")
    check("split_audit","data/splits/audit_report.json")
    check("split_metadata","data/splits/split_metadata.json")
    for protocol in PROTOCOLS:
        for split in ["train","validation","test"]:
            check("split",f"data/splits/{protocol}/{split}.parquet")
    for model,folder in MODELS.items():
        for protocol in PROTOCOLS:
            d=root/"results"/folder/protocol
            m=next((p for p in [d/"test_metrics.json",d/"metrics.json"] if p.exists()),None)
            pred=next((p for p in [d/"test_predictions.csv",d/"predictions.csv"] if p.exists()),None)
            checks.append({"category":"clean_metrics","artifact":str(m.relative_to(root)) if m else f"results/{folder}/{protocol}/test_metrics.json or metrics.json","status":"present" if m else "missing","required_for_paper":True,"model":model})
            checks.append({"category":"test_predictions","artifact":str(pred.relative_to(root)) if pred else f"results/{folder}/{protocol}/test_predictions.csv","status":"present" if pred else "missing","required_for_paper":True,"model":model})
    for category,terms in [("typo_robustness",["typo","robust"]),("semantic_evaluation",["semantic","counterfactual"])]:
        matches=[]
        for base in [root/"results",root/"data/challenge"]:
            if base.exists():
                matches += [p for p in base.rglob("*") if p.is_file() and any(t in p.name.lower() for t in terms)]
        checks.append({"category":category,"artifact":"; ".join(str(p.relative_to(root)) for p in matches[:30]) or "No matching artifacts found","status":"present" if matches else "missing","required_for_paper":True,"note":"Presence only; verify all models/protocols and human validation."})
    manifest=pd.DataFrame(checks)
    manifest.to_csv(out/"missing_artifacts_report.csv",index=False)

    # Copy split audit/metadata into a readable summary without changing originals.
    audit=[]
    for rel in ["data/splits/audit_report.json","data/splits/split_metadata.json"]:
        p=root/rel
        if p.exists():
            d=load_json(p)
            audit.append({"source_file":rel,"top_level_keys":";".join(map(str,d.keys())),
                          "json":json.dumps(d,ensure_ascii=False)})
    pd.DataFrame(audit).to_csv(out/"split_validation_summary.csv",index=False)

    missing=manifest[(manifest.status=="missing") & (manifest.required_for_paper==True)]
    summary=f"""Phase 7 consolidation complete.
Project root: {root}
Output directory: {out}
Clean metric rows found: {len(rows)}
Typo metric rows found: {len(pd.read_csv(out/'typo_robustness_comparison.csv'))}
Semantic metric rows found: {len(pd.read_csv(out/'semantic_consistency_comparison.csv'))}
Required artifact checks missing: {len(missing)}

This script does not train models or fabricate results. Review missing_artifacts_report.csv.
File presence does not establish research validity. Verify human annotation, matching test
examples/perturbations across models, and consistent metric definitions.
"""
    (out/"README_phase7_summary.txt").write_text(summary,encoding="utf-8")
    print(summary)
    print("Generated:")
    for p in sorted(out.iterdir()): print(" -",p.name)

if __name__=="__main__": main()
