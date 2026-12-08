"""将三个baseline独立预测转换为现有文字/引脚评分器输入，并评价旧版PEGT GT。
原预测和GT不修改；实例映射仅用类别、内容和框，不使用GT归属、角色或网络优化映射。
"""
import argparse,copy,hashlib,importlib.util,json,math,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"evaluate"))
import evaluate_pegt_connectivity_v4 as connectivity
import pegt_ned as ned
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
text_root=ROOT/"experiment/text_component_match"
text_ev=module("official_text_evaluator",text_root/"evaluate_component_text_binding.py")
pin_ev=module("official_pin_evaluator",ROOT/"tools/evaluate_pin_matching.py")
def boxcenter(b):return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
def diag(b):return math.hypot(b[2]-b[0],b[3]-b[1])
def iou(a,b):
 intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
 return intersection/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)
def align_boxes(pred,truth,kind):
 """固定一对一实例映射：文字要求全文严格相同；器件要求类别严格相同。
 器件沿用PEGT框规则；文字IoU>=0.1或中心距<=max(6px,较大框对角线的0.3倍)。
 输出只是评测实例ID映射；不推断任何文本归属，原始框和内容完整记录在审计中。
 """
 cost=np.full((len(pred),len(truth)),1e6)
 for i,p in enumerate(pred):
  for j,g in enumerate(truth):
   if kind=="text" and p["text"]!=g["text"]:continue
   if kind=="component" and p["category"]!=g["category"]:continue
   a,b=p["bbox"],g["bbox"];distance=float(np.linalg.norm(boxcenter(a)-boxcenter(b)))
   limit=max(6 if kind=="text" else 12,(.3 if kind=="text" else .35)*max(diag(a),diag(b)))
   ov=iou(a,b);ratio=max(diag(a),diag(b))/max(1,min(diag(a),diag(b)))
   if (ov<.1 and distance>limit) or ratio>3.5:continue
   cost[i,j]=1-ov+distance/limit
 result={}
 if cost.size:
  rr,cc=linear_sum_assignment(cost)
  result={int(i):int(j) for i,j in zip(rr,cc) if cost[i,j]<1e6}
 return result
def text_view(debug,gt,removed,label):
 """以原OCR全文为评测单位；复合语义项的角色取并集，不虚构文本或子框。"""
 texts=debug.get("ocr",debug.get("texts",[]));components=debug["components"]
 truth=list(gt["texts"])+[dict(text_id=r["text_id"],text=r["text"],bbox=r["bbox"],removed_by_scope=True) for r in removed]
 tm=align_boxes(texts,truth,"text");cm=align_boxes(components,gt["components"],"component")
 rows=[];by_id={};audit=dict(image=label,component_alignment=[],text_alignment=[],unmatched_prediction_texts=[],unobserved_gt_texts=[])
 for i,c in enumerate(components):
  converted=dict(category=c["category"],bbox=c["bbox"],prediction_component_id=c["id"])
  if i in cm:
   g=gt["components"][cm[i]];converted["bbox"]=g["bbox"]
   audit["component_alignment"].append(dict(prediction_id=c["id"],gt_id=g["component_id"],prediction_bbox=c["bbox"],evaluation_bbox=g["bbox"],category=c["category"]))
  row=dict(component=converted,matched_texts=[]);rows.append(row);by_id[c["id"]]=row
 result=dict(components=rows,explanatory_texts=[],lack_component_texts=[])
 for i,t in enumerate(texts):
  view=dict(text=t["text"],coord=t["bbox"],prediction_text_id=t["id"])
  if i in tm:
   g=truth[tm[i]];view["coord"]=g["bbox"]
   audit["text_alignment"].append(dict(prediction_id=t["id"],gt_id=g["text_id"],prediction_bbox=t["bbox"],evaluation_bbox=g["bbox"],text=t["text"],scope_removed=g.get("removed_by_scope",False)))
  else:audit["unmatched_prediction_texts"].append(dict(id=t["id"],text=t["text"],bbox=t["bbox"]))
  assignment=t.get("assignment")
  if isinstance(assignment,dict) and assignment.get("status")=="lack component":
   result["lack_component_texts"].append(view)
  elif assignment and assignment.get("component_id") in by_id:
   roles={x.get("role") for x in t.get("semantic_items",[]) if x.get("role")}
   if not roles:roles={assignment.get("role")} if assignment.get("role") else set()
   # baseline的designator与评分器的reference表示同一位号语义，只做字段别名转换。
   view["roles"]=sorted("reference" if r=="designator" else r for r in roles)
   by_id[assignment["component_id"]]["matched_texts"].append(view)
  else:result["explanatory_texts"].append(view)
 observed={j for j in tm.values()}
 audit["unobserved_gt_texts"]=[dict(id=t["text_id"],text=t["text"],status=t.get("status")) for j,t in enumerate(truth) if j not in observed and not t.get("removed_by_scope")]
 return result,audit
def pin_view(debug,path):
 """所有预测芯片引脚进入配对评测；未知编号为-1，空名称保留，不能借GT补齐身份。"""
 rows=[];audit=[]
 for c in debug["components"]:
  if c["category"]!="chip":continue
  for p in c.get("pins",[]):
   value=str(p.get("number") or "").strip()
   number=int(value) if re.fullmatch(r"[0-9]+",value) and p.get("number_kind")=="printed" else -1
   name=str(p.get("name") or "").replace("\n"," ").replace(","," ")
   rows.append(f"pin_no: {number}, pin_name: {name}, pin_no_bbox: []")
   audit.append(dict(component_id=c["id"],pin_id=p["id"],pin_no=number,pin_name=name,number_known=number>=0,name_known=bool(name)))
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text("\n".join(rows)+("\n" if rows else ""))
 return audit
def scope_module():
 """沿用用户指定的芯片删除清单包装器；只放宽其冻结OCR专用的22条齐全断言。
 baseline独立OCR可能没有识别全部被删除文本；不伪造记录，不改变任何评分或GT排除规则。
 原始evaluate_with_chip_scope.py保持不变；补丁源码及SHA随结果保留。
 """
 path=text_root/"evaluate_with_chip_scope.py";source=path.read_text()
 old=" assert len(audit)==len(ledger['records'])"
 assert source.count(old)==1
 source=source.replace(old," # 独立baseline不要求所有已删除文本均被OCR识别；删除与评分规则仍沿用原包装器。")
 source=source.replace("metrics['chip_scope_removed_from_gt']=len(ledger['records'])","metrics['chip_scope_removed_from_gt']=len(ledger['records']);metrics['chip_scope_observed_filtered']=len(audit);metrics['chip_scope_not_observed_in_baseline']=len(ledger['records'])-len(audit)")
 m=module("scope_original_dependencies",path);exec(compile(source,str(path),"exec"),m.__dict__)
 return m,source
def legacy_pegt(predictions,output,baseline_module):
 """30批GT保留原有拓扑；缺少物理坐标时不把身份无法对齐伪报为模型F1=0。
 文件名从原path恢复；芯片identity_mode=number仅映射为printed字段别名，数值不变。
 NED不依赖GT坐标，可以用同一个公共GED求解器评价，GT仍标记draft。
 """
 output.mkdir(exist_ok=False);gtroot=ROOT/"experiment/pegt/30images_gt";images=ROOT/"experiment/pegt/30images"
 reports=[];cache={};image_map={p.stem:p for p in images.iterdir() if p.suffix.lower() in (".jpg",".png",".jpeg",".bmp")}
 for path in sorted(gtroot.glob("*/ground_truth.json")):
  raw=read(path)["pegt_gt"];gt=copy.deepcopy(raw);debug=read(predictions/path.parent.name/"new_netlist_debug.json")
  image=image_map[path.parent.name];assert sha(image)==gt["image"]["sha256"]==debug["image"]["sha256"]
  gt["image"]["filename"]=image.name;objects={o["id"]:o for o in gt["objects"]};aliases=0
  for e in gt["endpoints"]:
   if objects[e["object_id"]]["category"]=="chip" and e.get("identity_mode")=="number":
    e["number_kind"]="printed";aliases+=1
  physical,semantic,objectmap,diagnostics=baseline_module.align(gt,debug)
  for o in gt["objects"]:o["source_ref"]={"frozen_component_id":objectmap[o["id"]]["id"]} if o["id"] in objectmap else {}
  for e in gt["endpoints"]:e["source_ref"]={}
  connectivity.validate_gt(gt)
  excluded_gt,excluded_pred,applied=connectivity.exclusion_sets(gt,physical,{c["id"]:c for c in debug["components"]})
  for o in gt["objects"]:
   endpoints={e["id"] for e in gt["endpoints"] if e["object_id"]==o["id"]}
   if endpoints and endpoints<=excluded_gt and o["id"] in objectmap:excluded_pred.add(objectmap[o["id"]]["id"])
  row=dict(sample_id=path.parent.name,status="evaluated",prediction_missing=False,input_hashes=dict(gt=sha(path),image=sha(image),prediction=sha(predictions/path.parent.name/"new_netlist_debug.json")),
   identity=dict(physical_mapping=[dict(kind=k[0],prediction_id=k[1],endpoint_id=e) for k,e in physical.items()]),scope=dict(excluded_gt_endpoint_ids=sorted(excluded_gt),excluded_prediction_component_ids=sorted(excluded_pred),applied=applied),diagnostics=diagnostics,
   schema_compatibility=dict(image_filename_from_path=True,chip_number_kind_alias_count=aliases),gt_review_status=raw.get("review_status"),
   physical_f1=dict(scored=False,reason="旧GT689个端点中653个缺少物理坐标；53个器件缺框，不能按45批的几何身份规则作完整F1比较。"))
  row["ned"]=ned.evaluate_ned(gt,debug,row,time_limit=10,cache=cache);reports.append(row)
  save(output/"report.json",dict(samples=reports,aggregate_ned=ned.aggregate_ned(reports),gt=str(gtroot),images=str(images),predictions=str(predictions)))
  print("PEGT30",path.parent.name,"done",flush=True)
 return dict(samples=reports,aggregate_ned=ned.aggregate_ned(reports),gt=str(gtroot),images=str(images),predictions=str(predictions))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--suite",type=Path,required=True);ap.add_argument("--baseline",required=True,choices=["SINA","Img2Sim","Netlistify"])
 args=ap.parse_args();jobs=[r for r in read(args.suite/"inference_jobs.json") if r["baseline"]==args.baseline]
 assert len(jobs)==2 and all(r["status"]=="success" for r in jobs)
 outputs=Path(jobs[0]["output"]).parents[1];stage=outputs/"text_evaluation_view";stage.mkdir(exist_ok=False)
 (stage/"evaluate_component_text_binding.py").symlink_to(text_root/"evaluate_component_text_binding.py")
 ledger=text_root/"chip_scope_exclusions.json";removed=defaultdict(list)
 for r in read(ledger)["records"]:removed[r["image"]].append(r)
 raw_hashes={};audits=[];pin_audits=[];pin_reports={}
 for job in jobs:
  batch=job["batch"];predictions=Path(job["output"])
  (stage/(batch+"images_gt")).symlink_to(text_root/(batch+"images_gt"),target_is_directory=True)
  for path in sorted((text_root/(batch+"images_gt")).glob("*.json")):
   if path.name=="manifest.json":continue
   label=batch+"/"+path.stem;pred=predictions/path.stem/"new_netlist_debug.json";raw_hashes[str(pred)]=sha(pred)
   debug=read(pred);gt=read(path);assert not text_ev.validate(gt,label)
   result,audit=text_view(debug,gt,removed[label],label);audits.append(audit)
   folder=stage/("ALL_testResults"+batch)/path.stem/"match";folder.mkdir(parents=True)
   save(folder/"text_binding_result.json",result);save(folder/"text_binding_diagnostics.json",dict(rows=[]))
   pin_audits.append(dict(image=label,pins=pin_view(debug,predictions.parent/"pins_evaluation_view"/path.stem/"match/pin_match.txt")))
  pin_output=predictions.parent/"pins_match_test";pin_output.mkdir(exist_ok=False)
  p=pin_ev.evaluate(ROOT/"experiment/pins_match_test"/(batch+"images_gt"),predictions.parent/"pins_evaluation_view")
  save(pin_output/"pin_matching_evaluation.json",p);(pin_output/"pin_matching_evaluation.md").write_text(pin_ev.markdown(p));pin_reports[batch]=p
 scope,source=scope_module();text_output=outputs/"text_component_match"
 (outputs/"scope_adapter_source.py").write_text(source)
 metrics=scope.run(stage,text_output,ledger)
 metrics["upstream_original_scope"]=metrics["scope"];metrics["scope"]="独立baseline OCR/检测输出；有效GT文本；包含arrow；chip/line_connector按原GT排除"
 metrics.update(protocol="baseline_independent_ocr_detection_automatic_alignment_v1",baseline=args.baseline,
  raw_predictions_unchanged=True,original_text_evaluator_sha256=sha(text_root/"evaluate_component_text_binding.py"),
  original_scope_wrapper_sha256=sha(text_root/"evaluate_with_chip_scope.py"),scope_ledger_sha256=sha(ledger),
  adaptation=dict(component_alignment="同类别+固定几何一对一，不使用GT归属",text_alignment="全文严格相同+固定几何一对一，不改OCR内容",roles_alias="designator->reference",unknown_OCR_policy="原评分器的GT之外OCR只审计，不计绑定FP；GT有效文本漏识别仍为FN"))
 save(text_output/"metrics.json",metrics);save(outputs/"text_alignment_audit.json",audits);save(outputs/"pin_prediction_audit.json",pin_audits)
 folder,script={"SINA":("SINA","evaluate_sina.py"),"Img2Sim":("Img2Sim","evaluate_img2sim.py"),"Netlistify":("Netlistify-main","evaluate_netlistify.py")}[args.baseline]
 baseline_module=module("baseline_connectivity_evaluator",ROOT/"baseline"/folder/script)
 first=next(r for r in jobs if r["batch"]=="30")
 legacy=legacy_pegt(Path(first["output"]),Path(first["output"]).parent/"pegt_legacy",baseline_module)
 assert all(sha(path)==digest for path,digest in raw_hashes.items())
 save(outputs/"tasks_metadata.json",dict(baseline=args.baseline,evaluator_sha256=sha(__file__),raw_prediction_hashes=raw_hashes,text_alignment_audit=str(outputs/"text_alignment_audit.json"),pin_prediction_audit=str(outputs/"pin_prediction_audit.json"),pegt_legacy_schema_compatibility="缺物理坐标，F1不评；芯片编号模式显式字段兼容；NED按同一公共定义"))
 print(args.baseline,"text binding F1",metrics["overall"]["binding"]["f1"],"pins",[(b,p["overall"]["f1"]) for b,p in pin_reports.items()],flush=True)
if __name__=="__main__":main()
