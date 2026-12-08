"""四个baseline的153张数据总评测适配；复用原评分器，不读取GT修补预测。"""
from __future__ import annotations
import argparse,collections,copy,json,math,re,shutil,sys
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"evaluate"))
import evaluate_all_metrics as total
import evaluate_component_seg as seg
import pegt_ned

BASES={"sina":"SINA","netlistify":"Netlistify-main","amsnet":"AMSNet","img2sim":"Img2Sim"}
LABELS={"sina":"SINA","netlistify":"Netlistify","amsnet":"AMSNet","img2sim":"Circuit Recognition（Img2Sim目录适配版）"}
SCHEMAS={"sina":"sina_restored_netlist.v1","netlistify":"netlistify_pegt_v1","amsnet":"amsnet_adapted_netlist.v1","img2sim":"img2sim_adapted_netlist.v1"}
read=total.read
save=total.save
sha=total.digest

def point(value):
    return isinstance(value,(tuple,list)) and len(value)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in value)

def graph(debug):
    return pegt_ned.build_graphs(dict(objects=[],endpoints=[],nets=[]),debug)[1]

def validate_manifest(args,images):
    source=args.predictions;base=PROJECT/"baseline"/BASES[args.baseline]
    if args.baseline=="netlistify":
        m=read(source/"run_manifest.json")
        if m["status"]!="complete" or m["prediction_reads_gt"]:
            raise ValueError("原生推理未全部完成，或声明读取GT")
        for path,digest in m["model_sha256"].items():
            if sha(Path(path))!=digest:raise ValueError("推理后权重变化："+path)
        for filename,digest in m["source_sha256"].items():
            if sha(base/filename)!=digest:raise ValueError("推理后源码变化："+filename)
    else:
        m=read(source/"manifest.json");meta=read(source/"run_metadata.json")
        if m["failed_count"] or m["processed_count"]!=m["expected_count"] or m["successful_count"]!=m["expected_count"]:
            raise ValueError("原生推理未全部完成，请检查失败记录")
        if meta.get("gt_used_for_prediction") is not False:raise ValueError("原生推理未声明GT隔离")
        for path,digest in meta.get("execution_source_sha256",{}).items():
            if sha(base/path)!=digest:raise ValueError("推理后源码变化："+path)
        entry=base/("adapters/pipeline.py" if args.baseline=="sina" else "full_pipeline.py")
        if sha(entry)!=meta["source_sha256"]:raise ValueError("推理入口与当前源码不同")
        for weight in meta.get("weights",[]):
            if sha(Path(weight["path"]))!=weight["sha256"]:raise ValueError("推理后权重变化")
        if meta.get("weights_sha256"):
            if sha(Path(meta["config"]["weights"]))!=meta["weights_sha256"]:raise ValueError("推理后权重变化")
    producer=(m if args.baseline=="netlistify" else meta).get("timing_producer")
    if producer:
        for file_key,hash_key in (("entry","entry_sha256"),("shared_timer","shared_timer_sha256")):
            if sha(Path(producer[file_key]))!=producer[hash_key]:raise ValueError("推理后计时入口变化")
    samples=m["samples"]
    if m["expected_count"]!=len(images) or len(samples)!=len(images) or {x["sample_id"] for x in samples}!=set(images):
        raise ValueError("原生预测清单与本次图片范围不一致")
    if any(x["status"]!="success" for x in samples):raise ValueError("原生清单存在失败图片")
    return m

def prepare(args,images):
    source=args.predictions;target=args.output_dir/"prediction_view";label=LABELS[args.baseline]
    hashes={str(p):sha(p) for p in source.rglob("*") if p.is_file()}
    counts=collections.Counter();audit=[]
    for sample,image in images.items():
        path=source/sample/"new_netlist_debug.json";raw=read(path)
        if raw.get("schema_version")!=SCHEMAS[args.baseline]:raise ValueError("预测schema与baseline不符："+sample)
        if raw.get("allowed_component_categories") is not None:raise ValueError("153张数据不能使用CI2N四类预测："+sample)
        if sha(image)!=raw["image"]["sha256"] or Path(raw["image"]["filename"]).stem!=sample:
            raise ValueError("预测图片摘要或名称不符："+sample)
        if raw.get("terminals"):raise ValueError("原生预测已有端点，本适配器不能重复添加："+sample)
        debug=copy.deepcopy(raw);terminals={};pin_audit=[]
        for comp in debug["components"]:
            for pin in comp["pins"]:
                # 只复用现有预测接触点和框边点；不新增坐标、不向GT吸附。
                observed=pin.get("point") if args.baseline=="netlistify" else pin.get("contact_point")
                anchor=pin.get("point")
                if not point(observed):continue
                if pin.get("contacts"):raise ValueError("原生引脚已有contacts，拒绝覆盖")
                tid=args.baseline.upper()+"_CONTACT:"+pin["id"]
                side={"top":"up","bottom":"down"}.get(pin.get("side"),pin.get("side"))
                pin["contacts"]=[dict(terminal_id=tid,point=observed,anchor_point=anchor,
                    assignment=dict(boundary_side=side,adapter_source="existing_baseline_predicted_contact"))]
                terminals[pin["id"]]=dict(id=tid,component_id=comp["id"],pin_id=pin["id"],point=observed,
                    net_id=pin.get("net_id"),physical_net_id=pin.get("net_id"),status="resolved" if pin.get("net_id") else "open")
                pin_audit.append(dict(pin_id=pin["id"],terminal_id=tid,point=observed,anchor_point=anchor))
        debug["terminals"]=list(terminals.values())
        for net in debug["physical_nets"]:
            for member in net["members"]:
                if member["pin_id"] in terminals:member["terminal_id"]=terminals[member["pin_id"]]["id"]
        if graph(raw)!=graph(debug):raise ValueError("格式适配改变了类型GED图："+sample)
        debug["evaluation_adapter"]=dict(baseline=label,original_prediction=str(path),
            original_prediction_sha256=sha(path),gt_used=False)
        folder=target/sample;save(folder/"new_netlist_debug.json",debug)
        timing_path=source/sample/"inference_timing.json"
        if timing_path.is_file():
            # 保留未经格式适配的预测字节；计时仍绑定原生输出，不把适配耗时算入推理。
            record=read(timing_path)
            if record.get("baseline")!=args.baseline or record.get("netlist_sha256")!=sha(path):
                raise ValueError("计时与原生baseline预测不一致："+sample)
            shutil.copy2(path,folder/"inference_source_netlist.json")
            record.update(native_prediction_filename=record.get("prediction_filename"),
                          prediction_filename="inference_source_netlist.json",format_adapter_only=True)
            save(folder/"inference_timing.json",record)
        rows=[];owners={}
        for comp in raw["components"]:
            if comp.get("segmentation"):raise ValueError("检测到原生掩码，应使用支持掩码的适配器")
            row=dict(component=dict(category=comp["category"],bbox=comp["bbox"],
                     conf=comp.get("confidence"),prediction_component_id=comp["id"]),matched_texts=[])
            rows.append(row);owners[comp["id"]]=row
        binding=dict(backend=label+"_existing_prediction_format_adapter",components=rows,
                     explanatory_texts=[],lack_component_texts=[])
        texts=raw["texts" if args.baseline=="netlistify" else "ocr"];ocr=[]
        for text in texts:
            value=dict(text=text["text"],coord=text["bbox"],prediction_text_id=text["id"])
            assignment=text.get("assignment")
            if isinstance(assignment,dict) and assignment.get("status")=="lack component":
                binding["lack_component_texts"].append(value)
            elif isinstance(assignment,dict) and assignment.get("component_id") in owners:
                roles={x["role"] for x in text.get("semantic_items",[]) if x.get("role")}
                if not roles and assignment.get("role"):roles.add(assignment["role"])
                value["roles"]=sorted("reference" if role=="designator" else role for role in roles)
                owners[assignment["component_id"]]["matched_texts"].append(value)
            else:binding["explanatory_texts"].append(value)
            item=dict(text=text["text"],bbox=text["bbox"],score=text["confidence"],prediction_text_id=text["id"])
            if text.get("polygon") is not None:item["polygon"]=text["polygon"]
            ocr.append(item)
        converted=[t for row in rows for t in row["matched_texts"]]+binding["explanatory_texts"]+binding["lack_component_texts"]
        if {t["prediction_text_id"]:(t["text"],t["coord"]) for t in converted}!={t["id"]:(t["text"],t["bbox"]) for t in texts}:
            raise ValueError("文字全文或框在适配时发生变化")
        lines=[]
        for comp in raw["components"]:
            if comp["category"]!="chip":continue
            for pin in comp["pins"]:
                value=str(pin.get("number") if pin.get("number") is not None else "").strip()
                number=int(value) if pin.get("number_kind")=="printed" and re.fullmatch(r"[0-9]+",value) else -1
                name=str(pin.get("name") or "").replace("\r"," ").replace("\n"," ")
                lines.append(f"pin_no: {number}, pin_name: {name}, pin_no_bbox: []")
        save(folder/"match/text_binding_result.json",binding)
        save(folder/"ocr/ocr_results.json",dict(image=image.name,final_results=ocr,source=label+"_original_ocr"))
        (folder/"match/pin_match.txt").write_text("\n".join(lines)+("\n" if lines else ""))
        counts.update(images=1,components=len(rows),ocr=len(ocr),chip_pins=len(lines),contacts=len(terminals))
        audit.append(dict(sample_id=sample,source_sha256=sha(path),contacts=pin_audit))
    save(args.output_dir/"raw_prediction_sha256.json",hashes)
    save(args.output_dir/"adapter_audit.json",dict(baseline=label,sample_count=len(images),counts=dict(counts),
        gt_read=False,typed_prediction_graphs_identical=True,samples=audit,
        segmentation_status="N/A：原生输出没有实例分割掩码，不以框或GT补掩码"))
    return hashes

def unavailable_seg(gt_root,prediction,output):
    """仅声明原生掩码缺失，不改动其它模块的指标定义、匹配或GT范围。"""
    records=seg.load_gt(gt_root)
    truth=collections.Counter(obj["category"] for record in records for obj in record["objects"])
    count=0
    for record in records:
        binding=read(prediction/record["stem"]/"match/text_binding_result.json")
        count+=sum(row["component"]["category"] in seg.CLASSES for row in binding["components"])
    summary=dict(all=dict(images=len(records),gt=sum(truth.values()),predictions=count,
        mask_iou50=dict(precision=None,recall=None,f1=None),
        pipeline_mask_ap=dict(map50=None,map50_95=None,classes=[dict(category=c,gt=truth[c]) for c in seg.CLASSES])),
        status="unavailable",reason="原生baseline未输出实例掩码，不伪造分割指标")
    save(output/"summary.json",summary)
    return summary

def main(default_baseline=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",choices=BASES,default=default_baseline,required=default_baseline is None)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--data-root",type=Path,default=PROJECT/"Final/Final_Data")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--expected-samples",type=int,default=153)
    p.add_argument("--samples",nargs="+",help="仅调试时显式限定子集，所有模块同一范围")
    p.add_argument("--ned-time-limit",type=float,default=60,help="每图GED求解上限秒数；未收敛结果按总入口原规则标记")
    p.add_argument("--ned-workers",type=int,default=2)
    p.add_argument("--check-only",action="store_true")
    args=p.parse_args()
    if default_baseline is not None and args.baseline!=default_baseline:p.error("入口与baseline不符")
    for name in ["predictions","data_root","output_dir"]:setattr(args,name,getattr(args,name).resolve())
    if args.output_dir.exists():p.error("评测输出必须使用新目录")
    if args.predictions in args.output_dir.parents or args.output_dir in args.predictions.parents or args.output_dir==args.predictions:
        p.error("评测目录与原始预测不能相互包含")
    images=total.selected_inventory(args.data_root/"Data",args.samples)
    if len(images)!=args.expected_samples:p.error("原图数量与expected-samples不符")
    validate_manifest(args,images)
    args.output_dir.mkdir(parents=True)
    save(args.output_dir/"command.json",dict(argv=sys.argv,python=sys.executable))
    shutil.copy2(__file__,args.output_dir/"adapter_source.py")
    hashes=prepare(args,images)
    original_seg=total.evaluate_seg
    total.evaluate_seg=unavailable_seg
    argv=["--data-root",str(args.data_root),"--run","full="+str(args.output_dir/"prediction_view"),
          "--output-dir",str(args.output_dir/"results"),"--expected-samples",str(args.expected_samples),
          "--ned-time-limit",str(args.ned_time_limit),"--ned-workers",str(args.ned_workers)]
    if args.samples:argv+=["--samples",*args.samples]
    if args.check_only:argv+=["--check-only"]
    try:code=total.main(argv)
    finally:total.evaluate_seg=original_seg
    if any(sha(Path(path))!=digest for path,digest in hashes.items()):raise RuntimeError("原始预测被改动")
    save(args.output_dir/"completion.json",dict(exit_code=code,raw_predictions_unchanged=True,
        original_total_evaluator=str(Path(total.__file__).resolve()),evaluator_sha256=sha(Path(total.__file__)),
        baseline=LABELS[args.baseline],sample_count=len(images),check_only=args.check_only))
    if code==0 and not args.check_only:
        path=args.output_dir/"results/summary.json";s=read(path)
        s.update(baseline=LABELS[args.baseline],adapter_audit=str(args.output_dir/"adapter_audit.json"),
                 segmentation_status="原生无实例掩码，相关指标N/A；其余指标沿用现有总入口")
        save(path,s)
        report=args.output_dir/"results/report.md"
        report.write_text("# "+LABELS[args.baseline]+"：153批总评测\n\n"
            "表内Full为总入口兼容组名，表示此baseline；当前样本数以报告记录为准。无实例掩码的指标为N/A。\n\n"+report.read_text())
    print("评测目录："+str(args.output_dir),flush=True)
    return code

if __name__=="__main__":raise SystemExit(main())
