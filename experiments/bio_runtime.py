"""Boundary checks and exports shared by the two native training pipelines."""
import ast,csv,json,types
from pathlib import Path

ACTIVE=None

def filter_candidates(candidates,fun):
 return ACTIVE.filter(candidates,fun)

def patch_full(source,base_patch):
 source,edits=base_patch(source)
 def replace(old,new,count=1):
  nonlocal source
  assert source.count(old)==count,(old,source.count(old),count)
  source=source.replace(old,new); edits.append(dict(old=old,new=new,count=count))
 old='    def train_module(fun, args, triple_preds=None, kge_model=None, self_model=None, rel_model=None, max_ephs=999999):'
 replace(old,old+'\n        triple_preds = bio_runtime.filter_candidates(triple_preds, fun)')
 replace('        triple_preds.sort(key=lambda x: x[1], reverse=True)',
         '        triple_preds.sort(key=lambda x: x[1], reverse=True)\n        triple_preds = bio_runtime.filter_candidates(triple_preds, fun)')
 replace('or getattr(args, "historical_paired_joint", False)):',
         'or getattr(args, "historical_paired_joint", False) or getattr(args, "bio_budget_protocol", False)):')
 replace('        stage_started(model, train_dataset, args, fun)','')
 old='        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate, weight_decay=weight_decay)'
 replace(old,old+'\n        bio_runtime.stage_started(model, train_dataset, args, fun, optimizer)')
 replace('stage_finished(model, args, fun, (test_acc, test_auc, test_aupr), opt_test_aupr)',
  'bio_runtime.stage_finished(model, args, fun, (test_acc, test_auc, test_aupr), opt_test_aupr, valid_dataloader, test_dataloader)')
 ast.parse(source,feature_version=(3,8))
 return source,edits

def baseline_pipeline(here):
 import baseline_basis.utils_mine as utils
 import pickle
 utils.pickle=pickle
 source=(Path(here)/'baseline_basis/std_main.py').read_text(encoding='utf-8')
 edits=[]
 def replace(old,new,count=1):
  nonlocal source
  assert source.count(old)==count,(old,source.count(old),count)
  source=source.replace(old,new); edits.append(dict(old=old,new=new,count=count))
 replace('args.model_path = f"var_models/{args.dataset}"','args.model_path = args.historical_models')
 replace('args.pkl_path = f"var_pkls/{args.dataset}"','args.pkl_path = args.historical_pkls')
 replace('f"{model_path}/../{load_kge_model}"','str(Path(args.historical_root) / "var_models" / load_kge_model)')
 old='    args.device = auto_select_device(\n        True,\n        args.device_num,\n        list(range(torch.cuda.device_count())),\n        strategy="random",\n    )'
 replace(old,'    assert args.device_num in (0, 2)\n    args.device = torch.device("cuda:" + str(args.device_num))')
 old='    def train_module(fun, args, triple_preds=None, kge_model=None, self_model=None, rel_model=None, max_ephs=999999):'
 replace(old,old+'\n        triple_preds = bio_runtime.filter_candidates(triple_preds, fun)')
 replace('        triple_preds.sort(key=lambda x: x[1], reverse=True)',
         '        triple_preds.sort(key=lambda x: x[1], reverse=True)\n        triple_preds = bio_runtime.filter_candidates(triple_preds, fun)')
 replace('        loss_fn = nn.CrossEntropyLoss()',
         '        loss_fn = nn.CrossEntropyLoss()\n        bio_runtime.stage_started(model, train_dataloader.dataset, args, fun, optimizer)\n        bio_strict_best = float("-inf")')
 replace('            print(f"valid acc:{acc:.4f}, auc:{auc:.4f}, aupr:{aupr:.4f}")',
         '            print(f"valid acc:{acc:.4f}, auc:{auc:.4f}, aupr:{aupr:.4f}")\n'
         '            bio_runtime.epoch_record(model, args, fun, i, loss, (acc, auc, aupr), train_dataloader)\n'
         '            if "projector" in fun and aupr > bio_strict_best:\n'
         '                bio_strict_best = aupr\n'
         '                bio_runtime.capture_gate_valid_event(model, args, i, (acc, auc, aupr))')
 replace('        return model, test_acc, test_auc, test_aupr',
  '        if "projector" in fun:\n'
  '            bio_runtime.restore_baseline_gate(model, args, valid_dataloader)\n'
  '        bio_runtime.stage_finished(model, args, fun, (test_acc, test_auc, test_aupr), opt_test_aupr, valid_dataloader, test_dataloader)\n'
  '        if "projector" in fun:\n'
  '            bio_runtime.baseline_export(model, valid_dataloader, test_dataloader, args)\n'
  '        return model, test_acc, test_auc, test_aupr')
 ast.parse(source,feature_version=(3,8))
 module=types.ModuleType('baseline_basis.bio_pipeline')
 module.__file__=str(Path(here)/'baseline_basis/std_main.py'); module.__package__='baseline_basis'
 module.__dict__.update(bio_runtime=__import__(__name__),Path=Path)
 exec(compile(source,module.__file__,'exec'),module.__dict__)
 return module,edits,source

def install(pipeline,boundary):
 global ACTIVE
 ACTIVE=boundary; pipeline.bio_runtime=__import__(__name__)

def move(value,device):
 if isinstance(value,tuple): return tuple(move(v,device) for v in value)
 if isinstance(value,list): return [move(v,device) for v in value]
 return value.to(device)

def predict(model,batches,args,kind):
 import torch
 model.eval()
 result=dict(ids=[],labels=[],probabilities={},classes={},logits={})
 with torch.no_grad():
  for batch in batches:
   smiles,proteins,labels,heads,tails=batch[:5]
   heads,tails=heads.to(args.device),tails.to(args.device)
   if kind=='relation': logits=dict(relation=model(heads,tails))
   else:
    smiles,proteins=move(smiles,args.device),move(proteins,args.device)
    if kind=='gate':
     if args.bio_method=='full': gate=model._forward_with_aux(heads,tails,smiles,proteins,args)[0]
     else: gate=model(heads,tails,smiles,proteins)
     logits=dict(gate=gate,self=model.self_model(smiles,proteins),relation=model.relation_model(heads,tails))
    else: logits=dict(self=model(smiles,proteins))
   result['ids'].extend(zip(heads.cpu().tolist(),tails.cpu().tolist())); result['labels'].extend(labels.tolist())
   for name,tensor in logits.items():
    result['probabilities'].setdefault(name,[]).extend(tensor.softmax(1)[:,1].cpu().tolist())
    result['classes'].setdefault(name,[]).extend(tensor.argmax(1).cpu().tolist())
    result['logits'].setdefault(name,[]).extend(tensor.cpu().tolist())
 return result

def scores(pred):
 from sklearn.metrics import accuracy_score,roc_auc_score,average_precision_score
 return {name:dict(acc=float(accuracy_score(pred['labels'],pred['classes'][name])),
  auc=float(roc_auc_score(pred['labels'],values)),aupr=float(average_precision_score(pred['labels'],values))) for name,values in pred['probabilities'].items()}

def write_predictions(path,pred):
 with Path(path).open('w',newline='') as f:
  w=csv.writer(f); names=list(pred['probabilities'])
  w.writerow(['head_id','tail_id','label']+[n+'_probability' for n in names]+[n+'_class' for n in names])
  for i,(h,t) in enumerate(pred['ids']): w.writerow([h,t,pred['labels'][i]]+[pred['probabilities'][n][i] for n in names]+[pred['classes'][n][i] for n in names])

def stage_started(model,dataset,args,fun,optimizer):
 from historical_support import stage_started as started,compact_state,tensor_hash,write_json
 ACTIVE.audit(dataset,fun)
 started(model,dataset,args,fun)
 param_ids={id(p) for group in optimizer.param_groups for p in group['params']}
 params=[dict(name=n,requires_grad=p.requires_grad,shape=list(p.shape)) for n,p in model.named_parameters() if id(p) in param_ids]
 if fun=='train_projector':
  trainable=[p['name'] for p in params if p['requires_grad']]
  if args.bio_method=='full': assert not any(n.startswith(('self_model.','relation_model.')) for n in trainable)
  else:
   assert any(n.startswith('self_model.') for n in trainable)
   assert any(n.startswith('relation_model.') for n in trainable)
  model.bio_expert_hashes={n:tensor_hash(sorted(compact_state(m).items())) for n,m in (('self',model.self_model),('relation',model.relation_model))}
 write_json(Path(args.historical_output)/('optimizer_parameters_'+fun+'.json'),dict(parameters=params,groups=[{k:v for k,v in g.items() if k!='params'} for g in optimizer.param_groups]))

def epoch_record(*args):
 from historical_support import epoch_record as fn
 return fn(*args)

def capture_gate_valid_event(*args):
 from historical_support import capture_gate_valid_event as fn
 return fn(*args)

def stage_finished(model,args,fun,test,opt,valid_loader,test_loader):
 import torch
 from historical_support import stage_finished as finished,capture_rng,restore_rng,compact_state,tensor_hash,write_json
 finished(model,args,fun,test,opt)
 rng=capture_rng()
 try:
  kind='gate' if 'projector' in fun else ('relation' if 'relation' in fun else 'self')
  metrics={}
  for split,loader in (('valid',valid_loader),('test',test_loader)):
   pred=predict(model,loader,args,kind); metrics[split]=scores(pred)
   write_predictions(Path(args.historical_output)/(fun+'_'+split+'_predictions.csv'),pred)
  state=compact_state(model)
  torch.save(dict(stage=fun,state=state,kwargs=model.kwargs),str(Path(args.model_path)/(fun+'.retained.pth')))
  record=dict(stage=fun,retained_state=metrics,state_sha256=tensor_hash(sorted(state.items())),
    evaluation='Metrics of actual retained stage state; no test-based selection')
  if kind=='gate':
   now={n:tensor_hash(sorted(compact_state(m).items())) for n,m in (('self',model.self_model),('relation',model.relation_model))}
   record['expert_state_changed']={n:now[n]!=v for n,v in model.bio_expert_hashes.items()}
   if args.bio_method=='full': assert not any(record['expert_state_changed'].values())
  write_json(Path(args.historical_output)/(fun+'_stage_metrics.json'),record)
 finally: restore_rng(rng)
 ACTIVE.stage_order.append(fun); ACTIVE.save()

def restore_baseline_gate(model,args,valid_loader):
 import torch
 from historical_support import restore_compact,capture_rng,restore_rng
 chosen=torch.load(str(Path(args.model_path)/'gate_valid_best_event.pth'),map_location='cpu')
 restore_compact(model,chosen['state'])
 rng=capture_rng()
 try:
  observed=scores(predict(model,valid_loader,args,'gate'))['gate']
  assert max(abs(observed[k]-chosen['valid'][k]) for k in observed)<1e-6
 finally: restore_rng(rng)
 model.bio_selection=dict(epoch=chosen['epoch'],metric='validation AP',tie_break='earliest strict maximum',valid=observed,
   rule='Complete joint S4 state restored; native S1-S3 states and S4 training/early stop preserved')

def baseline_export(model,valid_loader,test_loader,args):
 import torch
 from historical_support import compact_state,restore_compact,capture_rng,restore_rng,write_json
 from baseline_basis.esm_model import SelfModel,RelationModel,GateModel
 rng=capture_rng()
 try:
  result=dict(method='mosedti',protocol=args.historical_protocol,dataset=args.dataset,seed=args.seed,selection=model.bio_selection,
   primary_record='validation_selected_complete_S4',deployment=dict(predictor='gate',rule='native_MoseDTI'),environment=args.historical_environment)
  valid_pred=None; best=None
  for split,loader in (('valid',valid_loader),('test',test_loader)):
   pred=predict(model,loader,args,'gate')
   raw=scores(pred)
   if split=='valid': best='self' if raw['self']['aupr']>raw['relation']['aupr'] else 'relation'
   for name,choice in (('deployed','gate'),('validation_best_expert',best)):
    for field in ('probabilities','classes'): pred[field][name]=pred[field][choice]
   margins=[((s[1]-s[0])+(r[1]-r[0]))/2 for s,r in zip(pred['logits']['self'],pred['logits']['relation'])]
   pred['probabilities']['equal_logit']=torch.tensor(margins,dtype=torch.float64).sigmoid().tolist()
   pred['classes']['equal_logit']=[int(p>.5) for p in pred['probabilities']['equal_logit']]
   write_predictions(Path(args.historical_output)/('final_state_'+split+'_predictions.csv'),pred)
   result['final_state_'+split]=scores(pred)
   if split=='valid': valid_pred=pred
  path=Path(args.historical_output)/'final_state.pth'
  torch.save(dict(state=compact_state(model),self_kwargs=model.self_model.kwargs,relation_kwargs=model.relation_model.kwargs,
   gate_kwargs=model.kwargs,config={k:str(v) if k=='device' else v for k,v in vars(args).items()},selection=model.bio_selection,
   frozen_dependencies='Identified ESM1b and KG files in provenance.json'),str(path))
  saved=torch.load(str(path),map_location='cpu')
  clone=GateModel(RelationModel(model.relation_model.kwargs['entity_dim'],model.relation_model.entity_embeddings.detach()),
   SelfModel(model.self_model.kwargs['hidden_dim'],model.self_model.esm_model),args.double_layer).to(args.device)
  restore_compact(clone,saved['state'])
  reload_pred=predict(clone,valid_loader,args,'gate')
  error=max(abs(a-b) for a,b in zip(valid_pred['probabilities']['gate'],reload_pred['probabilities']['gate']))
  assert error<1e-6,error
  result['final_state_reload_max_probability_error']=error
  write_json(Path(args.historical_output)/'result.json',result)
  print('[bio-result] '+json.dumps(result),flush=True)
 finally: restore_rng(rng)
