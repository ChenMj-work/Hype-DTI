"""Deterministic nested label budgets; identity masks never consult held-out labels."""
import hashlib,json
from pathlib import Path

PROTOCOL='bioinformatics_budget_20261204_v1'
FAMILIES=('ago','e-')
BUDGETS=(10,20,40)
PARTITION_SEEDS=tuple(range(2026120400,2026120405))
TRAIN_SEEDS=(0,1,2)
FILES=('train','train_neg','valid','valid_neg','test','test_neg')

def digest(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def read_dataset(root,dataset):
 return {n:[tuple(line.split('\t')) for line in (Path(root)/'var_data'/dataset/(n+'.tsv')).read_text().splitlines() if line.strip()] for n in FILES}

def labelled_pool(root,family):
 pools=[]
 for fold in range(5):
  data=read_dataset(root,family+'_10shots_'+str(fold))
  labels={}
  for name,values in data.items():
   for triple in values:
    label=int(not name.endswith('_neg'))
    pair=(triple[0],triple[2])
    if pair in labels: assert labels[pair]==(triple,label),('conflicting/duplicate relation',pair)
    labels[pair]=(triple,label)
  pools.append(labels)
 assert all(p==pools[0] for p in pools),('Original fold label universes differ',family)
 return pools[0]

def partitions(root,family):
 pool=labelled_pool(root,family)
 result=[]
 for index,seed in enumerate(PARTITION_SEEDS):
  groups={}
  for label in (1,0):
   ordered=sorted((t for t,y in pool.values() if y==label),key=lambda t:digest([PROTOCOL,family,seed,label,t]))
   assert len(ordered)>60,(family,label,len(ordered))
   groups[label]=dict(max_train=ordered[:40],valid=ordered[40:60],test=ordered[60:])
  evaluation=digest([groups[y][k] for y in (1,0) for k in ('valid','test')])
  for budget in BUDGETS:
   dataset='bio_budget_20261204_{}_p{}_n{}'.format(family,index,budget)
   data={}
   for label in (1,0):
    suffix='' if label else '_neg'
    for split in ('train','valid','test'):
     data[split+suffix]=groups[label]['max_train'][:budget] if split=='train' else groups[label][split]
   protected=sorted([list(t) for t,_ in pool.values()])
   manifest=dict(protocol=PROTOCOL,kind='budget',family=family,partition=index,partition_seed=seed,
    budget_per_class=budget,dataset=dataset,files=data,pool_sha256=digest(sorted(pool.values())),
    protected_triples=protected,protected_targets=[],evaluation_sha256=evaluation,
    unused_max_train=[list(t) for y in (1,0) for t in groups[y]['max_train'][budget:]],
    candidate_rule='Every benchmark pair identity excluded from pseudo candidates at all budgets; actual training pairs enter labelled path only',
    fixed_KG=True,validation_per_class=20)
   manifest['sha256']=digest(manifest)
   result.append(manifest)
 return result

def freeze(root,here):
 root,here=Path(root),Path(here)
 all_splits=[m for family in FAMILIES for m in partitions(root,family)]
 dest=here/'split_manifests'
 dest.mkdir(exist_ok=True)
 for m in all_splits:
  base=root/'var_data'/m['dataset']
  base.mkdir(exist_ok=True)
  for n,values in m['files'].items():
   p=base/(n+'.tsv'); text=''.join('\t'.join(t)+'\n' for t in values)
   if p.exists(): assert p.read_text()==text,p
   else: p.write_text(text)
  p=dest/(m['dataset']+'.json')
  if p.exists(): assert json.loads(p.read_text())==json.loads(json.dumps(m))
  else: p.write_text(json.dumps(m,indent=2))
 jobs=[dict(dataset=m['dataset'],family=m['family'],partition=m['partition'],budget=m['budget_per_class'],
       split_sha256=m['sha256'],seed=seed,method=method) for m in all_splits for seed in TRAIN_SEEDS for method in ('full','mosedti')]
 assert len(jobs)==180
 matrix=dict(protocol=PROTOCOL,total=len(jobs),jobs=jobs,sha256=digest(jobs),
  aggregation='Average 3 training seeds within each partition, then mean/sample-SD over 5 partitions; all runs retained')
 p=here/'matrix.json'
 if p.exists(): assert json.loads(p.read_text())==matrix
 else: p.write_text(json.dumps(matrix,indent=2))
 return matrix

class Boundary:
 def __init__(self,root,manifest,output):
  self.manifest=manifest; self.output=Path(output); self.events=[]
  entities={line.split('\t')[1]:int(line.split('\t')[0]) for line in (Path(root)/'var_data/entities.dict').read_text().splitlines()}
  self.protected={(entities[h],entities[t]) for h,r,t in manifest['protected_triples']}
  self.targets={entities[t] for t in manifest.get('protected_targets',[])}
  self.real={(entities[h],entities[t]) for n in ('train','train_neg') for h,r,t in manifest['files'][n]}
  self.stage_order=[]
 def save(self):
  (self.output/'boundary_audit.json').write_text(json.dumps(dict(protocol=PROTOCOL,events=self.events,finished=self.stage_order),indent=2))
 def filter(self,candidates,fun):
  if candidates is None: return None
  kept=[row for row in candidates if (row[0][0],row[0][2]) not in self.protected and row[0][2] not in self.targets]
  self.events.append(dict(stage=fun,candidates=len(candidates),kept=len(kept),removed=len(candidates)-len(kept),label_blind=True)); self.save()
  return kept
 def audit(self,dataset,fun):
  samples=dataset.samples
  hits=[row for row in samples if ((row[0][0],row[0][2]) in self.protected and (row[0][0],row[0][2]) not in self.real) or row[0][2] in self.targets]
  assert not hits,(fun,'Protected optimizer input',hits[:3])
  # Record every actual optimizer record, including repetitions/weights.
  (self.output/('optimizer_'+fun+'.json')).write_text(json.dumps(samples,separators=(',',':')))
  self.events.append(dict(stage=fun,optimizer_records=len(samples),protected_pair_hits=0,protected_target_hits=0,
   optimizer_records_sha256=digest(samples))); self.save()
