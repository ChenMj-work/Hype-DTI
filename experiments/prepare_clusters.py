"""Sequence graph components over all eligible proteins, then fixed AGO partitions."""
import csv,datetime,hashlib,json,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
from budget_protocol import FILES,digest,labelled_pool,read_dataset

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'output/bioinformatics_supplement_20261204/homology_cluster'
PROTOCOL='ago_cluster_disjoint_20261204_v1'

def write(path,value):Path(path).write_text(json.dumps(value,indent=2))

def main(search=False):
 OUT.mkdir(parents=True,exist_ok=True)
 entity_names={line.split('\t')[0]:line.split('\t')[1] for line in (ROOT/'var_data/entities.dict').read_text().splitlines()}
 seqs={}
 with (ROOT/'var_data/ent_id2seq.csv').open(newline='') as f:
  for eid,sequence in csv.reader(f):seqs[entity_names[eid]]=''.join(sequence.split()).upper()
 by_sequence=defaultdict(list)
 for entity,sequence in seqs.items():by_sequence[sequence].append(entity)
 key_sequence={hashlib.sha256(s.encode()).hexdigest():s for s in by_sequence}
 keys=sorted(key_sequence);fasta=OUT/'all_protein_sequences.fasta'
 fasta.write_text(''.join('>'+key+'\n'+key_sequence[key]+'\n' for key in keys))
 binary='mmseqs'
 hits=OUT/'all_hits.tsv'
 settings=dict(sequence_mapping='Last source row per entity, complete sequence',entities=len(seqs),unique_sequences=len(keys),
  min_identity=.4,min_query_coverage=.8,min_target_coverage=.8,partition_seeds=list(range(1100,1105)),
  cluster_rule='Connected components of observed qualified MMseqs2 edges; exact sequence aliases share component',
  interpretation='Downstream cluster-disjoint semi-inductive evaluation; original fixed auxiliary KG retained')
 command=[str(binary),'easy-search',str(fasta),str(fasta),str(hits),str(OUT/'tmp'),
  '--format-output','query,target,fident,qcov,tcov,evalue,bits','--alignment-mode','3','--seq-id-mode','0',
  '--min-seq-id','0.4','-s','7.5','-e','0.001','-c','0.8','--cov-mode','0','--threads','8',
  '--max-seqs',str(len(keys)),'--max-accept',str(len(keys)),'--max-rejected',str(len(keys)),'--split-memory-limit','16G']
 if search:
  write(OUT/'protocol.json',dict(protocol=PROTOCOL,settings=settings,command=command,source_sha256=hashlib.sha256(fasta.read_bytes()).hexdigest()))
  marker=OUT/'alignment_completed.json'
  if not marker.exists():
   print('[cluster-alignment] '+json.dumps(command),flush=True)
   subprocess.check_call(command)
   write(marker,dict(success=True,hits_sha256=hashlib.sha256(hits.read_bytes()).hexdigest()))
  else: assert json.loads(marker.read_text())['hits_sha256']==hashlib.sha256(hits.read_bytes()).hexdigest()
  parent={key:key for key in keys}
  def find(key):
   while parent[key]!=key:
    parent[key]=parent[parent[key]];key=parent[key]
   return key
  def union(a,b):
   x,y=find(a),find(b)
   if x!=y:parent[max(x,y)]=min(x,y)
  edges=0
  with hits.open() as f:
   for line in f:
    q,t,identity,qcov,tcov,evalue,bits=line.rstrip().split('\t')
    if float(identity)+1e-12>=.4 and min(float(qcov),float(tcov))+1e-12>=.8:
     union(q,t);edges+=int(q!=t)
  component={entity:find(hashlib.sha256(sequence.encode()).hexdigest()) for entity,sequence in seqs.items()}
 else:
  # Each index refers to a unique sequence in sorted SHA-256 order.
  lookup={key:key for key in keys}
  for line in (HERE/'configs/sequence_groups.txt').read_text().splitlines():
   child,representative=map(int,line.split())
   lookup[keys[child]]=keys[representative]
  component={entity:lookup[hashlib.sha256(seq.encode()).hexdigest()] for entity,seq in seqs.items()}
  edges=None
 counts=Counter(component.values());pool=labelled_pool(ROOT,'ago');manifests=[];feasibility=[]
 for partition,seed in enumerate(range(1100,1105)):
  ordered=sorted(counts,key=lambda key:digest([PROTOCOL,seed,key]))
  a=int(.6*len(ordered));b=int(.8*len(ordered))
  group={key:('train' if i<a else ('valid' if i<b else 'test')) for i,key in enumerate(ordered)}
  classes={}
  for label in (1,0):
   for split in ('train','valid','test'):
    values=[t for t,y in pool.values() if y==label and group[component[t[2]]]==split]
    classes[(split,label)]=sorted(values,key=lambda t:digest([PROTOCOL,seed,split,label,t]))
  counts_by_class={split+('_pos' if label else '_neg'):len(values) for (split,label),values in classes.items()}
  feasible=all(len(classes[(split,label)])>=n for split,n in (('train',10),('valid',20),('test',20)) for label in (1,0))
  feasibility.append(dict(partition=partition,seed=seed,counts=counts_by_class,feasible=feasible))
  if not feasible:continue
  data={}
  for split in ('train','valid','test'):
   for label in (1,0):
    cap=10 if split=='train' else (20 if split=='valid' else None)
    data[split+('' if label else '_neg')]=classes[(split,label)][:cap]
  protected_targets=sorted(e for e,c in component.items() if group[c]!='train')
  manifest=dict(protocol=PROTOCOL,kind='cluster',family='ago',partition=partition,partition_seed=seed,
   budget_per_class=10,dataset='bio_cluster_20261204_ago_p'+str(partition),files=data,
   protected_triples=sorted([list(t) for t,y in pool.values()]),protected_targets=protected_targets,
   evaluation_sha256=digest([data[n] for n in ('valid','valid_neg','test','test_neg')]),
   sequence_component_sha256=digest(component),settings=settings,
   candidate_rule='Only training sequence components eligible for pseudo candidates; all benchmark pairs excluded from pseudo labels',
   fixed_KG=True,validation_per_class=20)
  manifest['sha256']=digest(manifest);manifests.append(manifest)
 write(OUT/'feasibility.json',dict(protocol=PROTOCOL,settings=settings,qualified_nonself_directed_edges=edges,
  components=len(counts),largest_components=counts.most_common(20),partitions=feasibility,all_five_feasible=len(manifests)==5))
 write(OUT/'entity_components.json',component)
 if len(manifests)!=5:
  print('[cluster-feasibility-insufficient] '+json.dumps(feasibility),flush=True)
  return
 expected=json.loads((HERE/'configs/resources.json').read_text())['cluster_manifests']
 if [m['sha256'] for m in manifests]!=expected:
  raise ValueError('Reconstructed clusters differ from archived partitions. Check inputs and MMseqs2 version.')
 for m in manifests:
  dest=ROOT/'var_data'/m['dataset']
  dest.mkdir(exist_ok=True)
  for n,values in m['files'].items():
   p=dest/(n+'.tsv')
   content=''.join('\t'.join(t)+'\n' for t in values)
   if p.exists() and p.read_text()!=content:
    raise ValueError('Conflicting split: '+str(p)+'. Use a fresh checkout if generated by fa0aeebb.')
   if not p.exists():p.write_bytes(content.encode('utf8'))
  actual=read_dataset(ROOT,m['dataset'])
  if any(actual[n]!=[tuple(t) for t in m['files'][n]] for n in FILES):
   raise ValueError('Cluster TSV round-trip mismatch: '+m['dataset'])
  p=HERE/'split_manifests'/(m['dataset']+'.json')
  p.parent.mkdir(exist_ok=True)
  if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(m)):
   raise ValueError('Conflicting manifest: '+str(p))
  if not p.exists():write(p,m)
 print('All five manifest hashes and 30 exported TSV files verified.')

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--search',action='store_true',help='Rebuild components with MMseqs2 instead of the frozen assignments')
 main(parser.parse_args().search)
