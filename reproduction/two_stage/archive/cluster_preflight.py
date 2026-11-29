from collections import defaultdict,Counter
from pathlib import Path
import hashlib,json,pandas as pd
audit=Path('/data_raid/yxhuang/ligandmpnn_data_audit')
dest=Path('/data_raid/lyzhao/ligandchorus_controls/20261128_two_stage_split')
peer=Path('/data/lyzhao/projects/LigandChorus/reproduction/2026-11-27')
cfg=json.loads((peer/'configs/resident_benchmark.json').read_text());assets=json.loads((peer/'assets.json').read_text())
def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
manifest=Path(assets['directories']['training_shard_root'])/'manifest_strict.jsonl'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==json.loads((audit/'final_summary.json').read_text())['manifest_sha256']['manifest_strict.jsonl']
pool=[r for r in rows(manifest) if r['split']=='train']
p2=Path(assets['files']['training_manifest']['path']);assert hashlib.sha256(p2.read_bytes()).hexdigest()==assets['files']['training_manifest']['sha256']
p2rows=rows(p2);enz={r['pdb_id'].lower() for r in p2rows if r['split']=='train'};val={r['pdb_id'].lower() for r in p2rows if r['split']=='valid'}
panel=Path(cfg['panel']['path']);assert hashlib.sha256(panel.read_bytes()).hexdigest()==cfg['panel']['sha256'];test={r['key'].lower() for r in rows(panel)};allp=enz|val|test
assert len(pool)==204571 and len(enz)==3570 and len(val)==128 and len(test)==140
frame=pd.read_pickle('/data_raid/yxhuang/downloads/all_data/pdb_dataset/cluster_representative_add_bromo.pkl')
cl=defaultdict(set);seq=defaultdict(set);protected_clusters=set();protected_sequences=set()
for chain,rep,raw in frame[['chain','cluster_representative','sequence']].itertuples(index=False):
 asm=chain.lower().split('-',1)[0];cl[asm].add(rep);seq[asm].add(raw)
 if asm.split('_')[0] in allp:protected_clusters.add(rep);protected_sequences.add(raw)
ids_enz={r['key'] for r in p2rows if r['split']=='train'}
pdb_clean=[r for r in pool if r['pdb_id'].lower() not in allp];covered=[r for r in pdb_clean if cl.get(r['key'].lower())];unknown=[r for r in pdb_clean if not cl.get(r['key'].lower())]
candidates=[r for r in covered if not cl[r['key'].lower()]&protected_clusters and not seq[r['key'].lower()]&protected_sequences]
clusters={g for r in candidates for g in cl[r['key'].lower()]};unique={s for r in candidates for s in seq[r['key'].lower()]}
covered_bound=len(clusters)+len(unknown)
doc={'base_sha':hashlib.sha256(manifest.read_bytes()).hexdigest(),'enzyme_manifest_sha':hashlib.sha256(p2.read_bytes()).hexdigest(),'test_panel_sha':cfg['panel']['sha256'],'pool_assemblies':len(pool),'train2_overlap_keys':sum(r['key'] in ids_enz for r in pool),'train2_overlap_assemblies_by_pdb':sum(r['pdb_id'].lower() in enz for r in pool),'removed_pdb_overlap_all':len(pool)-len(pdb_clean),'after_pdb_exclusion':len(pdb_clean),'with_cluster_annotation':len(covered),'without_cluster_annotation':len(unknown),'direct_pool_protected_provided_cluster_or_exact_sequence_exclusions':len(covered)-len(candidates),'remaining_cluster_annotated_assemblies':len(candidates),'remaining_distinct_provided_chain_clusters':len(clusters),'remaining_distinct_provided_chain_sequences':len(unique),'optimistic_one_per_chain_cluster_upper_bound':covered_bound,'max_target':50000,'validation_pdb':len(val),'test_pdb':len(test)}
dest.mkdir(exist_ok=True);(dest/'cluster_preflight.json').write_text(json.dumps(doc,indent=2));print(json.dumps(doc))
# Intermediate inventory, not a training manifest: additional sequence search is needed for unmapped/protected records.
with (dest/'candidate_keys_after_id_and_mapped_cluster_screen.jsonl').open('w') as h:
 for r in candidates:h.write(json.dumps({'key':r['key'],'pdb_id':r['pdb_id'],'clusters':sorted(cl[r['key'].lower()])})+'\n')
with (dest/'unmapped_candidate_keys.jsonl').open('w') as h:
 for r in unknown:h.write(json.dumps({'key':r['key'],'pdb_id':r['pdb_id']})+'\n')
