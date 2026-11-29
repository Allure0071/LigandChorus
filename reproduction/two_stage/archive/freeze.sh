#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'echo $? > selection_exit' EXIT
export TMPDIR=/data/lyzhao/tmp XDG_CACHE_HOME=/data/lyzhao/cache/xdg PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
while [[ ! -f external_exit || ! -f observed_exit ]]; do sleep 30; done
test "$(cat external_exit)" = 0
test "$(cat observed_exit)" = 0
mm=/data_raid/yxhuang/ligandmpnn_data_audit/mmseqs/bin/mmseqs
args=(--min-seq-id 0.30 -c 0.80 --cov-mode 0 -e 1e-3 -s 7.5 --threads 8 --max-seqs 100000 --alignment-mode 3 --format-output query,target,fident,qcov,tcov,evalue --remove-tmp-files 1)
"$mm" easy-search observed_unique.fasta protected_chains.fasta observed_hits.tsv obs_forward_tmp "${args[@]}" > observed_mmseqs.log 2>&1
"$mm" easy-search protected_chains.fasta observed_unique.fasta observed_reverse_hits.tsv obs_reverse_tmp "${args[@]}" >> observed_mmseqs.log 2>&1
"$mm" easy-linclust observed_unique.fasta chain_group group_tmp --min-seq-id 0.30 -c 0.80 --cov-mode 0 -e 1e-3 --threads 8 --remove-tmp-files 1 > group.log 2>&1
/data/lyzhao/envs/catif/bin/python -B freeze_stage1.py
