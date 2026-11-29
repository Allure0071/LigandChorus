#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'echo $? > external_exit' EXIT
export TMPDIR=/data/lyzhao/tmp XDG_CACHE_HOME=/data/lyzhao/cache/xdg PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
/data/lyzhao/envs/e18-py311-torch251/bin/python -B external_screen.py
mm=/data_raid/yxhuang/ligandmpnn_data_audit/mmseqs/bin/mmseqs
"$mm" easy-search candidate_chains.fasta protected_chains.fasta hits.tsv alignment_tmp --min-seq-id 0.30 -c 0.80 --cov-mode 0 -e 1e-3 -s 7.5 --threads 8 --max-seqs 10000 --alignment-mode 3 --format-output query,target,fident,qcov,tcov,evalue --remove-tmp-files 1 > mmseqs.log 2>&1
"$mm" easy-search protected_chains.fasta candidate_chains.fasta reverse_hits.tsv reverse_alignment_tmp --min-seq-id 0.30 -c 0.80 --cov-mode 0 -e 1e-3 -s 7.5 --threads 8 --max-seqs 100000 --alignment-mode 3 --format-output query,target,fident,qcov,tcov,evalue --remove-tmp-files 1 >> mmseqs.log 2>&1
