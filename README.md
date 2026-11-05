# DecLens-Code: mark the lines a vulnerability fix touches (C/C++)

Run everything from this folder. Python 3.12 and an NVIDIA GPU (tested on an RTX 2060 6 GB).

## Setup

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install torch==2.15.0 tokenizers==0.23.3 tree-sitter==0.26.0 tree-sitter-c==0.24.2 tree-sitter-cpp==0.23.4 transformers==5.22.1
```

## Data and graphs

`TitanVul.csv` is downloaded automatically when it is missing. `--download true` also fetches the tokenizer and the embedding table.

```bash
.venv/bin/python prepare.py --download true --n_workers 3
```

## Helpers (paste once per shell)

```bash
run() { n=$1; shift; .venv/bin/python train.py --name $n --steps 2500 --budget_min 0 --eval_every 0.5 --skip_test true "$@"; }
read_test() { .venv/bin/python train.py --name t_$1 --eval_only true --ckpt runs/$1/last.pt --skip_test false; }
```

## Train the main model

```bash
run main_s0 --seed 0 --pair_upd false --pair_dist data --dist_k 10
```

## Test score

```bash
read_test main_s0
```

## Inference on a C/C++ file

```bash
.venv/bin/python infer.py file.c --ckpt runs/main_s0/last.pt
```

```bash
.venv/bin/python infer.py file.c --ckpt runs/main_s0/last.pt --json
```

## Pretrained model (Hugging Face)

`--hf` downloads `model.pt` from `ScottFredman/DecLens-Code`. Full link: https://huggingface.co/ScottFredman/DecLens-Code. The Qwen tokenizer and table are fetched automatically when missing.

```bash
.venv/bin/python infer.py file.c --hf
```

Evaluate it (needs section 2):

```bash
.venv/bin/python train.py --name hf_eval --hf true --eval_only true --skip_test false
```

Train further from it (same model flags):

```bash
.venv/bin/python train.py --name finetune --hf true --pair_upd false --pair_dist data --dist_k 10
```

## Repeat our results

Every run prints its F1 at the end and writes it to `runs/NAME/results.json`.

### Seeds and models (3 seeds each)

```bash
for s in 1 2; do run main_s$s --seed $s --pair_upd false --pair_dist data --dist_k 10; done
```

```bash
for s in 0 1 2; do
  run base_s$s  --seed $s --pair_upd false
  run k1_s$s    --seed $s --pair_upd false --pair_dist data --dist_k 10 --pair_share true --node_ctx 1.0 --hub_recycle true
  run stack_s$s --seed $s --pair_parts node,mlp,oatt,iatt,tri_out,tri_in --dist_w 1.0
  run full_s$s  --seed $s
done
```

```bash
for r in main_s1 main_s2 base_s0 base_s1 base_s2 k1_s0 k1_s1 k1_s2 stack_s0 stack_s1 stack_s2 full_s0 full_s1 full_s2; do read_test $r; done
```

### Ablations (1 seed, valid F1)

```bash
run abl_edge_none  --pair_upd false --edge_types none
run abl_edge_ctrl  --pair_upd false --edge_types ctrl
run abl_edge_data  --pair_upd false --edge_types data
run abl_dist_edata --pair_upd false --pair_dist data --dist_k 10 --edge_types data
run abl_nohub      --pair_upd false --pair_dist data --dist_k 10 --hub_w 0
run abl_nover      --pair_upd false --pair_dist data --dist_k 10 --graph_w 0 --pair_w 0
run abl_nohead     --pair_upd false --pair_dist data --dist_k 10 --hub_w 0 --graph_w 0 --pair_w 0
run abl_node_only  --node_only true
run abl_ffn_only   --ffn_only true --node_only true --graph_w 0 --pair_w 0
```

### UniXcoder baseline

```bash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/unixcoder-base', local_dir='ext/models/unixcoder-base')"
```

```bash
.venv/bin/python baseline_lm.py --name lm_unix --variant line
.venv/bin/python baseline_lm.py --name lm_unix_tuned --variant line --epochs 3 --lr 5e-5
```
