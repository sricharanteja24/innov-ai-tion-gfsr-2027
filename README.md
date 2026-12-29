# Small Brain, Big Reasoning — Generalization-First Small Reasoner (GFSR)

Submission for **Innov-AI-tion 2027** (Elan & nVision 2027, IIT Hyderabad · Epoch AI/ML Club).

## Approach Summary
The competition's hidden objective is a weighted geometric mean $\text{seen}^{0.3} \times \text{harder}^{0.3} \times \text{unseen}^{0.4}$, where **40% of the weight lies on unseen puzzle types**. Naive LoRA SFT on `train.jsonl` drops the baseline objective from `0.245` to `0.213` due to catastrophic forgetting on out-of-distribution puzzles.

Our **Generalization-First Small Reasoner (GFSR)** addresses this with three complementary techniques:
1. **Synthetic Unseen-Family Replay (`generate_synthetic_data.py`):** Deterministically generates 2,400 verified puzzles across 6 new logic/aptitude families (*Knights & Knaves, Venn/Inclusion-Exclusion Sets, Transitive Ranking, Age Ratios, Work & Pipes, and 3x3 Logic Grids*) mixed with 4,000 difficulty-weighted stratified puzzles from `train.jsonl` (50% difficulty 3, 35% difficulty 2, 15% difficulty 1).
2. **Regularized LoRA + Post-Training LoRA Interpolation (`train_sft.py`):** Fine-tunes `Qwen3-1.7B` (1.72B parameters) for 1 epoch with gentle learning rate (`8e-5`), dropout (`0.05`), weight decay (`0.01`), and NEFTune (`alpha=5.0`), then applies WiSE-FT / Task-Vector LoRA scaling ($\lambda = 0.7$) to retain pretrained zero-shot generalization while capturing crisp `ANSWER:` formatting and multi-step deduction.
3. **Adaptive Early-Exit Self-Consistency (`solve.py`):** Uses vLLM (with automatic Transformers fallback) to draw 3 initial samples (1 greedy + 2 diverse). Puzzles reaching unanimous agreement exit immediately (saving runtime and tie-breaker tokens); uncertain puzzles automatically receive 4 additional samples (total $k=7$) aggregated via output-only normalized weighted majority voting. Zero code inspects or branches on the puzzle text.

## Reproduction Steps (Kaggle Free GPU: T4 x2)
1. Attach the starter kit dataset and `Qwen/Qwen3-1.7B` (`Qwen 3 -> transformers -> 1.7b`).
2. Generate the deterministic synthetic replay dataset:
   ```bash
   python generate_synthetic_data.py --out synthetic_unseen.jsonl --per-family 400 --seed 42
   ```
3. Train and scale the LoRA adapter (writes required `logs/` automatically):
   ```bash
   python train_sft.py \
     --model /kaggle/input/qwen-3/transformers/1.7b/1 \
     --train data/train.jsonl \
     --synthetic synthetic_unseen.jsonl \
     --out runs/gfsr_sft \
     --n 4000 --syn-n 2400 --lr 8e-5 --lora-scale 0.7 --seed 42
   ```
4. Run inference (exact organiser command):
   ```bash
   python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
   ```
5. Evaluate and validate:
   ```bash
   python evaluate.py out/predictions.csv data/dev.jsonl --details
   python validate.py out/predictions.csv data/dev_unlabeled.jsonl out/generations.jsonl
   ```

## Datasets & Models Disclosed
- **Base Model:** `Qwen/Qwen3-1.7B` (1.72B parameters, Apache 2.0).
- **Provided Dataset:** Official `train.jsonl` (4,000 difficulty-weighted stratified subset).
- **Synthetic Dataset:** `synthetic_unseen.jsonl` (2,400 puzzles generated offline by `generate_synthetic_data.py` in this repository).
