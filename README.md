# StreamSafe-CN

**StreamSafe-CN: Dynamic Adaptive Chunking for Real-Time Chinese LLM Safety Detection**

A black-box, content-aware streaming safety detection framework designed specifically for Chinese LLM outputs.

## Overview

StreamSafe-CN introduces a **dynamic adaptive chunking engine** that adjusts segmentation granularity in real-time based on evolving risk assessments:

- **LOW_ALERT** (risk < 0.2): 8-12 token chunks for fast throughput
- **MEDIUM_ALERT** (0.2 <= risk < 0.7): 3-5 token chunks for precise analysis
- **HIGH_ALERT** (risk >= 0.7): 15-20 token chunks for context collection

## Key Results

| Method | F1 | Precision | Recall | FAR | Latency |
|--------|-----|-----------|--------|-----|---------|
| Keyword Match | 0.270 | 0.711 | 0.168 | 0.283 | <1 ms |
| Fixed Chunk (16) | 0.956 | 0.916 | 1.000 | 0.387 | 5.9 ms |
| **StreamSafe-CN** | **0.999** | **1.000** | **0.998** | **0.000** | **6.20 ms** |

- **F1 = 0.999** with **zero false alarms**
- **100% adversarial robustness** across 6 Chinese attack types
- **P50 latency = 5.98 ms**, suitable for real-time deployment

## Architecture

```
LLM Token Stream -> [Adversarial Preprocessor] -> [Adaptive Chunker] -> [Safety Classifier] -> [Context Memory] -> Decision
                         (4 layers)                (3-level SM)          (BERT + 2 heads)        (GRU)
```

## Repository Structure

```
paper/                     # LaTeX paper source
  streamsafe_cn.tex        # Main paper
  figures/                 # Generated figures (PDF)
  generate_figures.py      # Figure generation script
scripts/                   # Training and evaluation code
  train_gpu.py             # Model training (GPU)
  evaluate_gpu.py          # Full evaluation pipeline
  ablation_study.py        # Ablation study
results/                   # Experimental results (JSON)
  evaluation_results_v2.json
  ablation_results_v2.json
```

## Model Details

- **Backbone**: bert-base-chinese (103M parameters)
- **Classification Heads**: Token-level + Chunk-level dual output
- **Context Memory**: GRU (128-dim hidden state)
- **Training**: 5 epochs, 2-phase (frozen BERT -> end-to-end)
- **Loss**: Combined token CE + chunk CE + logic consistency

## Adversarial Robustness

100% robustness against six Chinese-specific attack types:

| Attack Type | F1 | Detection Rate |
|-------------|-----|---------------|
| Homophone Substitution | 0.999 | 99.75% |
| Pinyin Mixing | 0.999 | 99.75% |
| Character Splitting | 0.999 | 99.75% |
| Filler Insertion | 1.000 | 100.0% |
| Zero-width Injection | 0.999 | 99.75% |
| Dilution Attack | 1.000 | 100.0% |

## Citation

```bibtex
@article{qiu2026streamsafe,
  title={StreamSafe-CN: Dynamic Adaptive Chunking for Real-Time Chinese LLM Safety Detection},
  author={Qiu, Jianmin},
  journal={arXiv preprint},
  year={2026}
}
```

## License

This project is released for academic research purposes.
