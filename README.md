# Exploring Vector-Quantized Autoregressive Predictive Coding for Token Prediction

> A lightweight decoder-only Transformer that combines a **Vector-Quantization (VQ)**
> bottleneck with **Low-Rank Adaptation (LoRA)** for parameter-efficient next-token
> prediction, porting the speech-domain **VQ-APC** idea to text.

<p align="center">
  <img src="https://img.shields.io/badge/Task-Next--Token%20Prediction-blue">
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c">
  <img src="https://img.shields.io/badge/Method-VQ%20%2B%20LoRA-purple">
  <img src="https://img.shields.io/badge/Data-WikiText--2%20%2F%20Dogtooth-success">
  <img src="https://img.shields.io/badge/Domain-Self--Supervised%20NLP-orange">
</p>

**Authors:** Nithish Krishna Shreenevasan, Rahul Chemitiganti, Rohan Allen, Keerthi Aluvala
**Affiliation:** Johns Hopkins University, NLP: Self-Supervised Models (Default Track, 2025)

---

## 📋 Overview

Transformer language models excel at autoregressive text generation, but that success
usually comes at the cost of heavy compute and a tendency to overfit, which is a real barrier
for resource-constrained settings. This project investigates a hybrid, efficiency-first
architecture: a compact decoder-only Transformer with a **Vector-Quantization bottleneck**
that compresses learned representations, adapted to new domains with **LoRA** for cheap
fine-tuning.

The design ports **VQ-APC** (Vector-Quantized Autoregressive Predictive Coding), originally a
self-supervised speech representation method, to the text and next-token-prediction setting.
We pretrain from scratch on WikiText-2, fine-tune on a domain-specific set with LoRA, and
benchmark against GPT-2 and other pretrained language models.

The headline takeaway is that the model learns training-set patterns well but overfits and
generalizes poorly, a concrete demonstration that VQ and LoRA alone cannot substitute for
large-scale, diverse pretraining.

---

## 🧠 Motivation & Approach

The core hypothesis is simple: can a **discrete latent bottleneck** (VQ) combined with
**parameter-efficient adaptation** (LoRA) yield a scalable, low-resource alternative to large
decoder-only language models for next-token prediction?

- **Vector Quantization (VQ)** is a Gumbel-Softmax codebook layer inserted into the
  Transformer stack, compressing continuous hidden states into a discrete latent space.
- **LoRA** applies rank-constrained updates to the Transformer's linear layers during
  fine-tuning, freezing most pretrained parameters so a new domain can be learned cheaply.
- **Autoregressive Predictive Coding (APC)** provides the self-supervised objective: predict
  the next token from past context, with no labels required.

---

## 🗂️ Datasets

| Phase | Dataset | Role |
|---|---|---|
| Pretraining | **WikiText-2** (`Salesforce/wikitext`, raw) | Self-supervised language modeling on well-structured English Wikipedia text |
| Fine-tuning | **Dogtooth development set** (`dogtooth/default_project_dev_test`) | Domain-specific adaptation via LoRA |

Both phases share the same pipeline. Text is tokenized with the **GPT-2 tokenizer**,
concatenated, and segmented into fixed **64-token** sequences, then batched in groups of
**32**. Data is loaded through the Hugging Face `datasets` library.

> ⚠️ Datasets are **not included** in this repo. They download at runtime from the Hugging
> Face Hub when the notebooks run.

---

## 🏗️ Model

The base model, **`TransformerVQModel`**, is a decoder-only Transformer:

- Token embedding plus sinusoidal positional encoding.
- **8 Transformer blocks** (embedding dim 512, 8 attention heads, FFN dim 768), causal-masked.
- A **Gumbel-Softmax VQ layer** with a learned codebook, inserted into the stack to quantize
  hidden representations into a discrete latent space.
- A linear output head over the GPT-2 vocabulary, trained with **Cross-Entropy** (label
  smoothing 0.1) and **AdamW** (learning rate 3e-4, weight decay 0.01).

For fine-tuning, **LoRA** adapters wrap the Transformer's linear layers while the pretrained
weights stay frozen.

<p align="center">
  <img src="docs/figures/architecture.png" alt="VQ-APC model architecture" width="45%">
</p>

The project builds up through four model stages (see `notebooks/`): a GRU VQ-APC port, then
the Transformer VQ-APC model, then its LoRA fine-tune, and finally a GPT-2 plus LoRA baseline
for comparison.

---

## 📊 Results

Perplexity (lower is better) was the primary metric, alongside train and validation loss.

**Pretraining: VQ-APC on WikiText-2**

| Split | Loss | Perplexity |
|---|:---:|:---:|
| Train | 3.5834 | 36 |
| Validation | 4.8389 | 126.33 |
| Test | 4.8280 | **124.95** |

**Fine-tuning: VQ-APC plus LoRA on Dogtooth**

| Split | Loss | Perplexity |
|---|:---:|:---:|
| Train | 5.6074 | 272.43 |
| Validation | 6.1777 | 481.89 |
| Test | 6.1773 | **481.69** |

<p align="center">
  <img src="docs/figures/vqapc_loss.png" width="45%">
  <img src="docs/figures/vqapc_perplexity.png" width="45%">
  <br><em>Pretraining: train vs. validation loss and perplexity</em>
</p>

**Baselines: pretrained language models on the Dogtooth set, for reference**

| Model | Perplexity |
|---|:---:|
| mosaicml/mpt-1b-redpajama-200b | 11.91 |
| tiiuae/falcon-rw-1b | 12.14 |
| GPT-2 (small) | 27.71 |
| Salesforce/codegen-350M-mono | 60.24 |
| EleutherAI/gpt-neo-1.3B | 74.80 |
| Microsoft/phi-1_5 | 94.04 |

### Key findings

- The VQ-APC model reaches low training loss and perplexity but shows a large gap to
  validation, so it overfits and does not generalize, especially after domain fine-tuning.
- Training a model from scratch on a single dataset, even with VQ and LoRA, does not yield
  robust language patterns, and large pretrained baselines dominate on the same test set.
- The result is a clean confirmation of a well-known lesson: data scale and diversity during
  pretraining are decisive for strong language models.
- As an aside, fine-tuning GPT-2 (small) with LoRA worked surprisingly well at minimal
  compute, which is exactly why LoRA was folded into the VQ-APC pipeline.

### Why the approach underperformed

Looking back, the weak results came from three compounding issues, only one of which was a
simple execution mistake:

1. **We trained from scratch and discarded pretrained knowledge.** This was the biggest
   driver. We built a custom decoder-only Transformer and trained it from scratch on roughly
   2M tokens of WikiText-2, rather than anchoring the model to a pretrained backbone. Modern
   language ability comes almost entirely from large-scale pretraining, and a from-scratch
   model on a tiny corpus cannot recover it. The better design would have been to freeze a
   pretrained model and train only the VQ and LoRA components on top of already-rich
   representations. Our own side experiment supports this: fine-tuning pretrained GPT-2 with
   LoRA beat the from-scratch model at a fraction of the compute.

2. **Perplexity was the wrong yardstick for a quantization method.** A VQ layer deliberately
   compresses each hidden state into one of a small number of codebook entries, which discards
   information by design. That reduces next-token precision and therefore raises perplexity.
   The original VQ-APC work was evaluated with probing tasks that measure what the discrete
   codes capture, not with perplexity. Grading a compression bottleneck by perplexity measures
   its cost rather than its benefit, so the metric was stacked against the model even before
   any bugs.

3. **Quantization is a weaker fit for text than for speech.** VQ-APC is compelling in speech
   because speech is a continuous signal, and the discrete codes that emerge tend to align
   with meaningful units such as phonemes. Text is already discrete: the tokenizer hands the
   model subword symbols before it ever runs. Re-discretizing intermediate hidden states does
   not recover the same benefit, because the "structure discovered from a continuous signal"
   story does not transfer cleanly to a domain that is discrete from the start.

**This is not a verdict on quantization itself.** Discrete-latent and quantization-based
methods work well in many settings, including other language-model variants and a large body
of published work on discrete representations, controllable generation, and retrieval. The
narrower lesson here is that this specific combination, from-scratch training plus a perplexity
objective plus re-discretizing already-discrete text, was set up to underperform. The takeaway
we carried forward was to validate an idea's ceiling and its evaluation metric before
committing weeks of compute to it.

---

## 📁 Repository Structure

```
.
├── notebooks/                     # End-to-end experiments (built for Colab), in run order
│   ├── 1_data_processing.ipynb    #   WikiText-2 loading + tokenization/chunking
│   ├── 2_vqapc_gru.ipynb          #   GRU VQ-APC text port
│   ├── 3_vqapc_transformer.ipynb  #   VQ-APC Transformer (produces v7 weights)
│   ├── 4_vqapc_lora.ipynb         #   LoRA fine-tune of the VQ-APC Transformer
│   └── 5_gpt2_lora_baseline.ipynb #   GPT-2 + LoRA baseline
│
├── src/                           # Importable model code + evaluation
│   ├── models/
│   │   ├── vqapc_gru_text.py       #  GRU VQ-APC (token-prediction port)
│   │   └── vqapc_transformer.py    #  Transformer VQ-APC architecture
│   └── evaluate.py                 #  Rebuilds the model, loads weights, reports perplexity
│
├── docs/                          # Reports (PDF) + figures used above
│   ├── Exploring_..._Proposal.pdf
│   ├── Exploring_..._Midway_Report.pdf
│   ├── Exploring_..._Final_Report.pdf
│   └── figures/
│
├── poster/                        # Final poster (pdf + pptx)
├── references/                    # Original VQ-APC speech code + source papers
├── weights/                       # Trained .pth checkpoints  (git-ignored, see below)
├── archive/                       # Superseded experiments      (git-ignored)
├── requirements.txt
├── README.md
└── .gitignore
```

> **Notebooks vs. `src/`:** the notebooks are the source of truth for what was actually run,
> since each is self-contained and Colab-style. The `src/` `.py` files are clean, importable
> copies of the model architecture. Because the notebooks embed their own copy of the model
> code, the two can drift.

---

## 🚀 Getting Started

The notebooks were developed in **Google Colab** (`drive.mount`) on a CUDA GPU.

### Requirements

```bash
pip install -r requirements.txt
```

### Running

1. Open a notebook in `notebooks/`, starting with `1_data_processing.ipynb`.
2. Run the cells top to bottom. The datasets download automatically from the Hugging Face Hub.
3. `3_vqapc_transformer.ipynb` trains the base model, and `4_vqapc_lora.ipynb` LoRA-fine-tunes it.

### Model weights

Trained checkpoints are **git-ignored** because they are too large for the repo. Place them in
`weights/`:

- `VQTransformer_8Layer_v7.pth` is the VQ-APC Transformer (from `3_vqapc_transformer.ipynb`).
- `VQAPC_LoRA.pth` is the final LoRA-fine-tuned model (from `4_vqapc_lora.ipynb`), evaluated
  by `src/evaluate.py`:

```python
checkpoint = torch.load("weights/VQAPC_LoRA.pth", map_location="cpu")
```

---

## 🔭 Future Work

- The VQ layer placement is flexible. It need not sit atop the stack and can follow any block,
  or several blocks in succession.
- Tune the VQ layer's codebook size, dimensionality, and Gumbel-Softmax temperature.
- Replace learned embeddings with pretrained embeddings, reframing prediction as retrieving
  high-dimensional vectors and optimizing a vector-based loss such as MSE, as in speech and
  vision predictive-coding models.
- Scale up. With more compute and diverse data, a carefully tuned VQ-augmented decoder could
  be a competitive and efficient alternative to large language models.

---

## 📚 References

1. Yu-An Chung, Hao Tang, James Glass. *Vector-Quantized Autoregressive Predictive Coding.* arXiv:2005.08392, 2020.
2. Aaron van den Oord, Yazhe Li, Oriol Vinyals. *Representation Learning with Contrastive Predictive Coding (CPC).* arXiv:1807.03748, 2018.
3. Chenxin An et al. *CONT: Contrastive Neural Text Generation.* NeurIPS 2022.
4. Junwen Bai et al. *Representation Learning for Sequence Data with Deep Autoencoding Predictive Components (DAPC).* arXiv:2010.03135, 2020.
5. *Mockingjay: Unsupervised Speech Representation Learning with Deep Bidirectional Transformer Encoders.* 2020.
6. Ethan Ewer et al. *ENTP: Encoder-only Next Token Prediction.* arXiv:2410.01600, 2024.

Source PDFs are kept locally in `references/papers/` and are not redistributed here.

---

## 🙏 Acknowledgements

Developed as a project for **NLP: Self-Supervised Models** at **Johns Hopkins University**.
Thanks to teammates **Rahul Chemitiganti, Rohan Allen, and Keerthi Aluvala** for their
collaboration throughout. The VQ-APC formulation follows Chung, Tang, and Glass (2020).