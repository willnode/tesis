# AGENTS.md — Indonesian Image Captioning with Vision Mamba (Thesis Workspace)

## 1. Project Overview
- **Title**: *Image Captioning Indonesia berbasis Arsitektur Vision Mamba*
- **Author**: Muhammad Wildan Mubarok Asy Syauqy (NRP `6025231076`, ITS)
- **Supervisor**: Shintami Chusnul Hidayati, S.Kom., M.Sc., Ph.D.
- **Core Idea**: Replace quadratic-complexity Vision Transformer (ViT, $\mathcal{O}(N^2)$) visual encoders with linear-complexity **Vision Mamba (Vim)** ($\mathcal{O}(N)$ Bidirectional SSM) paired with **IndoBERT** (`indobenchmark/indobert-base-p1`) as a causal cross-attention decoder via a linear projection bridge, and scale training from small Flickr8k-ID (8k images) to **MS-COCO Multilingual 30k** (30k images) to mitigate overfitting.

---

## 2. Repository Structure
- **Python Prototype** (managed via `uv`, Python `>=3.12`, `.venv/`):
  - `model.py` — `VimIndoBERTCaptioner`: `Vim` encoder (`dim=256`, `dt_rank=32`, `dim_inner=256`, `d_state=256`, `image_size=224`, `patch_size=16`, `dropout=0.1`, `depth=12`) → `nn.Linear(256, 768)` projection bridge → `AutoModelForCausalLM.from_pretrained("indobenchmark/indobert-base-p1", is_decoder=True, add_cross_attention=True)`.
  - `vision_mamba/model.py` — Local `Vim` & `VisionEncoderMambaBlock` implementation backed by `zeta.nn.SSM` (`selective_scan`), modified to return the full spatial token sequence `(B, 196, 256)` instead of pooled classification output.
  - `loader.py` — `MSCOCOIndonesianDataset`: reads `mscoco/metadata.csv` (`file_name`, `Indonesian` column), resizes images to `224×224`, normalizes with ImageNet stats (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), tokenizes captions with IndoBERT tokenizer (`max_length=50`, `padding="max_length"`, `truncation=True`).
  - `train.py` — Training loop using `AdamW(lr=2e-5)`, causal LM cross-entropy loss masking `pad_token_id` as `-100` (HuggingFace handles internal 1-token left shift). Currently has `limit=5`, `batch_size=1` for smoke testing; saves `vim_indobert_captioner.pth`.
  - `test.py` — Inference with `model.decoder.generate(...)`: start token `[CLS]`, end token `[SEP]`, Beam Search (`num_beams=5`, `max_length=50`, `early_stopping=True`).
  - `teval.py` — Evaluation using `pycocoevalcap`: BLEU-1..4, ROUGE-L ($\beta=1.2$), CIDEr-D ($\sigma=6.0$), with `Meteor()` currently commented out.
  - `translate.py` — Local offline EN→ID batch translation utility using `Helsinki-NLP/opus-mt-en-id`.
  - `config.py` — Device selection (`mps` → `cuda` → `cpu`).
- **Datasets (gitignored)**:
  - `mscoco/` (`metadata.csv` + 30k images) and `mscoco-multilingual-30k/`.
- **Reference PDFs (gitignored)**:
  - `Tesis Referensi/` — 15 reference PDFs used for verified page-level citations.
- **LaTeX Thesis Proposal**:
  - `text/Tectonic.toml` — Tectonic v2 build config (`_preamble.tex`, `index.tex`, `_postamble.tex`).
  - `text/src/_preamble.tex` — Fonts (Noto Serif/Sans via `fontspec`), `babel` (`indonesian`), `amsmath`, `amssymb`, `booktabs`, `array`, `apacite` (`natbibapa`) configured for Indonesian APA 7th edition.
  - `text/src/index.tex` — Main proposal manuscript.
  - `text/src/bib.bib` — Single authoritative BibTeX database (compiled via `\bibliography{bib}`). Do not recreate `bib.tex`.
  - `text/build/index/index.pdf` — Compiled PDF output.

---

## 3. Build Command
```bash
cd /Users/willnode/tesis/run/text && tectonic -X build
```
*(Note: Tectonic uses built-in BibTeX; `biber` is not installed. Keep bibliography compatible with standard BibTeX + `apacite`.)*

---

## 4. Writing, Math & Citation Conventions

### Language & Terminology
- Write thesis prose in **formal academic Indonesian**.
- **Do NOT translate standard ML/NLP/CV terms into stiff or unfamiliar Indonesian words.** Use the standard English technical term in italics (`\textit{...}`):
  - Use `\textit{caption}` (never *takarir*)
  - Use `\textit{greedy decoding}` (never *serakah*)
  - Use `\textit{loss}`, `\textit{padding}`, `\textit{learning rate}`, `\textit{momentum decay}`, `\textit{beam width}`, `\textit{baseline}`, `\textit{attention}`, `\textit{hidden state}`, `\textit{skip connection}`, `\textit{residual connection}`, `\textit{gating}`, `\textit{linear projection bridge}`, `\textit{causal decoder}`, `\textit{causal mask}`, `\textit{subword}`, `\textit{lemmatization}`, `\textit{pre-trained language model}`, `\textit{language modeling head}`, `\textit{modified clipped precision}`, `\textit{Brevity Penalty}`, `\textit{fragmentation penalty}`, `\textit{chunks}`, `\textit{clipping}`, `\textit{Gaussian length penalty}`, `\textit{gaming}`, `\textit{cross-modal}`.

### Citation Style (Indonesian APA 7th Edition)
- Configured in `text/src/_preamble.tex` using `\usepackage[natbibapa]{apacite}` with:
  - 3+ authors always use *et al.* from the first citation (`\shortcites{...}` — add any new 3+ author keys here).
  - Narrative two-author separator: `dan`; parenthetical separator: `&`.
  - Page prefix: `hlm.` — always cite **down to verified page numbers in the PDFs**:
    - Narrative: `\citet[hlm. 5]{zhu2024vim}` → `Zhu et al. (2024, hlm. 5)`
    - Parenthetical: `\citep[hlm. 5]{zhu2024vim}` → `(Zhu et al., 2024, hlm. 5)`
    - Grouped parenthetical (alphabetical): `(\citealp[hlm. 1192]{apandi2025}; \citealp[hlm. 343]{wijadi2024})`
  - No `Retrieved from`, no `doi:` prefix, no publisher city (`address` omitted in `bib.bib`), clickable `https://doi.org/...` URLs.

### Unified Mathematical Symbols (Match Python Code)
- Image & patches: $I, \tilde{I} \in \mathbb{R}^{C \times H \times W}$ ($C=3, H=W=224$), patch size $P=16$, number of patches $N = 196$, patch index $n \in \{1, \dots, N\}$.
- Vision Mamba: $D_{\text{vim}} = D_{\text{inner}} = 256$, $d_{\text{state}} = 256$, $r_\Delta = 32$, $L_{\text{vim}} = 12$ (layer index $\ell$), visual sequence output $\mathbf{V} \in \mathbb{R}^{N \times D_{\text{vim}}}$.
  - Matches `zeta.nn.SSM`: $\mathbf{A} = -\exp(\mathbf{A}_{\log})$, $[\boldsymbol{\delta}_n, \mathbf{B}_n, \mathbf{C}_n] = \mathbf{u}_n \mathbf{W}_{\Delta BC}$, $\boldsymbol{\Delta}_n = \operatorname{Softplus}(\boldsymbol{\delta}_n \mathbf{W}_\Delta + \mathbf{b}_\Delta)$, $[\bar{\mathbf{A}}_n]_{d,s} = \exp(\Delta_{n,d} A_{d,s})$, $\bar{\mathbf{B}}_n = \boldsymbol{\Delta}_n \mathbf{B}_n^\top$, $\mathbf{H}_n = \bar{\mathbf{A}}_n \odot \mathbf{H}_{n-1} + (\boldsymbol{\Delta}_n \odot \mathbf{u}_n)\mathbf{B}_n^\top$, $\mathbf{y}_n = \mathbf{H}_n \mathbf{C}_n + \mathbf{D} \odot \mathbf{u}_n$.
  - Matches `vision_mamba/model.py`: `LayerNorm` → `proj` ($\mathbf{U}, \mathbf{Z}$) → parallel `forward_conv1d`/`backward_conv1d` + `Softplus` + `SSM` → `SiLU` gating + residual.
- Bridge & IndoBERT: $\mathbf{H}_{\text{vis}} = \mathbf{V}\mathbf{W}_{\text{bridge}} + \mathbf{b}_{\text{bridge}} \in \mathbb{R}^{N \times D_{\text{bert}}}$ ($D_{\text{bert}} = 768$), $L_{\text{bert}} = 12$ (layer index $l$), $h = 12$ heads ($d_k = 64$), $d_{\text{ff}} = 3072$, $|V| = 30{,}522$, caption tokens $Y = (y_1, \dots, y_T)$ ($T \le T_{\max}=50$, step index $t$), optimizer step $k$.
- **Known code caveats to watch during experiments**:
  1. In `vision_mamba/model.py`, `backward_conv1d` does not yet explicitly reverse (`flip`) the sequence before/after SSM, positional embeddings are not added yet, and `self.proj` is shared between `z1` and `x`.
  2. `train.py` currently uses `limit=5` and `batch_size=1` (smoke-test values).
  3. `teval.py` currently has `Meteor()` commented out.

---

## 5. Verified Reference Map (`text/src/bib.bib` ↔ `Tesis Referensi/`)

| BibTeX Key | Key Verified Facts & Exact PDF Pages |
|---|---|
| `lin2004rouge` | ROUGE-L LCS precision, recall, F-measure (**hlm. 75**). |
| `banerjee2005meteor` | METEOR motivation (**hlm. 65**), alignment stages (**hlm. 67**), $F_{\text{mean}}$ & fragmentation penalty (**hlm. 68**), score & human correlation (**hlm. 68–69**). |
| `lin2014mscoco` | MS-COCO: 328k images, 91 categories, 2.5M instances, 7.7 instances/image, non-iconic scenes (**hlm. 1–2, 4** in PDF). |
| `vedantam2015cider` | CIDEr TF-IDF & cosine consensus (**hlm. 4569**); CIDEr-D no stemming, clipping, Gaussian length penalty $\sigma=6$, scale 10 (**hlm. 4573**). |
| `mulyanto2019` | CNN (VGG) + LSTM on FEEH-ID (8,099 images, 40,495 captions; **hlm. 2–4**); BLEU-1=50.0, BLEU-4=13.1 (**hlm. 4**); notes larger dataset helps (**hlm. 1**). |
| `nugraha2019` | IEEE ICoICT 2019 (3 authors: Nugraha, Arifianto, Suyanto): Inception-v3 + 3-layer GRU on translated Flickr30k (31,783 images; **hlm. 2–4**); BLEU-1=36.7, BLEU-4=2.0, recommends subword units (**hlm. 5**). |
| `wilie2020indonlu` | IndoBERT-base: 124.5M params, 12L/12H/768d/3072ff, Indo4B 23.43 GB / ~4B words (**hlm. 846–847**); SentencePiece BPE vocab 30,522, no stemming/lemmatization (**hlm. 848**). |
| `fudholi2022` | 6 CNNs (best NASNetLarge) × 3 embeddings + LSTM (Greedy vs Beam Search) on 773 manual MS-COCO-ID images (**hlm. 92–96**); BLEU-4 up to 0.4900 (FastText) / 0.4542 (Word2Vec); warns BLEU alone is insufficient (**hlm. 95, 97**). |
| `pratiwi2023` | Inception-V3 + Transformer (6+6 layers) on Flickr8k (8,000 images; **hlm. 1, 6–9**); BLEU-1=0.306, BLEU-4=0.084 (**hlm. 1**). |
| `navastara2023` | DenseNet-201 + 1-layer LSTM & 2-layer BiLSTM with attention on Flickr30k + Surabaya sidewalk images; BLEU-1=0.518, BLEU-4=0.080 (**hlm. 994**). |
| `wijadi2024` | Image captioning definition (**hlm. 342**); InceptionV3 + GRU with Bahdanau Attention on Flickr8k-ID (8,091 images; **hlm. 343–344**); BLEU-1=38.7, BLEU-4=3.2 (**hlm. 345**); warns of overfitting on Flickr8k & suggests MS-COCO + METEOR (**hlm. 345–346**). |
| `zhu2024vim` | Vision Mamba: 2.8× faster & 86.8% less GPU memory than DeiT at 1248×1248 (**hlm. 1–2**); SSM & patch embedding (**hlm. 4**); $\Omega(\text{self-attention})$ vs $\Omega(\text{SSM})$ (**hlm. 5**); Vim Block Algorithm 1 (**hlm. 6**); bidirectional ablation (**hlm. 8**). |
| `apandi2025` | Apandi, Mutiara, & Dharmayanti (2025, pp. 1191–1202): ViT + IndoBERT on Flickr8k-ID (8,000 images, 70:15:15 split; **hlm. 1192–1196**); overfitting onset in val loss (**hlm. 1198**); BLEU=0.9826, METEOR=0.9948 (**hlm. 1199**); recommends expanding dataset diversity (**hlm. 1200**). |
| `pasi2026m2m` | M2M: lightweight linear projection for cross-modal alignment (**hlm. 2750, 2752**); releases **MS-COCO Multilingual 30K** (`piyushsinghpasi/mscoco-multilingual-30k`, **hlm. 2750–2751**). |

*(Foundational papers not yet added as PDFs in `Tesis Referensi/`: Papineni et al. 2002 BLEU, Dosovitskiy et al. 2021 ViT, Gu & Dao 2023 Mamba, Loshchilov & Hutter 2019 AdamW.)*

---

## 6. Current Draft Status & Next Steps
- **Done**:
  - **Front Matter (Abstrak ID & English Abstract)** completed on single pages (`\singlespacing`), with alphabetical keywords, NRP, Supervisor, multi-metric benchmark, and training/inference compute-cost framing.
  - **BAB 1 (Pendahuluan)** completed: Latar Belakang (APA 7th page-level citations, explicit BLEU baseline context—not expecting BLEU to increase over saturated/overfitted small-dataset scores, motivating multi-metric + compute-cost benchmarking), 2 aligned Rumusan Masalah & Tujuan Penelitian (1: Vim–IndoBERT integration; 2: simultaneous multi-metric quality + training/inference compute-cost evaluation matching Gambar 3.1 Step 6), Manfaat, expanded Kontribusi Penelitian, and Batasan Masalah (strictly quantitative automatic evaluation, no subjective qualitative check).
  - **BAB 2 (Kajian Pustaka)** fully rewritten with code-matched formulas, equation/subsection labels (`sec:*`, `eq:*`), APA 7th page-level citations, updated Table 2.1, and natural Indonesian + italicized English terminology.
  - **BAB 3 (Metodologi Penelitian)** fully rewritten: TikZ research flowchart (`Gambar 3.1`, 1-to-1 with Sections 3.2–3.7), `VimIndoBERTCaptioner` tensor-dimension architecture diagram (`Gambar 3.2`), dataset acquisition & 80:10:10 split (`Tabel 3.1`), image/text preprocessing, tensor dimension summary (`Tabel 3.2`), training/inference hyperparameters (`Tabel 3.3`), 2×2 experimental matrix (`Tabel 3.4`), quality + compute-cost metric summary (`Tabel 3.5`) referencing BAB 2 equations/subsections, and 6-month **Jadwal Kegiatan Penelitian** (Januari–Juni, `Tabel 3.6`).
  - **Daftar Pustaka** wired to `bib.bib` with APA 7th formatting and compiles cleanly via Tectonic (with `tikz`).
- **Still Pending (User Review / Future Experiments)**:
  1. Fill in Seminar dates/examiner names on **Lembar Pengesahan** when ready.
  2. Accuracy check of BAB 1–3 content & citations by user.
  3. Optionally add foundational PDFs (Papineni 2002 BLEU, Dosovitskiy 2021 ViT, Gu & Dao 2023 Mamba, Loshchilov & Hutter 2019 AdamW) to `Tesis Referensi/` + `bib.bib`.
  4. Resolve code caveats in `vision_mamba/model.py`, `train.py`, and `teval.py` before running full E1–E4 experiments.
