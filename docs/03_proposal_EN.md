# Research Proposal (Reviewer's Perspective)

> **Provenance.** This is an English translation of the original Chinese preregistration `docs/03_proposal.md` (dated 2026-11-11), whose integrity is anchored by SHA-256 (first 16 hex) `f9820ed6c5ee26fa`. The Chinese original is the authoritative, hash-verified version; this translation is provided for reviewer convenience and introduces no changes to content. Translated 2026-11-28.

## Can a shared dictionary separate "language-shared / language-specific" subspaces, and predict cross-lingual interference?

> Positioning: **a mechanistic study with a falsifiable diagnostic framework**, not another "train one more language" PEFT paper.
> One sentence: decompose the updates produced by multilingual fine-tuning into "a cross-lingual shared dictionary + per-language sparse codes," and test whether these two subspaces are **identifiable, causally separable, predictive of interference, and transferable as initialization**; if so, the shared dictionary is not merely a compression tool but an analytic coordinate system for multilingual interference.

---

## 1. Problem and Gap

**Known**:
- LAPE can identify language-specific neurons (Tang et al., ACL 2024); training only these neurons improves low-resource languages with <1% parameters and without forgetting (Gurgurov et al., arXiv 2510.13580).
- Shared bases / shared experts can carry cross-lingual knowledge (VB-LoRA, MoE shared experts, Group-Merger).
- When language-specific subnetworks are independent, parameters grow linearly with the number of languages and cross-lingual transfer is limited (Composable SFT, LAFT).

**Unknown**:
1. Are "language-shared" and "language-specific" genuinely **separable subspaces**, or merely projections of data/script differences?
2. Can **interference** between languages be **predicted** from subspace **overlap**, rather than only observed after the fact?
3. Can the shared subspace serve as **initialization for new languages**, yielding measurable transfer gains?

**Why now**: LAPE provides neuron-level attribution, and DictLLM / dictionary learning provides the "shared basis + sparse codes" parameterization; together they make the shared/specific decomposition **computable, intervenable, and comparable** for the first time.

---

## 2. Claims and Hypotheses (all falsifiable)

| # | Hypothesis | Operationalization | If it holds |
|---|---|---|---|
| **H1 Identifiability** | Multilingual updates can be stably decomposed into a shared dictionary $D$ and language sparse codes $C^{(l)}$ | Cross-seed/data-split **principal angles** and atom-support Jaccard | The decomposition is not an artifact of arbitrary rotation |
| **H2 Causal separation** | Shared atoms affect multiple languages; specific atoms mainly affect one | **Selectivity index** $S$ from atom-group ablation | "Shared/specific" has causal meaning, not just correlation |
| **H3 Interference predictability** | Language-pair subspace overlap $O_{ij}$ predicts interference $I_{ij}$ | **Partial correlation and $\Delta R^2$** after controlling for script/family/tokenization/data size | The shared dictionary can serve as an interference predictor |
| **H4 Shared transferability** | Initializing a new language's codes with shared atoms beats zero/random initialization | **Convergence speed and final scores** at equal parameters and budget | The shared subspace has practical value |
| **H5 LAPE alignment** | LAPE scores predict the set of "specific atoms" | AUC / precision-recall | LAPE is a cheap proxy for the shared/specific split |

> H1–H2 are the mechanistic contribution; H3–H4 are the methodological/practical contribution; H5 upgrades LAPE from a "heuristic" to a "testable signal." **Any failure must be reported as-is; the criteria must not be changed after the fact.**

---

## 3. Method

### 3.1 Notation and decomposition

The base $\theta$ is frozen. For language $l\in\{1,\dots,L\}$, learn a sparse update $\Delta_l$ under the same parameter budget $B$ (dictionary not constrained yet). Concatenate the update matrices column-wise:

$$\Delta=[\Delta_1,\dots,\Delta_L].$$

Learn a shared dictionary $D\in\mathbb{R}^{d\times k}$ and sparse codes $C^{(l)}\in\mathbb{R}^{k\times d_{\text{out}}}$:

$$\min_{D,\{C^{(l)}\}}\sum_{l=1}^{L}\big\|\Delta_l-DC^{(l)}\big\|_F^2+\lambda\sum_{l}\|C^{(l)}\|_1,\quad \|D_{:,j}\|_2=1.$$

- **Shared atoms**: used by $\ge 2$ languages (or cross-lingual usage entropy above threshold);
- **Specific atoms**: used by exactly one language;
- **Ambiguous atoms**: in between; handled in sensitivity analyses, excluded from the main conclusions.

**Three decomposition levels (main analysis + mechanism verification)**:
1. **Update space** (main): $\Delta_l$ is the fine-tuning delta;
2. **Activation space** (verification): the mean activation difference between language $l$ and English, decomposed per layer;
3. **Weight space** (control): decompose $W$ directly; language specificity is expected to be weak — used to show that "language information lives mainly in updates/activations, not in the raw weights."

### 3.2 Where the dictionary comes from (three variants, all must be compared)

| Variant | Construction | Expectation |
|---|---|---|
| **A. Posthoc decomposition** | First train $\Delta_l$ independently, then run dictionary learning on $\{\Delta_l\}$ | Cleanest, but the dictionary may be a mere fit |
| **B. Gradient dictionary** | Build $D$ from the principal directions of multilingual gradients, then train codes | More likely to capture "transferable directions" |
| **C. Joint training** | Train $D$ and $C^{(l)}$ simultaneously with the multilingual loss | Strongest, but conflates "decomposition" with "optimization" |

Main conclusions use **A** (interpretable, reproducible); **B/C serve as robustness**. If only C holds, reviewers will question whether "the gain comes from joint optimization, not from the decomposition."

### 3.3 The role of LAPE

- **LAPE is not a contribution but a probe**:
  1. Map atoms to their dominant-neuron coordinates;
  2. Test whether low-entropy LAPE neurons are enriched on "specific atoms" (H5);
  3. Use LAPE as a **prior mask**, compared against Fisher and random masks (ablation).
- If H5 fails, state explicitly: "LAPE is an effective training heuristic, but not a mechanistic explanation of the shared/specific split."

### 3.4 Interventions and readouts

- **Ablation**: zero out the codes of shared-atom groups / specific-atom groups, evaluate all languages → interference matrix;
- **Swapping**: replace language $i$'s specific codes with language $j$'s, measure output language and task scores;
- **Initialization**: initialize a new language $k$'s codes with shared atoms vs. zero/random;
- **Routing**: at inference, select codes by language ID (main); additionally test "no language ID, select codes via activation signatures" as an extension.

---

## 4. Experimental Design

### 4.1 Models and languages

- **Models**: Llama-3.1-8B, Mistral-Nemo-12B, Aya-Expanse-8B (aligned with Gurgurov for direct comparison).
- **Languages (8–10, covering scripts/families/resources)**:
  - High-resource: English, German, Chinese;
  - Mid-resource: Hindi, Indonesian, Icelandic;
  - Low-resource: Swahili, Javanese, Sundanese, Hausa;
  - **Held-out language**: Amharic (Ge'ez script) or Georgian, used only for the H4 transfer test.
- **Rationale**: covers Latin/Devanagari/Han/Arabic/Javanese/Ge'ez scripts simultaneously, avoiding conclusions confined to Latin-script languages.

### 4.2 Data and budget

- Equal token budget per language (e.g., 50M–100M tokens), 20% English replay;
- All methods under **equal trainable parameters, equal GPU hours, equal data**;
- Fixed seeds 3–5; main metrics and thresholds preregistered.

### 4.3 Controls (reviewers read this column first)

| Control | Purpose | Must match |
|---|---|---|
| Full fine-tuning | Upper bound | data/steps |
| LoRA (r adjusted to equal parameter count) | Strong PEFT baseline | parameters/compute |
| **Gurgurov-style LAPE subnetwork** | **Closest prior work** | parameters/data/model |
| Per-language independent dictionaries (no sharing) | Tests whether "sharing" is necessary | parameters |
| Shared dictionary + random support | Tests whether the "LAPE support" is necessary | parameters |
| Shared dictionary + Fisher mask | Tests whether "language-awareness" is necessary | parameters |
| SVD/PCA decomposition | Linear decomposition baseline | rank/parameters |
| Shared dictionary with shuffled language labels | Negative control | parameters |
| English monolingual fine-tuning | Lower bound / interference source | data |

> Key point: **without the "Gurgurov-style independent subnetwork" row, this paper's delta does not stand; without the "shared vs. independent dictionary" row, "sharing" is merely decorative.**

### 4.4 Ablations

1. Dictionary size $k\in\{64,128,256,512\}$;
2. Sparsity $p\in\{80\%,90\%,95\%\}$;
3. Sharing threshold (≥2 / ≥3 languages);
4. Layer scope (all / last 1/3 / FFN-only / attention-only);
5. Dictionary refitting (DictLLM's refit) or not;
6. Seed stability (3–5 seeds);
7. Calibration data size (32/128/512 examples);
8. LAPE vs. Fisher vs. random vs. gradient saliency.

### 4.5 Metrics

| Category | Metric | Definition |
|---|---|---|
| Language performance | PPL, FLORES BLEU/chrF, downstream QA | per language, per model |
| Interference | $I_{ij}=\text{perf}_j(\theta+\Delta_i)-\text{perf}_j(\theta)$ | diagonal = own gain; off-diagonal = interference |
| Selectivity | $S_i=\frac{|\Delta\text{PPL}_i|}{\frac{1}{L-1}\sum_{j\ne i}|\Delta\text{PPL}_j|}$ | larger = "affects only itself" |
| Subspace overlap | Principal angles, support Jaccard, atom-usage entropy | at language-pair level |
| Stability | Cross-seed principal angles / Jaccard | H1 |
| Transfer | New-language convergence steps, final scores | H4 |
| Predictiveness | $\Delta R^2$ after controlling confounds, permutation test | H3 |
| Forgetting | English MMLU/HellaSwag change | safety |

Statistics: bootstrap 95% CIs; at language-pair level, a mixed-effects model

$$I_{ij}\sim O_{ij}+\text{script}_{ij}+\text{family}_{ij}+\text{tokenizer}_{ij}+\text{data}_j+(1|i)+(1|j),$$

with a permutation test on $O_{ij}$.

---

## 5. Decision Criteria (Preregistered)

| Hypothesis | Success threshold | Failure verdict |
|---|---|---|
| H1 | Cross-seed mean principal angle < 30°, Jaccard > 0.6 | Decomposition not identifiable; stop the main claim |
| H2 | Specific atoms $S>2$; shared-atom ablation affects ≥ 2/3 of languages | "Shared/specific" is merely descriptive |
| H3 | $\Delta R^2>0.1$ after controlling confounds, permutation $p<0.05$ | No predictive value |
| H4 | Shared initialization beats random by ≥ +1 BLEU or ≥5% PPL | No practical value |
| H5 | LAPE predicts specific atoms with AUC > 0.7 | LAPE is only a heuristic |

---

## 6. Expected-Outcome Matrix

| Outcome | Interpretation | Paper form |
|---|---|---|
| H1+H2 hold, H3/H4 do not | Subspaces separable, but predict neither interference nor transfer | Mechanism paper (publishable, limited impact) |
| H1–H4 all hold | The shared dictionary is a coordinate system for interference and an initialization for transfer | Mechanism + method paper (strong) |
| Only H3 holds | Overlap predicts interference, but causal separation is weak | Diagnostic/analysis paper |
| Only H4 holds | Shared initialization has practical value; mechanism unclear | Method paper (needs mechanism) |
| None hold | Shared/specific is a projection of data/script differences | Negative-results paper (still valuable, must be honest) |

---

## 7. Preregistered Failure Signals (any trigger ⇒ stop/rewrite)

1. **At equal parameters, the shared dictionary does not outperform per-language independent dictionaries** → "sharing" has no independent value; it degenerates into reparameterization.
2. **At equal parameters, LAPE masks do not outperform Fisher/random** → LAPE is not the key ingredient; drop it and run a pure dictionary analysis.
3. **The interference matrix is highly collinear with script/family/tokenization overlap, and the incremental contribution of $O_{ij}$ vanishes** → interference is explained by data differences; the shared dictionary adds no explanatory power.
4. **Cross-seed mean principal angle > 45° or Jaccard < 0.4** → the subspace is not identifiable; no "shared/specific" claim can be made.
5. **Ablating shared atoms affects single languages no differently from specific atoms** → causal separation fails.
6. **Shared initialization only accelerates convergence without improving final scores** → weak practical value; demoted to a "training trick."

> These six must be written into the paper's "preregistration/analysis plan"; reviewers will use them to judge whether the story was written after the results.

---

## 8. Eight Reviewer Questions and Responses

| Reviewer question | This proposal's response |
|---|---|
| "Isn't this just PCA/SVD?" | SVD is a **baseline**; we use overcomplete dictionaries + sparse codes + causal ablations, and H1 tests identifiability with principal angles. If SVD does equally well, we report it honestly. |
| "Isn't interference just script/family/data size?" | The mixed-effects model controls all three explicitly; we also reserve **same-family-different-script** and **same-script-different-family** language pairs as natural controls. |
| "Subspace decomposition is unidentifiable (rotation invariance)?" | We use principal angles, support Jaccard, and cross-seed stability; we do not claim a "unique solution," only a "stable subspace." |
| "How does this differ from Gurgurov 2025?" | They train a single language; this project tests whether "shared/specific is separable and predicts interference." If we also train, that is an application of H4, not the main contribution. |
| "LAPE is off-the-shelf; why is it a contribution?" | LAPE serves only as a probe and an ablation item; the contributions are the decomposition framework and interference prediction. If H5 fails, we remove the LAPE narrative. |
| "Only 8–10 languages; does it generalize?" | Six scripts and four families are covered; a held-out language serves H4; statistical power is reported at language-pair level. |
| "Is the gain just more parameters?" | All controls are equal-parameter, equal-compute, equal-data; the main table reports parameter counts and GPU hours. |
| "Is this a paper or a workshop?" | Two claims: H1–H2 mechanism, H3–H4 method. If only half holds, we submit to the matching venue without padding. |

---

## 9. Contribution Statement (if all hypotheses hold)

1. **Conceptual**: upgrades "language-shared/specific" from a neuron-level description to a **decomposable, intervenable subspace**.
2. **Methodological**: an **analysis framework** of shared dictionary + language sparse codes (not a new PEFT), and a **diagnostic metric** that predicts interference from subspace overlap.
3. **Empirical**: interference matrices, selectivity indices, and transfer curves on 8–10 languages and 3 models; clarifies when LAPE is useful and when it is merely a heuristic.
4. **Negative results** (if any): if the shared subspace does not predict interference, this itself is evidence against the popular assumption that "shared bases necessarily promote transfer."

---

## 10. Resources and Timeline (rough)

| Phase | Content | Budget |
|---|---|---|
| P0 (2 weeks) | Base/language/data pipeline; LAPE profiling; preregistration | little GPU |
| P1 (3 weeks) | Per-language independent updates + dictionary decomposition (variants A/B) | ~100–200 GPU-h |
| P2 (2 weeks) | Ablation/swapping/initialization (H2/H4) | ~100 GPU-h |
| P3 (1 week) | Statistics and interference prediction (H3) | CPU |
| P4 (1 week) | Writing and reproducibility package | — |

> If compute is tight, run **Llama-3.1-8B + 6 languages + H1/H2** first, as a minimal closed loop to decide whether scaling up is worthwhile.

---

## 11. One Sentence for the Reviewer

> **We do not claim "yet another multilingual PEFT"; we claim and test that multilingual updates can be stably decomposed into shared/specific subspaces, and that subspace overlap predicts cross-lingual interference. If this holds, the shared dictionary is an analytic coordinate system for multilingual interference; if not, we deliver a clear negative result with explicit failure boundaries.**
