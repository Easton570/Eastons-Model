---
kind: exploration
title: "Plato's Blind Spot: Why Static Representation Similarity Fails Across Autoregressive Circuits"
authors: Easton
highlight_author: Easton
venue: "Technical Blog Report · Ongoing Research Exploration (Living Draft)"
venue_short: Technical Report · Representation Alignment
date: 2026.12
status: Ongoing Exploration (Living Draft)
pdf_url:
pdf_note:
code_url: https://github.com/Easton570/platos-blind-spot
workshop_url:
slug: platos-blind-spot
bibtex_key: easton2026platosblindspot
bibtex_type: misc
bibtex_howpublished: "Technical Blog Report (Working Draft), GitHub: Easton570/platos-blind-spot"
tldr: "Across Qwen2.5 and SmolLM2, maximizing mKNN, Linear CKA, Debiased CKA, or RSA selects 0.0%-transfer layers in 15/16 final-token combinations and retired deep subject fossils—while active-circuit Procrustes swaps reach 82.0–91.8% and generalize to 39.5–64.0% of strictly unseen answers."
prompt: "Tell me about your ongoing platos-blind-spot exploration—why do static similarity metrics fail across autoregressive circuits, and what open questions are you still iterating on?"
---

*Code & Colab T4 notebooks at [github.com/Easton570/platos-blind-spot](https://github.com/Easton570/platos-blind-spot).*

Independently trained neural networks appear to converge toward surprisingly similar internal geometries as they grow, an empirical trend formalized as the Platonic Representation Hypothesis by Huh et al. (ICML 2024). When researchers measure this convergence or attempt to align two frozen models, they almost universally rely on static geometric metrics computed over fixed hidden-state snapshots, most notably Mutual $k$-Nearest Neighbors (mKNN), Linear Centered Kernel Alignment (CKA), Debiased CKA, and Representational Similarity Analysis (RSA). A quiet assumption sits underneath that workflow: the layer pair with the highest geometric similarity should also be the layer pair where one model's internal representation is most interchangeable with another's.

In autoregressive language models, that assumption breaks down completely. Across four cross-family transfer directions spanning `Qwen2.5` (0.5B and 3B) and `SmolLM2` (360M and 1.7B), maximizing any of these four static similarity metrics at the final prompt token selects layers that yield 0.0% cross-model factual transfer in 15 out of 16 pair-metric combinations, even while CKA and RSA climb to 0.97 and 0.99. At the subject token, all four metrics fail in the opposite direction by peaking too late in the network, between 71% and 92% relative depth, right where causal transfer has already collapsed to zero. Yet zero-training orthogonal Procrustes swaps still reach 82.0% to 91.8% accuracy in every model pair once you align layers where the fact is causally active in the recipient's circuit. Separating output vocabulary effects through strict 100% unseen-answer splits and a zero-hidden-state static unembedding baseline further confirms that 39.5% to 64.0% of this late-layer transfer generalizes beyond both seen answers and the static output vocabulary, beating pure unembedding rotation by 16 to 60 percentage points in every direction.

## 1. Where Observational Alignment Collides with Autoregressive Circuits

To see why this failure matters, it helps to trace how two lines of research developed side by side without ever fully meeting. On one side, representation comparison began with observational geometry: Kriegeskorte et al. (2008) introduced RSA in systems neuroscience, Song et al. (JMLR 2012) derived an unbiased Hilbert-Schmidt Independence Criterion estimator to remove high-dimensional finite-sample bias, and Kornblith et al. (ICML 2019) popularized Linear CKA for comparing neural network layers. Huh et al. (ICML 2024) used mKNN and CKA across vision and language backbones to propose the Platonic Representation Hypothesis, and Gröger et al. (ICML 2026) refined that picture through permutation null calibration, showing that global similarity can be inflated by width and depth while local neighborhood alignment remains robust. In parallel, model stitching (Lenc & Vedaldi, CVPR 2015; Bansal et al., NeurIPS 2021) and Relative Representations (Moschella et al., ICLR 2023) tested functional compatibility by connecting intermediate layers across networks, mostly on static encoders or with trained linear connectors.

Late in 2026, Stanford Hazy Research's *Plato's Key* (Cheng et al., 2026) brought functional testing directly into frozen autoregressive language models. Rather than training a stitching layer, they applied a single closed-form orthogonal Procrustes rotation and scalar rescale to transplant a donor model's subject activation into a recipient model and flip its factual prediction. Shortly afterward, Sergei Parfenov (`P0rt/platos-key-small-models`, 2026) reproduced this protocol on sub-2B checkpoints and uncovered an unsettling paradox: choosing the swap layers by maximizing PRH's mKNN metric picked deep layers around 85% depth where cross-model swap accuracy fell to 0% to 2%, even though mid-layers reached 31% to 38%.

That paradox looks mysterious only if you treat transformer layers as static point clouds. A decade of mechanistic interpretability points to a very different picture of how autoregressive models recall facts (Elhage et al., 2021; Meng et al., NeurIPS 2022; Geva et al., EMNLP 2023; Belrose et al., 2023; Lad et al., NeurIPS 2025). During a forward pass, information does not stay stationary at one token across depth. Early and middle MLP layers enrich entity attributes at the final token of the subject, middle-to-late attention heads copy the retrieved attribute over to the final prompt token, and the last few blocks rotate that representation toward the output unembedding basis. Observational alignment studies rarely ask whether the vector they are scoring is still being read by downstream layers. Combining these two perspectives leads directly to three testable questions: does the deep subject collapse mark a breakdown of cross-model linear geometry or simply a spatial-depth circuit handoff; do all major static geometric metrics share this blind spot; and when late final-token transfer exceeds 80%, how much of it reflects genuine semantic alignment rather than answer memorization or alignment of static output vocabularies?

## 2. Mathematical Formulation of Causal Transplantation

Consider a frozen donor causal language model $M_A$ with $L_A$ layers and hidden width $d_A$, and a frozen recipient model $M_B$ with $L_B$ layers and hidden width $d_B$. For a factual prompt $p_i$ with subject $s_i$ and ground-truth answer $a_i$, such as *"Windows 7 was developed by"* followed by *"Microsoft"*, we probe two spatially separated sites in the residual stream. The subject site $t_{\text{subj}}(p_i)$ is the final token of the subject $s_i$, while the final prompt site $t_{\text{last}}(p_i) = t_{\text{ans\_start}}(p_i) - 1$ is the last prompt token immediately preceding the first answer token. Every evaluated test swap across all four model directions strictly satisfies $t_{\text{last}}(p_i) > t_{\text{subj}}(p_i)$ (`206/206`, `206/206`, `303/303`, and `304/304`), ensuring that the two positions never coincide.

Given $n_{\text{tr}}$ jointly recalled training facts, let $X_A \in \mathbb{R}^{n_{\text{tr}} \times d_A}$ and $X_B \in \mathbb{R}^{n_{\text{tr}} \times d_B}$ stack donor activations at layer $\ell_A$ and recipient activations at layer $\ell_B$ for a fixed token site $t \in \{t_{\text{subj}}, t_{\text{last}}\}$. Subtracting each model's training mean yields the centered activation matrices $A = X_A - \mathbf{1}\mu_A^\top$ and $B = X_B - \mathbf{1}\mu_B^\top$. To map donor states into recipient space without introducing arbitrary stretching along noisy directions, we solve the orthogonal Procrustes problem with a single positive scalar scale $s > 0$ over matrices $R \in \mathbb{R}^{d_B \times d_A}$ having orthonormal columns when $d_B \ge d_A$ or orthonormal rows when $d_B < d_A$:

$$\min_{R, \, s > 0} \left\| s A R^\top - B \right\|_F^2.$$

Expanding the squared Frobenius norm separates the quadratic magnitude term from the cross-covariance alignment term:

$$\left\| s A R^\top - B \right\|_F^2 = s^2 \left\| A R^\top \right\|_F^2 + \|B\|_F^2 - 2 s \, \mathrm{tr}\!\left(R^\top B^\top A\right).$$

When $d_A = d_B$, orthogonality leaves the Frobenius norm identically invariant ($\|A R^\top\|_F = \|A\|_F$). Even across mismatched widths such as `Qwen2.5-0.5B` ($d=896$) and `SmolLM2-360M` ($d=960$), setting $s = \|B\|_F / \|A\|_F$ preserves the target residual-stream scale rather than shrinking injected states toward zero the way regularized linear regression does. With $s$ fixed, minimizing the squared error reduces to maximizing $\mathrm{tr}(R^\top B^\top A)$. Writing the singular value decomposition $B^\top A = U \Sigma V^\top$ with singular values $\sigma_1, \dots, \sigma_r \ge 0$ and invoking cyclic invariance of the trace gives

$$\mathrm{tr}\!\left(R^\top B^\top A\right) = \mathrm{tr}\!\left(R^\top U \Sigma V^\top\right) = \mathrm{tr}\!\left(V^\top R^\top U \, \Sigma\right) = \sum_{k=1}^{r} \sigma_k \left(V^\top R^\top U\right)_{kk} \le \sum_{k=1}^{r} \sigma_k.$$

The upper bound holds because $V^\top R^\top U$ has orthonormal rows or columns, forcing every diagonal entry to be at most $1$ by Cauchy-Schwarz. Equality is attained on the active subspace by setting $R_{\text{hidden}} = U V^\top$.

One practical numerical detail turns out to be essential when running this closed-form fit on real language models. Because the training set size $n_{\text{tr}} \approx 460\text{--}680$ is much smaller than the hidden dimension $d \in \{896, 960, 2048\}$, the cross-covariance matrix $B^\top A$ is strictly rank-deficient, and divide-and-conquer LAPACK routines (`dgesdd`) frequently fail to converge on raw unnormalized hidden states. Multiplying $B^\top A$ by any positive scalar $c = (\|A\|_F \|B\|_F)^{-1}$ rescales only the singular values $\Sigma \mapsto c\Sigma$ while leaving the left and right singular vectors $U$ and $V$ mathematically unchanged:

$$U (c\Sigma) V^\top = \mathrm{SVD}\!\left(\frac{B^\top}{\|B\|_F} \frac{A}{\|A\|_F}\right) \implies R_{\text{hidden}} = U V^\top, \qquad s = \frac{\|B\|_F}{\|A\|_F}.$$

Pre-normalizing $A$ and $B$ by their Frobenius norms, paired with a standard `gesvd` fallback, eliminates every SVD failure and keeps orthogonality error $\|R^\top R - I\|_F$ below $10^{-6}$ across all runs.

At evaluation time, we take a held-out swap pair $(f, g)$ from the same CounterFact relation with distinct subjects ($s_f \neq s_g$), distinct ground-truth answers ($a_f \neq a_g$), and an identical pre-subject template prefix. We run the recipient model $M_B$ on prompt $p_g$ and replace its post-block residual stream at layer $\ell_B$ and token site $t$ with the rotated donor vector:

$$T(z) = \mu_B + s (z - \mu_A) R_{\text{hidden}}^\top, \qquad h_B^{(\ell_B)}(g, t) \leftarrow T\!\left(h_A^{(\ell_A)}(f, t)\right).$$

A swap is scored as successful if and only if teacher-forced greedy decoding reproduces every token of the donor answer $a_f$. However, raw cross-model accuracy cannot be interpreted in isolation. If transfer equals 0% at some layer $\ell_B$, we do not yet know whether cross-model linear alignment failed or whether $M_B$ itself can no longer read anything from $(\ell_B, t)$. Every intervention must therefore be read through an implicit two-factor decomposition:

$$\text{Acc}\!\left(M_A \to M_B;\, \ell, t\right) \approx \text{Self-swap}\!\left(M_B;\, \ell_B, t\right) \times \text{Retention}\!\left(M_A \to M_B \mid \text{causally alive}\right).$$

Here `Self-swap` patches $M_B$'s own clean activation $h_B^{(\ell_B)}(f, t)$ into $p_g$, establishing an exact within-model causal ceiling with zero cross-model alignment error. On the lower end, we pair every test with three controls sharing the exact same moments $(\mu_A, \mu_B, s)$: a Haar-random orthogonal matrix (`Random`), a Procrustes rotation fit on shuffled donor-recipient pairs (`Shuffled`), and a constant mean injection $z \mapsto \mu_B$ (`MeanKey`) that isolates pure frequency priors. Following Parfenov (2026), we also filter out facts whose subject ends at sequence position $0$ (where attention-sink norms roughly $100\times$ above median distort centered least-squares fits; Xiao et al., ICLR 2024) as well as lexical-leak facts where the answer string appears verbatim inside the subject, such as *Ferrari F40* mapping to *Ferrari*. This hygiene protocol leaves 846 clean jointly recalled facts for `Qwen2.5-0.5B` $\leftrightarrow$ `SmolLM2-360M` (evaluated in `fp32`) and 1,217 to 1,223 clean facts for `Qwen2.5-3B` $\leftrightarrow$ `SmolLM2-1.7B` (evaluated in `fp16`), all reproducible on a single free Google Colab T4 GPU.

## 3. Universal Spatial-Depth Double Dissociation

If the deep subject collapse seen in prior small-model audits comes from attention heads finishing factual extraction rather than from a breakdown of cross-model geometry, then sweeping matched relative depths $\ell_A = \mathrm{clip}(\mathrm{round}(\frac{\ell_B}{L_B}L_A), 1, L_A - 1)$ at both $t_{\text{subj}}$ and $t_{\text{last}}$ should produce a clear geometric signature. Subject-token transfer and subject `Self-swap` should fall together in deep layers, while final-token transfer and final-token `Self-swap` should stay near zero throughout early and middle layers and then rise sharply at the exact depth where the subject channel closes.

![Universal spatial-depth double dissociation across four cross-family directed pairs](/static/images/platos-blind-spot/fig1_4pair_x_curves.png)

Figure 1 confirms this prediction across all four directed pairs, both model families, both transfer directions, and a six-fold increase in parameter count. Regardless of whether the recipient model has 24, 32, or 36 layers, final-token transfer overtakes subject-token transfer inside the tight relative depth band of 75.0% to 81.2%. Mid-layer subject transfer scales cleanly with capacity, rising from 31.1% and 33.0% at the 360M-0.5B scale to 38.8% and 47.5% at the 1.7B-3B scale, before falling to 0.0% past 83% to 92% depth. Over the same depth range, final-token transfer remains locked at 0.0% through roughly 65% depth and then climbs to between 82.0% and 91.8% in the final layers.

| Directed Pair ($L_A \to L_B$) | Clean Facts | Mid Subj Best (Rot / Self) | Crossover Depth | Subj Cliff (`0.0%`) | Late Final Best (Rot / Self) | $\rho(\text{Self}, \text{Rot})$ (Subj / Final) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B → SmolLM2-360M` (24→32) | 846 | 31.1% / 36.4% | **81.2%** | 84.4% | 82.0% / 88.8% | `+0.831` / `+0.999` |
| `SmolLM2-360M → Qwen2.5-0.5B` (32→24) | 846 | 33.0% / 43.2% | **75.0%** | 91.7% | 83.5% / 97.6% | `+0.929` / `+0.904` |
| `Qwen2.5-3B → SmolLM2-1.7B` (36→24) | 1,223 | **47.5%** / 55.8% | **79.2%** | 83.3% | 82.2% / 90.8% | `+0.966` / `+0.857` |
| `SmolLM2-1.7B → Qwen2.5-3B` (24→36) | 1,217 | 38.8% / 43.8% | **77.8%** | 91.7% | **91.8%** / 95.4% | `+0.829` / `+0.945` |

Look closely at the bottom-right panel of Figure 1 (`SmolLM2-1.7B → Qwen2.5-3B`), where the handoff is sharpest. Across a single transformer block between layer 27 (75.0% depth) and layer 28 (77.8% depth), subject `Self-swap` plunges from 41.8% to 5.9% and subject rotation falls from 34.5% to 5.6%, while in that exact same block final-token `Self-swap` leaps from 2.3% to 66.5% and final-token rotation jumps from 2.6% to 55.6%, eventually reaching 91.8% (96.2% of `Self-swap`) at layer 32. Notice also what happens immediately prior to the cliff in every pair: at layer 26 of `Qwen2.5-0.5B → SmolLM2-360M`, cross-model rotation still achieves 11.7% against a 13.6% `Self-swap` ceiling (86% retention), and at layer 27 of `SmolLM2-1.7B → Qwen2.5-3B`, it achieves 34.5% against 41.8% (83% retention). Across all eight trajectories (four model directions across two token sites), cross-model rotation tracks within-model `Self-swap` with Spearman correlations ranging from $+0.829$ to $+0.999$ ($p < 10^{-6}$). Cross-model linear geometry does not deteriorate in late layers; the recipient's attention circuit simply completes extraction and moves the active factual state from $t_{\text{subj}}$ to $t_{\text{last}}$.

## 4. Why All Four Static Geometric Metrics Fail Symmetrically

Knowing how the causal circuit behaves now lets us test whether poor layer selection is merely an idiosyncrasy of local `mKNN` or a general failure of static representation similarity. At every matched depth on held-out validation sets ($n_{\text{val}} \le 250$), we compute four widely used metrics side by side. Following Huh et al. (2024), Mutual $k$-Nearest Neighbors ($k=10$) clips activations at the mean per-sample 95th percentile $q_{95}$ of $|x|$, applies $\ell_2$ normalization without centering to obtain $\tilde{x}_i$, and measures the average overlap between top-$k$ inner-product neighbor sets:

$$\mathrm{mKNN}_k(X_A, X_B) = \frac{1}{n}\sum_{i=1}^{n} \frac{|N_k^A(i) \cap N_k^B(i)|}{k}.$$

To capture global linear structure rather than local neighborhoods, we compute standard Linear CKA (Kornblith et al., 2019) from centered Gram matrices $K = A A^\top$ and $L = B B^\top$:

$$\mathrm{CKA}_{\text{lin}}(A, B) = \frac{\langle K, L \rangle_F}{\|K\|_F \|L\|_F} = \frac{\|B^\top A\|_F^2}{\|A^\top A\|_F \|B^\top B\|_F}.$$

Because our 3B-scale activations have hidden width $d = 2048$ while $n_{\text{val}} \le 250$, biased HSIC carries an $O(d/n)$ upward finite-sample distortion. To rule out small-sample bias as an explanation, we also compute Debiased Linear CKA using the unbiased U-statistic $\widehat{\mathrm{HSIC}}_1$ of Song et al. (2012) over zero-diagonal Gram matrices $\tilde{K} = K - \mathrm{diag}(K)$ and $\tilde{L} = L - \mathrm{diag}(L)$:

$$\widehat{\mathrm{HSIC}}_1(K, L) = \frac{1}{n(n-3)}\!\left[\mathrm{tr}(\tilde{K}\tilde{L}) + \frac{(\mathbf{1}^\top \tilde{K}\mathbf{1})(\mathbf{1}^\top \tilde{L}\mathbf{1})}{(n-1)(n-2)} - \frac{2}{n-2}\mathbf{1}^\top \tilde{K}\tilde{L}\mathbf{1}\right], \qquad \mathrm{CKA}_{\text{deb}}(A, B) = \frac{\widehat{\mathrm{HSIC}}_1(K, L)}{\sqrt{\widehat{\mathrm{HSIC}}_1(K, K)\,\widehat{\mathrm{HSIC}}_1(L, L)}}.$$

Finally, to test purely rank-based relational geometry insensitive to monotonic rescalings, we compute RSA (Kriegeskorte et al., 2008) as the Spearman correlation between the strictly upper-triangular entries of row-normalized centered cosine similarity matrices $S_A = \hat{A}\hat{A}^\top$ and $S_B = \hat{B}\hat{B}^\top$:

$$\mathrm{RSA}(A, B) = \rho_{\text{Spearman}}\!\left(\mathrm{vec}_{i<j}(S_A),\; \mathrm{vec}_{i<j}(S_B)\right).$$

![Dual failure mode of mKNN, Linear CKA, Debiased CKA, and RSA on Qwen2.5-3B to SmolLM2-1.7B](/static/images/platos-blind-spot/fig2_all_static_metrics_failure.png)

Plotting all four metrics against causal transfer on `Qwen2.5-3B → SmolLM2-1.7B` in Figure 2 exposes a sharp symmetry. At the subject token (Panel A), every metric stays near its maximum throughout the shaded 70% to 96% depth zone precisely as causal transfer plunges from 47.5% to 0.0%. At the final prompt token (Panel B), Linear CKA, Debiased CKA, and RSA jump straight to 0.98 at 35% to 50% depth while causal transfer is identically 0.0%, and then dip downward right around 80% depth as factual transfer surges to 82.2%. Evaluating peak-metric layer selection across all four model directions confirms that this pattern holds without exception.

| Site | Directed Pair | Best Rot | mKNN Peak | Lin. CKA Peak | Deb. CKA Peak | RSA Peak | Deep $\rho$ (mK / CKAd / RSA) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Final** | `Q0.5B → S360M` | 82.0% | **0.0%** (50%) | **0.0%** (.99) | **0.0%** (.99) | **0.0%** (.98) | `-0.89 / -0.84 / -0.86` |
| **Final** | `S360M → Q0.5B` | 83.5% | **0.0%** (50%) | **0.0%** (.99) | **0.0%** (.99) | **0.0%** (.98) | `-0.90 / -0.91 / -0.89` |
| **Final** | `Q3B → S1.7B` | 82.2% | **0.3%** (21%) | **0.0%** (.98) | **0.0%** (.98) | **0.0%** (.98) | `-0.84 / -0.84 / -0.78` |
| **Final** | `S1.7B → Q3B` | 91.8% | **0.0%** (25%) | **0.0%** (.98) | **0.0%** (.98) | **0.0%** (.97) | `-0.54 / -0.67 / -0.73` |
| **Subj** | `Q0.5B → S360M` | 31.1% | **0.0%** (84%) | 11.7% (81%) | 11.7% (81%) | 11.7% (81%) | `-0.87 / -0.72 / -0.55` |
| **Subj** | `S360M → Q0.5B` | 33.0% | 11.7% (83%) | 11.7% (83%) | 11.7% (83%) | 11.7% (83%) | `-0.76 / -0.72 / -0.39` |
| **Subj** | `Q3B → S1.7B` | 47.5% | **0.0%** (92%) | 32.3% (71%) | 18.2% (79%) | **0.0%** (83%) | `-0.80 / +0.12 / +0.10` |
| **Subj** | `S1.7B → Q3B` | 38.8% | **0.0%** (92%) | **4.0%** (83%) | **4.0%** (83%) | **4.0%** (83%) | `-0.84 / +0.24 / +0.33` |

Across the 16 final-token combinations in the top half of the table, 15 metric peaks yield 0.0% transfer and the sole remaining entry (`mKNN` on `Q3B → S1.7B`) yields 0.3%, even though Debiased CKA removes all finite-sample bias and still scores 0.98 to 0.99 on zero-transfer layers. Over the deep half of the network ($\ge 50\%$ depth), every static metric turns strongly negatively correlated with final-token transfer ($\rho \in [-0.54, -0.91]$). At the subject token, mKNN selects 0.0%-transfer layers in three of four directions, while in `SmolLM2-1.7B → Qwen2.5-3B` Linear CKA (0.920), Debiased CKA (0.911), and RSA (0.887) all peak together at layer 30 (83.3% depth), returning just 4.0% transfer compared to the 38.8% mid-layer optimum. Figure 4 aggregates the full-layer Spearman correlations across all four pairs, contrasting the uniform `+0.83` to `+0.999` alignment of `Self-swap` against the collapse of every static metric.

![Full-layer Spearman correlations across all four model pairs](/static/images/platos-blind-spot/fig4_correlation_summary.png)

Why do four mathematically distinct similarity measures fail in such exact symmetry? Because every static metric is a function solely of the point cloud $(X_A^{(\ell_A)}, X_B^{(\ell_B)})$ and has no access to the recipient's downstream sensitivity Jacobian $\mathbf{J}_B(\ell_B, t) = \partial \mathrm{logits}_B(t_{\text{last}}) / \partial h_B^{(\ell_B)}(t)$. At the subject token past the extraction depth $\ell_{\text{extract}}$, additive residual updates leave the enriched entity representation sitting intact in the stream as $h_B^{(\ell)}(t_{\text{subj}}) = h_{\text{entity}} + \Delta_{\text{late}}$. Static similarity stays high because the neighborhood geometry is still physically present, yet later attention heads place near-zero weight on $t_{\text{subj}}$, driving $\mathbf{J}_B(\ell_B, t_{\text{subj}}) \to \mathbf{0}$. Static metrics are therefore measuring retired semantic fossils that no downstream computation reads.

At the final prompt token before extraction ($\ell < \ell_{\text{extract}}$), the mirror-image mechanism operates. Both models represent the final token almost purely through the shared syntactic template ending $e_{\text{tmpl}}(p_i)$, such as *"is"*, *"by"*, or *"in"*, giving $h^{(\ell)}(t_{\text{last}}) = u_{\text{tmpl}}(p_i) + \varepsilon$. Because both models partition prompts into identical syntactic relation clusters, their Gram matrices $K$ and $L$ align almost perfectly ($\mathrm{CKA}_{\text{deb}} \approx 0.98\text{--}0.99$) even though the conditional mutual information with the specific subject entity is zero ($I(h^{(\ell)}(t_{\text{last}}); s_i \mid \text{tmpl}) \approx 0$), guaranteeing 0.0% factual swap accuracy. The moment entity-specific answers arrive at $t_{\text{last}}$ after layer $\ell_{\text{extract}}$, vectors disperse out of those tight syntactic clusters, causing static similarity to drop precisely as causal transfer rises past 80%.

## 5. Stress-Testing Late-Layer Transfer Against the Output Vocabulary

Reaching 82.0% to 91.8% accuracy at the final prompt token invites an immediate and rigorous objection. Four layers before the end of the network, the residual stream is already approaching `lm_head`, and standard CounterFact subject-disjoint splits allow frequent answers such as *English* and *French* to appear in both training and test sets. If late-layer transfer were driven purely by memorizing recurring answers or linearly aligning the static output unembedding matrices $W_{U,A}$ and $W_{U,B}$, then calling it cross-model semantic alignment would be misleading.

To test this objection quantitatively, we isolate the exact linear readout geometry of pre-norm RMSNorm transformers. In both `Qwen2.5` and `SmolLM2`, output logits are computed from a pre-norm residual vector $h \in \mathbb{R}^d$ via

$$\mathrm{logits}(h) = W_{\text{lm\_head}}\!\left(\gamma_{\text{RMSNorm}} \odot \frac{h}{\sqrt{\frac{1}{d}\|h\|_2^2 + \varepsilon}}\right) = \frac{1}{\mathrm{RMS}(h)} \, \left(W_{\text{lm\_head}}\,\operatorname{diag}(\gamma_{\text{RMSNorm}})\right) h.$$

Because $\mathrm{RMS}(h)$ is a positive scalar per token, the linear directional structure seen by the output layer in pre-norm residual space is governed by the rows of the effective unembedding matrix $W_U^{\text{eff}} = W_{\text{lm\_head}} \odot \gamma_{\text{RMSNorm}}$. We gather a calibration vocabulary $\mathcal{V}_{\text{cal}}$ of $m = 2{,}000$ shared leading-space single-token ASCII English words present in both tokenizers while strictly excluding every test target answer ($\mathcal{V}_{\text{cal}} \cap \mathcal{A}_{\text{test}} = \emptyset$). Stacking their effective unembedding rows into $E_A \in \mathbb{R}^{m \times d_A}$ and $E_B \in \mathbb{R}^{m \times d_B}$ and centering them into $\tilde{E}_A$ and $\tilde{E}_B$, we compute a pure static vocabulary rotation using zero hidden-state training data:

$$R_{W_U} = U_U V_U^\top, \qquad U_U \Sigma_U V_U^\top = \mathrm{SVD}\!\left(\frac{\tilde{E}_B^\top}{\|\tilde{E}_B\|_F}\frac{\tilde{E}_A}{\|\tilde{E}_A\|_F}\right).$$

We then evaluate $T_{W_U}(z) = \mu_B + s(z - \mu_A) R_{W_U}^\top$ using the exact same moments $(\mu_A, \mu_B, s)$ as hidden-state rotation. In parallel, to eliminate seen-answer memorization completely, we partition distinct target answers 70%/30% into a strict 100% Answer-Disjoint split ($\mathcal{A}_{\text{train}} \cap \mathcal{A}_{\text{test}} = \emptyset$, yielding $n = 114$ strictly unseen test swaps at Scale 1 and $n = 293\text{--}300$ at Scale 2), and separately report Non-Language subsets that drop the three dominant language relations (`P103`, `P37`, and `P364`).

![Unembedding decomposition across all four directed pairs](/static/images/platos-blind-spot/fig3_unembedding_decomposition.png)

Figure 3 and the decomposition table below cleanly separate mid-layer subject space from late-layer final-token space, while quantifying every contributing component inside late-layer transfer.

| Directed Pair | Site `[lA, lB]` | Subj-Disj All (`Hid / W_U / Ctrl`) | Non-Language (`Hid / W_U / Ctrl`) | 100% Unseen Answers (`Self / Hid / W_U / Ctrl`) |
| :--- | :--- | :---: | :---: | :---: |
| `Q0.5B → S360M` | Mid Subj `[11,15]` | 31.1 / 5.3 / 3.9 | 24.7 / **0.0** / 0.0 | 35.1 / 11.4 / 1.8 / 0.9 |
| `S360M → Q0.5B` | Mid Subj `[11,8]` | 33.0 / 6.8 / 5.8 | 15.1 / **0.0** / 0.0 | 26.3 / 4.4 / 0.0 / 0.0 |
| `Q3B → S1.7B` | Mid Subj `[16,11]` | 47.5 / 10.6 / 8.6 | 27.6 / **1.6** / 1.6 | 52.2 / **29.0** / 4.4 / 0.3 |
| `S1.7B → Q3B` | Mid Subj `[15,23]` | 38.8 / 6.2 / 6.6 | 18.7 / **0.0** / 0.7 | 45.0 / **26.3** / 1.7 / 1.3 |
| `Q0.5B → S360M` | Late Fin `[22,29]` | 82.0 / 44.7 / 25.2 | 72.6 / 16.4 / 0.0 | 86.0 / **39.5** / 8.8 / **0.0** |
| `S360M → Q0.5B` | Late Fin `[29,22]` | 83.5 / 42.2 / 25.2 | 79.5 / 16.4 / 0.0 | 96.5 / **42.1** / 10.5 / **0.0** |
| `Q3B → S1.7B` | Late Fin `[32,21]` | 82.2 / 32.7 / 22.1 | 72.4 / 26.8 / 0.0 | 91.5 / **42.3** / **25.9** / **0.0** |
| `S1.7B → Q3B` | Late Fin `[21,32]` | **91.8** / 32.6 / 21.4 | **87.1** / 2.9 / 0.0 | 96.3 / **64.0** / 4.3 / **0.0** |

In Panel A of Figure 3, mid-layer subject space is cleanly separated from output vocabulary alignment. Once dominant language relations are removed, pure static $R_{W_U}$ sits right on the control floor at 0.0% to 1.6% across all four pairs, while hidden-state rotation reaches 15.1% to 27.6% and climbs to 26.3% and 29.0% on 300 strictly unseen answers at the 3B-1.7B scale against 0.3% to 1.3% controls.

In Panel B, the controls show that two secondary effects genuinely contribute to raw late-layer scores. A recurring-answer frequency prior inflates uncalibrated totals: on all subject-disjoint swaps, the `MeanKey` control reaches 21.4% to 25.2% by biasing `lm_head` toward frequent languages, whereas removing language relations or enforcing 100% unseen answers drives all three lower-bound controls to 0.0% across every pair and lowers hidden-state rotation from 82.0%–91.8% to 39.5%–64.0%. Static unembedding alignment also switches on in deep layers, with pure $R_{W_U}$ rising from near zero mid-network to 16.4%–26.8% on non-language entities in three pairs and reaching 25.9% on 293 unseen answers in `Qwen2.5-3B → SmolLM2-1.7B`, giving direct cross-model evidence for progressive readout-basis convergence (Belrose et al., 2023; Lad et al., 2025).

Even after stripping away both seen answers and static $W_U$ geometry, however, hidden-state rotation still outperforms pure $R_{W_U}$ by 16.4 to 59.7 percentage points on strictly unseen answers in every direction. The cleanest refutation of a pure vocabulary-lookup explanation appears in `SmolLM2-1.7B → Qwen2.5-3B` at layer 32 of 36, four full blocks upstream of Qwen's 151k-token `lm_head`, where hidden-state rotation generalizes to 64.0% of 300 strictly unseen answers while pure static $R_{W_U}$ achieves only 4.3%.

## 6. Boundaries, Practical Consequences, and the Multimodal Question

Honesty about experimental scope is just as important as the headline curves. Every intervention in this study evaluates single-hop factual recall on CounterFact, base checkpoints up to 3B parameters, matched relative-depth diagonals, and closed-form orthogonal linear maps. Multi-hop reasoning chains, algorithmic circuits, and open-ended generation may relay representations through multiple intermediate tokens rather than a single subject-to-final-token handoff. Larger frontier scales (7B to 70B), post-trained SFT or RLHF checkpoints, and non-transformer architectures such as state-space models remain open ground for verifying whether the 75% to 81% crossover band and linear residual alignment persist under stronger optimization and alignment tuning.

Within those boundaries, however, the practical lesson for representation alignment and model stitching is immediate. High static similarity under mKNN, Linear CKA, Debiased CKA, or RSA is neither necessary nor sufficient for operational compatibility between autoregressive models, because static point-cloud metrics cannot distinguish an actively read semantic state from a shared early syntactic template or a retired late-layer fossil. Before fitting cross-model maps, stitching connectors, or merging heterogeneous models, researchers should first run cheap within-model `Self-swap` sweeps to locate where task information is causally alive in the recipient circuit, and fit geometric alignment inside that active window.

This same diagnostic raises a concrete, falsifiable question for multimodal representation fusion. Vision-Language Models such as `Qwen2-VL` and `SmolVLM` are routinely evaluated for cross-modal convergence using static similarity metrics over deep visual and textual tokens, even though inference studies such as *FastV* (Chen et al., ECCV 2024) show that visual patch tokens receive sharply reduced attention after early transformer layers. Applying this exact four-metric double-dissociation protocol to visual tokens versus final text tokens in open VLMs will directly test whether high deep-layer cross-modal similarity reflects genuine multimodal integration or merely retired visual fossils left behind after language attention heads have moved on.

Every table, curve, and JSON log in this note reproduces end-to-end on a free Google Colab T4 GPU with open Apache-2.0 weights via the public repository at [github.com/Easton570/platos-blind-spot](https://github.com/Easton570/platos-blind-spot). Critiques, replications on larger or post-trained models, and pointers on the upcoming VLM double-dissociation experiments are warmly welcome.
