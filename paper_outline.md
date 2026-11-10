# SceneLift: paper outline (draft 1, 30 Oct 2026)

Plan Week 1, item A. For the G0 meeting (2 Nov) and to refine at G5 (29 Jan). Target: ICCV 2027 (8 pages plus references); IROS 2027 is the alternative (6 pages plus 2).

Numbers marked **[have]** exist; **[pending]** says which plan week produces them. No result in this outline may be quoted from the Town05 test set for a decision. Town05 numbers are reported, and the fresh test town (Week 11) is the final word.

## Title options

1. *SceneLift: Single-Image Novel Views of Crowded Streets with Object-Grounded Diffusion and Amodal Completion*
2. *Lifting Crowded Street Photos to New Viewpoints, One Actor at a Time*
3. *What Did the Model Keep, and What Did It Invent? Object-Centric Novel View Synthesis of Crowded Streets*

## One-sentence pitch

From one ordinary street photo, SceneLift renders a new viewpoint in which every person and vehicle keeps its identity, and people hidden behind cars are completed. A provenance-aware evaluation separates what a model kept from what it invented.

## Abstract skeleton

> Single-image novel view synthesis of street scenes fails on what matters most for driving: the people and vehicles, especially the ones partly hidden. We lift the photo into an object-centric 3D scene, render it at the new camera, and refine the render with a diffusion model conditioned on one grounded token per actor. An amodal front-end, trained on simulator ground truth that real data cannot provide, completes hidden people before lifting. To measure this honestly, we introduce a provenance-aware protocol: pixels are scored by whether the photo showed them, actors are scored one by one with frame-clustered intervals, and every number carries a seed-aware interval, since one diffusion seed shifts a whole test set. On a held-out town, SceneLift beats a ControlNet refiner trained on the same data per actor (+X dB, Y on hidden people) and [baselines] by Z, with estimated geometry at test time. It also transfers qualitatively to real photos.

## Contributions and the evidence for each

| Claim | Says | Evidence now | Missing (plan week) |
|---|---|---|---|
| **C1** method | Grounded per-actor tokens beat one flat guide image, per actor and most on occluded people, with ESTIMATED geometry | Town05, 3 seeds, GT geometry: per actor +0.18 / +0.22 dB in both arms **[have]**. Val, estimated geometry, models trained on GT renders: +0.055 per actor, **people a tie** (vehicles +0.11) **[have, weak]**. Where the estimated scene loses (val, coarse, job 3801): the depth scale 1.3 dB (people as rulers recover 0.6, people +1.8), the labels 0.2, the depth's shape 2.6 **[have]**. With the ruler calibration (job 40438): +0.077 [+0.040, +0.112] per actor, **people +0.096 [+0.049, +0.143]**, vehicles +0.061, about 40% of the GT lead **[have]**. The depth's shape (job 855731, coarse): smooth error +1.20 dB, edges and fine detail +1.15 (people +3.5); the edge filter buys +0.11 **[have]** | The edge filter's full eval and the depth fine-tune, cross-fitted by town (W2); retrain on estimated renders (W3), then fresh town (W11). A trained baseline: Flash3D (W3–5) **[pending]**. If people stay a tie after the retrain, C1 narrows to vehicles and R1/R2's fallback framing applies |
| **C2** amodal | Simulator-supervised completion recovers hidden people for any refiner | Town05 refined, strict: per hidden person +0.91 [+0.13, +1.65] dB (ControlNet) and +0.73 [+0.15, +1.30] (method); pooled +2.34 / +2.35 dB. The first definition gave +0.35, not significant **[have]**. People at least 20% hidden: not significant (n = 41). Val coarse, strict: +1.78 dB per person, +1.95 for people at least 20% hidden **[have]**. The completer is within 0.15 dB of a ground-truth mask-and-colour oracle **[have]** | The band check (W1). Occlusion-rich benchmark with power (A, W1–3). Strict hidden-part rows on the fresh town (W11) **[pending]** |
| **C3** transfer | It works on real street photos | One real photo, qualitative **[have]** | Real set, quantitative if G4 passes (W9–10) **[pending]** |
| **C4** protocol | Single-seed evaluation of diffusion NVS understates uncertainty; the provenance protocol fixes it | Shared-noise-latent finding: whole-image seed SD 0.04–0.13 dB vs per-actor 0.01–0.03; swings up to 0.23 dB **[have]** | Shown on a public model (GEN3C or GenWarp, W2–5) **[pending]** |

**Possible fifth, if E passes G2:** 3D bodies instead of billboards. The oracle says the billboard is now the limit for hidden people (2.9 dB below the same people's visible parts, even with true mask and colours).

## Sections and page budget (ICCV, 8 pages)

1. **Introduction** (1.0 p). Crowded streets; why per-actor; why amodal needs a simulator; the protocol; the contributions list.
2. **Related work** (0.75 p). From `related_work.md`:
   - single-image NVS (GenWarp, Flash3D, ZeroNVS);
   - render-and-refine (ViewCrafter, GEN3C, FreeVS, StreetCrafter);
   - object-centric conditioning (Neural Assets, GenAssets);
   - amodal completion;
   - evaluation of generative NVS.
3. **Method** (2.0 p).
   - 3.1 Lifting the photo: parse, per-actor 3D proxies, background, z-ordered render.
   - 3.2 Amodal front-end: the completer, the `allowed` invariant (a zero move is unchanged), training on amodal ground truth.
   - 3.3 Grounded per-actor tokens: what a token holds, where it lands in the target, occlusion order.
   - 3.4 Training: data, losses (the blur lesson from v7), parity with ControlNet.
4. **Provenance-aware evaluation** (1.0 p).
   - Pixel provenance (KEPT, D-LIFT, P-LIFT); hidden-part classification with amodal ground truth (observed / occluded / unseen; the strict definition).
   - Per-actor frame-cluster bootstrap with Holm.
   - Seed-aware intervals and the shared-latent effect.
5. **Experiments** (2.75 p).
   - 5.1 Setup: CARLA data, towns, splits, moves, estimated geometry.
   - 5.2 Main 2x2: method vs ControlNet, with and without the completer (Table 1).
   - 5.3 Baselines: Flash3D (trained), GEN3C, GenWarp, ViewCrafter zero-shot (Table 2).
   - 5.4 Hidden people: completer, oracle ceilings, strata (Table 3, Figure 5).
   - 5.5 Estimated vs ground-truth geometry (Table 1's second block, Figure 6).
   - 5.6 Seeds (Figure 7).
   - 5.7 Real photos (Figure 8).
   - 5.8 Ablations (Table 4).
6. **Limitations** (0.25 p). Simulator domain; billboards; small whole-image gains; SD 1.5 backbone.
7. **Conclusion** (0.25 p).

Supplementary: the full metric definitions, seed tables, per-town results, the oracle and B2 analyses, implementation details, the amodal benchmark's statistics, and a video.

## Figures

1. **Teaser:** one crowded photo, the novel view from ControlNet / ViewCrafter / ours, a hidden person recovered.
2. **Pipeline:** parse, lift (people as billboards, completer), render, refine with per-actor tokens.
3. **Provenance map:** photo, coarse render, the kept / sky / outside / behind-something map, target.
4. **Qualitative grid:** method vs ControlNet vs baselines at turn, lateral and orbit moves.
5. **Hidden people:** completer before and after, the oracle ceiling bars (strict, val: none 12.4, completer 15.2, true mask 15.2, true mask and colours 15.3 dB), and the billboard-limit breakdown.
6. **Estimated geometry:** inspect_geometry grid (depth, labels, coarse renders) and where the drop comes from: the partial-oracle ladder (est, true scale, true labels, true depth) and the streaks at occlusion edges that the edge filter removes. The depth-shape split (job 855731): a smooth share and a fine share, about 1.2 dB each; thin things (fences, poles, trees, people) are what only true depth recovers.
7. **Seeds:** per-seed whole-image vs per-actor differences.
8. **Real photos:** the Queen St grid needs a licensed or blurred image; plus the real set if G4 passes.

## Tables (empty until the runs exist)

**Table 1: Main results, Town05 and fresh town, 3 seeds, seed-aware 95% CIs.**

| Geometry | Method | Completer | PSNR all | PSNR uncovered | Per-actor PSNR (person) | Per-actor PSNR (occluded) | Per-actor VGG | KEPT |
|---|---|---|---|---|---|---|---|---|
| GT | ControlNet | no | | | | | | |
| GT | ControlNet | yes | | | | | | |
| GT | Ours | no | | | | | | |
| GT | Ours | yes | | | | | | |
| Estimated | (same four rows) | | | | | | | |

**Table 2: Baselines, same protocol.**

| Model | Trained on CARLA | PSNR all | KEPT | Per-actor PSNR (person) | Hidden-part PSNR (strict) | Seconds per image |
|---|---|---|---|---|---|---|
| Flash3D | yes | | | | | |
| GenWarp | no | | | | | |
| GEN3C | no | | | | | |
| ViewCrafter | no | | | | | |
| ControlNet + completer | yes | | | | | |
| Ours + completer | yes | | | | | |

**Table 3: Hidden people (strict hidden part, people at least 20% hidden).**

| Front-end | Refiner | PSNR | Low-frequency PSNR | VGG | Silhouette recall |
|---|---|---|---|---|---|
| none | coarse / ControlNet / ours | | | | |
| completer | coarse / ControlNet / ours | | | | |
| oracle (true mask and colours) | coarse | | | | |

**Table 4: Ablations (val).** Tokens off; grounding off; source labels off; completer off; render conditioning off (the Neural Assets-style arm).

## Open decisions for G0 (2 Nov)

1. **Venue:** ICCV primary with IROS as the alternative, or IROS first?
2. **CVPR 2027 (16 Nov):** skip. Recommended.
3. **Thesis freeze:** move from 15 Nov to late January, so the thesis reports the paper's numbers?
4. **Framing:** lead with C1 (method) or C2 + C4 (amodal benchmark and protocol)? Risk R1 says keep the second ready. New input (30 Oct): with estimated geometry, before any retraining, the method's per-actor edge shrinks to +0.05 dB and is a tie on people, while the completer's strict gain is larger than first reported (+1.78 dB per person on val). Update (10 Nov): with people as rulers the people edge is back, +0.096 [+0.049, +0.143] per person (val, no retraining).
5. **Real image for the teaser:** a licensed dataset frame, or the Queen St photo with faces blurred?
