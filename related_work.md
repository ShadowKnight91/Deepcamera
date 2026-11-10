# SceneLift: related work and baselines (pass 1, 28 Oct 2026)

What this note is for:
- **Week 1:** choose the trained baseline. Done 30 Oct: Flash3D (section 5).
- **Gate G2 (4 Dec):** fix the full baseline list.
- **Week 2 onwards:** write the related-work section.

Every fact below comes from the paper, its project page or its README, as checked on 28 Oct 2026. Anything not checked is marked *unverified*.

## 1. Where SceneLift sits

SceneLift takes one photo of a crowded street and produces a novel view of it:

1. A geometry front-end lifts the photo into 3D and renders the target view, holes included.
2. An optional amodal completer finishes hidden people before the lift.
3. A diffusion refiner on SD 1.5 turns the render into the final image, steered by per-actor tokens.
4. The evaluation scores separately what was **kept** from the input and what was **invented**.

The prior work falls into four groups:

| Group | Papers | Shared idea |
|---|---|---|
| A. Render-and-refine with video diffusion | ViewCrafter, GEN3C, FreeVS, StreetCrafter | Render a point cloud into the target camera; a diffusion model repairs the render |
| B. Single-image NVS, no explicit render | GenWarp, ZeroNVS (generative); Flash3D (feed-forward reconstruction) | One photo in, novel view out |
| C. Object-level control of diffusion | Neural Assets; GenAssets (actor assets for driving simulation) | Per-object representations steer generation |
| D. Amodal completion (found this pass) | pix2gestalt, DeOcc-1-to-3, EscherNet++, PHAC | Complete what occlusion hides |

## 2. The nine papers

| Paper | What it takes at test time | How it works | Code | Backbone and cost | Overlap with SceneLift | Use it as |
|---|---|---|---|---|---|---|
| **ViewCrafter** (TPAMI 2025; arXiv 2409.02048) | One image, or sparse views. Its own DUSt3R point cloud, rendered along a camera path | Video diffusion (DynamiCrafter-based; 25 frames at 576x1024) refines the point-cloud renders | Inference only (Apache-2.0). No training code | 23.5 GB and about 2 min per sample on an A100. Trained on 632k video pairs | Same render-and-refine idea; generic scenes; no objects | **Done:** zero-shot on our renders. Fine-tuning would need our own training code: drop it |
| **GEN3C** (CVPR 2025; arXiv 2503.03751; NVIDIA) | One image, sparse views or a video. A "3D cache" of predicted depth, rendered along the path | Video model conditioned on the cache renders; checkpoint `GEN3C-Cosmos-7B` | Inference code and model released June 2025 (code Apache-2.0, model NVIDIA Open Model License). No training code. A driving fine-tune is announced, not released | About 43 GB with full CPU offloading; tested on A100/H100 | Same idea; the strongest 2025 external model; no objects, no amodal completion | **Zero-shot external baseline #2** |
| **FreeVS** (ICLR 2025; arXiv 2410.18079) | A driving sequence. LiDAR points projected into the target camera ("pseudo-images"), several frames | Stable Video Diffusion (img2vid-xt) conditioned on the pseudo-images | Training and inference code for Waymo released (esdolo/FreeVS) | SVD; GPU needs not stated | Its condition is closest to our coarse render (a point projection), but it needs LiDAR and a sequence | **Cite.** Training it on CARLA is possible (depth gives pseudo-LiDAR) but costly, and it is multi-frame by design |
| **StreetCrafter** (CVPR 2025; arXiv 2412.13188) | Calibrated multi-camera images, LiDAR and object tracklets (Waymo) | Vista (SVD-based) video diffusion on LiDAR renders, distilled into dynamic 3D Gaussians; edits by changing the LiDAR | Training code released (built on Vista's codebase); tested on one A100/A800 80 GB | Diffusion runs at about 0.2 FPS | Same idea at sequence level; object edits through LiDAR and tracklets | **Cite** |
| **Neural Assets** (NeurIPS 2024 spotlight; arXiv 2406.09292; DeepMind) | A reference frame, plus each object's 3D box in the target | Per-object appearance tokens (pooled from the reference) and pose tokens (target 3D box) replace the text tokens of a fine-tuned Stable Diffusion; occlusion by in-/out-painting; background modelled separately | JAX model definitions and a demo only. The README says it "does not include a full training loop". No weights. SD 2 based | n/a | **The closest prior work to our per-actor tokens.** It conditions on tokens and boxes only, with no geometry render, and is shown on Objectron, Waymo and synthetic scenes, not crowds | **Reimplement a Neural Assets-style variant on our stack** (section 5) |
| **GenAssets** (CVPR 2025; Waabi) | In-the-wild driving LiDAR and camera | Learns an object latent space by occlusion-aware neural rendering across many scenes, then a diffusion model on it that generates complete 3D actor assets (conditioned on a view, time of day or class) | No code found | n/a | Completes partly seen actors, but at the 3D-asset level for simulation | **Cite** next to our amodal completer |
| **GenWarp** (NeurIPS 2024; arXiv 2405.17251; Sony) | One image, its depth (ZoeDepth, Depth Anything or DUSt3R) and the relative camera | SD 1.5 fine-tuned with cross-view attention driven by the warp, so the model decides where to warp and where to generate | Inference only (MIT; checkpoints under their own licences). No training code | Trained on 2x H100, batch 48, for 2-3 days, on RealEstate10K + ScanNet + ACID at 512x384 / 512x512 | Single-image NVS **on the same backbone as ours (SD 1.5)** | **Zero-shot baseline now.** Fine-tune on CARLA only if a training loop takes at most a week (section 5) |
| **Flash3D** (arXiv 2406.04343, 2024; Oxford VGG) | One image | Feed-forward 3D Gaussians from a frozen monocular-depth foundation model, with extra layers for occluded and truncated regions. Deterministic, no generative prior | Training code and data scripts released (July 2024) | "Trainable on a single GPU in a day"; trained on RealEstate10K, transfers to KITTI | Single-image scene NVS without a generative prior | **The cheap trained baseline** (section 5) |
| **ZeroNVS** (CVPR 2024; arXiv 2310.17994) | One image | 3D-aware diffusion in the Zero-1-to-3 line, trained on CO3D + RealEstate10K + ACID; 360-degree views by SDS distillation with "SDS anchoring" | Released (threestudio-based, plus zeronvs_diffusion) | Tested on an A100 40 GB; per-scene distillation is slow | Object- and room-scale scenes | **Cite.** Not a baseline: poor fit to streets, costly per scene |

## 3. Found this pass, not on the list

- **A Single Image and Multimodality Is All You Need for NVS** (arXiv 2602.17909, Feb 2026). Single-image NVS on real driving scenes. Sparse radar or LiDAR depth, filled in by a Gaussian process, replaces the monocular depth inside existing diffusion rendering pipelines; the generator itself is unchanged. No object or occlusion modelling. **The most recent single-image driving paper: cite it.** It improves depth; we add objects and amodal completion.
- **DeOcc-1-to-3** (arXiv 2506.21544, 2025) and **EscherNet++** (arXiv 2507.07410, 2025): novel views of *occluded objects*, i.e. amodal completion plus NVS, for single objects rather than scenes.
- **PHAC** (arXiv 2603.14741, Mar 2026): promptable human amodal completion. The closest match to our person completer; read it before writing that section.
- **pix2gestalt** (CVPR 2024): diffusion-based amodal completion; the reference point for our completer (known from its citations here, not opened).
- **SplatDiff** ("High-Fidelity NVS via Splatting-Guided Diffusion", SIGGRAPH 2025): pixel splatting plus video diffusion from one image.
- **SGD** (WACV 2025): street views from Gaussian splatting with a diffusion prior; multi-view input.
- **Animating Street View** (SIGGRAPH Asia 2023): fills one street image with moving pedestrians; a different task, but the closest in theme.
- *Unverified, still to check:* Stable Virtual Camera, CAT3D, MegaScenes, OmniRe, DriveDreamer4D / ReconDreamer, UniSim.

## 4. What is ours, and what is not

**Not ours (cite it, don't claim it):**
- Rendering lifted geometry into the target view and letting diffusion repair it (group A, and GenWarp's warping).
- Per-object tokens that steer an image diffusion model (Neural Assets).

**Ours, and what has to back each claim:**

1. **Per-actor tokens grounded in the target view, used *together with* a geometry render, for one photo of a crowded street.**
   - Evidence we have: the method beats ControlNet (render only) per actor on Town05, by +0.18 dB without the completer and +0.22 dB with it, including people and heavily occluded actors; and actor tokens beat their no-token ablation on val.
   - Missing: the tokens-only side. A Neural Assets-style variant would complete the comparison "render only / tokens only / both". It is also the direct answer to "why not Neural Assets?".
2. **Amodal person completion as a front-end for novel-view synthesis.**
   - Evidence we have: +1.86 dB pooled over hidden person pixels for *either* refiner on Town05.
   - Related work: 2D completers (pix2gestalt, PHAC) only complete images; DeOcc-1-to-3, EscherNet++ and GenAssets complete single objects or assets. None feeds completed people into a scene view-synthesis pipeline.
3. **An evaluation that separates kept pixels from invented ones** (KEPT / D-LIFT / P-LIFT, the per-actor frame-cluster bootstrap), **plus the finding that one seed shifts a whole test set.**
   - None of the nine papers reports kept and invented regions separately.
   - The ViewCrafter diagnostic shows why it matters: a generic NVS model scores 2.2 dB *below* a copy of its own input on the pixels it was given.

**Where reviewers will press:**
1. The gain over ControlNet is small (about +0.2 dB per actor).
2. Estimated rather than simulator geometry (the val job is now running).
3. Real images (the first photo is now running).
4. SD 1.5 against Cosmos- and SVD-class models.

## 5. Baseline proposal (decide at G2, Fri 4 Dec)

Ranked by what each answers per unit of cost:

| # | Baseline | What it answers | Work | Compute (rough) | Priority |
|---|---|---|---|---|---|
| 1 | **Flash3D trained on CARLA** | What a feed-forward single-image reconstruction does on our data. Expected: decent on kept pixels, poor on uncovered ones, which shows what the generative refiner adds | A CARLA dataset adapter for its released trainer (2-3 days) | About 1 A100-day | MUST |
| 2 | **Neural Assets-style variant on our stack**: per-actor appearance tokens plus target 3D-box pose tokens, *no* render conditioning, SD 1.5 | "Why not Neural Assets?", and the tokens-only arm of render / tokens / both | A box-pose token encoder and a background token in our compositional code (about 1 week) | One training run, about 27 A100-hours like ours | MUST |
| 3 | **GEN3C zero-shot** on the 100-image Town05 band subset | The strongest 2025 external model, in the same protocol as ViewCrafter | Settle "our renders as its 3D cache" vs "its native single-image mode" with a 3-sample check; a band driver like viewcrafter_band.py | 7B model, at least 43 GB with offloading; about 10-20 A100-hours per seed | MUST (seed 0; 3 seeds if cheap) |
| 4 | **GenWarp zero-shot** (released checkpoint, our estimated depth) | A published single-image generative NVS on the *same backbone* (SD 1.5) | A small driver (inputs: image, depth, relative camera) | A few A100-hours | SHOULD |
| 4b | GenWarp fine-tuned on CARLA | The fairest published generative baseline | A training loop (none is released; the networks are in the repo) | 2 A100s for 2-3 days from their checkpoint | Only if it takes at most a week; decide at G2 |
| 5 | ViewCrafter fine-tuned on CARLA | Removes the domain caveat | No training code; a 576x1024 video model | High | DROP |
| 6 | FreeVS, StreetCrafter, ZeroNVS, GenAssets | n/a | n/a | n/a | Cite only |

Rows 1-4 come to about 75 A100-hours, roughly the plan's 60 for baselines plus 20 for GEN3C.

### Week 1 decision (30 Oct): the trained baseline is Flash3D

The plan's Week 1 choice was between GenWarp, Flash3D and SD-inpainting, made by code and cost. To confirm with the advisor at G0; the full list stays open until G2.

| Candidate | Training code | Cost to train on CARLA | Verdict |
|---|---|---|---|
| **Flash3D** | Released, with data scripts | Adapter 2–3 days; about 1 A100-day | **Chosen: trained baseline #1** |
| GenWarp | None released (the networks are in the repo) | We would write a loop; 2 A100s for 2–3 days | Zero-shot now (row 4). Fine-tune only if a loop takes ≤ 1 week (G2) |
| SD-inpainting (warp, then inpaint the holes) | Nothing to train | Hours | Not a paper baseline: our ControlNet arm already is render-then-refine, and trained on the same data |

**Why Flash3D:**
- It is the only candidate whose own trainer we can run, so "trained on the same data" stays honest. GenWarp would be our reimplementation of a loop they never released.
- It is single-image, like us, but deterministic: no generative prior. Against it, the paper can show what the refiner adds on uncovered pixels and hidden people, not just that it differs.
- It is cheap enough to finish before G2, leaving room for the Neural Assets-style variant (row 2).

**Order:**
- **Week 2:** the GEN3C 3-sample memory check (as the plan has it).
- **Week 3:** the Flash3D adapter and first training run. CARLA pairs give what its RealEstate10K loader expects (source and target images, intrinsics, relative pose). At test time it gets the photo only, matching claim C1's estimated geometry.
- **Weeks 4–5, after G1:** the Neural Assets-style variant.

**Risk:** Flash3D's frozen depth model was not trained on CARLA renders. That is the same footing as our estimated geometry, so it is fair, but check its depth on 10 val photos before training.

## 6. Sources

- ViewCrafter: <https://arxiv.org/abs/2409.02048>, <https://github.com/Drexubery/ViewCrafter>
- GEN3C: <https://arxiv.org/abs/2503.03751>, <https://research.nvidia.com/labs/toronto-ai/GEN3C/>, <https://github.com/nv-tlabs/GEN3C>
- FreeVS: <https://arxiv.org/abs/2410.18079>, <https://freevs24.github.io/>, <https://github.com/esdolo/FreeVS>
- StreetCrafter: <https://arxiv.org/abs/2412.13188>, <https://github.com/zju3dv/street_crafter>
- Neural Assets: <https://arxiv.org/abs/2406.09292>, <https://neural-assets.github.io/>, <https://github.com/google-deepmind/neural_assets>
- GenAssets: <https://waabi.ai/genassets>, <https://openaccess.thecvf.com/content/CVPR2025/html/Yang_GenAssets_Generating_in-the-wild_3D_Assets_in_Latent_Space_CVPR_2025_paper.html>
- GenWarp: <https://arxiv.org/abs/2405.17251>, <https://github.com/sony/genwarp>
- Flash3D: <https://arxiv.org/abs/2406.04343>, <https://github.com/eldar/flash3d>
- ZeroNVS: <https://arxiv.org/abs/2310.17994>, <https://github.com/kylesargent/zeronvs>
- Single image + multimodality (2026): <https://arxiv.org/abs/2602.17909>
- DeOcc-1-to-3: <https://arxiv.org/abs/2506.21544>; EscherNet++: <https://arxiv.org/abs/2507.07410>; PHAC: <https://arxiv.org/abs/2603.14741>
- SGD: <https://openaccess.thecvf.com/content/WACV2025/papers/Yu_SGD_Street_View_Synthesis_with_Gaussian_Splatting_and_Diffusion_Prior_WACV_2025_paper.pdf>; SplatDiff: <https://dl.acm.org/doi/10.1145/3721238.3730669>; Animating Street View: <https://dl.acm.org/doi/fullHtml/10.1145/3610548.3618230>
