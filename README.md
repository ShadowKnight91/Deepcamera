# SceneLift: new views of crowded streets from a single photo

SceneLift (code name **Deepcamera**) takes **one photo of a street full of people and vehicles** and renders the scene **from a different camera position**. In the new view, every person and car should keep its identity and place, and people partly hidden behind cars should come back whole.

It is the MS thesis of Vishnu Honnavalli (Computer Science, Arizona State University). The chair is Hua Wei; the committee members are Aviral Shrivastava and Yezhou Yang. The work is also being written up as a paper. ICCV 2027 is the main target and IROS 2027 the alternative.

> **Status, 10 Nov 2026.** The method and its evaluation work on the simulator's own geometry, and the method beats a strong baseline on a held-out town. The current work makes everything run on geometry **estimated from the photo alone**. Gate G1 is on 20 Nov 2026. See [9. Current status and next steps](#9-current-status-and-next-steps).

## Contents

1. [What the project aims to do](#1-what-the-project-aims-to-do)
2. [How it works](#2-how-it-works)
3. [Data](#3-data)
4. [Technologies](#4-technologies)
5. [Repository layout](#5-repository-layout)
6. [How results are measured](#6-how-results-are-measured)
7. [Results so far](#7-results-so-far)
8. [Timeline of the work](#8-timeline-of-the-work)
9. [Current status and next steps](#9-current-status-and-next-steps)
10. [How to run things](#10-how-to-run-things)
11. [Working rules](#11-working-rules)
12. [What is not in this repository](#12-what-is-not-in-this-repository)

---

## 1. What the project aims to do

### The task

This is **single-image novel view synthesis**. The input is one photo plus a camera move:
- a turn of up to 25°;
- an orbit of 10–40° around a person or car;
- or a sideways step of 1–4 m, with some tilt and lift.

The output is the photo the moved camera would have taken. Moving the camera reveals surfaces the photo never showed, so part of every new view has to be invented.

### Why crowded streets are hard

Most single-image methods treat the scene as one picture. In a crowded street the most important content is the people and vehicles. They hide each other, and they change depth order when the camera moves. Generic methods blur them, merge neighbours into one blob or drop them. A person whose legs were behind a car has no legs once the car moves out of the way.

### Who would use it

- **Driving simulation and testing:** new viewpoints of real street scenes.
- **Training data:** the camera move is known exactly, so every generated view comes with labels for each person and car at no extra cost.

### The approach in one sentence

Lift the photo into a 3D scene where each person and vehicle is a separate object, render that scene at the new camera, and let a diffusion model refine the render. The diffusion model is conditioned on a set of tokens for each actor, placed where that actor lands in the new view. Before lifting, an **amodal completer** fills in the parts of people that are hidden. It is trained on ground truth that only a simulator can provide.

### How it differs from related work

| Family | Examples | Why it is not this project |
|---|---|---|
| Multi-view reconstruction | OmniRe, Street Gaussians, NeuRAD | Needs a full driving log (hundreds of posed frames, often LiDAR). It never has to invent, and cannot run on one photo |
| Video-diffusion view synthesis | ViewCrafter, StreetCrafter, FreeVS, GEN3C | Can invent, but inside one monolithic prior. Nothing addresses individual objects, and nothing records what was kept versus invented |
| Single-image scene view synthesis | GenWarp, Flash3D, ZeroNVS | Works on the whole scene and ignores objects. Not built for many actors hiding each other |
| Per-object tokens | Neural Assets (NeurIPS 2024) | Uses per-object tokens in an image diffusion model, but does not condition on a rendered view |

Our distinct ground has four parts:
- a single image as input;
- crowded scenes;
- amodal completion learned from a simulator;
- an evaluation that separates what a model kept from what it invented.

[related_work.md](related_work.md) has the full review.

### The four claims the paper needs to support

From [paper_outline.md](paper_outline.md):

- **C1, the method.** Per-actor tokens placed in the target view beat a ControlNet refiner trained on the same data, and a published baseline. The win should hold per actor, be largest on occluded people, and hold with geometry estimated from the photo.
- **C2, amodal completion.** The completer, trained in the simulator, recovers hidden people for any refiner.
- **C3, transfer.** It works on real street photos: qualitatively at least, and quantitatively if gate G4 passes.
- **C4, the evaluation protocol.** Scoring a diffusion view-synthesis model with one random seed understates uncertainty. The protocol here fixes that.

---

## 2. How it works

```mermaid
flowchart LR
    P["Source photo"] --> S["Scene parsing<br/>metric depth +<br/>panoptic segmentation"]
    S --> A["Amodal completer<br/>(people)"]
    A --> L["3D lift<br/>people: billboards<br/>vehicles: box meshes<br/>background: planes + points"]
    L --> R["Z-buffer render at the target camera<br/>coarse image, hole mask,<br/>labels, actor map"]
    M["Camera move"] --> R
    R --> F["Refiner on frozen Stable Diffusion 1.5<br/>ControlNet (baseline) or<br/>per-actor tokens (method)"]
    M --> F
    F --> V["Novel view"]
```

### 2.1 The geometry front-end: [pipeline2_carla_v2.py](pipeline2_carla_v2.py)

**Scene parsing (`SceneParser`).** The scene can come from two sources:
- **Estimated**, which is all a real photo allows. Depth Anything V2 Metric Outdoor (Small) gives metric depth. Mask2Former (Swin-S, Cityscapes panoptic) gives labels and instances.
- **Simulator ground truth**, for training and as an upper bound. CARLA provides depth, semantic labels, instance IDs and actor boxes.

**Depth calibration.** On CARLA images, the estimated depth comes out about 1.4× too far. The available corrections are:
- people as rulers, using their known body height;
- one global scale factor;
- the camera height;
- an edge filter that drops points straddling a depth jump (`--depth_edge_tau`);
- since 10 Nov 2026, a depth model fine-tuned on the training towns and cross-fitted by town (`--depth_crossfit`, [finetune_depth.py](finetune_depth.py)).

**3D proxies.**
- `PersonModule` turns each person into a billboard facing the camera, cut to the person's mask (or to the completed mask, if the completer ran).
- `VehicleModule` turns each vehicle into a 3D box mesh, textured from the photo.
- `BackgroundModule` builds the background: the road as a plane, buildings as vertical planes, the sky as a dome, and everything else as a point cloud lifted from depth.
- `SceneGraph` keeps the depth order.

**The coarse render (`CoarseRenderer`).** A vectorised NumPy z-buffer renderer draws the scene at the target camera. It outputs:
- a coarse RGB image;
- a **hole mask**: the pixels no source pixel reached;
- target-view labels;
- a map of which actor owns each pixel.

The same file also holds:
- the configuration (`Config`);
- `CameraMove`, which defines one sign convention for the whole codebase;
- the CARLA collector (`CARLACollector`);
- the dataset loader (`CARLADataset`), which also repairs older data.

### 2.2 Two refiners on frozen Stable Diffusion 1.5

Both refiners turn the coarse render into a photo-like view. Both keep the SD 1.5 VAE and UNet frozen and train only small added parts.

**The baseline: ControlNet** ([pipeline2_controlnet.py](pipeline2_controlnet.py)).
- A ControlNet branch reads the coarse render, the hole mask and the segmentation.
- A small `DeltaEncoder` maps the camera move into the cross-attention slots that normally hold the text prompt.
- A LoRA adapter lets the UNet's style shift toward CARLA's look.

**The method: SceneLift-C** ([pipeline2_compositional.py](pipeline2_compositional.py)).
- `AmodalAssetEncoder` encodes each person and vehicle once, from its source crop and pose, into a few tokens.
- `SceneComposer` builds the cross-attention sequence from:
  - a background token;
  - camera-move tokens;
  - each actor's tokens, tagged with where the actor lands in the new view and its depth rank.

  A small transformer lets the actors see each other before the UNet does.
- **Grounded tokens** are part of the current recipe. Cross-attention is masked by region, with 2×2 tokens per actor and up to 24 actors. Each actor's tokens therefore act only where that actor appears in the new view.
- The final recipe is `RECIPE=parity,GROUNDED=1`.
  - It runs on a larger backbone than the first runs: UNet LoRA rank 128, with the UNet's up-blocks unfrozen.
  - Its training settings match the baseline's: guidance, loss weighting, the known-region term, EMA, batch size and schedule. A win therefore comes from the conditioning, not from a different recipe.
- The file also holds ideas tried earlier, including cycle and equivariance losses and unpaired training on real photos. They are switched off in the final recipe.

### 2.3 The amodal front-end

When a car hides someone's legs, the person's billboard is cut to the visible pixels. When the camera moves until the car no longer covers the legs, nothing tells the refiner that legs belong there.

- **[amodal_completer.py](amodal_completer.py)** is a small U-Net.
  - **Input:** one person in a window sized from their depth. It sees the RGB, the visible mask, and `allowed`: the pixels where something nearer hides the person, or where the person runs off the frame.
  - **Output:** the person's whole mask and the colour of the hidden part. The billboard then spans the whole body.
  - **Invariant:** pixels are added only where `allowed`. With no camera move, the render is therefore identical to the uncompleted one.
  - **Training data:** simulator ground truth, plus synthetic occlusions of people who are fully visible.
- **[amodal_data.py](amodal_data.py)** defines the ground-truth format. For each actor, the same simulation frame is re-rendered with everything in front of that actor removed, from both cameras. No real dataset has this for a crowd.
- **[amodal_capture.py](amodal_capture.py)** is the collector for that data, and runs on the Windows CARLA machine. It has:
  - an occlusion-rich mode that places the camera to find hidden people;
  - walker skeletons;
  - a band check;
  - a report.

### 2.4 The evaluation layer: [pipeline2_provenance.py](pipeline2_provenance.py)

One evaluation code path scores both refiners and the external baselines on the same samples. [Section 6](#6-how-results-are-measured) explains the measures. It also offers:
- cross-view identity checks (`eval_identity`);
- novel views exported with free per-actor labels and COCO JSON (`export_views`);
- counterfactual edits (`edit_scene`: remove, duplicate or move an actor);
- a camera-sweep figure (`orbit`);
- a real-photo path (`real_photo`, `real_photo_figure`);
- the geometry diagnostic (`inspect_geometry`).

---

## 3. Data

**Simulator.** CARLA 0.9.16 runs on a local Windows desktop. Data is collected with `pipeline2_carla_v2.py collect` and `amodal_capture.py collect`.

**What one sample holds.** A sample is a (source, target) pair of 512×512 images at a 70° horizontal field of view. Each view has RGB, depth, semantic labels and instance IDs. A `camera.json` records the move and the sensor settings.

**Camera moves.** The source camera sits 2–5 m above a spawn point. The collector's standard profile samples the target from three move types:

| Move | Share | Range |
|---|---|---|
| In-place turn | 25% | turn ±25°, tilt down 0–20°, lift 0.5–4 m |
| Orbit around a person or car within 25 m | 50% | 10–40°, lift up to 3 m |
| Lateral step | 25% | 1–4 m sideways, lift up to 2 m |

**`carla_data_v4`** has 15,045 pairs, split by town so that no val or test scene is ever seen in training:

| Split | Towns | Pairs | Used for |
|---|---|---|---|
| Train | Town01, Town03, Town04, Town10HD | 12,973 | training |
| Val | Town02 | 792 | every decision |
| Test | Town05 | 1,280 | reported only, never used to choose anything |

**Other data and checks.**
- **`carla_data_amodal`** has 8,300 pairs with amodal ground truth.
- **A fresh test town is planned.** It will be an occlusion-rich capture of an unused town; Town13 and Town15 are the candidates. It will be frozen with [freeze_manifest.py](freeze_manifest.py) and read only by decision rules written beforehand. See [fresh_town_capture_plan.md](fresh_town_capture_plan.md).
- **Quality control:**
  - [check_geometry.py](check_geometry.py) warps each source view to the target with true depth, to test the geometry;
  - [carla_data_v4_quarantine.tsv](carla_data_v4_quarantine.tsv) lists the excluded samples;
  - data written before 23 Sep 2026 is repaired when loaded. It had sensors at mismatched fields of view and an old pitch convention.

---

## 4. Technologies

| Area | What is used |
|---|---|
| Language and core | Python 3, PyTorch, NumPy, OpenCV, trimesh |
| Diffusion | Hugging Face `diffusers`: Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) and ControlNet. `peft` for LoRA, `accelerate` |
| Perception models | Hugging Face `transformers`: Depth Anything V2 Metric Outdoor (Small; Large tried) and Mask2Former Swin on Cityscapes panoptic (Small; Large tried) |
| Simulator | CARLA 0.9.16 (Unreal Engine) through its Python API, with the traffic manager for crowds and traffic |
| Compute | ASU's Sol supercomputer: SLURM jobs on NVIDIA A100 80 GB GPUs, mamba environments. The `*.sbatch` files are the job scripts |
| External baseline | ViewCrafter in its own environment (Python 3.9, PyTorch 1.13, PyTorch3D 0.7.3) |
| Statistics | Paired bootstrap; per-actor bootstrap clustered by frame; Holm correction; seed-aware intervals |
| Reporting | `reportlab` for [results.pdf](results.pdf); `pptxgenjs` for the progress slides |
| Testing | Plain-Python test scripts that run on a laptop CPU, with the diffusion stack stubbed out; self-tests inside the main modules; a checker for the contracts between modules |

---

## 5. Repository layout

### Core code

| File | What it does |
|---|---|
| [pipeline2_carla_v2.py](pipeline2_carla_v2.py) | Config, camera moves, CARLA collection, the dataset, scene parsing, 3D proxies, the coarse renderer, depth calibration (about 5,900 lines) |
| [pipeline2_controlnet.py](pipeline2_controlnet.py) | The ControlNet refiner: training and inference (about 3,500 lines) |
| [pipeline2_compositional.py](pipeline2_compositional.py) | The method: actor tokens, `SceneComposer`, its trainer (about 5,500 lines) |
| [pipeline2_provenance.py](pipeline2_provenance.py) | Evaluation for every model: provenance, per-actor and hidden-part scores, seeds, comparisons, estimated geometry, the geometry diagnostic, external baselines, real photos (about 9,400 lines) |
| [amodal_completer.py](amodal_completer.py) | The person completer: model, training, validation |
| [amodal_data.py](amodal_data.py) | The amodal ground-truth format (NumPy and OpenCV only) |
| [amodal_capture.py](amodal_capture.py) | CARLA collection with amodal re-renders, occlusion-rich placement, walker skeletons, band check (runs on Windows) |
| [finetune_depth.py](finetune_depth.py) | Fine-tunes Depth Anything on the training towns, one model per held-out town plus one on all four |
| [viewcrafter_band.py](viewcrafter_band.py) | Runs ViewCrafter's video diffusion on our coarse renders, inside ViewCrafter's environment |
| [check_geometry.py](check_geometry.py) | Tests the dataset's geometry by warping with true depth |
| [freeze_manifest.py](freeze_manifest.py) | Freezes a collected dataset: every file's size and SHA-256, plus one fingerprint |
| [selfcall_check.py](selfcall_check.py) | Static check that every `self.method(...)` call has a target |
| [run_provenance_selftest.py](run_provenance_selftest.py) | Runs the evaluation self-test on a laptop without the diffusion stack |

### Job scripts for Sol

| Script | Job |
|---|---|
| [pipeline2_compositional.sbatch](pipeline2_compositional.sbatch) | Train the method (`RECIPE=parity,GROUNDED=1`; `AMODAL_LIFT=1` adds the completer) |
| [pipeline2_controlnet.sbatch](pipeline2_controlnet.sbatch) | Train the ControlNet baseline (`AMODAL_LIFT=1` adds the completer) |
| [pipeline2_provenance.sbatch](pipeline2_provenance.sbatch) | Evaluate: provenance, comparisons, seeds, estimated geometry and its calibrations. Its comments record the test-town plan |
| [pipeline2_amodal_lift.sbatch](pipeline2_amodal_lift.sbatch) | Train the completer; the oracle runs |
| [pipeline2_amodal_eval.sbatch](pipeline2_amodal_eval.sbatch) | Score hidden parts |
| [pipeline2_viewcrafter.sbatch](pipeline2_viewcrafter.sbatch) | The ViewCrafter baseline: export, generate, score, diagnose, real photo |
| [pipeline2_geometry_diag.sbatch](pipeline2_geometry_diag.sbatch) | Where the drop from estimated geometry comes from (partial oracles, calibrations, depth models) |
| [pipeline2_depth_finetune.sbatch](pipeline2_depth_finetune.sbatch) | The depth fine-tune as an array of five folds |
| [pipeline2_sweep.sbatch](pipeline2_sweep.sbatch) | Sweep of guidance and blending settings on val |
| [pipeline2_epsdiag.sbatch](pipeline2_epsdiag.sbatch) | Noise-prediction error by diffusion timestep |

### Tests

Each `test_*.py` runs as a script and prints PASS or FAIL per check:

| File | What it covers |
|---|---|
| [test_provenance_stats.py](test_provenance_stats.py) | The evaluation statistics, plus the job scripts run against a fake Sol |
| [test_geometry.py](test_geometry.py) | Geometry, calibrations, cross-fitting |
| [test_backends_smoke.py](test_backends_smoke.py) | How both refiners handle camera moves and labels: `DeltaEncoder`, `SceneComposer`, the conditioning image, actor assets |
| [test_compositional.py](test_compositional.py) | Fast NumPy-only checks of the method's code, run ahead of the expensive steps in a job |
| [test_parity_grounding.py](test_parity_grounding.py) | The settings that match the method's training to the baseline's, and grounded tokens |
| [test_actor_guidance.py](test_actor_guidance.py) | Actor-stream dropout and actor guidance |
| [test_training_fixes.py](test_training_fixes.py) | The 15 Oct fixes to the method's training (padded actor slots masked out, and others) |
| [test_amodal.py](test_amodal.py), [test_amodal_completer.py](test_amodal_completer.py), [test_amodal_capture.py](test_amodal_capture.py) | The amodal track: capture geometry and file format, the completer, the collector (on a fake CARLA world) |

### Plans, write-ups and results

| File | What it is |
|---|---|
| [new_weekly_plan.txt](new_weekly_plan.txt) | **The working record.** The paper plan week by week, the decision gates, each result as it arrived, and every decision rule written down before its result |
| [paper_outline.md](paper_outline.md) | Paper outline: claims and evidence, sections, figures, tables |
| [amodal_strategy.md](amodal_strategy.md) | The amodal track's strategy and declared rules |
| [related_work.md](related_work.md) | Related work, the novelty argument, baseline choices |
| [fresh_town_capture_plan.md](fresh_town_capture_plan.md) | Plan and protocol for the fresh test town |
| [results.pdf](results.pdf) | Results record, built from the job outputs by `report/build_results_pdf.py` |
| [report/](report/) | `report/inputs/` holds the logs and JSON outputs of each Sol job, one folder per job. `report/data/` holds derived files. The `report/*.py` scripts read them and print each declared reading |
| `weekly_plan.txt`, `result/`, `sol_code.tar.gz` | Earlier uploads from October 2026: the first plan, some training outputs and a code snapshot. Kept for history; superseded by the files above |

---

## 6. How results are measured

Most papers in this area report one PSNR over the whole image. This project measures more carefully, because the differences that matter are small and live in specific places.

**Splits.**
- Every decision is made on **val** (Town02).
- **Town05** is reported, never used to choose anything.
- The **fresh town** will be the final word.

**Provenance: where did each pixel come from?** The hole mask tells, for every pixel, whether the photo showed it or the model had to invent it. Each metric is computed against the coarse render as a do-nothing control:
- **KEPT**: model minus coarse render, on pixels the photo showed. Negative means the refiner damaged what it was given.
- **D-LIFT**: model minus coarse render, on revealed surfaces (PSNR). This is what the diffusion prior adds where geometry is silent.
- **P-LIFT**: the same comparison with a perceptual (VGG-feature) distance. On fully invented pixels, PSNR rewards a blurry average, so this is the tiebreaker.

**Per-actor scores.**
- Every person and vehicle is scored on its own pixels.
- Groups are reported separately: people, vehicles, and heavily occluded actors.
- Confidence intervals come from a bootstrap that resamples whole frames, since actors in one frame are not independent. A Holm correction covers the multiple rows.

**Hidden parts.**
- Amodal ground truth classifies each actor pixel as observed, occluded or unseen.
- The **strict** definition counts a pixel as hidden only when something nearer was in front of it. This leaves out a 1–2 px outline band that the ground-truth render draws around people.

**Seeds.**
- Each evaluation run uses one noise latent for every image, so changing the seed shifts the whole test set at once. On the whole image, the seed's standard deviation is 0.04–0.13 dB, against 0.01–0.03 dB per actor.
- Final numbers therefore use 3 seeds, merged (`merge_seeds`), with **seed-aware intervals**.

**Estimated versus true geometry.**
- `eval_all --geometry estimated` builds the model's scene from the photo. The true scene still decides which actors are scored, so the two runs pair actor for actor.
- `inspect_geometry` renders each val frame with partial oracles (true scale, true labels, true depth and others) to show where the loss comes from.

**Safety rails.**
- Every job first checks the contracts between modules (`check_contracts`, 35 contracts), so stale copies on Sol fail fast.
- Code sent to Sol is checked by MD5.

---

## 7. Results so far

All differences are in dB of PSNR unless stated, and brackets are 95% confidence intervals.
- "Method" means SceneLift-C with grounded tokens.
- "Completer" means the amodal front-end.
- Job numbers refer to Sol jobs whose outputs are under `report/inputs/`, or are recorded in `new_weekly_plan.txt`.

### 7.1 Main result: held-out Town05, simulator geometry, 3 seeds (27 Oct 2026)

This test covered 1,280 images and about 3,200 actors.

| Method minus ControlNet | Without completer | With completer |
|---|---|---|
| Per actor | +0.18 | +0.22 |
| People | +0.15 | +0.27 |
| Heavily occluded actors | +0.18 | +0.24 |
| Whole image (seed-aware) | +0.17 [−0.11, +0.46] | +0.09 [+0.01, +0.17] |

- Every per-actor interval excludes zero, even after adding the variation between seeds.
- Whole-image differences are small and dominated by the seed.

### 7.2 Hidden people and the amodal completer

**Town05, pooled PSNR on hidden person pixels.**

| | No completer | With completer |
|---|---|---|
| ControlNet | 13.75 | 15.61 |
| Method | 14.23 | 16.09 |

The completer adds about +1.9 dB to either refiner, and the method adds about +0.5 dB in either column. The two effects add up.

**Town05, strict hidden parts, per person.** The completer adds +0.91 [+0.13, +1.65] with ControlNet and +0.73 [+0.15, +1.30] with the method.

**Oracle ceilings (val, coarse render, job 66956254).**

| Hidden parts filled by | PSNR |
|---|---|
| Nothing | 12.67 |
| The completer | 15.19 |
| The true hidden mask | 15.18 |
| The true mask and true colours | 15.28 |

The completer is within about 0.1 dB of these oracles. What limits hidden people now is the billboard itself.

### 7.3 Against a published model: ViewCrafter, zero-shot (28 Oct 2026)

On 100 Town05 images and 3 seeds, ViewCrafter got the same coarse renders as our refiners.

| Method minus ViewCrafter | Difference |
|---|---|
| Per actor | +4.43 [+3.91, +4.96] |
| People | +5.05 |
| Whole image | +2.60 [+1.90, +3.29] |

A separate diagnostic (`diagnose_external`) checked that the comparison is aligned. Most of the gap comes from training on CARLA: ControlNet with the completer is also +4.25 per actor over ViewCrafter.

### 7.4 With geometry estimated from the photo (val; models still trained on true-geometry renders)

| Step | Job | Finding |
|---|---|---|
| No calibration | 66967277 | Estimated minus true geometry: −3.45 whole image, −5.1 to −5.3 per actor. Method minus ControlNet: +0.055 per actor, a tie on people |
| Where the loss comes from | 3801 | True scale would recover +1.29; true labels +0.19; the true *shape* of the depth +2.59 |
| People as rulers | 40438 | The gap to true geometry narrows to −3.00. Method minus ControlNet: +0.077 per actor, people +0.096 [+0.049, +0.143], about 40% of the lead with true geometry |
| The shape of the depth | 855731 | Smooth depth error is worth +1.20; edges and thin things (fences, poles, trees, people) +1.15 (people +3.5). An edge filter gains +0.11 [+0.05, +0.16]. Perfect depth would gain +2.97 over the ruler |
| Depth fine-tune | 920811 | See the table below |

**The depth fine-tune (job 920811, 10 Nov 2026).** Each model was scored on 200 frames from a town it never trained on, base model → fine-tuned. AbsRel is the mean relative depth error. Scale is the median of predicted ÷ true depth, so 1 is right.

| Model | Scored on | AbsRel | Scale |
|---|---|---|---|
| without Town01 | Town01 | 0.511 → 0.099 | 1.41 → 1.02 |
| without Town03 | Town03 | 0.473 → 0.105 | 1.36 → 0.93 |
| without Town04 | Town04 | 0.517 → 0.120 | 1.40 → 1.05 |
| without Town10HD | Town10HD | 0.338 → 0.216 | 1.20 → 0.85 |
| all four towns | val (Town02) | 0.568 → 0.081 | 1.44 → 1.00 |

Town10HD, the one high-detail map in training, gains least. Whether the fine-tuned depth replaces the ruler is decided by a rule written before the result, using image quality from the geometry diagnostic. That diagnostic is the next job.

### 7.5 Earlier milestones on val

- **ControlNet plateau.** After about 290 epochs it painted a generic street. This motivated the compositional backend.
- **10 Oct.** On a larger backbone, the method tied ControlNet.
- **19 Oct.** With matched training settings (the parity recipe), the method beat ControlNet by +0.13, and actor tokens beat their no-token ablation by +0.15.
- **23 Oct.** Grounded tokens won per actor by +0.23 and were the first to win on people (+0.20). They became the recipe.
- **21 Oct.** Carrying hidden appearance through the tokens failed (about −1.5 dB). It was replaced by the completer as a front-end.
- **26 Oct.** The fair 2×2 on val: the completer adds about +0.8 on hidden person parts to either refiner, and the method adds about +0.37 over ControlNet with or without it.

### 7.6 Real photos

One real street photo, from Auckland, was run with three camera moves. This is qualitative only, since there is no true view. The photo is not in this repository (see [section 12](#12-what-is-not-in-this-repository)).

---

## 8. Timeline of the work

| When | What happened |
|---|---|
| Up to Sep 2026 | Pipeline v1 to v2, aimed at crowded scenes. People and vehicles were added to training renders, along with true instance IDs, a vectorised renderer, a per-instance loss and a hole-mask fix. A from-scratch GAN refiner collapsed, which led to ControlNet on SD 1.5 |
| 23 Sep | Capture fixes: every sensor at the same 70° field of view, and one pitch convention. Older data is repaired when loaded |
| Late Sep – mid Oct | ControlNet plateaued, so the compositional backend was built. The larger-backbone tie came on 10 Oct and the parity recipe on 15 Oct |
| 19–23 Oct | Seed-averaged evaluation, frame-clustered bootstrap with Holm correction. Grounded tokens won |
| 21–26 Oct | The amodal completer as a front-end; the fair 2×2 with ControlNet plus completer |
| 27–28 Oct | Town05 test with 3 seeds; the shared-noise-latent finding; seed-aware intervals; the ViewCrafter baseline |
| 28–30 Oct | The paper plan (ICCV 2027 / IROS 2027), related work, progress report v8 (29 Oct), paper outline (30 Oct) |
| 29–31 Oct | Amodal oracles, the outline-band finding and the strict hidden-part metric; first estimated-geometry evaluation and the geometry diagnostic; the fresh-town capture plan and capture code |
| 1–10 Nov | Depth calibration with people as rulers, the edge filter, the depth-shape diagnostic, and the depth fine-tune cross-fitted by town |

---

## 9. Current status and next steps

**Next on Sol.**
- The geometry diagnostic with the fine-tuned depth. A rule written beforehand decides whether it replaces the ruler.
- The full evaluation with the edge filter.

**Week 3 (16–22 Nov).**
- Retrain the final pair on estimated-geometry renders: method plus completer, and ControlNet plus completer. This takes about 46 A100-hours.
- The code path that trains on estimated geometry is the next piece to build.

**Baselines.**
- Flash3D, trained on CARLA.
- GEN3C and GenWarp, zero-shot.
- A tokens-only variant in the style of Neural Assets.

**Amodal.**
- An occlusion-rich capture of the fresh town with walker skeletons, starting with a 50-frame pilot.
- Geometry-aware extent.
- Possibly 3D bodies instead of billboards, decided at G2.

**Real images.** A quantitative real set if gate G4 passes.

**Writing.**
- Introduction and related work are next.
- The thesis draft goes to the advisor on 21 Mar 2027.
- Paper submission: ICCV 2027 (about 5–8 Mar 2027) or IROS 2027 (1 Mar 2027).

**Decision gates.**

| Gate | Date | Question |
|---|---|---|
| G0 | Mon 2 Nov 2026 | With the advisor: venue, CVPR or not, thesis-freeze date |
| G1 | Fri 20 Nov | Is the drop from estimated geometry understood? Retrain on it or not; which depth model |
| G2 | Fri 4 Dec | Baselines chosen and training; real dataset chosen |
| G3 | Fri 18 Dec | Method frozen on val |
| G4 | Fri 15 Jan 2027 | Real-image results: quantitative, qualitative, or a stated limitation |
| G5 | Fri 29 Jan | Fresh-town results; ICCV or IROS; final framing |
| G6 | Fri 19 Feb | Full draft read by the advisor: submit in March, or move to NeurIPS (May) |

---

## 10. How to run things

### On a laptop: tests, no GPU

```bash
python pipeline2_provenance.py selftest   # needs diffusers, accelerate and peft
python run_provenance_selftest.py         # the same self-test with those three stubbed
python finetune_depth.py selftest         # needs torch and transformers
python amodal_capture.py selftest
python test_geometry.py                   # every test_*.py runs as a script
```

Some tests import `torchvision` or the diffusion stack. On a machine without them, stub those modules the way `run_provenance_selftest.py` does.

### On Sol

Code goes to `/scratch/vshonnav/deepcamera`. After copying, check it with `md5sum -c`.

**Train the method and the baseline, both with the completer:**

```bash
sbatch --export=ALL,RECIPE=parity,GROUNDED=1,AMODAL_LIFT=1 pipeline2_compositional.sbatch
sbatch --export=ALL,AMODAL_LIFT=1 pipeline2_controlnet.sbatch
```

**Evaluate on val with estimated geometry and the ruler calibration.** The backend names are in the script's header.

```bash
sbatch --export=ALL,SPLIT=val,GEOMETRY=estimated,DEPTH_RULER=2.033,DEPTH_SCALE=1.327,FIGURES=0,SWEEP=0,GALLERY=0,METHOD=...,BACKENDS="..." pipeline2_provenance.sbatch
```

**Run the depth fine-tune, then the geometry diagnostic with it.**

```bash
sbatch pipeline2_depth_finetune.sbatch
sbatch --export=ALL,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEFAULT=0 pipeline2_geometry_diag.sbatch
```

### On the Windows CARLA machine

```bash
python pipeline2_carla_v2.py collect --carla_host localhost --carla_port 2000 --output_dir ./carla_data
python amodal_capture.py collect --output_dir ./carla_data_fresh_pilot --town <town> --num_samples 50 --num_npc_walkers 300 --weather random --occlusion_rich
```

### Rebuild the results record

```bash
python report/build_results_pdf.py results.pdf   # needs reportlab
```

---

## 11. Working rules

- **Decisions on val only.** Town05 is reported but never used to choose anything; the fresh town is the final word.
- **Rules before results.**
  - Every decision rule is written into `new_weekly_plan.txt` before its result exists.
  - Amendments are dated and also made before the result.
  - For the fresh town, only counts may be looked at before its declared plan runs.
- **The 1 dB rule.** Retrain on estimated geometry only after every fix worth more than 1 dB is in. Otherwise the refiner learns errors that could have been removed.
- **Cross-fitting.** Anything fitted on the training towns gives each training frame predictions only from a model that never saw that frame's town.
- **Archive, don't retype.** Each Sol job's logs and JSON go into `report/inputs/<job>/`, and scripts read them.
- **Fail fast on Sol.** Jobs check the contracts between modules at start, and code copies are checked by MD5.

---

## 12. What is not in this repository

- **Datasets** (`carla_data_v4`, `carla_data_amodal`), **checkpoints** and **fine-tuned weights**. These live on Sol under `/scratch/vshonnav/deepcamera`.
- **`real_photos/`**: a real street photo with identifiable people, for research use only.
- **`SceneLift_Progress_Report_v8.pptx`**: the 29 Oct progress deck, left out because one slide shows that photo.
- Python caches and macOS metadata (see [.gitignore](.gitignore)).
