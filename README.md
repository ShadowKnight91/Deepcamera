# SceneLift: new views of crowded streets from a single photo

SceneLift (code name **Deepcamera**) takes **one photo of a street full of people and vehicles** and renders the scene **from a different camera position**. In the new view, every person and car should keep its identity and place, and people partly hidden behind cars should come back whole.

It is the MS thesis of Vishnu Honnavalli (Computer Science, Arizona State University). The chair is Hua Wei; the committee members are Aviral Shrivastava and Yezhou Yang. The work is also being written up as a paper. ICCV 2027 is the main target and IROS 2027 the alternative.

> **18 Nov:** The main claim now holds on geometry estimated from the photo. Retrained on the fine-tuned estimators, the method leads ControlNet + completer by +0.26 dB per actor and +0.26 on people. Before, it was a tie on people; on the simulator's geometry the lead is +0.26 / +0.31. Estimated geometry costs both models about 2.9 dB per actor. R1 also beats a Neural-Assets-style baseline by +0.20 dB per actor and +0.25 on the whole image. The method is frozen; baselines and real data come next. See section 9.
>
> **16 Nov:** SPRINT 3 made R1, actor-focused training without the layers, the recipe. It leads ControlNet + completer by +0.26 dB per actor and +0.31 on people. With the simulator's instances on estimated depth, the lead on people comes back to +0.12 dB (from a tie). The amodal track is frozen, and its failed in-method pieces are deleted. SPRINT 4's segmenter fine-tune passed its gate: person recall on val went from 0.50 to 0.78. People as 3D bodies from a pretrained body-mesh model (idea 1) is dropped, because that model found fewer people than the segmenter. A Neural-Assets-style baseline joins SPRINT 4 as a third run. See section 9.
>
> **Status, 15 Nov 2026.** The method and its evaluation work on the simulator's own geometry, and the method beats a strong baseline on a held-out town. On geometry estimated from the photo, its lead shrinks to a tie on people. SPRINT 2 (14 Nov) put amodal completion **inside** the method (person layers plus a who-hides-whom head) and added reveal edits scored against ground truth, plus a real-people and real-stereo path. Its best fine-tune leads ControlNet + completer by +0.30 dB per actor and +0.32 on people on val, up from +0.22 / +0.24. That gain comes from the actor-focused training; the layers and the head add nothing measurable yet. The 2× actor pass failed its rule and was deleted. A completer trained 30% on real people keeps its simulator score and doubles its score on real people. See [9. Current status and next steps](#9-current-status-and-next-steps).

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
- since 10 Nov 2026, a depth model fine-tuned on the training towns and cross-fitted by town (`--depth_crossfit`, [finetune_depth.py](finetune_depth.py));
- since 16 Nov 2026, the same for the segmenter (`--seg_crossfit`, [finetune_seg.py](finetune_seg.py)). Its folds are trained (job 1650217): on val, person recall rose from 0.50 to 0.78 and precision from 0.48 to 0.75.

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
- `AmodalAssetEncoder` encodes each person and vehicle once, from its source crop and pose, into a small grid of tokens.
- `SceneComposer` builds the cross-attention sequence from:
  - a background token;
  - camera-move tokens;
  - each actor's tokens, tagged with where the actor lands in the new view and its depth rank.

  A small transformer lets the actors see each other before the UNet does.
- **Grounded tokens** are part of the current recipe. Cross-attention is masked by region, with 2×2 tokens per actor and up to 24 actors. Each actor's tokens therefore act only where that actor appears in the new view.
- The final recipe is `RECIPE=parity,GROUNDED=1`.
  - It runs on a larger backbone than the first runs: UNet LoRA rank 128, with the UNet's up-blocks unfrozen.
  - Its training settings match the baseline's: guidance, loss weighting, the known-region term, EMA, batch size and schedule. A win therefore comes from the conditioning, not from a different recipe.
- **Switches added on 14 Nov, none trained yet** (all method-only: they use the actors, which the baseline does not have):
  - `TOK_GRID=4`: a 4×4 token grid per actor instead of 2×2.
  - `ACTOR_CROP=whole`: the encoder sees the whole actor, with the completer's texture where the photo hid it, lined up with the whole-body box its tokens are grounded on. This is the amodal completion inside the method's own tokens: a hidden part can reach the image through them even where the coarse render's depth test lost it.
  - `ACTOR_WEIGHT=2`: the training loss counts the latent cells of actors three times.
  - `ACTOR_BLANK=30`: on 30% of training rows one actor's box is blanked in the render, so that actor has to be drawn from its tokens.
- **Amodal inside the method was tried in SPRINT 2 and deleted on 16 Nov.**
  - What was tried: person layers as six extra ControlNet channels (`AMODAL_LAYERS`), and a who-hides-whom head predicting each actor's visible mask (`W_VIS`).
  - Result: together they added +0.01 dB on people, and the head's masks were half as good as the coarse render's own instance map.
  - Commit `ab579f5` still has the code. Setting either switch is now refused.
- `INIT_FROM=<checkpoint or folder>`: a new run from a trained checkpoint's EMA weights. Inputs that grew (whole-actor crops, a 4×4 token grid) start at zero, so the run starts exactly where the checkpoint was. A folder means its latest checkpoint.
  - It refuses a checkpoint trained on another geometry or front-end.
- Ideas tried earlier and never part of the recipe were removed from the code on 14 Nov: the cycle and equivariance losses, unpaired training on real photos, the pixel-space losses, and the first amodal attempt through the tokens. The code as it was is in `_archive/2026-11-14/code_before_cleanup`.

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
- **Real people behind pasted occluders** (14 Nov): `amodal_completer.py prepare_real` finds people standing whole in any folder of street photos with the scene's own estimators. `train --real_people --real_frac` then hides part of each behind a pasted occluder, mixed with the simulator (0.3) or alone (1, the control). This measures what the simulator's natural occlusions buy over pasted ones.

### 2.4 The evaluation layer: [pipeline2_provenance.py](pipeline2_provenance.py)

One evaluation code path scores both refiners and the external baselines on the same samples. [Section 6](#6-how-results-are-measured) explains the measures. It also offers:
- cross-view identity checks (`eval_identity`);
- novel views exported with free per-actor labels and COCO JSON (`export_views`);
- counterfactual edits (`edit_scene`: remove, duplicate or move an actor);
- a camera-sweep figure (`orbit`);
- a real-photo path (`real_photo`, `real_photos`, `real_photo_figure`);
- the geometry diagnostic (`inspect_geometry`);
- **reveal edits** (`eval_amodal --reveal`, 14 Nov): remove the actors that hide a person in the new view, regenerate with the same seed, and score the revealed part against the simulator's occluder-free re-render;
- **real stereo pairs** (`real_stereo`): each left photo moved one baseline right and scored against the right photo.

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
- **The fresh test town is collected and frozen (12 Nov 2026).** It is an occlusion-rich capture of Town15, a town no model has seen: 2,447 frames from 194 camera positions, 1,550 people at least 20% hidden (Town05 has 41), walker skeletons in every frame. [freeze_manifest.py](freeze_manifest.py) froze it as `manifest_fresh.json`. Nobody has looked at its images, and the code refuses to score it (`--split fresh`) until the final evaluation is declared. See [fresh_town_capture_plan.md](fresh_town_capture_plan.md), section 8.7.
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
| [finetune_seg.py](finetune_seg.py) | The same for the panoptic segmenter (16 Nov): labels and instances, scored on instance recall |
| [viewcrafter_band.py](viewcrafter_band.py) | Runs ViewCrafter's video diffusion on our coarse renders, inside ViewCrafter's environment |
| [gen3c_band.py](gen3c_band.py) | Runs GEN3C's video model on our coarse renders and hole masks, inside GEN3C's environment |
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
| [pipeline2_cut_check.sbatch](pipeline2_cut_check.sbatch) | Coarse-only check of the vehicle-proxy cut under the retrain's geometry, with the trained completer |
| [pipeline2_amodal_eval.sbatch](pipeline2_amodal_eval.sbatch) | Score hidden parts. `SILHOUETTE=1` adds silhouette and hidden-limb recall; `GEOMETRY=estimated` lifts from the estimators; `SPLIT=fresh` runs only as the declared final evaluation |
| [pipeline2_viewcrafter.sbatch](pipeline2_viewcrafter.sbatch) | The ViewCrafter baseline: export, generate, score, diagnose, real photo |
| [pipeline2_real_photos.sbatch](pipeline2_real_photos.sbatch) | The real-photo batch: every photograph in `real_photos/` (less the files in [real_photos_exclude.txt](real_photos_exclude.txt)) through the declared moves and the zero move, for each model |
| [pipeline2_geometry_diag.sbatch](pipeline2_geometry_diag.sbatch) | Where the drop from estimated geometry comes from (partial oracles, calibrations, depth models) |
| [pipeline2_depth_finetune.sbatch](pipeline2_depth_finetune.sbatch) | An estimator fine-tune as an array of five folds: depth (default) or the segmenter (`ESTIMATOR=seg`) |
| [pipeline2_estgeo_precompute.sbatch](pipeline2_estgeo_precompute.sbatch) | Run the estimators on every source photo and cache the maps, before a retrain on estimated geometry (`GEOMETRY=estimated` in the two training scripts) |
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
| [docs/](docs/) | The thesis proposal (`.docx`/`.pdf`, rebuilt by `docs/finish_proposal.py`), the progress decks v5–v7, the novelty matrix and the related-work sheet |
| `_archive/` | Retired code, backups and outputs (git-ignored). `_archive/2026-11-14/` holds the code before the 14 Nov cleanup and the old root files |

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
- Every job first checks the contracts between modules (`check_contracts`, 46 contracts), so stale copies on Sol fail fast.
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

The completer is within about 0.1 dB of these oracles. That was first read as "the flat billboard is the limit".

**What actually covers the hidden part (12 Nov, val, 400 frames, coarse render with the oracle).** Only 29% of the strictly hidden pixels a move uncovers show the completion. On 29% the coarse render draws the vehicle's stand-in box mesh, and on 25% the person's own visible pixels, spread by the 2 px splat. Under a tenth are lost to anything a 3D body could fix. Scored without the vehicle meshes, the oracle's silhouette recall on hidden parts rises from 47% to 73% (the real photo: 84%) and its pooled PSNR from 15.9 to 17.6 dB; people's visible parts also gain +0.55 dB. The meshes are worth 0.45 dB on vehicles' unseen sides, so the fix is to cut them where the photo saw past the car, not to drop them. Details: [amodal_strategy.md](amodal_strategy.md), F2.

**The vehicle-proxy cut (12 Nov, all of val, coarse render).** `Config.proxy_carve` leaves out every point of a vehicle's mesh that the source photo saw past. It is off by default.

| Cut minus no cut, per actor | Ground-truth geometry | Estimated geometry (base depth, ruler) |
|---|---|---|
| People's visible parts | +0.47 [+0.36, +0.59] dB | −0.03 [−0.07, +0.00] |
| Vehicles' visible parts | +0.42 [+0.34, +0.50] | −0.04 [−0.07, −0.01] |
| Vehicles' unseen sides | −0.02 [−0.07, +0.04] | −0.11 [−0.17, −0.07] |

On ground-truth geometry the cut passes its declared reading. On the estimated geometry that could be tried without Sol it does nothing, so it stays off for the estimated-geometry pair. For hidden people the oracle's silhouette recall rises from 55% to 60%; the box's far corners still cover 16% of the hidden pixels. Whether the cut helps under the fine-tuned depth is open: `pipeline2_cut_check.sbatch` measures it.

**New hidden-part metrics (12 Nov).** `eval_amodal --silhouette` asks whether a body is drawn at all: the share of a hidden part that a panoptic segmenter calls a person, and, with walker skeletons, how many hidden limbs are found. `--geometry estimated` scores hidden parts from estimated geometry.

**First refined results with them (13 Nov, job 1165630; val, true geometry, 1 seed, 166 people).**

| Val, strict hidden person parts, refined image | Silhouette recall | PSNR | Per person, minus plain ControlNet (PSNR) |
|---|---|---|---|
| ControlNet | 48.0% | 12.74 | |
| ControlNet + completer | 56.0% | 14.82 | +1.25 [+0.86, +1.68] |
| Method | 53.0% | 13.55 | +0.25 [−0.13, +0.61] |
| Method + completer | 61.7% | 15.49 | +1.50 [+1.03, +2.01] |
| The real photo | 84.7% | | |

The full method against plain ControlNet is the row where every measure clears zero: +1.50 dB, +2.00 dB low-frequency PSNR and +8.5 points of silhouette recall per person. The method alone, without the completer, is not significantly ahead on hidden parts. Hidden parts under estimated geometry are not measured yet.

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
| Both refiners retrained on estimated renders | 1245543, 1245309 (13 Nov) | Method minus ControlNet, both retrained: +0.068 per actor [+0.014, +0.119], whole image +0.089 [+0.025, +0.155], people +0.047 [−0.031, +0.124], a tie. Retraining recovers +0.17 per actor, under the 0.3 declared as "the refiner cannot learn the geometry's errors away". Estimated minus true geometry, models trained on true geometry: −1.7 whole image, −3.0 to −3.1 per actor, −4.1 to −4.2 on people. On true geometry the retrained models sit 2.5 to 2.7 per actor below their twins |
| Hidden parts under estimated geometry | 1245552 (13 Nov) | The completer's gain per hidden person shrinks from +1.25 to +0.24 [+0.04, +0.44]. Its completion reaches 0.7% of the hidden pixels (21% with true geometry). Silhouette recall is 26–33% for every model (48–62% with true geometry) |

So under estimated geometry the actors are the problem: people lose 4 dB, the method's lead on people is a tie, and the amodal front-end is all but switched off. The next check is the labels oracle (`EST_LABELS=gt`: estimated depth with the simulator's labels and instances), which says how much of that is the segmenter's missed people.

**The depth fine-tune (job 920811, 10 Nov 2026).** Each model was scored on 200 frames from a town it never trained on, base model → fine-tuned. AbsRel is the mean relative depth error. Scale is the median of predicted ÷ true depth, so 1 is right.

| Model | Scored on | AbsRel | Scale |
|---|---|---|---|
| without Town01 | Town01 | 0.511 → 0.099 | 1.41 → 1.02 |
| without Town03 | Town03 | 0.473 → 0.105 | 1.36 → 0.93 |
| without Town04 | Town04 | 0.517 → 0.120 | 1.40 → 1.05 |
| without Town10HD | Town10HD | 0.338 → 0.216 | 1.20 → 0.85 |
| all four towns | val (Town02) | 0.568 → 0.081 | 1.44 → 1.00 |

Town10HD, the one high-detail map in training, gains least.

**The fine-tuned depth in the geometry diagnostic (job 938367, read 11 Nov 2026 by the rule written before it).** Coarse renders, 200 val frames, paired with job 855731.

| Reading | Result |
|---|---|
| Fine-tuned depth minus the off-the-shelf ruler | +1.29 [+1.12, +1.46]; people +1.26 [+0.97, +1.59]. It replaces the ruler |
| Edge filter on top, best at 0.02 | +0.12 [+0.05, +0.19] |
| Left to true depth | 1.68 [1.51, 1.85], down from 2.97. No single part reaches 1 dB |

So the retrain uses the cross-fitted fine-tuned depth, the global factor 0.965 and the edge filter at 0.02. People are still 3 to 4 dB below their true-depth render, and the segmenter still finds only 57% of them.

### 7.5 Earlier milestones on val

- **ControlNet plateau.** After about 290 epochs it painted a generic street. This motivated the compositional backend.
- **10 Oct.** On a larger backbone, the method tied ControlNet.
- **19 Oct.** With matched training settings (the parity recipe), the method beat ControlNet by +0.13, and actor tokens beat their no-token ablation by +0.15.
- **23 Oct.** Grounded tokens won per actor by +0.23 and were the first to win on people (+0.20). They became the recipe.
- **21 Oct.** Carrying hidden appearance through the tokens failed (about −1.5 dB). It was replaced by the completer as a front-end.
- **26 Oct.** The fair 2×2 on val: the completer adds about +0.8 on hidden person parts to either refiner, and the method adds about +0.37 over ControlNet with or without it.

### 7.6 Real photos

- **The autoencoder limits people (14 Nov, this PC, 46 photos, no refiner needed).** At a still camera the coarse render hands every refiner a 33.5 dB copy of a person; the frozen SD 1.5 autoencoder alone brings it to 19.5 dB. At twice the resolution it keeps 26.0 dB: +6.47 dB [+6.26, +6.68] on people, every photo at least +4.0. By the rule declared on 13 Nov this builds the 2× actor pass.
- **The 2× actor pass does not turn that headroom into accuracy (15 Nov, this PC, 200 val frames, 390 people).** Per person, the pass minus no pass: PSNR −0.02 [−0.17, +0.13] for the method and +0.09 [−0.04, +0.23] for ControlNet. LPIPS falls 0.66 → 0.58 for both, with 85% of people improving. The people come out sharper but not more correct, and the method's lead over ControlNet does not move. By the declared rule (≥ +0.5 dB on people) it is not adopted, and it was deleted from the code the same day. What limits a person's PSNR is what the refiner knows about that person, not the autoencoder's resolution.
- **28 Oct.** One real street photo, from Auckland, was run with three camera moves. Qualitative only, since there is no true view.
- **13 Nov: a set of 46 photographs.** 52 files were collected; six are left out for provenance only (one AI-generated image, one duplicate, four screen captures; [real_photos_exclude.txt](real_photos_exclude.txt)). `real_photos` runs every photo through five declared moves and the zero move. It scores each model on how much of its input it kept, and on how well it hands the photo back when the camera does not move, beside the frozen autoencoder's own ceiling at one and two times the resolution. Not run on Sol yet; the declared reading is in `new_weekly_plan.txt`, Week 4 D.
- **A bug found and fixed on 13 Nov.** Since 1 Nov the real-photo path had lifted photos at the depth model's own scale: the camera-height option did nothing and no depth edge was filtered. Any Queen St view made after 1 Nov is from uncalibrated geometry.
- **A photo's scale now.** People as rulers (1.7 m) first, then the camera height (1.5 m), then a fixed factor (×0.6). On the 46 photos: 19 by rulers, 6 by camera height, 21 by the factor (dense crowds hide every pair of feet and the ground). The base depth model reads these photos about 1.7× too far. Where both could be read, the ruler and a hand-held camera agree (Queen St: 14 rulers, the ground then 1.40 m below the camera).
- **What the estimators find.** 13.5 people per photo (median); 26 photos show ten or more, 4 none. The median person is about 41 px tall on the 512-px canvas, five latent cells.
- **Vehicle proxies on photos.** On photos full of traffic the segmenter merges neighbouring cars, and the merged box paints a flat slab over the cars behind it even when the camera does not move. The vehicle-proxy cut of 12 Nov is therefore on for photos: at the zero move the coarse render moves toward the photo by +1.28 dB [+0.81, +1.81] on every covered pixel and +1.94 on vehicle pixels. Vehicle pixels are still only 16.8 dB from the photo there (people: 33.5 dB), so a tighter rule is the next front-end item.

The photos are not in this repository (see [section 12](#12-what-is-not-in-this-repository)).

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
| 3–12 Nov | The fresh test town: an occlusion-rich capture of Town15 with walker skeletons, 2,447 frames in 63.8 h, capped at 30 frames per camera position, frozen on 12 Nov |
| 11–12 Nov | Training on estimated geometry (code, then ControlNet's retrain on Sol); silhouette and hidden-limb recall; hidden parts from estimated geometry; the finding that the vehicle proxy mesh and the splat, not the flat billboard, cover most of a hidden body part; the vehicle-proxy cut, which helps on ground-truth geometry only |
| 13 Nov | The retrained pair evaluated on both geometries, with hidden parts: the lead holds per actor at a third of its size and ties on people; the amodal gain does not survive estimated geometry. The labels oracle. The real-photo batch (46 photos), with the real-photo calibration fixed |
| 14 Nov | Cleanup: the trainer went from 5,492 to about 3,750 lines, its job script from 1,031 to about 400, and old backups and outputs moved to `_archive/`. Four method-only switches built for the next training runs (token grid, whole-actor crops, actor loss weight, actor blanking) |
| 14 Nov | The two code trees synced into `C:\DeepCamera` (the only working tree from now on; old root files to `docs/` and `_archive/`). SPRINT 2: person layers and the who-hides-whom head inside the method, `--init_from` fine-tunes, reveal edits, the 2× actor pass (the autoencoder rows: +6.5 dB for people at 2×), real people with pasted occluders and real stereo pairs. Local sampling: diffusers on the PC, SD 1.5 cached, a trainer smoke run passes on the 4080 |
| 15 Nov | SPRINT 2 read. The actor-focused fine-tune (F2) leads ControlNet + completer by +0.30 per actor and +0.32 on people; the layers and the who-hides-whom head add nothing measurable yet. The actor pass failed its rule and was deleted. `best.pt` is not the paper's epoch-100 model. The Mall dataset gives real people; a 30% real-people completer becomes the front-end at the freeze. SPRINT 3 declared |

---

## 9. Current status and next steps

**Done on Sol.**
- The estimators' maps are precomputed for every source photo.
- Both refiners are retrained on estimated-geometry renders, each with the completer: ControlNet (job 1002228) and the method (job 1000356).
- The retrained pair is evaluated on val on both geometries (jobs 1245309 and 1245543), with hidden parts (job 1245552). See [7.4](#74-with-geometry-estimated-from-the-photo-val-models-still-trained-on-true-geometry-renders).
- Hidden parts of the four existing models on val, with the silhouette rows (job 1165630), and the trained completer's coarse check (job 1165632).

**SPRINT 2 results (15 Nov; details in `new_weekly_plan.txt`, SPRINT 2).**
- **The three fine-tunes** (val, all 792 frames, 1 seed; F0 the control, F1 amodal inside the method, F2 = F1 plus the actor-focused training; each 25 epochs from the method's epoch-75 checkpoint):

  | Per actor, PSNR (dB) | Per actor | People |
  |---|---|---|
  | F1 minus F0 | +0.01 [−0.03, +0.05] | −0.02 [−0.06, +0.02] |
  | F2 minus F0 | +0.09 [+0.05, +0.12] | +0.08 [+0.04, +0.12] |
  | F0 minus ControlNet + completer | +0.22 [+0.17, +0.26] | +0.24 [+0.20, +0.29] |
  | F2 minus ControlNet + completer | **+0.30 [+0.25, +0.35]** | **+0.32 [+0.28, +0.37]** |

  - Nothing reaches the recipe bar (+0.3 dB over F0). F2 is the best model so far. Its gain comes from the actor-focused training: F1, which has the layers, the who-hides-whom head and the 4×4 whole-actor tokens, ties F0.
  - The who-hides-whom head's visible masks reach IoU 0.28 against the truth, while the coarse render's own instance map reaches 0.59.
  - On strict hidden person parts, F0 beats ControlNet + completer by +0.36 [+0.09, +0.64]. F1 and F2 add +0.14 and +0.07 over F0, neither significant.
  - On reveal edits, F0 beats ControlNet + completer by +0.34 [+0.02, +0.66].
  - Whole-image PSNR ties in every pair.
- **The completers** (idea 3, Mall people with pasted occluders):
  - The simulator-only completer wins on Town02's natural occlusions (IoU 0.69 vs 0.40), and the real-only one wins on real people (0.63 vs 0.32). So "why a simulator" is not supported as declared: each wins its own domain.
  - The 30% mix keeps Town02 (0.675) and real people (0.630), so by its rule it becomes the front-end at the freeze.
- **Local checks** (`report/inputs/local_1115_sprint2/`): the actor pass is not adopted and was deleted on 15 Nov (see 7.6). Reveal edits work for both refiners.
- **`best.pt` is not the paper's model.** Every reported val and test number is epoch 100, the eval jobs' default.
  - On the same val frames, `best.pt` minus epoch 100 on people is −0.30 dB for the method (epoch 75) and −0.12 for ControlNet (epoch 85).
  - For local work matching the paper, copy `checkpoint_epoch0100.pt` instead.
  - `INIT_FROM=<dir>` now takes the folder's latest checkpoint.

**SPRINT 3 results (16 Nov; details in `new_weekly_plan.txt`, SPRINT 3).**
- **The recipe is R1**: grounded 4×4 whole-actor tokens and actor-focused training (actor cells 3×, 30% of rows blanked), with the completer front-end and without the layers or the who-hides-whom head.
  - It leads ControlNet + completer on val by +0.26 [+0.21, +0.31] per actor, +0.31 [+0.27, +0.35] on people, and +0.32 [+0.01, +0.64] on strict hidden person parts.
  - Putting the layers and the head back (F2) adds +0.05 per actor, mostly on vehicles, +0.01 on people and +0.11 on hidden parts (not significant). By the declared rule they go.
  - Twice the actor-focused training (R2) adds nothing.
- **The labels oracle** (estimated depth, the simulator's instances):
  - The method's lead on people comes back, from +0.05 (a tie) to +0.12 [+0.04, +0.20]. Instances are the lever for the per-actor lead.
  - The completer still reaches only 3.4% of hidden pixels (21% on true geometry). Its depth test is what estimated depth breaks.
- Stereo pairs for idea 3 still need a dataset only you can register for (Cityscapes has them).

**The amodal track is frozen (16 Nov).**
- Every attempt to put amodal inside the method lost: the token route in October, then the person layers and the who-hides-whom head. Both are deleted; commit `ab579f5` still has the last two.
- What stays, unchanged, is the completer front-end, the amodal data, and the hidden-part and reveal evaluations. They support one analysis section of the paper and a thesis chapter.

**SPRINT 4 results (18 Nov; numbers and readings in `new_weekly_plan.txt`, SPRINT 4).** Its goal was better instances under estimated geometry.
- `finetune_seg.py` fine-tuned the panoptic segmenter on the training towns, cross-fitted by town like the depth model (job 1650217). On val, person recall rose from 0.50 to 0.78. `SEG_CROSSFIT=<dir>` reaches the estimator cache, both trainers and every estimated-geometry evaluation.
- The pair retrained on both fine-tuned estimators (the method on R1's recipe) leads by +0.26 dB per actor [+0.20, +0.32] and +0.26 on people [+0.17, +0.34]. Before, it was a tie on people; on the simulator's geometry, R1 leads by +0.26 / +0.31. **The main claim holds without the simulator's geometry**, and the recipe is frozen for the fresh-town runs.
- Estimated geometry costs both models about 2.9 dB per actor (3.8 on people): the method goes from 18.76 to 15.90 dB, and ControlNet + completer from 18.50 to 15.64. On estimated depth, hidden person parts are a tie, because the completer paints only 2.2% of them.
- The Neural-Assets-style baseline has per-object tokens and none of grounding, the depth rank or actor-to-actor attention (`COMPOSER_DEPTH=0`). R1 beats it by +0.20 dB per actor, +0.19 on people and +0.25 on the whole image. Per-object tokens alone lose 0.18 dB on the whole image against ControlNet + completer.

**Next (18 Nov; commands in `new_weekly_plan.txt`, NEXT).** G2 (4 Dec) is the critical path.
- CPU-only compares on Sol: the headline pairs with the new crowd-density strata (`compare` now splits actors by how many are scored in their frame), and the cost of estimated geometry with intervals.
- Baselines: Flash3D trained on CARLA and GEN3C zero-shot, after the downloads are approved.
- Decide the front-end at the freeze. The 15 Nov rule says the mixed completer goes in; the estimated-geometry pair has the simulator-only one. The real-photo batch waits on this. A local pre-check (19 Nov) found the completer's depth test is not what fails on estimated geometry. Estimated masks and depth each roughly halve what the completer fills (70% on the simulator, 18% on estimates), so an ordinal depth test adds only 2 points.
- Choose the real dataset (G2).

**Baselines.**
- Flash3D, trained on CARLA: the adapter is built and tested (`flash3d_carla.py`, 19 Nov). It runs in Flash3D's own environment on Sol, and reads a manifest of poses and intrinsics written by this project's code. UniDepth is pinned to `bebc4b2` (its 2024 code, which matches Flash3D's torch 2.2). The adapter adds three things Flash3D lacks: a "carla" case in its validation (without it the run stops at step 0), a save after the last epoch, and losses and val scores on stdout. It also works around two start-up failures seen on Sol on 20 Nov. It supplies empty values for the Neptune account file that Flash3D's logger imports, which its repository leaves out (Neptune logging is off). It passes Flash3D's configs folder to Hydra by absolute path, because Hydra reads a relative path as a Python package once `train.py` is imported. The CARLA run (`run1`, 15 epochs) finished on 20 Nov. Its `export` mode renders any checkpoint's target views for an `export_band` manifest, which `eval_all --external_dir` then scores like ViewCrafter's. With `export_band --size 512 512`, that manifest covers the whole frame. On CARLA val (21 Nov) the trained Flash3D beats our method on PSNR (people −0.27 dB) and loses on the perceptual distance (uncalibrated VGG so far). Its `export_pairs` mode renders the same model on `real_stereo`'s real pairs: each photo at the focal length Flash3D trained with (192 × 352 for nuScenes), the target camera written at that size for `real_stereo --external_dirs` to place and score beside our models.
- nuScenes, the real dataset chosen at G2 (20 Nov). `nuscenes_pairs.py prep` reads nuScenes' JSON tables directly (no devkit) and writes front-camera pairs for `real_stereo`: two photos, the true camera move between them, the intrinsics, the camera height, and masks of what moved. Every pair is checked against its LiDAR. `real_stereo` puts such photos onto the canvas camera exactly and adds two rows, static region and static people. On v1.0-mini (21 Nov) it gave 15 pairs, every one passing the LiDAR check, and a run with no refiner works end to end. The full run uses three trainval blob parts (every scene in them; nothing compared was trained on nuScenes), with the reading declared in the plan before any model sees a pair. `prep --min_scenes / --min_pairs` stops a job chain early if too few pairs qualify. The data is CC BY-NC-SA 4.0 and stays out of git.
- GEN3C, zero-shot: the driver is built and tested without the model (`gen3c_band.py`, 21 Nov). It gets ViewCrafter's protocol: the same 100 Town05 samples and the same coarse renders, now 121 frames with a hole mask each (`export_band` writes `hole_<k>.png`). GEN3C's frame is 704 × 1280, so the band is rows 116–396, padded by 2 rows. It runs at GEN3C's own single-image defaults with its face-blurring guardrail off. It waits on GEN3C's environment and weights on Sol. GenWarp: not started.
- A tokens-only variant in the style of Neural Assets: done 18 Nov, R1 beats it by +0.20 dB per actor.

**Amodal.**
- Done 12 Nov: the fresh town is collected and frozen; silhouette and hidden-limb recall and hidden parts from estimated geometry are built; position-level intervals are merged in.
- Done 12 Nov: the vehicle-proxy cut is built and measured. It helps on ground-truth geometry and not on the estimated geometry tried, so it is off for the estimated-geometry pair.
- Candidates left for hidden people, on ground-truth evidence only: a rounder vehicle proxy (the box's far corners) and the splat over the completion. Neither is built.
- Next, Sol: the four existing models on val with `SILHOUETTE=1`, on both geometries; the real completer's coarse check with `ORACLE=1,SILHOUETTE=1`.
- 3D bodies instead of billboards: dropped 16 Nov (`report/body_check.py`). A pretrained body-mesh model (Multi-HMR) found 65% of the usable val people at least 40 px tall, against the segmenter's 74%. The rule needed 80% and a lead of 15 points. It does place the people it finds far better than Depth Anything: median depth error 15%, against 46%.

**Real images.** The 46-photo batch (figures, and the kept and zero rows). A quantitative real set with target views if gate G4 passes. Since 19 Nov there is also Cityscapes val stereo, 500 pairs: a step of about 0.22 m with a true target. Each pair's baseline comes from its camera file (0.209 to 0.222 m), and the camera height is 1.18 m. `pipeline2_provenance.py stereo_cityscapes` builds the pairs, and `PAIRS_DIR=` on `pipeline2_real_photos.sbatch` scores them. Its reading is declared in the plan, NEXT 4.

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

### On the Windows PC: sampling and short training runs (since 14 Nov)

The `deepcamera` conda env has `diffusers` 0.40, `peft` 0.20 and `accelerate` 1.6 (Sol runs the same diffusers), and the SD 1.5 VAE, UNet and scheduler are in the Hugging Face cache. On the RTX 4080 SUPER one guided step at batch 2 takes about 50 ms, so all of val takes about 16 minutes per model. Set `HF_HUB_OFFLINE=1` to skip the hub's network checks. Checkpoints copied from Sol go in `checkpoints\` (git-ignored); a checkpoint's completer is found at `checkpoints\amodal_completer\completer.pt` when its Sol path is not there (same hash required).

```bash
python pipeline2_provenance.py eval_amodal --checkpoint checkpoints/checkpoints_comp_v4_parity_grounded_alift/checkpoint_epoch0100.pt --data_dir carla_data_amodal --output out/method_reveal.json --reveal --mixed_precision bf16
python pipeline2_provenance.py eval_all --checkpoint checkpoints/checkpoints_comp_v4_parity_grounded_alift/checkpoint_epoch0100.pt --data_dir carla_data_v4 --out_provenance out/method_val.json --out_identity out/method_val_id.json --n_samples 200 --mixed_precision bf16
```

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

**Train the method and the baseline, both with the completer.** The method's job script now defaults to the recipe of record (`RECIPE=parity,GROUNDED=1,AMODAL_LIFT=1`).

```bash
sbatch pipeline2_compositional.sbatch
sbatch --export=ALL,AMODAL_LIFT=1 pipeline2_controlnet.sbatch
```

**The method's new switches (14 Nov).** Each writes its own checkpoint folder (`..._alift_g4`, `..._alift_g4_whole`, `..._alift_g4_whole_aw2_ab30`).

```bash
sbatch --export=ALL,TOK_GRID=4 pipeline2_compositional.sbatch
sbatch --export=ALL,TOK_GRID=4,ACTOR_CROP=whole pipeline2_compositional.sbatch
sbatch --export=ALL,TOK_GRID=4,ACTOR_CROP=whole,ACTOR_WEIGHT=2,ACTOR_BLANK=30 pipeline2_compositional.sbatch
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

**Retrain both on estimated geometry.** Precompute first; the trainers read the maps and refuse a frame the cache does not hold.

```bash
sbatch --export=ALL,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft pipeline2_estgeo_precompute.sbatch
sbatch --export=ALL,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_compositional.sbatch
sbatch --export=ALL,AMODAL_LIFT=1,GEOMETRY=estimated,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_controlnet.sbatch
```

**Score hidden parts on val with silhouette and hidden-limb recall,** the four existing models. Add `GEOMETRY=estimated` and the three depth settings above for the same from estimated geometry.

```bash
sbatch --export=ALL,RUNS="checkpoints_cn_v4 checkpoints_cn_v4_alift checkpoints_comp_v4_parity_grounded checkpoints_comp_v4_parity_grounded_alift",DO_PROBE=0,SILHOUETTE=1 pipeline2_amodal_eval.sbatch
```

**The labels oracle** (13 Nov): the retrained pair on estimated depth with the simulator's labels and instances, whole scenes and then hidden parts.

```bash
sbatch -t 0-06:00:00 --export=ALL,SPLIT=val,GEOMETRY=estimated,EST_LABELS=gt,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02,FIGURES=0,SWEEP=0,GALLERY=0,INSPECT=0,METHOD=compositional_parity_grounded_alift_est,BACKENDS="compositional_parity_grounded_alift_est controlnet_alift_est" pipeline2_provenance.sbatch
sbatch --export=ALL,RUNS="checkpoints_cn_v4 checkpoints_cn_v4_alift checkpoints_cn_v4_alift_est checkpoints_comp_v4_parity_grounded_alift_est",DO_PROBE=0,SILHOUETTE=1,GEOMETRY=estimated,EST_LABELS=gt,DEPTH_CROSSFIT=/scratch/vshonnav/deepcamera/depth_ft,DEPTH_SCALE=0.965,DEPTH_EDGE=0.02 pipeline2_amodal_eval.sbatch
```

**The real-photo batch.** Copy `real_photos/` to Sol first; it is not in git. The first line is a three-photo smoke test.

```bash
sbatch --export=ALL,LIMIT=3,TAG=smoke pipeline2_real_photos.sbatch
sbatch pipeline2_real_photos.sbatch
```

### On the Windows CARLA machine

```bash
python pipeline2_carla_v2.py collect --carla_host localhost --carla_port 2000 --output_dir ./carla_data
python amodal_capture.py collect --output_dir ./carla_data_fresh_pilot --town <town> --num_samples 50 --num_npc_walkers 300 --weather random --occlusion_rich
python freeze_manifest.py check --data_dir ./carla_data_fresh --manifest manifest_fresh.json
```

The same machine runs the coarse-only hidden-part checks (no diffusion; it has the segmenter and a GPU): `python report/splat_check.py` reads the archived runs, and `python report/hidden_cover.py run <amodal data> <out> 400 r2 r2_noveh` makes new ones. `report/body_check.py` scores a body-mesh model against the segmenter on val people; it runs in the separate Python layer its docstring names.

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
- **Keep it lean (14 Nov).** No new job scripts: a new experiment is a switch on an existing one or a local run. At most three method runs in flight, each with an adopt/drop rule of a few lines. A switch that loses is deleted from the code. Test locally first; Sol is for full training and full-val evaluation. No backup folders (git is the backup); outputs go to the scratchpad or `report/inputs/`, documents to `docs/`.

---

## 12. What is not in this repository

- **Datasets** (`carla_data_v4`, `carla_data_amodal`), **checkpoints** and **fine-tuned weights**. These live on Sol under `/scratch/vshonnav/deepcamera`; the datasets also sit in `C:\DeepCamera` on the Windows PC (git-ignored), and checkpoints copied there go in `checkpoints\`.
- **`real_photos/`**: a real street photo with identifiable people, for research use only.
- **`SceneLift_Progress_Report_v8.pptx`**: the 29 Oct progress deck, left out because one slide shows that photo.
- Python caches and macOS metadata (see [.gitignore](.gitignore)).
