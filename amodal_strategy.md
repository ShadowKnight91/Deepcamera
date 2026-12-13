# Amodal: diagnosis and strategy (29 Oct 2026)

Amodal completion is the paper's reason to use a simulator. Only a simulator gives ground truth for what occlusion hides: `amodal_capture.py` re-renders each actor with everything in front of it removed, from both cameras. No real dataset has this for crowds. So the amodal result has to be strong, well measured and statistically powered.

## 1. What the Town05 numbers say

Source: the eight eval_amodal JSONs in `report/inputs/`. Rows are **people's hidden parts**: pixels hidden in the source photo and visible in the target. Pooled PSNR is in dB. VGG is a perceptual distance (lower is better), weighted by pixels.

| Source hidden fraction | People | Share of hidden px | Completer coverage | Coarse with completer | Refined: ControlNet + completer | Refined: method + completer | VGG coarse → method + completer |
|---|---|---|---|---|---|---|---|
| < 5% | 70 | 30% | 0% | 14.16 | 17.03 | 17.47 | 1.171 → 0.963 |
| 5–20% | 21 | 11% | 13% | 15.54 | 15.51 | 16.22 | 1.061 → 0.874 |
| 20–50% | 32 | 45% | 37% | **16.46** | 15.17 | 15.75 | 1.146 → 1.073 |
| ≥ 50% | 10 | 14% | 34% | **15.64** | 14.71 | 14.83 | 1.164 → 1.100 |
| All | 133 | 100% | 23% | 15.45 (13.04 without completer) | 15.61 | 16.09 | 1.148 → 1.050 |

The far side of people (never visible) is the worst region: about 12.5 dB coarse, 13.9–14.9 dB refined.

**Findings**

1. **The completer is the amodal gain.** It lifts the coarse render on hidden person pixels from 13.04 to 15.45 dB (+2.4), and both refiners keep about +1.9 of that.
2. **Coverage is the ceiling.** The completer paints only 23% of the hidden pixels that become visible, and about 35% even for heavily hidden people. Two thirds of the hidden region still shows non-person content.
3. **PSNR misreads hidden parts.** Where people are heavily hidden, the refiners *lower* PSNR (16.46 → 15.75 for the method) but *improve* the perceptual distance in every bin (1.146 → 1.073).
   - The completer's blur is the PSNR-optimal guess; the refiners add plausible texture.
   - So pasting the completer back over the refiner would game PSNR, not improve the image. Not a strategy.
4. **The declared row had no statistical power.** Only 42 Town05 people are at least 20% hidden; they hold 60% of the hidden pixels, in 39 frames. The median hidden area is 36 px, so the per-person mean averages over slivers the completer never touches. That is why the row was not significant on test (and why the gains were "half of val").
5. **The far side is untouched.** The completer works in the image, and a flat billboard has no back.

## 2. Strategies, ranked by value per cost

### A. Use the simulator for what only it can do: an occlusion-rich amodal benchmark (MUST, starts now)

The fresh test town (scheduled for collection in Weeks 0–3) should be **occlusion-rich by design**, and amodal-captured:
- **Scripted scenes:** crowds, pedestrians behind parked cars, poles and each other, at controlled hidden fractions (10–90%).
- **Target:** at least 1,000 people at least 20% hidden in the test town (Town05 had 42), and at least 20k for training.
- **Also record walker bones** (the capture already drives them), which gives ground-truth skeletons for hidden limbs.
- **Feeds three things:**
  - the completer's training data (real occlusions, not mostly synthetic ones);
  - the refiners' fine-tuning;
  - declared test rows with power (MDE80 ≤ 0.3 dB).
- **It is also a contribution in itself:** the first view-synthesis benchmark with ground truth for occluded people. It suits a datasets-and-benchmarks track as a fallback venue.
- **Cost:** about a week of capture scripting (Windows), then 2–3 days of collection.
- **Built 30 Oct** (`amodal_capture.py`, details in `fresh_town_capture_plan.md`): rejection sampling replaces scripted scenes (`--occlusion_rich`, two stages, logged and audited), walker skeletons (`skeletons.npz`), and band QA on every record. Tested against a fake CARLA world; the Windows runs (band check, 50-frame pilot) are next.

### B. Oracle ceilings before building anything (MUST, this week; each run takes minutes)

Run `eval_amodal --coarse_only` with the completer's output replaced by ground truth from `amodal.npz`:
- **O1:** the true amodal mask, with the completer's colours. This is the shape ceiling.
- **O2:** the true mask and the true hidden colours. This is the completion ceiling with today's billboard geometry.
- **Reading:**
  - The gap O1 → O2 is what better colour completion can buy.
  - The gap today → O1 is what better extent can buy.
  - If O2 is still low, the flat billboard is the limit, and E becomes the priority.
- **Cost:** a small "oracle completer" path plus three short val runs.
- **Built 29 Oct:** `coarse_amodal --oracle {mask,mask_rgb}`, and `ORACLE=1` in `pipeline2_amodal_lift.sbatch`.
  - Each oracle run also logs, in the source view, the share of true hidden pixels that the completer's rules allow (`allowed`, then its window), and the completer's own recall and precision of them.
- **Declared reading, before any result.** Each step is read on val person/occluded, pooled over pixels, coarse render.
  - **mask − completer ≥ 1 dB** (or coverage at least doubles): extent is the bottleneck, so do C (geometry-aware extent) first.
  - **mask_rgb − mask ≥ 1 dB:** colour is worth a better completer (G: diffusion completer).
  - **mask_rgb still more than 2 dB below the coarse render's own score on people's *visible* parts:** the flat billboard and its depth are the limit, so E (3D bodies) moves up.
  - **`allowed` or the window keeping under 80% of the true hidden pixels:** the completer's design rules cap coverage. Revisit the nearer-than threshold and the window size before retraining anything.
  - These thresholds are judgement calls fixed now, so the result can't move them.
- **Result (30 Oct, job 66956254; data in `report/inputs/oracle_val/`, tables from `report/oracle_breakdown.py`).**
  - **Pooled coarse PSNR,** val person/occluded, 256 people: no completer 12.67, completer 15.19, mask 15.18, mask_rgb 15.28.
  - **Paired, per person** (frame-cluster CIs):
    - completer − none: +1.15 [+0.89, +1.43];
    - mask − completer: +0.01 [−0.06, +0.08];
    - mask_rgb − mask: +0.13 [+0.06, +0.21].
  - **Extent: no.**
    - mask − completer is −0.01 dB, and the completed share only goes from 25.8% to 27.3%.
    - Within its rules, the completer already finds 82% of the hidden pixels it is allowed to paint, at 81% precision.
  - **Colour: no.**
    - mask_rgb − mask is +0.10 dB.
    - True colours do help perceptually (VGG gain +0.086 [+0.066, +0.107]), so G stays a stretch goal for the perceptual rows.
  - **Billboard: yes, so E moves up.**
    - With the true mask and colours, hidden parts still score 4.8 dB below all people's visible parts (20.08), and 2.9 dB below the same people's visible parts (15.46 vs 18.38).
    - Even under the oracle, only 27% of hidden-part pixels are drawn by the completion. 38% show some person's visible billboard in the wrong place, and 34% are not drawn as a person at all.
    - This split barely moves with rotation: 24–30% drawn by the completion in every bin.
    - **Corrected 12 Nov (F2):** the hidden part scores low mostly because the vehicle's proxy mesh and the splat are drawn over it, not because the billboard is flat. The "visible billboard in the wrong place" is the person's own points spilled by the 2 px splat; much of the "not drawn as a person" is the vehicle's box.
  - **Rules: yes.** `allowed` keeps 60% of the true hidden pixels, and the window removes nothing beyond that. So 40% of what occlusion hides can never be painted, by any completer.
    - **Corrected by B2:** almost all of that 40% is a ground-truth outline band, not occlusion. See the B2 result.
  - **Caveats:**
    - 500 of 2,830 people have no usable ground truth, so they keep the completer's output in the oracle runs.
    - The true colours come from occluder-free re-renders, so they lack the occluder's cast shadow.
- **B2, before retraining anything.** Built 30 Oct as `coarse_amodal --oracle mask_rgb_free` and `ORACLE=free` in `pipeline2_amodal_lift.sbatch`.
  - **Oracle without `allowed`:**
    - It uses the true mask and colours on every hidden pixel inside the window, and is paired with the existing ORACLE=1 mask_rgb run.
    - The zero-move invariant is knowingly off for this measurement.
  - **Breakdown of the excluded 40%.** Every oracle run now logs this in the source view:
    - what the photo shows there: something nearer by less than the margin, something at the person's own depth, or something behind them;
    - how much lies within 2 px of the visible part;
    - the class there: the same person, another person, a vehicle, or anything else;
    - how much a margin of max(0.25 m, 2.5%) or max(0.1 m, 1%) would let in.
  - **Declared reading, before any result** (person/occluded, pooled):
    - **free − mask_rgb ≥ 1 dB:** the rule costs real coverage, so loosen it before retraining anything.
      - If most excluded pixels are nearer, within the margin: use a smaller margin (the zero-move invariant still holds) and retrain the completer (about 3 h).
      - If most are at the person's own depth or behind: no depth margin can let them in without breaking the invariant. Find out why first (mask edges, see-through occluders) before choosing a rule.
    - **free − mask_rgb < 1 dB:** the rule is not what limits the target view. E is the lever.
    - **Also check** the free run's "all / observed" row: painting outside `allowed` must not cost other actors' visible parts.
- **B2 result (30 Oct, job 66961776; `report/oracle_breakdown.py`).**
  - **The rule is not the limit.**
    - free − mask_rgb is +0.09 dB [+0.03, +0.17] per person (pooled 15.28 → 15.36), far below 1 dB. Only 44 of 256 people change at all.
    - So `allowed` stays as it is and nothing is retrained for it. E remains the lever.
  - **No cost elsewhere:** all actors' visible parts change by +0.002 [+0.001, +0.003].
  - **What the excluded 40% was.** Of the 27,141 pixels `allowed` excluded:
    - 98% lie within 2 px of the person's visible outline;
    - 79% are where the photo shows something behind the person;
    - 87% are on neither a person nor a vehicle;
    - a smaller margin would let in only 4 more points (60% → 64%).
  - **So it is an outline band.** The occluder-free re-render draws each person 1–2 px wider than the original photo does. That is a ground-truth edge mismatch, not body parts hidden behind something.
    - `allowed` therefore loses few real hidden pixels.
    - The completer finds 82% of the pixels it may paint; its 49% recall was diluted by the band.
- **New issue for A and F: the band is in the ground truth.** About 26,600 of the 67,944 val "hidden" pixels (39%) are this band.
  - **Effects:**
    - It lowers the completer's recall and IoU, and the network is trained to predict pixels it can never paint.
    - It may also reach the hidden-part metric. A target pixel on a person's outline can project onto the band and count as "occluded". The 83 "< 5% hidden" people look like this: no completion ever touches their hidden part, and it scores 14.8 dB in every run.
  - **Before the occlusion-rich benchmark:**
    1. Measure the band's share of the hidden-part score, counting a pixel as hidden only where the photo has something nearer in front.
    2. Find its cause on the Windows capture: re-render one frozen frame twice and diff the instance maps at the silhouettes. Built 30 Oct as `amodal_capture.py band_check`, with a declared four-way verdict (`fresh_town_capture_plan.md` 4a).
  - **Built 30 Oct:** eval_amodal labels the band (`classify_actor_pixels(split_band=True)`) and records `occluded_strict` next to `occluded`. The job: ORACLE=1 with ORACLE_OUT=oracle_val_suite.
  - **Declared reading, before the result:**
    - The fresh-town hidden-part rows use `occluded_strict` either way: it is the physical definition.
    - Re-score the Town05 refined hidden-part numbers under the strict definition before the paper quotes them, if either:
      - the band is at least 10% of person/occluded px; or
      - the completer's gain (completer − none) moves by at least 0.3 dB between the two definitions.
  - **RESULT (job 66995928, 30 Oct; val Town02, coarse render). Both triggers fire, so re-score Town05.**
    - The band is **28.0%** of person/occluded px (trigger: 10%).
    - The completer's per-person gain moves **+0.63 dB**: +1.15 [+0.89, +1.43] as reported, **+1.78 [+1.37, +2.22] strict** (trigger: 0.3). Pooled: 12.67 → 15.19 as reported, 12.35 → 15.21 strict.
    - People at least 20% hidden, strict: **+1.95 [+1.45, +2.45]** (n = 119). Low-frequency PSNR (σ 3 px) gives the same picture: +1.36 strict, +1.90 for the 20% stratum.
    - **Who the band was.** 1,131 people had "occluded" pixels that were all band: a median of 3 px, a median 0.1% hidden, 98% of them under 5% hidden. These are people nobody hid; the 83 "< 5% hidden" people at 14.8 dB were among them. Among the 341 people with real hidden parts, the band is a median 2% of those pixels. The scored person/occluded row shrinks from 256 to 166 people.
    - **B's verdicts hold under the strict definition.** mask − completer +0.01 [−0.10, +0.13]; mask_rgb − mask +0.22 [+0.10, +0.33] (both far below the declared 1 dB). True mask and colours sit at 15.32, still 4.8 dB below the same people's visible parts (20.08): the billboard (E) remains the limit.
    - Reproducibility: on the old definition the job reproduces the 29 Oct oracle job exactly (every actor's occluded SSE and pixel count identical across all four runs).
    - **Consequence (declared):** re-run the Town05 refined hidden-part eval (pipeline2_amodal_eval.sbatch, SPLIT=test, the same four runs and order as 27 Oct) and quote `occluded_strict`; keep the old row only as "as first reported".
  - **RESULT, Town05 re-scored strict (job 67007173, 30 Oct; refined, one seed; inputs in `report/inputs/town05_strict/`, tables from `report/town05_strict.py`).**
    - **Reproducible:** under the first definition, every actor's occluded SSE and pixel count is identical to 27 Oct in all four runs (now on torch 2.13.0+cu130).
    - **The band is 49.5%** of Town05's person/occluded px (val: 28%). The strict row keeps 61 of the 133 people; 41 are at least 20% hidden.
    - **The completer's gain per person, strict:**
      - **ControlNet: +0.91 [+0.13, +1.65] dB.** As first reported: +0.35 [−0.05, +0.76], not significant.
      - **Method: +0.73 [+0.15, +1.30] dB.** As first reported: +0.35 [−0.03, +0.75].
      - Pooled: +2.34 dB (12.75 → 15.09) and +2.35 dB (13.20 → 15.55), against +1.86 as first reported.
      - VGG gain: +0.10 [+0.05, +0.15] (ControlNet); +0.05 [−0.01, +0.10] (method).
    - **People at least 20% hidden (n = 41) are not significant:** +0.68 [−0.26, +1.58] and +0.61 [−0.09, +1.32]. Power again, which is what A's occlusion-rich benchmark is for.
    - **Method − ControlNet on strict hidden people is a tie in both arms:**
      - with the completer, −0.13 [−0.75, +0.47];
      - without it, +0.05 [−0.55, +0.66]; low-frequency PSNR favours the method here, +0.83 [+0.03, +1.70].
      - The method's lead lies elsewhere: visible person parts +0.31 [+0.23, +0.39], and vehicles' strict hidden parts +0.46 [+0.25, +0.67].
    - **Refined vs its own coarse input, strict hidden person pixels (finding 3 again):**
      - With the completer, both refiners score below the coarse render in pooled PSNR: 15.97 coarse, 15.09 ControlNet, 15.55 method.
      - But they score above it in low-frequency PSNR (+1.9 / +2.1 dB per person) and in VGG (gain +0.10 / +0.09).
      - So PSNR penalises the texture they add.
    - **For the paper:** C2 quotes `occluded_strict`, "+0.9 / +0.7 dB per hidden person on the test town (+2.3 dB pooled), for both refiners". The first definition's row is kept only as "as first reported".

### C. Geometry-aware amodal extent (MUST, Weeks 1–2)

The completer guesses a body's extent from a 2D window, but the scene already fixes most of it: the person's depth, the fitted ground plane and a human-height prior put the feet on the ground and the head about 1.7 m above them.
- Feed the completer an "expected body" channel (the box from depth, ground plane and height), or snap its mask to it.
- This targets the main street case: legs hidden behind cars.
- **Cost:** one input channel, then retrain the small U-Net (hours on one GPU), then coarse-only evals.
- **On hold (30 Oct):**
  - Under today's rules, a true mask buys −0.01 dB (B result).
  - Revisit only if B2 loosens `allowed` and so gives extent more pixels to fill.

### D. An amodal-aware refiner (MUST, Weeks 2–4; fine-tunes from today's checkpoints)

- **Tell it what was guessed.** Add a conditioning channel marking the completer's painted pixels; `render_provenance` already returns `completed`.
- **Keep colour and shape, add texture.** Use a *low-frequency* consistency loss on hidden person pixels: the blurred output against the blurred target, from the amodal ground truth. This rewards correct colour and silhouette without forbidding sharp texture, and so addresses finding 3 honestly.
- **Amodal actor tokens.** Compute each person's token from the completer's whole-body crop instead of the visible pixels only. This gives the tokens the hidden appearance the failed token route (job 66229640) never had.
- **Cost:** about 1–2 A100-days per fine-tune; compare on val coarse-only and full evals.

### E. 3D bodies instead of billboards (BOLD; a time-boxed spike in Weeks 3–4, go/no-go at G2 on 4 Dec)

- **How:** fit posed 3D bodies (SMPL-X) with a monocular human-mesh model (for example HMR 2.0 / 4DHumans), which infers occluded limbs. Texture the visible part from the photo and the hidden part from the completer, then render at the target.
- **What it fixes, in one move:** hidden extent (the body knows where the legs are), the far side (a body has a back), and billboard distortion at large turns.
- **How to judge it:** CARLA walker bones give the true 3D pose to check the fit.
- **Risk:** the mesh models' domain gap on CARLA walkers, and crowded crops. Spend one week on feasibility (silhouette IoU against the amodal ground truth) before committing.
- **Moved up by B (30 Oct):** the billboard is now the measured limit. Start the feasibility week in Weeks 1–2 rather than 3–4. The go/no-go stays at G2.

### F. Measure what amodal completion is for (MUST, declared with A)

Hidden-part rows for the fresh-town plan:
1. Pooled PSNR, and per-person PSNR on people at least 20% hidden: power, and no slivers.
2. A perceptual distance on hidden parts. This is where the refiners actually gain.
3. Low-frequency (blurred) PSNR on hidden parts: colour and shape correctness, independent of texture.
4. Silhouette recall/IoU: does a person segmenter find the full body in the generated target?
5. Hidden-limb keypoint error against the walker bones projected into the target.

This is a better instrument for finding 3, not a way to inflate scores.

**Built 30 Oct**, in `eval_amodal` and `compare_amodal`:
- the people-at-least-20%-hidden stratum (`person_hid20`);
- the strict hidden part (`occluded_strict`, the ground truth's outline band removed);
- low-frequency PSNR (both images blurred with sigma 3 px), next to VGG.

**Built 12 Nov** (`eval_amodal --silhouette`, `coarse_amodal --silhouette`; paired in `compare_amodal`):
- **Silhouette recall.** The panoptic segmenter the front-end already uses (Mask2Former, Cityscapes) labels the generated view, the coarse render and the real target photo. Each actor records, per part, how many of the part's pixels are given its own class, and the best IoU of one segment with its whole target mask. The real photo's numbers are the ceiling.
- **Hidden limbs.** With `skeletons.npz`: the body bones the target shows on the walker (hands, fingers and the root left out), found or not as a person pixel within 1 px, split by what the source photo showed of each bone: hidden, shown, or out of frame. No pose model is needed, and bones sit inside the body, so this row has no outline band.
- **Hidden parts from estimated geometry.** `eval_amodal --geometry estimated` lifts the photo from the estimators (the same cache and flags as `eval_all`). The scored people and their hidden parts stay the ground truth's, so the two geometries pair person for person.
- **Not yet run on a refined image.** The first numbers are coarse-only, from the capture PC (below). Val and Town05 have no skeletons, so the limb row is tested on synthetic fixtures and will first be read on the fresh town, unless a val capture with skeletons is made.

**First read, val, coarse render, the first 400 frames, ground-truth geometry (12 Nov; `report/splat_check.py`).** Silhouette recall on strictly hidden person pixels: 33% with no completion, 47% with the oracle completion, 84% in the real photo. So the segmenter is a usable judge at this size (the declared floor was 70%), and the oracle leaves a wide gap.

**On refined images (13 Nov, jobs 1165630 and 1165632; all of val, ground-truth geometry, 1 seed, 166 people with a strict hidden part).**

| Val, strict hidden person parts, refined image | Silhouette recall | PSNR | Per person, minus plain ControlNet (PSNR) |
|---|---|---|---|
| ControlNet | 48.0% | 12.74 | |
| ControlNet + completer | 56.0% | 14.82 | +1.25 [+0.86, +1.68] |
| Method | 53.0% | 13.55 | +0.25 [−0.13, +0.61] |
| Method + completer | 61.7% | 15.49 | +1.50 [+1.03, +2.01] |
| The real photo | 84.7% | | |

- **The trained completer, coarse render:** silhouette recall 37.8% → 56.2%, per person +0.112 [+0.078, +0.146]; PSNR +1.78 [+1.33, +2.24]. Swapping in the true mask, or the true mask and colours, moves recall by −0.02 (not significant): on silhouettes too the completer is at its ceiling.
- **The refiners draw bodies the coarse render lacks:** 37.8% → 48–53% with no completer. With the completer ControlNet stays at the coarse render's 56%; the method reaches 62%.
- **The full method against plain ControlNet** is the one row where every measure clears zero: PSNR +1.50 [+1.03, +2.01], low-frequency PSNR +2.00 [+1.16, +2.80], silhouette recall +0.085 [+0.024, +0.141]. On people at least 20% hidden: +1.53 dB and +0.080.
- **The method alone** is not significantly ahead of ControlNet on hidden parts (+0.25 [−0.13, +0.61]).
- **Not measured yet:** method + completer against ControlNet + completer as a pair, and all of this under estimated geometry.

### F2. What covers the hidden part (12 Nov)

All on val, the first 400 frames, ground-truth geometry, the coarse render with the oracle completion (`--oracle mask_rgb`), run on the capture PC. Each reading was declared in `new_weekly_plan.txt` (SPLAT, COVER, PROXY) before its output was read.

- **A smaller splat alone buys nothing** (`report/splat_check.py`). The renderer writes each lifted point over a 2 px disc, so nearer surfaces grow by 2 px. With radius 2, 1 and 0 the oracle completion is drawn on 28.8%, 38.1% and 47.5% of the hidden pixels, but its PSNR there stays at 15.9 dB: what a smaller splat uncovers, it loses again to holes. A radius of 0 also costs the parts the photo did show 1.3 dB on people and 2.8 dB on vehicles.
- **What is drawn on the hidden part instead of the completion** (`report/hidden_cover.py`; 187 people, 11,341 strict hidden pixels, the renderer as trained on):

  | The coarse render draws | Share of the hidden pixels |
  |---|---|
  | The completion | 28.8% |
  | A vehicle | 28.9% (1.2% without the vehicles' proxy meshes: it is the mesh, not the car's own pixels) |
  | The same person's observed points, spilled by the splat | 24.5% (5% at radius 0) |
  | Background or another person | 13.3% |
  | A hole | 4.5% |

  The oracle had painted the source pixel for 90% of them, so its own rules are not the cap either. Without the meshes the completion reaches 49%; without the meshes and with no spill, 72%.
- **The flat billboard is not the main limit.** Under a tenth of the hidden pixels are lost to a hole or to background, which is all a 3D body (E) could win back. About half are lost to the vehicle's stand-in box and to the splat. This replaces the 30 Oct reading in B, which had moved E up.
- **What the vehicle meshes cost** (`report/proxy_check.py`; the same frames scored without them):

  | Person, strict hidden part, with the oracle | With the meshes | Without |
  |---|---|---|
  | Pooled PSNR | 15.89 | 17.56 |
  | Pooled low-frequency PSNR | 19.02 | 23.94 |
  | Silhouette recall (real photo 83.7%) | 46.7% | 73.4% |
  | Per person, paired | | PSNR +0.35 [−0.04, +0.84], silhouette recall +0.11 [+0.03, +0.20] |

  Without a completion, leaving the meshes out also lifts what the photo did show: people's visible parts by +0.55 [+0.37, +0.76] dB per person and vehicles' by +0.36 [+0.26, +0.48]. It costs vehicles' unseen sides −0.45 [−0.62, −0.29] dB (covered 51% → 16%), which is what the mesh is for.
- **The fix this points to: cut the proxy, do not drop it.** A point of the vehicle's mesh whose source pixel shows something farther cannot be part of the car: the photo saw past it. Removing those points keeps the far sides the mesh exists for and stops it standing in front of people the photo showed, or of bodies the completion drew.
- **Built and measured 12 Nov: `Config.proxy_carve`** (off by default; `--proxy_carve`, `PROXY_CARVE=1`; `report/cut_check.py`, all 800 val frames, declared in `new_weekly_plan.txt`, CUT and TOLERANCE).

  | Coarse render, cut minus no cut, per actor | Ground-truth geometry | Estimated geometry (base depth, ruler) |
  |---|---|---|
  | People's visible parts | **+0.47 [+0.36, +0.59] dB** | −0.03 [−0.07, +0.00] |
  | Vehicles' visible parts | +0.42 [+0.34, +0.50] | −0.04 [−0.07, −0.01] |
  | Vehicles' unseen sides (what the mesh is for) | −0.02 [−0.07, +0.04] | −0.11 [−0.17, −0.07] |
  | Hidden person parts, oracle: silhouette recall | +0.04 [+0.01, +0.07] (55% → 60% pooled) | not measurable here |
  | Hidden person parts, oracle: low-frequency PSNR | +0.56 [+0.18, +1.00] | not measurable here |

  - On ground-truth geometry it passes its declared reading. On the estimated geometry that could be tried on the capture PC it does nothing, so by the declared reading it stays off for the estimated-geometry pair, and the retrain goes ahead on the renderer as it is.
  - With the cut the completion is drawn on 38% of the hidden pixels (29% before, 49% with no mesh at all). The vehicle share that is left, 16%, is the box's far corners: behind the car's visible surface, where the photo has no say. Only a rounder proxy would remove them.
  - With predicted depth the cut uses one cautious rule: cut only when the photo's depth is farther than the point by more than max(0.3 m, 15%). The first, tighter rule cost vehicles' unseen sides 0.16 dB there.
  - Open: the retrain's own depth is the fine-tuned model, with half the base model's error. `pipeline2_cut_check.sbatch` measures the cut there with the trained completer (coarse only, about 3 h).
- **Limits of this evidence:** the cover breakdown is from 400 frames and 94 people with a scored hidden part; the hidden-part rows use the oracle, not the trained completer (its checkpoint is on Sol); everything is a coarse render, not a refined image. My guess on 12 Nov that estimated boxes would make the meshes cost more was wrong on the one estimated setting tried: there the cut changed nothing.

### G. Stretch

- **A diffusion amodal completer** (pix2gestalt-style, fine-tuned on CARLA crops) for sharper hidden appearance. Expect perceptual gains and possibly lower PSNR.
- **Multi-view self-supervision:** render each person from several simulator cameras at once, so one view's hidden part is another's visible part.
- **Posterior-mean reporting:** PSNR of the mean of K samples, as an appendix number only, never in place of single-sample results.

## 3. Order and gates

| When | What | Decides |
|---|---|---|
| Week 0–1 | B: oracle ceilings (done 30 Oct: geometry E, not extent C or colour G). F: metric definitions. A: design the occlusion-rich capture | Whether to put effort on extent (C), colour (G) or geometry (E) |
| Week 1–2 | B2: what `allowed` costs (done 30 Oct: not the limit; found a ground-truth outline band). Band: measure and fix before A collects. E: start the feasibility week. A: collect | Loosen `allowed` or not (no) |
| Week 2–4 | D: amodal-aware refiner fine-tunes. E: 3D-body spike | G2 (4 Dec): E go/no-go |
| Week 5–7 | Fold the winners into the final recipe (the method sprint) | G3 (18 Dec): freeze |
| Week 11–12 | Declared amodal rows on the occlusion-rich fresh town, 3 seeds | G5 |

## 4. Claims this could support

- **Simulator-only supervision works for occluded people:** a completer trained on amodal ground truth improves the hidden-part render for *any* refiner. Already shown on Town05 under the strict definition: +0.91 / +0.73 dB per hidden person, +2.3 dB pooled, for both refiners. Still needed: power, and shape and pose metrics.
- **The completer reaches its ceiling** (B, val):
  - Under its design rules, it is within 0.15 dB (CI upper bound 0.25) of ground-truth mask and colours.
  - What remains is the representation (the billboard), which motivates E.
- **Shape matters:** hidden extent (C/E) moves silhouette and keypoint metrics, not just PSNR.
- **A benchmark:** occlusion-rich, amodal ground truth, released with the protocol.
