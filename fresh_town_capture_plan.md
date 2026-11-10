# Fresh test town: occlusion-rich amodal capture plan (draft 2, 30 Oct 2026)

Plan Week 1, items G (collection plan) and amodal A (occlusion-rich design). Collection runs on the Windows machine with CARLA 0.9.16 [you]. The capture code is built and tested without CARLA (30 Oct). Section 6 has the commands and the pilot's decision rules; section 7 the work list.

## 1. What this capture must deliver

One collection serves two purposes:
- **G: the final test set.** A town no model, threshold or plot has seen, scored once after its plan is declared (Week 10–11).
- **Amodal A: a hidden-people benchmark with statistical power.** Town05 had only 42 people at least 20% hidden, so the declared hidden-part row could not detect anything under about 1 dB.

| Target | Town05 today | Fresh town |
|---|---|---|
| People at least 20% hidden (source view, usable ground truth) | 42 | **≥ 1,000** |
| ... of them at least 50% hidden | about 10 | ≥ 250 |
| Frames | 800 | 1,500–2,000 |
| Moves | standard profile | the same profile as val/test, so the move strata compare |
| Walker skeletons | not recorded | **recorded, both views** |
| Minimum detectable effect, hidden-part row (80% power) | not powered | ≤ 0.3 dB (MDE80) |

The training side also needs about 20k hidden people, captured from the training towns with the same script. That is optional for the paper and needed only if D (amodal-aware refiner) goes ahead.

## 2. Which town

- **Candidates, unused so far:** Town13, Town15, Town06, Town07.
  - Town06 and Town07 are highway and rural maps with few pedestrians, so they are unlikely to work.
  - Town13 and Town15 are the large urban maps. They need CARLA's additional maps package.
- **Pick by:** pedestrian density reachable at 30 fps (spawn 250–400 walkers, check the frame rate), sidewalks with parked cars, and crossings.
- **Week 0 task still open [you]:** spawn walkers in each candidate and count how many are in view per frame.

## 3. How to make it occlusion-rich

Rejection sampling on the capture's own occlusion signal, rather than hand-scripted scenes. It is cheap, keeps the scene distribution natural, and the selection rule is declared. **Built 30 Oct** as `amodal_capture.py collect --occlusion_rich`:

1. **Density:** 300+ walkers (`--num_npc_walkers 300`) and parked cars on (the default).
2. **Camera placement biased to people:** each placement targets a random walker and puts the source camera on a spawn point 5–25 m from it, aimed at it (±15°). Spawn points are on roads, next to the sidewalks. The move profile is unchanged.
3. **Stage 1, before anything is rendered (boxes only):** at least 2 walkers whose 3D box is at least 10% covered by a nearer box. Nearer boxes are other walkers, vehicles, parked cars, and small map objects (poles, signs, trees, bus stops). It saves the render and disk time of hopeless placements. Boxes are crude, so this stage is deliberately loose. **5% of its rejects are rendered anyway** (the audit), which measures how many good frames it throws away.
4. **Stage 2, the declared rule (rendered source depth, before the expensive re-renders):** keep a frame only if at least **2 matched walkers** have their box at least **20% covered by something nearer**. Ground and sky do not count. Up to 40 placements per sample.
5. **Every placement is logged** in `selection_log.jsonl`: what each stage saw and what became of it. The acceptance rate and the audit's estimate come from `report`.

**Caveat for the paper:** frames are selected for occlusion. Say so, and report the unselected Town05 numbers too.

**"At least 20% hidden" means strictly hidden** (the outline band removed; `strict_hidden_fraction`), everywhere in this plan. For a small person, the 1–2 px band alone can pass 20%.

## 4. Two fixes before collecting

### 4a. The outline band (found 30 Oct, B2)
The occluder-free re-render draws each person 1–2 px wider than the original photo. That is 39% of val's "hidden" pixels.
- **Diagnose (Windows, about 1 hour): `amodal_capture.py band_check`.** It captures 30 natural frames, each with two extra renders before the normal ones:
  - **r0:** a repeat of the frozen frame with nothing changed;
  - **r1:** the walkers frozen in their custom pose and settled, exactly as for a layer, but nothing hidden.

  The report then compares how much of the band's rim each repeat redraws.
- **Declared reading** (`band_verdict`; "explains" = redraws at least 50% of the rim):

  | Verdict | When | Then |
  |---|---|---|
  | NOT_REPRODUCED | the re-renders add < 0.1 band px per outline px | this capture has no band; find what differed in the val capture |
  | RENDERER | r0 explains the band | the renderer is not repeatable at silhouettes; try the capture settings, else keep the QA and drop the band |
  | FREEZE | r1 does, r0 does not | the custom pose or the settle ticks move silhouettes; freeze the walkers before the pair, so both share the pose |
  | HIDING | neither does | it comes from hiding the occluders; keep the QA and drop the band in the metric |

- **The metric already handles it:** the hidden-part rows use `occluded_strict` (the band removed; `pipeline2_provenance.py`, 30 Oct).
- **QA on every record (built):** `hidden_px`, `band_px` and `band_edge_px` per actor and view (`amodal_data.py`). Band pixels are hidden pixels where the original shows nothing nearer, with the evaluation's tolerance, or shows ground or sky. A gate option exists (`AmodalGate.max_band_frac`, off by default).

### 4b. Walker skeletons (built)
`skeletons.npz` per sample: every walker whose box reaches either view, at the captured frame. It holds:
- the bones' world positions (`get_bones()`);
- their projections into both views;
- a visibility code per bone: off frame, hidden, or shown. "Hidden" means the pixel shows something else nearer than the bone. The tolerance is 0.05 m when the walker's instance id is known, else 0.3 m + 1% of depth, since bones sit inside the body.

The walkers link to the amodal records by actor id and instance id. They feed:
- F's hidden-limb keypoint metric: keypoints of hidden limbs, found or not in the generated target;
- E's 3D-body feasibility check: fitted pose against the true one.

Bone names follow CARLA's (`crl_Head__C`, `crl_foot__L`, ...); the file stores them, so nothing assumes a list.

## 5. Protocol (the rules that make the final number trustworthy)

1. **Freeze the manifest** (sample list and hashes) when collection ends. Commit it. Built 10 Nov: `python freeze_manifest.py write --data_dir <dir> --output manifest_fresh.json` (standard library only; hashes file bytes, opens no image). It refuses interrupted samples. After every copy (Windows to Sol), and before the final evaluation: `python freeze_manifest.py check --data_dir <dir> --manifest manifest_fresh.json`.
2. **Nobody looks at the images or numbers** until the plan is declared. Only QA counts are allowed: frames, people, hidden-fraction histogram.
3. **Declare the final evaluation in the sbatch comments** before any run (Week 10): models, baselines, 3 seeds, estimated and GT geometry, and the rows:
   - per-actor PSNR and VGG, people and occluded;
   - hidden-part PSNR (`occluded_strict`), low-frequency PSNR and VGG on people at least 20% hidden;
   - silhouette recall and keypoints, if built by then.
4. **Score once.**

## 6. Running it on Windows

Copy `amodal_capture.py`, `amodal_data.py` and `test_amodal_capture.py`. `pipeline2_carla_v2.py` is unchanged. Then, in the `deepcamera` env with the server at Epic quality:

1. `python amodal_capture.py selftest` and `python test_amodal_capture.py`. Both must print ALL PASS.
2. **Band check:** `python amodal_capture.py band_check --town Town10HD --num_npc_walkers 250`. Writes `./amodal_band_check`, then prints the report with the VERDICT line. Send me `amodal_band_check/capture_report.json`.
3. **Pilot,** in the town the survey picks: `python amodal_capture.py collect --output_dir ./carla_data_fresh_pilot --town <town> --num_samples 50 --num_npc_walkers 300 --weather random --occlusion_rich`. The report prints at the end; rerun it any time with `python amodal_capture.py report --data_dir ./carla_data_fresh_pilot`. Only its counts may be looked at (section 5): no images.

**Pilot decision rules (declared 30 Oct, before any pilot number):**

| Check (from `report`) | Pass | If not |
|---|---|---|
| Skeleton sanity: shown bones inside their walker's own amodal mask | ≥ 0.90 | stop; the bone convention is wrong, debug before collecting |
| Stage 1's lost share (audit estimate) | ≤ 0.10 | rerun the pilot with `--precheck_min_frac 0.05`; if still above, `--precheck_min_frac 0` (stage 1 off) |
| Projected time for 1,000 people strictly ≥ 20% hidden (frames needed × wall seconds per frame) | ≤ 72 h | `--min_occluded_people 3`, or 400 walkers if the frame rate allows |
| People strictly ≥ 50% hidden, projected to the full run | ≥ 250 | report it; no change |
| Band share of hidden person pixels | report it | compare with band_check's verdict |

The stage-2 cue's precision and recall against strict hidden ≥ 20% are reported, not acted on. The cue picks frames; every person in a kept frame counts.

The pilot is a calibration run: its frames are not part of the test set. The full collection goes to a new directory with the settings the rules give.

## 7. Work list

| Step | Who | When | Effort |
|---|---|---|---|
| Town survey (section 2) | you | this week | 1–2 h |
| Band diagnosis (4a): `band_check` | me code (**done 30 Oct**), you run | Week 1 | 1 h |
| Occlusion cue and rejection sampling (section 3) | me | **done 30 Oct** | |
| Skeleton recording (4b) and the band QA | me | **done 30 Oct** | |
| Tests without CARLA: `selftest` (28 checks) and `test_amodal_capture.py` (18 checks, fake CARLA world) | me | **done 30 Oct** | |
| The 50-frame pilot, read by the rules in section 6 | you | Week 2 | half a day |
| Full collection, then freeze (`freeze_manifest.py write`, built 10 Nov) | you | Weeks 2–3 (frozen by G1, 20 Nov) | 2–3 days |
| Copy to Sol, then `freeze_manifest.py check` there | you | after the freeze | hours |
