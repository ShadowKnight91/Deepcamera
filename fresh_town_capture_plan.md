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
   **Done 12 Nov** (8.7): `manifest_fresh.json`, 2,447 samples, fingerprint `3cec9cfc75dc…`. Still to do: commit it, and `check` after the copy to Sol.
2. **Nobody looks at the images or numbers** until the plan is declared. Only QA counts are allowed: frames, people, hidden-fraction histogram. Since 12 Nov the code holds this too: Town15 is `Config.fresh_towns`, its own split `fresh`, never part of train, and every evaluation refuses `--split fresh` until the declared job sets `SCENELIFT_FRESH_DECLARED` (`pipeline2_amodal_eval.sbatch`: `SPLIT=fresh FRESH_DECLARED=<date>`, after a manifest check). Results carry that date.
3. **Declare the final evaluation in the sbatch comments** before any run (Week 10): models, baselines, 3 seeds, estimated and GT geometry, and the rows:
   - per-actor PSNR and VGG, people and occluded;
   - hidden-part PSNR (`occluded_strict`), low-frequency PSNR and VGG on people at least 20% hidden;
   - silhouette recall and keypoints, if built by then. Built 12 Nov as `eval_amodal --silhouette`: silhouette recall per part, the best segment IoU per person, and the hidden limbs found (body bones from `skeletons.npz`, no pose model). To be read on val first (`new_weekly_plan.txt`, amodal F).

   **Every interval resamples whole camera positions** (declared 9 Nov 2026, 8.6): `compare` and `compare_amodal` run with `--data_dir <test folder> --ci_unit position`. A row with fewer than 30 positions gets no verdict.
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

## 8. Results and amendments (1–4 Nov 2026; counts only, no images looked at)

### 8.1 What ran
- **Band check** (Town10HD, 30 frames): declared verdict NOT_REPRODUCED (0.098 band px per outline px, cut-off 0.1). The same measure on the val capture where the band was found is 0.064, so the cut-off sat above the band's own size. Read as **HIDING**: a plain repeat redraws 6% of the rim, the frozen pose 45% (bar 50%). No capture change; band QA and `occluded_strict` stay.
- **Pilot** (Town10HD, 50 frames, `--step_s 0.0005`): 0.48 people strictly ≥ 20% hidden per frame, 10.2 s per frame. The skeleton check failed as declared (0.79 < 0.90), but the misses are hands, fingers and `crl_root` within ~1 px of the mask; body bones 0.95.
- **Town installed:** CARLA's AdditionalMaps_0.9.16 (Town06, 07, 11, 12, 13, 15) into a separate copy of the install, so the earlier captures keep their exact assets. Town15 chosen: a standard map; Town12/13 load tiles only around the spectator, which the collector does not move.
- **First Town15 run** (stopped at 96 frames; now `carla_data_fresh_pilot2`, calibration only): 0.77 people strictly ≥ 20% hidden per frame (0.10 at ≥ 50%), but 109 s per frame and slowing. Town15 is a large campus: 8 walkers per frame (Town10HD 54), 74% of placements had 0–1 walkers within 40 m, one frame saved per ~2,300 placements. Wall time: 42% on renders below the collector's own pixel floor (`source_no_actors`), 33% on stage-2 rejects, and the 5% audit alone took 34%.
- **Stage 1's loss**, re-read: 0.69 of passing frames (0.87 before the report fix below), but **0.21 of the people strictly ≥ 20% hidden**, from a single audited person (95% interval roughly 0.01–0.6). The frames stage 1 dropped held 0.10 such people per frame against 0.85 in the frames it kept (3 of their 21 people usable), and their occluders were "static" props and poles, not buildings. So stage 1 was not the bias first suspected, and adding large map objects to it would only have slowed it.

### 8.2 Changes (amodal_capture.py, 3 Nov; tested: `test_amodal_capture.py` 26 checks, `selftest` 31)
1. **Clustered targeting** (`--target_min_neighbors 1`, default): aim at a walker with at least one other walker within 10 m that has a spawn point 5–25 m away; fallbacks logged. Placement only: the declared stage-2 rule is unchanged. `--target_min_neighbors 0` restores the old choice.
2. **Pixel floor before rendering** (default on; `--no_fg_precheck`): a placement whose person/vehicle boxes (padded 0.3 m, within 200 m) cannot cover `min_source_fg_pixels` is rejected unrendered and never audited (`fg_precheck`). Such a frame was already rejected after rendering, so nothing savable is lost: on all 277 Town15 walkers, the full silhouette lies inside the box's rectangle (2 of 70,226 px outside even unpadded).
3. **Report:** stage 1's lost share divides by all audited rejects (it divided by those reaching stage 2, ~3× too high); the same estimate in people strictly ≥ 20% hidden; the pixel-floor count; the targeting levels; the skeleton check on body bones (hands, fingers and `crl_root` out).

### 8.3 Rules, amended before the re-pilot
- Skeleton sanity: **body bones** inside the own amodal mask ≥ 0.90 (`shown_in_amodal_body`).
- Stage 1's loss is read in **people strictly ≥ 20% hidden** (frames reported beside it). Revise stage 1 only if that share is clearly above 0.10, i.e. its 95% interval lies above 0.10. Otherwise proceed and report the estimate with its interval in the paper.
- Time: projected hours for the declared frame count ≤ 72 (as before).
- The band reading of 8.1 stands.

### 8.4 Next
1. Re-pilot in Town15 with the changes (50 frames, `carla_data_fresh_pilot3`), read by 8.3.
2. If it passes: the full run into `carla_data_fresh`, 2,600 frames (about 2,000 people ≥ 20% and 260 ≥ 50% hidden at the Town15 rates), 360 walkers + 120 vehicles, crowd refresh every 50 frames (the crowd thinned from 8.5 to 7.2 walkers per frame over 96 frames). If the projected time for 2,600 exceeds 72 h, collect 1,400 (the 1,000-people target) instead.

### 8.5 Second Town15 run and the restart (3–4 Nov)
- **Second run** (the re-pilot in 8.4 was skipped; stopped at 1,220 frames; now `carla_data_fresh_run2`, calibration only): 28.8 s per frame, 0.66 people strictly ≥ 20% hidden per frame (0.10 at ≥ 50%), body bones 0.956.
- **Stage 1 failed 8.3:** it lost 0.34 of the people strictly ≥ 20% hidden, 95% interval [0.24, 0.44], from 21 audited people (0.41 of frames). Trees hid 27% of the hidden person pixels in the dropped frames against about 5% in the kept ones, and buildings 6% against 3%; stage 1 leaves out map objects with a half-footprint over 2 m. This replaces the reading in 8.1, which rested on one person.
- **Fallback taken (section 6 rule):** `--precheck_min_frac 0`, so stage 1 only requires 2 sized walkers. Restarted 3 Nov 23:56 into `carla_data_fresh`: 2,600 frames, 360 walkers, 120 vehicles, `--refresh_every 50`, `--step_s 0.0005`.
- **First read (4 Nov, about 90 frames):**
  - 51 s per frame, so 2,600 frames take 37 h (95% interval 28–46 h).
  - 0.49 people strictly ≥ 20% hidden per frame [0.36, 0.65], or about 1,270 [930, 1,700] at 2,600 frames. At ≥ 50%: about 250 [120, 480].
  - Body bones 0.96; band 8% of hidden person pixels; cue recall 1.00, precision 0.70.
  - Stage-1 audit: 0 of 39 saved. Pooled with the second run's 821 audits of the same kind of placement, 0 of 860, which puts the lost share of frames at ≤ 0.03.
  - Trees 8% [1, 17] of hidden person pixels: too early to confirm the fix.
- **Finding, few camera positions:** the second run reached about 55 effective positions by 600 frames and stayed there (162 used in 1,220 frames; Town05 has 268 used, about 189 effective, in 1,100). Its hidden people came from about 36 effective positions, and 13% of its hidden-person count repeats the same person from the same position. The busy positions belong to the map: run 2's top 10 hold 34% of the current run's frames. Frames are not duplicates (yaw and height are jittered), but they are not independent views either.
- **Open, to settle before the evaluation is declared (section 5, step 3):** resample whole camera positions rather than frames for the intervals, and report the count of distinct person + position pairs. Simulated on the second run, a cap of 20 frames per position keeps 83% of frames and 77% of hidden people and raises effective positions from 55 to 83; the cap would bind harder at 2,600 frames, so it fits as a robustness row, not the main result.
- **Next read at about 660 frames:** with no audit save by then, the current run's own upper limit on the lost share reaches 0.10, and the tree share should be readable.

### 8.6 Declared 9 Nov: position-level intervals and a cap of 30 frames per position (counts only)
- **Where the run stood** (stopped 9 Nov at 1,954 frames, 30.0 h of capture in four sessions): all section 6 checks passing. The audit saved 0 of 827, the trees' share of hidden person pixels rose to 8.1% [5.8, 10.7] from about 4%, and there was one hang (3.3 h, not counted). But two adjacent spawn points held 15.6% of the frames. The busiest had 166 frames and the same few people frame after frame, and the folder had 40 effective positions of 170 used. This settles the open item in 8.5.
- **Rule 1, intervals:** every interval in `compare` and `compare_amodal` resamples whole camera positions (`--ci_unit position`, read from `camera.json` under `--data_dir`).
  - This covers the headline, strata and slope rows, the per-actor rows and the hidden-part rows.
  - Fewer than 30 positions in a row gives no verdict: the existing minimum, now counted in positions.
  - The MDE grows by √(design effect).
  - `--ci_unit frame` stays only for results from before this date.
  - The three sbatch files pass `--data_dir`.
  - Tested in `test_provenance_stats.py` (14 new checks). With one position per frame, the frame-level numbers come back exactly.
- **Rule 2, at most 30 frames per camera position, the first 30 in capture order.** A position is the spawn point's x, y at 0.1 m.
  - **Frames already captured:** `position_cap --apply` kept 1,468 and moved 486 into `carla_data_fresh/_quarantine/`, listed in `carla_data_fresh_quarantine.tsv`. Nothing was deleted.
  - **Result:** effective positions went from 40 to 78, and the busiest position now holds 2.0% of the frames (it held 8.5%).
  - **Rest of the run:** `--max_per_position 30` rejects a placement at a full position before anything renders ("position_cap").
  - **Same set as capping from the start:** together the two keep what a capped run from the start would have kept. The rejected placements are exactly the frames the post-hoc cap drops, and the rest of the selection is unchanged.
  - Tested in `test_amodal_capture.py` (10 new checks) and `selftest` (one new check). The evaluation and the capture code give all 1,954 frames the same position key.
- **Why 30:** a cap binds harder as positions fill. In the last session, 52% / 46% / 40% of the frames came from positions already full at a cap of 20 / 25 / 30. At that session's kept rate, reaching 2,600 kept frames takes 74 / 66 / 60 h of capture in total. 30 is the tightest of the three that stays inside the 72 h rule with margin. Tightening later stays possible (the first 20 are part of the first 30); loosening would not.
- **The capped set now:** 1,468 frames and 937 people strictly ≥ 20% hidden (0.64 per frame), 152 of them ≥ 50% (0.10 per frame). Body bones 0.956, band 11.6%. At 2,600 kept frames that projects to about 1,660 and 270.
- **Next:** resume with `--max_per_position 30` up to 2,600 kept frames; `--num_samples` counts only the frames left in the folder. Re-read the time projection at about 2,000 kept frames. The 72 h rule and its fallback to the 1,000-people target (8.4) stand.

### 8.7 Collection closed and frozen (12 Nov 2026; counts only, no images looked at)
- **How it ended.** The collector stopped by itself at 2,447 kept frames, 153 short of the 2,600 asked for. Its last session used up its attempt budget: ten tries per frame still wanted, 3,440 tries for 344 frames, of which 191 saved a frame. Positions kept filling: 45% of that session's placements were turned away at a full position, and a saved frame took 162 s (194 s over the last 90) against about 50 s before the cap.
- **Not resumed.** Every target below is met, and at the last rate the missing 153 frames would take about 8 more hours, which would pass the 72 h rule.
- **The capture:** 63.8 h in nine sessions (4-12 Nov), 625,633 placements, 2,933 frames saved, 486 of them set aside by the position cap (8.6), 2,447 kept.
- **Final counts** (`capture_report.json`, the kept set) against the declared rules:

| Check | Rule | Final |
|---|---|---|
| People strictly at least 20% hidden, usable ground truth | at least 1,000 (section 1) | **1,550** (0.63 per frame), of 5,126 usable people |
| ... of them at least 50% hidden | at least 250 (report only) | **255** |
| Frames | 1,500-2,000 (section 1); 2,600 asked (8.4) | 2,447 |
| Capture time | at most 72 h | 63.8 h |
| Body bones inside their walker's own amodal mask | at least 0.90 (8.3) | 0.954 (hidden body bones 0.891) |
| Stage 1's loss | interval not above 0.10 (8.3) | the audit rendered 1,832 of its rejects; 379 reached stage 2 and none passed. Lost share of frames at most about 2% |
| Frames per camera position | at most 30 (8.6) | 194 positions, 107 effective; the largest holds 30 frames (1.2%), the ten largest 12.3% |
| Band share of hidden person pixels | report | 12.5% |
| Stage-2 cue against strictly at least 20% hidden | report | precision 0.71, recall 0.996 |
| Skeletons | recorded, both views | every frame; 9.0 walkers per frame, 66 bone names, no read failures; source bones 16% out of frame, 29% hidden, 55% shown |

- **Power, a rough projection only:** Town05's hidden-part differences spread about 3 dB per person. With 1,550 people over 107 effective positions that gives a minimum detectable effect near 0.2-0.3 dB, the target of section 1. `compare_amodal` reports the real figure when the set is scored.
- **Frozen** (section 5, step 1): `python freeze_manifest.py write --data_dir C:\DeepCamera\carla_data_fresh --output manifest_fresh.json`. 2,447 samples, 29,365 files, 8.99 GB, nothing incomplete; `_quarantine/` is listed as set aside and not hashed. Fingerprint `3cec9cfc75dcb8a6db35a3f2352776c39605aaf7e53b7dba0fc39fe327e01a28`. From here nothing is added, removed or re-captured; `capture_report.json` may be rewritten (it is derived).
- **Next [you]:** commit `manifest_fresh.json` and `carla_data_fresh_quarantine.tsv`; copy `carla_data_fresh` to Sol without `_quarantine/`; run `python freeze_manifest.py check --data_dir /scratch/vshonnav/deepcamera/carla_data_fresh --manifest manifest_fresh.json` there.
- **For the paper:** the frames were selected for occlusion (section 3) and capped per position (8.6); say both, and report the stage-1 audit and the position counts.
