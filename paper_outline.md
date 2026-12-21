# SceneLift: paper outline (draft 3, 13 Dec 2026, IROS 2027)

> **Draft 3.2 (17 Dec 2026): the 17 Dec results fill the slots, not committed.** This box adds to the 3.1 box below.
> - **Fig. 1** is now a real figure: `paper/fig/fig1_val_people_h48.png`. It is the header plus the first six rows of the declared ≥ 48 px page (`Downloads/val_people/people_h48_p1.png`), cropped and otherwise unchanged. The images are CARLA validation town (Town02), synthetic.
>   - The caption states the rule. It says most picks look alike: ControlNet draws a fuller body in row 4, SceneLift a clearer person in rows 2 and 5, and every model loses the person in row 3. In rows 2 and 4 PSNR and the eye disagree (17 Dec correction from the research session: row 2 is not a ControlNet win).
>   - It gives the 40-pick means (16.51 / 16.83 / 16.96 dB) and claims no visible win.
>   - The intro's "legs behind a car" sentence no longer points to Fig. 1.
> - **C1's second support (V-B, exploratory, validation town, one sample).** A detector still finds people in each view:
>   - kept: coarse 35.05%, ControlNet 46.66%, SceneLift 51.01%, SceneLift-F 49.88%;
>   - SceneLift − ControlNet +4.35 points [+1.88, +6.60], heavily occluded +6.27 [+2.27, +9.76];
>   - SceneLift-F − ControlNet +3.22 [+1.22, +5.21]; SceneLift-F − SceneLift is a tie.
>   - The text says both refiners still lose about half the target's people.
>   - The detector is now described here (its first use); V-E points back to it. The measure is also in the abstract and C1, both marked exploratory.
> - **C3 is now a finding about the copy.**
>   - Table II has an upper block (everything with the copy, Flash3D +seen filled in, Telea's detector numbers) and a lower block (no copy: SceneLift-WB, both Flash3Ds).
>   - V-E reports that at equal input both Flash3Ds tie SceneLift-WB on whole PSNR, people and recall. RE10K leads in the holes (0.82 dB) and the CARLA Flash3D ties there. Telea leads by 1.37 in the holes.
>   - The copy costs RE10K 0.62 dB, so RE10K without the copy keeps the best whole PSNR (23.59).
>   - V-E also gives the declared reading (lead holds only if ours beats both on whole PSNR and recall: it ties both).
>   - The abstract, intro, C3, limitations and conclusion say the same. The human study is tied to V-E, not C3.
> - **Numbers.** Every number was read from the 17 Dec JSONs (val_people, f3dseen). SceneLift-WB+seen − Flash3D (RE10K)+seen whole is +0.0248, so the paper says +0.02, not +0.03.
> - **Length.** The 6-page version is 5,179 words, about 7.5 pages by estimate (± 0.4), with Fig. 1 now about 11 cm tall. All versions pass the structure script, and 46 of 50 references are cited. Cut plan, about −1.2 p:
>   - Fig. 1 with 3 picks instead of 6 (−0.1).
>   - Table I's "Against Flash3D" block moved to the V-D text (−0.07).
>   - Intro 773 → 600 words (−0.17) and abstract 272 → 200 (−0.07).
>   - Sec. IV 546 → 420 (−0.12) and method 1,130 → 950 (−0.17).
>   - Experiments −350 words (−0.25).
>   - Limitations and conclusion −100 (−0.1); the human study shorter once filled.
>   - Alternative: a paid 7th page, if the user confirms IROS's extra-page rule.

> **Draft 3.1 (16 Dec 2026): the strict review's fixes, not committed.** Everything below this box still describes draft 3 (13 Dec), except where the box says otherwise.
> - **Equal cost is the headline.** Table I has a cost column (denoiser runs per view: 1, 2, 8, 16) and three blocks:
>   - equal cost: SceneLift − ControlNet at 1/1, on true geometry, and at 8/8 (per actor +0.15 [+0.10, +0.20], whole −0.10 [−0.13, −0.06]);
>   - SceneLift-F at twice the cost (the 10 and 11 Dec declarations);
>   - against Flash3D: SceneLift at 1 and 8 runs, ControlNet at 8. SceneLift-F − Flash3D moved to the text of V-D.
> - **Cost wording.** Every "ahead on every row" now says "at twice the cost". Sec. III-D adds the local check: at the same cost, the mean of two samples added +0.59 dB (32 val scenes, an older checkpoint, true geometry), against SceneLift-F's +0.06 on the test town.
> - **New references, checked online.** GLIGEN, InstanceDiffusion, MIGC and MagicDrive go in the related work, under grounded generation. The asymmetric VQGAN is credited for conditioning the decoder on known pixels. refs.bib now has 50 entries; the 6-page version cites 46.
> - **Disclosed:**
>   - Flash3D's training (V-D): 15 epochs, 24,315 steps, 3 h 36 min, still improving by +0.09 dB per 5k steps; native 216×384 (224×384 on nuScenes), resized to our frame.
>   - Town15's capture rule and the height range (V-A): 360 walkers; cameras 5–25 m from a random walker with a neighbour within 10 m; ≥ 2 walkers ≥ 20% covered. Tilt 0–20°; lift 0.5–4 / 0–3 / 0–2 m; val mean 1.67 m.
>   - The four declarations in order, by date (IV).
>   - Cityscapes (VI): an earlier SceneLift, 500 pairs, 0.22 m step. People −0.11 [−0.18, −0.03], whole −0.09 [−0.14, −0.03].
> - **Real photos.** C3, the abstract and V-E say the detector gain comes from copying the camera's pixels. Table II has two pending Flash3D+seen rows (TODO). V-H says the human study bears on C3, not C1.
> - **Slots.**
>   - Fig. 1 is now the declared random crops of validation people: target, coarse render, ControlNet, SceneLift, SceneLift-F.
>   - V-B has a TODO for the people-kept-by-a-detector measure on validation.
> - **Writing.**
>   - The text uses no internal names: the four declarations go by date, and KEPT, P-LIFT and A1/A2/F1 are gone.
>   - dB values have two decimals in the text and in Table I; recall fractions are percentage points.
> - **Length.** The 6-page version is 4,854 words, about 6.9 pages by estimate (± 0.4): about 0.9 over the provisional 6. All versions pass the structure script. The cut order below predates these additions.

**Target.** IROS 2027, due 1 Mar 2027.
- Draft 3 adds region-fused sampling (SceneLift-F), the mean of 8 samples, Flash3D at both ends, the order of the four declared tests on Town15, and the human study as fixed on 13 Dec.
- Draft 2 is commit 310fe98. Draft 1 (30 Oct, written for ICCV's 8 pages) is in git history.

**Page limit: PROVISIONAL, 6 pages with the references inside.** No IROS 2027 call is out yet, so this was set on 7 Dec from what could be checked:
- The IROS 2017 and 2020 calls allowed 6 pages plus up to 2 extra pages at a per-page charge, references included.
- ICRA 2026 and 2027 moved to 8 pages including references, with no charge. Nothing says IROS follows.
- The user has not confirmed the limit; they or the advisor may override it.

**The draft.** [paper/main.tex](paper/main.tex) is written toward 6 pages, and by estimate it comes to **about 6.3 (± 0.4)**: about 0.3 over, counting 127 words of visible TODO text. The cut order is below.
- Everything else sits behind ten switches, ranked below, worth about 2 more pages.
- With every switch off, the paper has two tables, two figures and two equations.
- [paper/refs.bib](paper/refs.bib) holds 45 references. The 6-page version cites 41; the long related work cites the other 4.
- **Not compiled:** this PC has no TeX. A script checked the structure instead (braces, `$`, environments, cells per table row, cite keys against the .bib, refs against labels). It ran on the 6-page version, the version with every switch on, and each switch on alone. No problems were found.
- **Placeholders:** figures are framed boxes. Everything not final is a red `\TODO{}` in the PDF or a `% TODO` comment in the source.

**Numbers** come from `new_weekly_plan.txt`. A comment beside each table names its section in the plan.
- Draft 3's Town15 cells were also read from the compare files in Downloads (`fresh_fuse`, `fresh_m8_fuse`, `fresh_mean8`) by a script. They match the plan.
- A few cells come from README.md only. They carry a dagger and a TODO to check them against the job outputs.

**Rules carried over:**
- No image, score or render of the test town (Town15, `carla_data_fresh`) goes into any figure. Its scores are the declared ones only.
- No Queen St or nuScenes image goes into the paper, and none is uploaded or published. The nuScenes figure (switch 5) stays an empty box until the licence decision.
- The paper claims neither IRB approval nor an exemption (the advisor's ruling, 13 Dec).
- The mean of K is a sampling choice, not a contribution. Wherever the mean of 8 beats Flash3D, the same sentence or table says that the ControlNet refiner's mean of 8 does too (+0.70 dB).

---

## Title options

1. **SceneLift: Keeping the People in Single-Image Novel Views of Crowded Streets.** Recommended, and used in main.tex. It is led by people, short, and true to the results.
2. *Every Pedestrian Counts: Object-Grounded Diffusion for Single-Image Novel Views of Crowded Streets.*
3. *SceneLift: Per-Actor Grounded Diffusion for Single-Image Novel View Synthesis of Crowded Streets.* Descriptive and safe.

## One-sentence pitch

From one street photo, SceneLift renders the view of a moved camera and keeps the pedestrians:
- on a held-out town, in tests declared before any score, its people are 0.37 dB better than a matched ControlNet refiner's;
- letting that refiner draw everything outside the actors' boxes puts the combined system ahead of it on every declared row;
- on real nuScenes photos, a pedestrian detector finds about a third more of the target photo's people in its views than in either Flash3D model's.

## Abstract skeleton (the full text, 223 words, is in main.tex)

> Novel views of one street photo could let a robot test its perception from unrecorded camera poses, if the pedestrians survive the move. Single-image view synthesis treats the scene as one picture and blurs, merges or drops people, above all the partly hidden ones.
>
> **What SceneLift does.**
> - It lifts the photo into an object-centric 3D scene and renders the target view.
> - It refines the render with a diffusion model in which every pedestrian and vehicle has its own tokens, each read only where its actor lands.
> - An amodal completer trained on simulator ground truth restores hidden body parts.
>
> **The evaluation** scores each actor on its own pixels, separates kept from invented pixels, and counts the diffusion seed, which commonly shifts a whole test set at once.
>
> **Results.**
> - Declared tests on a held-out CARLA town, estimated geometry: SceneLift beats a matched ControlNet refiner by +0.32 dB per actor and +0.37 dB per person.
> - Letting that refiner draw outside the actors' boxes puts the combined system ahead of it on every declared row.
> - From one sample, Flash3D still leads whole-image PSNR and SSIM. A mean of eight samples overtakes it, for the ControlNet refiner too.
> - On 465 nuScenes pairs, a detector finds about a third more of the people than in either Flash3D model's views.
> - `[TODO: one sentence on the human study.]`

---

## Contributions, the final evidence, and what each does not claim

The four declared tests on Town15 (2,447 frames, 194 camera positions):

| Test | Declared | Compares | Result | Plan section |
|---|---|---|---|---|
| 1 | 1 Dec | SceneLift − ControlNet, one sample, 3 seeds; hidden parts (C2) | C1 holds | j.3 "FINAL, 7 Dec" |
| 2 | 8 Dec | SceneLift − Flash3D, means of 8, 3 seeds | holds, whole +0.51 [+0.34, +0.67] | "FRESH MEAN-OF-8 RESULT, 9 Dec" |
| 3 | 10 Dec | SceneLift-F − ControlNet, one sample, 3 seeds, 11 rule rows | holds, all rows | "RESULT, 11 Dec" under "FRESH-TOWN F1" |
| 4 | 11 Dec | SceneLift-F − ControlNet, means of 8, seed 0, 11 rule rows | holds, all rows | "RESULT, 13 Dec" under "FRESH-TOWN F1 AT THE MEAN OF 8" |

| Claim | What the paper says | Final evidence | Stated limit |
|---|---|---|---|
| **C1** object-grounded refinement | Per-actor tokens, grounded in the target view, with a geometry render. With **estimated** geometry, the gains over a matched ControlNet refiner are **broad and largest on people**. Fused with that refiner by region, the system is ahead of it on every declared row. | **Test 1**, SceneLift − ControlNet:<br>• per actor **+0.321 [+0.267, +0.376]**<br>• people **+0.367 [+0.289, +0.445]**<br>• heavily occluded **+0.287 [+0.222, +0.352]**<br>• all three pass Holm; ahead in each seed (+0.30 / +0.32 / +0.35)<br>• kept pixels +0.131; VGG per actor better<br><br>**Test 3**, SceneLift-F − ControlNet, one sample:<br>• per actor +0.330 [+0.291, +0.368], people +0.363, heavily occluded +0.290 (Holm)<br>• ahead on all 11 rule rows, in each seed: whole +0.057 [+0.046, +0.069], disocclusions +0.026, kept +0.103, SSIM, VGG, LPIPS<br>• fusion costs the actors nothing: SceneLift-F − SceneLift +0.008 [−0.019, +0.035] per actor<br><br>**Test 4**, means of 8: per actor +0.141 [+0.105, +0.178], whole +0.033 [+0.025, +0.042], all 11 rows<br><br>**Elsewhere:**<br>• true geometry: per actor +0.225 [+0.190, +0.259]<br>• Town05 2x2, 3 seeds: +0.18 / +0.22 per actor<br>• validation: the NA-style variant gives about a fifth of the lead<br><br>**Against baselines:**<br>• Flash3D, one sample (SceneLift-F): per actor +0.65, person +0.99, heavily occluded +0.51, LPIPS +0.094<br>• Flash3D, means of 8 (SceneLift-F): whole +0.73 [+0.62, +0.84], per actor +1.51, SSIM and LPIPS better<br>• GEN3C zero-shot: +2.12 per actor; ViewCrafter: +4.43 | **Whole image, test 1:** ControlNet is ahead by 0.114 [0.065, 0.163], and on disocclusions by 0.218. Fusion was built and chosen on validation after test 1 showed this.<br><br>**Flash3D, one sample:** it leads SceneLift-F by 0.87 dB in PSNR, in every seed (1.47 / 0.70 / 0.45), and by 0.023 in SSIM. Only the seed-aware interval [−2.14, +0.40] makes it a tie.<br><br>**The mean of 8 is generic:** ControlNet's mean of 8 also leads Flash3D (whole +0.70, per actor +1.37), and averaging costs LPIPS.<br><br>**What the lead counts:** SceneLift − ControlNet includes the decoder's object branch (open decision 6).<br><br>**Crowding:** the lead does not grow with crowding (validation; behind switch 10). |
| **C2** hidden people | An amodal completer supervised by simulator re-renders recovers hidden person pixels for either refiner. With the completer in both, SceneLift draws hidden parts better. | **The completer:** +1.86 dB pooled on hidden person pixels, Town05, for either refiner. README 7.2 levels: ControlNet 13.75 → 15.61, SceneLift 14.23 → 16.09; to verify.<br><br>**Town15, true geometry** (test 1, RUN 1, job 2950575):<br>• strict hidden parts **+0.292 [+0.175, +0.412]** on 1,288 people<br>• at least 20% hidden: +0.286 [+0.163, +0.408]<br>• limbs found +0.031 [+0.005, +0.057]<br>• silhouette recall +0.033 [+0.007, +0.059] | **True geometry only.**<br>• Estimated geometry: a tie, +0.04 [−0.13, +0.22] (RUN 2, job 3006818).<br>• On unseen parts ControlNet is ahead, −0.19 [−0.33, −0.06].<br>• With estimated depth, the completer paints only 2.2% of hidden person pixels. |
| **C3** real photos | On real photos, a pedestrian detector finds more of the people in SceneLift's views than in both Flash3D models', at equal or better precision and with lower LPIPS. | **465 nuScenes pairs, 145 scenes, one seed** ("Standing on nuScenes"; detector: j.1 RESULT 1 Dec, job 2939720).<br><br>**SceneLift-WB +seen vs Flash3D CARLA:**<br>• whole +0.16 [−0.02, +0.33], a tie<br>• people +0.49; static people +1.27<br>• LPIPS −0.018<br><br>**vs Flash3D RE10K:** people +0.28, static people +0.63, LPIPS −0.026.<br><br>**Detector recall:**<br>• +0.105 [+0.070, +0.138] vs Flash3D CARLA<br>• +0.095 [+0.066, +0.127] vs RE10K<br>• precision +0.046 / +0.007<br><br>**Warp-back vs its control, holes:** +0.968 [+0.726, +1.236]. | **Losses:**<br>• RE10K leads whole-image PSNR by 0.59 [0.46, 0.73].<br>• Telea inpainting leads in the holes by 1.37 (LPIPS equal).<br><br>**Credit:** the recall gain comes from keeping the camera's pixels. Every +seen view is within 0.002.<br><br>**Not tested on real photos:** fusion and the mean of 8.<br><br>**Open:** whether the baselines also get +seen (open decision 13).<br><br>**Pending:** the human study (V-H). |
| **C4** provenance- and seed-aware protocol | A seed is one noise pattern shared by every image of a pass. Absolute levels, and comparisons with a deterministic model, need seed-aware intervals. Paired model-vs-model rows are sound. | **Town15, by seed** (j.3, WHY THE SEEDS MOVE):<br>• SceneLift whole 17.13 / 17.91 / 18.17<br>• SceneLift − ControlNet −0.12 / −0.12 / −0.10, so it moves 0.02<br>• SceneLift vs Flash3D −1.65 / −0.87 / −0.61<br>• cluster CI [−1.15, −0.94] vs seed-aware [−2.33, +0.25]<br>• means of 8: the seed SD of the level falls from 0.54 to 0.087 dB (switch 7)<br><br>**Provenance:** GEN3C loses on kept pixels, KEPT +2.09 [+1.70, +2.47] (switch 6). | Our own earlier single-seed validation numbers carry the same unmeasured spread. V-F says so when the seed switch (rank 7) is on. |

## What the paper says plainly (keep these sentences through every cut)

All eight are in the 6-page version.

1. On test 1, the ControlNet refiner is ahead on the whole image by 0.11 dB.
2. From one sample, Flash3D trained on CARLA leads whole-image PSNR by 0.87 dB over SceneLift-F, and SSIM. It is ahead in every seed; only the seed-aware interval makes it a tie.
3. The mean of 8 that overtakes Flash3D is generic: the ControlNet refiner's mean of 8 leads Flash3D by +0.70 dB too, and averaging costs LPIPS.
4. On nuScenes, Flash3D's RealEstate10K model leads whole-image PSNR by 0.59 dB.
5. Telea inpainting beats the refiner in the holes by 1.37 dB PSNR.
6. C2 holds on true geometry only.
7. The detector gain comes from keeping the camera's pixels, not from the refiner.
8. Town15 served four declared tests. Fusion and the mean of 8 were built after test 1 showed the whole-image losses. "Nothing changed after the first score" is said of test 1 (C1) only.

---

## Page budget: 6 pages with the references inside (provisional)

These are estimates from word counts, since nothing was compiled.
- The 6-page version has 4,306 words of running text, at about 1,040 words a full page. 127 of them are visible TODO text.
- Headings and paragraph ends cost about 0.5 page more.
- The floats (title block, two figures, two tables, two equations) take about 1.0 page.
- The 41 references take about 0.65 page.
- The total is **about 6.3 pages (± 0.4)**: about 0.3 over. Compile first; if it runs over, cut in the order given below.

| Section | Contents (6-page version) | Floats | Words now | Pages (est.) |
|---|---|---|---|---|
| Title, abstract | People-led abstract | | 223 | 0.4 |
| I Introduction | Why actors and crowds; the gap; SceneLift and SceneLift-F; the protocol and the declared tests; results with the losses; C1–C4 | Fig. 1 (teaser) | 670 | 0.85 |
| II Related work | Single-image NVS; render-and-refine; objects and amodal completion | | 160 | 0.2 |
| III Method | A lifting; B amodal front-end; C grounded per-actor tokens and training (UniPC, 30 steps, guidance 3.0); D region-fused sampling (Eq. 1) and the mean of K; E provenance decoder and object branch; F real photos (+seen, warp-back) | Fig. 2 (pipeline, 2 columns) | 1,044 | 1.35 |
| IV Evaluation protocol | Pixel provenance; per-actor scores, cluster bootstrap, Holm; hidden parts; seed-aware intervals (Eq. 2); the four declared tests and the 11 rule rows | | 553 | 0.6 |
| V-A Setup | Data, moves, test-town selection, models | | 230 | 0.25 |
| V-B Main results | Test 1 (C1); region fusion (tests 3 and 4) | Table I (2 columns) | 227 | 0.55 |
| V-C Hidden people | Completer gain; strict hidden parts; true vs estimated, all in text | | 140 | 0.15 |
| V-D Published baselines | Flash3D at both ends, with the generic-mean caveat; GEN3C and ViewCrafter in one sentence | | 165 | 0.17 |
| V-E Real photos | The +seen TODO; nuScenes; warp-back vs control; Telea; detector check | Table II | 264 | 0.45 |
| V-F Seeds | The worked example, in text | | 112 | 0.12 |
| V-G Ablations | NA-style variant, the decoder, fusion vs paste, in text | | 121 | 0.13 |
| V-H Human study | The fixed design in one paragraph; results TODO | | 135 | 0.14 |
| VI Limitations, VII Conclusion, acknowledgment | | | 261 | 0.27 |
| References | 41 entries | | | 0.65 |
| **Total** | | | **4,306** | **≈ 6.3** |

When the human study has run, its results need about 0.1–0.15 page more: the three shares with their intervals, in text or a small table. Take it from the cut list below.

### Optional pages, ranked (up to 2 more pages)

Each item is a switch near the top of main.tex. Turn on ranks 1, 2, 3 and so on by uncommenting the matching `\opt...true` line. Each switch puts its item in the right place, and a few replace a short version of the same passage.

| Rank | Switch | What it adds | Est. pages | Running total |
|---|---|---|---|---|
| 1 | `\optQualGridtrue` | A qualitative CARLA grid (2 columns): turn, orbit and sideways step × source, Flash3D, ControlNet, SceneLift(-F), truth, with enlarged people. Validation town or Town05 only; **the figure still has to be made.** | 0.30 | 0.30 |
| 2 | `\optHiddenDetailtrue` | The hidden-people table (C2): Town15 true vs estimated, every row, plus the Town05 completer levels. The 6-page version gives the key numbers in text only. | 0.25 | 0.55 |
| 3 | `\optAblationstrue` | The ablation table (NA-style variant, decoder rows, and the sampling rows: SceneLift, SceneLift-F, paste, adapter) and its full paragraph | 0.25 | 0.80 |
| 4 | `\optRuleRowstrue` | A table of all 11 declared rule rows of tests 3 and 4 (one sample and mean of 8) | 0.20 | 1.00 |
| 5 | `\optRealFigtrue` | The nuScenes figure with detector boxes. **Licence decision first** (open decision 7); the box stays empty until then. | 0.12 | 1.12 |
| 6 | `\optTownFivetrue` | The Town05 table (2x2 rows; GEN3C and ViewCrafter with intervals) and the KEPT sentence on GEN3C | 0.20 | 1.32 |
| 7 | `\optSeedDetailtrue` | The seed table (every model's level by seed), the mean-of-8 seed spread, and the caveat about single-seed comparisons, including our own earlier validation numbers | 0.15 | 1.47 |
| 8 | `\optProvMaptrue` | A provenance-map figure (validation town): photo, render, kept / disoccluded / sky / outside map, truth | 0.12 | 1.59 |
| 9 | `\optRelatedLongtrue` | The longer related work. It adds SynSin, 3D Gaussians, OmniRe, amodal segmentation, and a paragraph on evaluating generative NVS. | 0.25 | 1.84 |
| 10 | `\optExtraDetailtrue` | Crowd strata; the seed-0 whole-image remark; SceneLift-WB on CARLA; design rationale; the 41-pixel statistic; the Town05 power note; the nuScenes pair details | 0.25 | 2.09 |

- **One extra page** is ranks 1–4 (about 1.0 page).
- **Two extra pages** is all ten (about 2.1 pages), a little over; drop rank 10 or 9 if the compiled version shows it.

### If the compiled 6-page version runs over, cut in this order

| # | Cut | Saves |
|---|---|---|
| 1 | V-G ablations → two sentences (the NA-style fifth; "the tokens carry the lead"); the fusion sentence stays in V-B | ~0.06 p |
| 2 | Four secondary references: Cityscapes, Satterthwaite (keep Welch), FPN, classifier-free guidance | ~0.06 p |
| 3 | Introduction paragraph 4 (the protocol) → two sentences, since Sec. IV covers it | ~0.05 p |
| 4 | Table I: drop the true-geometry row and put "+0.225 per actor" back into the text of V-B | ~0.04 p |
| 5 | Abstract → about 190 words | ~0.03 p |
| 6 | Last resort: V-D's GEN3C and ViewCrafter sentence behind switch 6 (the 6-page version then has no video-diffusion baseline) | ~0.04 p |
| | **Total** | **~0.28 p** |

Never cut:
- the plain-loss sentences above;
- the declared-tests paragraph (IV), including the order of the four tests;
- the seed worked example (V-F), which is C4's only evidence;
- Table I, and the generic-mean caveat beside every mean-of-8 win over Flash3D.

---

## Tables (all filled in main.tex)

The 6-page version has Tables I and II. Optional tables take numbers in order of appearance when their switches are on.

| # (6-page) | Label | Contents | Source in the plan |
|---|---|---|---|
| I | `tab:fresh` | **Town15, all four tests** (2 columns):<br>• one sample: SceneLift − ControlNet, est. (test 1, Holm) and true; SceneLift-F − ControlNet (test 3, Holm); SceneLift-F − Flash3D (test 3)<br>• means of 8: SceneLift-F − ControlNet (test 4, Holm); SceneLift-F − Flash3D (test 4); ControlNet − Flash3D (test 2)<br>• columns: per actor, people, heavily occluded; whole PSNR, SSIM, LPIPS; the test | j.3 "FINAL, 7 Dec"; "FRESH MEAN-OF-8 RESULT, 9 Dec"; "RESULT, 11 Dec" (FRESH-TOWN F1); "RESULT, 13 Dec" (FRESH-TOWN F1 AT THE MEAN OF 8) |
| II | `tab:real` | **nuScenes, 465 pairs.** Unchanged from draft 2.<br>• Rows: SceneLift-WB, SceneLift and ControlNet (+seen); seen + Telea; both Flash3Ds<br>• Columns: whole / holes / people PSNR, LPIPS, detector recall / precision | "Standing on nuScenes"; j.1 RESULT 1 Dec |
| opt. 2 | `tab:hidden` | **Hidden people on Town15**, true vs estimated geometry: strict hidden parts, ≥ 20% hidden, silhouette recall, limbs, unseen; Town05 completer levels† | j.3 RUN 1 / RUN 2; "WHERE THE PROJECT STANDS" |
| opt. 3 | `tab:ablations` | **Validation town, one seed.**<br>• SceneLift vs NA-style vs ControlNet; the decoder's gain; the pair with the decoder in both<br>• sampling, minus ControlNet: SceneLift +0.43 / SceneLift-F +0.45 / paste +0.48 / adapter +0.45 per actor; whole −0.02 / +0.07 / +0.08 / +0.10 | "RESULT 18 Nov"; PUSH (23 Nov) b; the 10 Dec Sol result (fusion) |
| opt. 4 | `tab:rules` | **All 11 rule rows of tests 3 and 4**, SceneLift-F − ControlNet, one sample and mean of 8 | "RESULT, 11 Dec" and "RESULT, 13 Dec" |
| opt. 6 | `tab:town05` | **Held-out Town05, true geometry.**<br>• 2x2 rows (27 Oct refiners, 3 seeds)<br>• GEN3C and ViewCrafter zero-shot<br>• †cells from README 7.1 / 7.3 | "WHERE THE PROJECT STANDS"; "23 Nov, GEN3C RESULT" |
| opt. 7 | `tab:seeds` | **Whole-image level by seed for every model, and paired differences by seed** | j.3 WHY THE SEEDS MOVE; RUN 2 |
| (new) | — | Human study: share of trials choosing SceneLift-WB in each of 3 comparisons, two-way bootstrap, Holm. **TODO: collection closes 21 Dec** | "HUMAN STUDY: SETUP FIXED 13 Dec 2026"; study_2afc.py |

## Figures (all placeholders in main.tex)

| # | Label | Contents | Constraint |
|---|---|---|---|
| 1 | `fig:teaser` | One crowded street: source, moved camera, target from Flash3D / ControlNet / SceneLift-F beside the truth, and two enlarged pedestrian crops, one partly hidden in the source | Town05 or validation town only, **never Town15** |
| 2 | `fig:pipeline` | Vector drawing: parse → completer → lift → render → refiner (ControlNet branch + grounded actor tokens) → region-fused sampling (ControlNet outside the boxes) → provenance decoder; inset of one actor's 4x4 tokens and its cells (2 columns) | Draw by hand; no data |
| opt. 1 | `fig:qual` | Qualitative grid across the three camera moves (2 columns) | Town05 or validation town only |
| opt. 5 | `fig:real` | 2–3 nuScenes test pairs with the detector's boxes | **Licence decision first** (open decision 7); empty box until then; never uploaded |
| opt. 8 | `fig:provmap` | A provenance map: photo, coarse render, kept / disoccluded / sky / outside map, target | Validation town only |

The video attachment can hold what the page limit drops: qualitative grids, moves along a path, more hidden people. It must follow the same rules.

## Numbers and facts to check before submission

- **SceneLift-F − Flash3D, one sample, whole image** (Table I and V-D): the seed-aware interval [−2.14, +0.40] and the per-seed values (1.47 / 0.70 / 0.45) were derived by hand in the plan (7 Dec SceneLift − Flash3D per seed plus SceneLift-F − SceneLift per seed). Recompute them with a merged compare if the tool allows.
- **Dagger intervals in Table I:** the actor rows against Flash3D count camera positions only (no seed term). Replace them with seed-aware intervals if a merged compare gives them, or keep the dagger.
- **Dagger cells from README** sit behind switches:
  - the Town05 pooled levels (switch 2);
  - Town05 people and whole-image intervals, and ViewCrafter's interval and people cell (switch 6).
- **refs.bib.** Check every entry against the publisher's page, starting with those marked "TODO verify":
  - new in draft 3: UniPC (pages), MultiDiffusion (pages, PMLR vol. 202), and whether Mixture of Diffusers has a later venue;
  - from draft 2: OmniRe, Flash3D (venue), ViewCrafter (volume and pages), GEN3C, FreeVS, StreetCrafter, Neural Assets, GenAssets, UniDepth (pages), Bouthillier et al.
- **Training details** (III-C TODO): batch size, learning rate, A100-hours per run, seconds per image. The sampler, steps and guidance are now in the text (UniPC, 30 steps, guidance 3.0, from the code defaults and the recorded results).
- **Real-photo segmenter** (III-A TODO): which segmenter runs on nuScenes.
- **Ablation intervals** (V-G and switch 3): the bootstrap unit of each row, frames or camera positions.

---

## Open decisions (for the user and the advisor)

1. **Page limit and format.**
   - The 6 pages with references are provisional until the IROS 2027 call is out. By estimate the 6-page version is about 0.3 page over; compile before cutting.
   - If the call keeps the extra-page charge, decide whether to pay for one or two pages. Ranks 1–4 fill one page; all ten fill about two.
   - Also settle from the call:
     - the template (IEEEtran or PaperCept `ieeeconf`; switching takes two lines);
     - whether review is double-blind (this decides the author block and the acknowledgment);
     - whether a supplement is allowed, or only a video;
     - the abstract's word limit (the draft's abstract has 223 words).
2. **Headline models and names.**
   - Test 1 names SceneLift (A1) against ControlNet (A2), so C1's claim stays on A1. Tests 3 and 4 name SceneLift-F (F1 = A1 fused with A2).
   - The draft uses SceneLift-WB for real photos.
   - Should SceneLift-F take the plain name? Recommended: no. Keep "SceneLift" for the token model and "SceneLift-F" for the fused sampler, so each test's model stays clear.
3. **Title.** Option 1 is recommended.
4. **How plainly to show the losses.** The draft states Flash3D's one-sample lead in the abstract, introduction, results, limitations and conclusion, and keeps Telea as a row of Table II. Recommended: keep it that way. C1 is argued from people, perceptual quality and the detector check.
5. **Human study.**
   - The advisor ruled on 13 Dec that no IRB submission is needed. The paper claims neither IRB approval nor an exemption; V-H says only that adult volunteers gave informed consent and took part anonymously.
   - The design was fixed on 13 Dec, with at least 13 participants. Collection closes 21 Dec 2026, 23:59 IST.
   - Ask the advisor whether the IROS call needs an ethics statement for human-subject data, and what it should say.
   - If the results are short of 13 valid participants on 21 Dec, decide between reporting what there is, with that number, or dropping V-H.
6. **What the declared lead measures.** SceneLift − ControlNet includes the decoder's object branch, which only SceneLift can feed.
   - The plan queued the validation same-decoder compares on 25 Nov (`method_vs_cn_samedec.json`, true and estimated geometry; CPU, seconds). They were never reported.
   - On validation, the branch alone gave +0.15 per actor, which includes 10k extra decoder steps; the clean local estimate was +0.13.
   - The choice: run the two compares and split the lead between tokens and branch, or describe C1 as the whole system, as the draft now does.
7. **Figures and licences.**
   - Teaser and qualitative grid: from Town05 or validation, never Town15.
   - nuScenes is CC BY-NC-SA 4.0 and IEEE asks for a copyright transfer. Check whether its images may be printed. Otherwise, use CARLA-only figures and show nuScenes only in the video, if even there.
   - Queen St photos: never.
8. **The ranking of the optional pages.** HiddenDetail moved to rank 2 because the 6-page version no longer has a hidden-people table. RuleRows (rank 4) lists the 11 rows that tests 3 and 4 were decided on. Swap ranks if the advisor values the ablation table more.
9. **Town05 in the paper.** In the 6-page version, the GEN3C and ViewCrafter results appear only as a sentence. Their table is switch 6, and its 2x2 rows use the 27 Oct refiners.
10. **Release statement.** What is released:
    - code, the written declarations, the Town15 manifest and the evaluation scripts;
    - which licences bind: UniDepth CC BY-NC 4.0, nuScenes terms, Flash3D's licence.
11. **The 41-pixel statistic.** It is now behind switch 10. It comes from the 52 Queen St photos (QA, never shown). Cite them as "52 street photos of our own", or drop the number.
12. **Authors, order and acknowledgment**, including compute on ASU Sol.
13. **Keep-the-seen-pixels for the baselines on real photos.** Table II gives +seen to SceneLift-WB, SceneLift, ControlNet and Telea, and none to either Flash3D. Should the baselines also get it, or only SceneLift? The user prefers SceneLift only. The table stays as it is, with a visible TODO, until this is decided.
    - The 13 Dec Queen St check (not for the paper): +seen leaves the holes pixel-identical, while the other models redraw the seen pixels.
    - If the ControlNet and Telea +seen rows go, V-E loses its evidence that the recall gain comes from keeping the pixels. "SceneLift-WB without it loses 0.082" would then carry that sentence alone.
14. **The mean of 8.** The draft treats it as a sampling choice and reports it beside single samples in Table I, always with ControlNet's own mean of 8 against Flash3D. Keep it in Table I (recommended), or move it to V-D's text.
15. **Four uses of Town15.** The draft says that fusion and the mean of 8 were built after test 1, and says in the limitations that the test town served four declared tests. Keep both (recommended): a reviewer who finds the dates will look for them.
