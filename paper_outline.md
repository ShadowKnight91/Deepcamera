# SceneLift: paper outline (draft 2, 7 Dec 2026, IROS 2027)

**Target.** IROS 2027, due 1 Mar 2027. This draft replaces draft 1 (30 Oct, written for ICCV's 8 pages), which is in git history.

**Page limit: PROVISIONAL, 6 pages with the references inside.** No IROS 2027 call is out yet, so this was set on 7 Dec from what could be checked:
- The IROS 2017 and 2020 calls allowed 6 pages plus up to 2 extra pages at a per-page charge, references included.
- ICRA 2026 and 2027 moved to 8 pages including references, with no charge. Nothing says IROS follows.
- The user has not confirmed the limit; they or the advisor may override it.

**The draft.** [paper/main.tex](paper/main.tex) is written to the 6 pages. Everything cut for space stays in the file behind nine switches, ranked below, worth about 1.6 more pages. With every switch off, the paper has three tables and two figures. [paper/refs.bib](paper/refs.bib) holds 42 references: the 6-page version cites 38, and the long related work cites the other 4.
- **Not compiled:** this PC has no TeX. A script checked the structure instead: braces, `$`, environments, cells per table row, cite keys against the .bib, and refs against labels. It checked the 6-page version, the version with every switch on, and each switch on alone. No problems were found.
- **Placeholders:** figures are framed boxes. Everything not final is a red `\TODO{}` in the PDF or a `% TODO` comment in the source.

**Numbers** all come from `new_weekly_plan.txt`. A comment beside each table names its section in the plan. A few cells come from README.md only; they carry a dagger and a TODO to check them against the job outputs.

**Rules carried over:**
- No image, score or render of the test town (Town15, `carla_data_fresh`) goes into any figure. Its scores are the declared ones only.
- No photo from `real_photos/` or nuScenes is uploaded or published while drafting. Figures come only from local files, and printing nuScenes images is an open decision.

---

## Title options

1. **SceneLift: Keeping the People in Single-Image Novel Views of Crowded Streets.** Recommended, and used in main.tex. It is led by people, short, and true to the results.
2. *Every Pedestrian Counts: Object-Grounded Diffusion for Single-Image Novel Views of Crowded Streets.*
3. *SceneLift: Per-Actor Grounded Diffusion for Single-Image Novel View Synthesis of Crowded Streets.* Descriptive and safe.

## One-sentence pitch

From one street photo, SceneLift renders the view of a moved camera and keeps the pedestrians:
- on a held-out town, in a test declared before any score, its people are 0.37 dB better than a matched ControlNet refiner's and 0.99 dB better than Flash3D's;
- on real nuScenes photos, a pedestrian detector finds about a third more of the target photo's people in its views than in either Flash3D model's.

## Abstract skeleton (final numbers; the full text, 193 words, is in main.tex)

> Novel views of a single street photo could let a robot test its perception from unrecorded camera poses, if the pedestrians survive the move. Single-image NVS treats the scene as one picture and blurs, merges or drops people, above all the partly hidden ones.
>
> **What SceneLift does.**
> - It lifts the photo into an object-centric 3D scene and renders the target view.
> - It refines the render with a diffusion model in which every pedestrian and vehicle has its own tokens. Each actor's tokens are read only where that actor lands.
> - An amodal completer trained on simulator ground truth restores hidden body parts.
>
> **The evaluation.** It scores each actor on its own pixels and separates kept from invented pixels. It also counts the diffusion seed, which under common practice shifts a whole test set at once.
>
> **Results.**
> - On a held-out CARLA town (declared test, estimated geometry), SceneLift beats a matched ControlNet refiner by +0.32 dB per actor and +0.37 dB per person.
> - It beats Flash3D by +0.99 dB per person, while Flash3D leads whole-image PSNR.
> - On 465 nuScenes pairs, a detector finds about a third more of the people than in either Flash3D model's views.
> - `[TODO: one sentence on the human study.]`

---

## Contributions, the final evidence, and what each does not claim

| Claim | What the paper says | Final evidence (plan section) | Stated limit |
|---|---|---|---|
| **C1** object-grounded refinement | Per-actor tokens, grounded in the target view, together with a geometry render. With **estimated** geometry, the gains over a matched ControlNet refiner are **broad and largest on people**. | **Declared test, Town15** (2,447 frames, 194 positions, 3 seeds; j.3 "FINAL, 7 Dec"). SceneLift − ControlNet:<br>• per actor **+0.321 [+0.267, +0.376]**<br>• people **+0.367 [+0.289, +0.445]**<br>• heavily occluded **+0.287 [+0.222, +0.352]**<br>• all three pass Holm; ahead in each seed (+0.30 / +0.32 / +0.35)<br>• kept pixels +0.131; VGG per actor better<br><br>**Elsewhere:**<br>• true geometry: per actor +0.225 [+0.190, +0.259]<br>• Town05 2x2, 3 seeds: +0.18 / +0.22 per actor<br>• validation: +0.20 [+0.16, +0.24] per actor over a Neural Assets-style variant<br><br>**Against baselines:**<br>• Flash3D: per actor +0.64 [+0.40, +0.87], person +0.99 [+0.80, +1.18], heavily occluded +0.50, VGG better<br>• GEN3C zero-shot: +2.12 per actor; ViewCrafter: +4.43 | **Whole image:**<br>• ControlNet is ahead by 0.114 [0.065, 0.163], and on disocclusions by 0.218.<br>• Flash3D leads by 1.04 and is ahead in every seed (1.65 / 0.87 / 0.61); a tie only by the seed-aware interval [−2.33, +0.25].<br><br>**What the lead counts:** SceneLift − ControlNet includes the decoder's object branch (open decision 6).<br><br>**Crowding:** the lead does not grow with crowding (validation; the sentence is behind a switch, rank 9). |
| **C2** hidden people | An amodal completer supervised by simulator re-renders recovers hidden person pixels for either refiner. With the completer in both, SceneLift draws hidden parts better. | **The completer:** +1.86 dB pooled on hidden person pixels, Town05, for either refiner. README 7.2 levels ControlNet 13.75 → 15.61, SceneLift 14.23 → 16.09; to verify.<br><br>**Town15, true geometry** (RUN 1, job 2950575):<br>• strict hidden parts **+0.292 [+0.175, +0.412]** on 1,288 people<br>• at least 20% hidden: +0.286 [+0.163, +0.408]<br>• limbs found +0.031 [+0.005, +0.057]<br>• silhouette recall +0.033 [+0.007, +0.059] | **True geometry only.**<br>• Estimated geometry: a tie, +0.04 [−0.13, +0.22] (RUN 2, job 3006818).<br>• On unseen parts ControlNet is ahead, −0.19 [−0.33, −0.06].<br>• With estimated depth, the completer paints only 2.2% of hidden person pixels. |
| **C3** real photos | On real photos, a pedestrian detector finds more of the people in SceneLift's views than in both Flash3D models', at equal or better precision and with lower LPIPS. | **465 nuScenes pairs, 145 scenes, one seed** ("Standing on nuScenes"; detector: j.1 RESULT 1 Dec, job 2939720).<br><br>**SceneLift-WB +seen vs Flash3D CARLA:**<br>• whole +0.16 [−0.02, +0.33], a tie<br>• people +0.49; static people +1.27<br>• LPIPS −0.018<br><br>**vs Flash3D RE10K:** people +0.28, static people +0.63, LPIPS −0.026.<br><br>**Detector recall:**<br>• +0.105 [+0.070, +0.138] vs Flash3D CARLA<br>• +0.095 [+0.066, +0.127] vs RE10K<br>• precision +0.046 / +0.007<br><br>**Warp-back vs its CTL control, holes:** +0.968 [+0.726, +1.236]. | **Losses:**<br>• RE10K leads whole-image PSNR by 0.59 [0.46, 0.73].<br>• Telea inpainting leads in the holes by 1.37 (LPIPS equal).<br><br>**Credit:** the recall gain comes from keeping the camera's pixels. Every +seen view is within 0.002.<br><br>**Pending:** the human study (V-H). |
| **C4** provenance- and seed-aware protocol | A seed is one noise pattern shared by every image of a pass. Absolute levels and comparisons with a deterministic model need seed-aware intervals. Paired model-vs-model rows are sound. | **Town15, by seed** (j.3, WHY THE SEEDS MOVE):<br>• SceneLift whole 17.13 / 17.91 / 18.17<br>• SceneLift − ControlNet −0.12 / −0.12 / −0.10, i.e. it moves 0.02<br>• vs Flash3D −1.65 / −0.87 / −0.61<br>• cluster CI [−1.15, −0.94] vs seed-aware [−2.33, +0.25]<br><br>**Provenance:** GEN3C loses on kept pixels, KEPT +2.09 [+1.70, +2.47]. | Our own earlier single-seed validation numbers carry the same unmeasured spread. V-F says so when the seed switch (rank 6) is on. |

## What the paper says plainly (keep these sentences through every cut)

All six are in the 6-page version.

1. On the declared test, the ControlNet refiner is ahead on the whole image by 0.11 dB.
2. Flash3D trained on CARLA leads whole-image PSNR by 1.04 dB and is ahead in every seed. Only the seed-aware interval makes it a tie.
3. On nuScenes, Flash3D's RealEstate10K model leads whole-image PSNR by 0.59 dB.
4. Telea inpainting beats the refiner in the holes by 1.37 dB PSNR.
5. C2 holds on true geometry only.
6. The detector gain comes from keeping the camera's pixels, not from the refiner.

---

## Page budget: 6 pages with the references inside (provisional)

These are estimates from word counts, since nothing was compiled.
- The 6-page version has about 3,930 words of running text, at about 1,040 words a full page.
- Headings and paragraph ends cost about 0.5 page more.
- The floats (title block, two figures, three tables, one equation) take about 1.1 pages.
- The 38 references take about 0.6 page.
- The total is **about 6.0–6.1 pages (± 0.4)**. Compile first, and if it runs over, cut in the order given below.

| Section | Contents (6-page version) | Floats | Words now | Pages (budget) |
|---|---|---|---|---|
| Title, abstract | People-led abstract | | 193 | 0.4 |
| I Introduction | Why actors and crowds; the gap; SceneLift in one paragraph; the protocol; results with the losses; C1–C4 | Fig. 1 (teaser) | 642 | 0.8 |
| II Related work | Single-image NVS; render-and-refine; objects and amodal completion | | 160 | 0.2 |
| III Method | A lifting; B amodal front-end; C grounded per-actor tokens and training; D provenance decoder and object branch; E real photos (+seen, warp-back) | Fig. 2 (pipeline, 2 columns) | 893 | 1.2 |
| IV Evaluation protocol | Pixel provenance; per-actor scores, cluster bootstrap, Holm; hidden parts; seed-aware intervals (Eq. 1); the declared test | | 494 | 0.55 |
| V-A Setup | Data, moves, test-town selection, models | | 227 | 0.25 |
| V-B Main result | The declared verdict, true geometry, SceneLift-WB | Table I (2 columns) | 230 | 0.55 |
| V-C Hidden people | Completer gain; strict hidden parts; true vs estimated | Table II | 133 | 0.3 |
| V-D Published baselines | Flash3D; GEN3C and ViewCrafter zero-shot, in text | | 149 | 0.15 |
| V-E Real photos | nuScenes; warp-back vs control; Telea; detector check | Table III | 272 | 0.45 |
| V-F Seeds | The worked example, in text | | 122 | 0.15 |
| V-G Ablations | NA-style variant and the decoder, in text | | 124 | 0.15 |
| V-H Human study | Declared protocol in one paragraph; results TODO | | 80 | 0.1 |
| VI Limitations, VII Conclusion | | | 212 | 0.25 |
| References | 38 entries | | | 0.6 |
| **Total** | | | **3,930** | **≈ 6.0–6.1** |

When the human study has run, its results need room in the 6-page version: one small table and about three sentences, roughly 0.15 page. Take it from the over-run list below.

### Optional pages, ranked (up to 2 more pages)

Each item is a switch near the top of main.tex. Turn on ranks 1, 2, 3 and so on by uncommenting the matching `\opt...true` line. Each switch puts its item in the right place, and a few replace a short version of the same passage.

| Rank | Switch | What it adds | Est. pages | Running total |
|---|---|---|---|---|
| 1 | `\optQualGridtrue` | A qualitative CARLA grid (2 columns): turn, orbit and sideways step × source, Flash3D, ControlNet, SceneLift, truth, with enlarged people. Validation town or Town05 only; **the figure still has to be made.** | 0.30 | 0.30 |
| 2 | `\optAblationstrue` | The ablation table (NA-style variant, decoder rows) and its full paragraph | 0.20 | 0.50 |
| 3 | `\optRealFigtrue` | The nuScenes figure with detector boxes. **Licence decision first** (open decision 7). | 0.12 | 0.62 |
| 4 | `\optTownFivetrue` | The Town05 table (2x2 rows; GEN3C and ViewCrafter with intervals) and two sentences | 0.20 | 0.82 |
| 5 | `\optHiddenDetailtrue` | The fuller hidden-people table: Town05 completer levels and the low-frequency row | 0.10 | 0.92 |
| 6 | `\optSeedDetailtrue` | The seed table (every model's level by seed) and the caveat about single-seed comparisons, including our own earlier validation numbers | 0.15 | 1.07 |
| 7 | `\optProvMaptrue` | A provenance-map figure (validation town): photo, render, kept / disoccluded / sky / outside map, truth | 0.12 | 1.19 |
| 8 | `\optRelatedLongtrue` | The longer related work. It adds SynSin, 3D Gaussians, OmniRe, amodal segmentation, and a paragraph on evaluating generative NVS. | 0.25 | 1.44 |
| 9 | `\optExtraDetailtrue` | Crowd strata; the seed-0 whole-image remark; design rationale (identity across views, why grounding); the Town05 power note; the nuScenes pair details | 0.20 | 1.64 |

- **One extra page** is ranks 1–5 (about 0.9 page).
- **Two extra pages** is all nine (about 1.6 pages), with room left for the human study's results and the video's still frames.

### If the compiled 6-page version runs over, cut in this order

| # | Cut | Saves |
|---|---|---|
| 1 | Table II → two sentences (its key numbers are already in the text of V-C) | ~0.1 p |
| 2 | V-H → one sentence in V-E until the study has results | ~0.06 p |
| 3 | Four secondary references: Cityscapes, Satterthwaite (keep Welch), FPN, classifier-free guidance | ~0.06 p |
| 4 | Table I caption shortened; Fig. 1 box at 3.2 cm | ~0.05 p |
| 5 | The 41-pixel sentence in the introduction, if the advisor drops it anyway (open decision 11) | ~0.03 p |
| | **Total** | **~0.3 p** |

Never cut:
- the plain-loss sentences above;
- the declaration paragraph (IV);
- the seed worked example (V-F), which is C4's only evidence;
- Table I.

---

## Tables (all filled in main.tex)

The 6-page version has Tables I–III. Optional tables take numbers in order of appearance when their switches are on.

| # (6-page) | Label | Contents | Source in the plan |
|---|---|---|---|
| I | `tab:fresh` | **The declared test, Town15, 3 seeds merged.**<br>• SceneLift − ControlNet, est. (the declared rows, Holm) and true<br>• SceneLift-WB − SceneLift<br>• SceneLift and SceneLift-WB − Flash3D<br>• Columns: per actor, people, heavily occluded, whole, VGG (2 columns) | j.3 "FINAL, 7 Dec" |
| II | `tab:hidden` | **Hidden people on Town15**, true vs estimated geometry: strict hidden parts, ≥ 20% hidden, silhouette recall, limbs, unseen. Switch 5 swaps in the fuller version (Town05 levels†, low-frequency row). | j.3 RUN 1 / RUN 2; "WHERE THE PROJECT STANDS" |
| III | `tab:real` | **nuScenes, 465 pairs.**<br>• Rows: SceneLift-WB, SceneLift and ControlNet (+seen); seen + Telea; both Flash3Ds<br>• Columns: whole / holes / people PSNR, LPIPS, detector recall / precision | "Standing on nuScenes"; j.1 RESULT 1 Dec |
| opt. 2 | `tab:ablations` | **Validation town, one seed.**<br>• SceneLift vs NA-style vs ControlNet<br>• The decoder's gain; the pair with the decoder in both | "RESULT 18 Nov"; PUSH (23 Nov) b |
| opt. 4 | `tab:town05` | **Held-out Town05, true geometry.**<br>• 2x2 rows (27 Oct refiners, 3 seeds)<br>• GEN3C and ViewCrafter zero-shot<br>• †cells from README 7.1 / 7.3 | "WHERE THE PROJECT STANDS"; "23 Nov, GEN3C RESULT" |
| opt. 6 | `tab:seeds` | **Whole-image level by seed for every model, and paired differences by seed** | j.3 WHY THE SEEDS MOVE; RUN 2 |
| (new) | — | Human study: share preferring SceneLift-WB in each of 3 comparisons, two-way bootstrap, Holm. **TODO: not run** | `docs/irb_2afc_package.md` §4 |

## Figures (all placeholders in main.tex)

| # | Label | Contents | Constraint |
|---|---|---|---|
| 1 | `fig:teaser` | One crowded street: source, moved camera, target from Flash3D / ControlNet / SceneLift beside the truth, and two enlarged pedestrian crops, one partly hidden in the source | Town05 or validation town only, **never Town15** |
| 2 | `fig:pipeline` | Vector drawing: parse → completer → lift → render → refiner (ControlNet branch + grounded actor tokens) → provenance decoder; inset of one actor's 4x4 tokens and its cells (2 columns) | Draw by hand; no data |
| opt. 1 | `fig:qual` | Qualitative grid across the three camera moves (2 columns) | Town05 or validation town only |
| opt. 3 | `fig:real` | 2–3 nuScenes test pairs: source, target, Flash3D RE10K, seen + Telea, SceneLift-WB, with the detector's boxes | **Licence decision first** (open decision 7); local files only; never uploaded |
| opt. 7 | `fig:provmap` | A provenance map: photo, coarse render, kept / disoccluded / sky / outside map, target | Validation town only |

The video attachment can hold what the page limit drops: qualitative grids, moves along a path, more hidden people. It must follow the same rules.

## Numbers and facts to check before submission

- **Dagger cells.** Some cells come from README only; check them against the job outputs. All of them sit behind switches:
  - the Town05 pooled levels (switch 5);
  - Town05 people and whole-image intervals, and ViewCrafter's interval and people cell (switch 4).
- **refs.bib.** Check every entry against the publisher's page, starting with those marked "TODO verify": OmniRe, Flash3D (venue), ViewCrafter (volume and pages), GEN3C, FreeVS, StreetCrafter, Neural Assets, GenAssets, UniDepth (pages), and Bouthillier et al.
- **Training details** (III-C TODO): batch size, learning rate, A100-hours per run, sampler and steps, guidance scale, seconds per image.
- **Real-photo segmenter** (III-A TODO): which segmenter runs on nuScenes.
- **Ablation intervals** (V-G and switch 2): the bootstrap unit of each row, frames or camera positions.

---

## Open decisions (for the user and the advisor)

1. **Page limit and format.**
   - The 6 pages with references are provisional until the IROS 2027 call is out.
   - If the call keeps the extra-page charge, decide whether to pay for one or two pages. Ranks 1–5 fill one page; all nine fill about 1.6.
   - Also settle from the call:
     - the template (IEEEtran or PaperCept `ieeeconf`; switching takes two lines);
     - whether review is double-blind (this decides the author block and the acknowledgment);
     - whether a supplement is allowed, or only a video.
2. **Headline model and names.** The declaration names SceneLift (A1) against ControlNet (A2), so the simulator claims must stay on A1. The draft uses SceneLift-WB for real photos, and Table I shows that it is better than A1 on every row. Keep this split and these names?
3. **Title.** Option 1 is recommended.
4. **How plainly to show the losses.** The draft states Flash3D's whole-image lead in the abstract, introduction, results and conclusion, and keeps Telea as a row of Table III. Recommended: keep it that way. Reviewers will find the losses anyway, and C1 is argued from people, perceptual quality and the detector check.
5. **Human study.** The IRB package is still a draft, and it says to submit by mid-December. Set a cutoff date:
   - if the results are not in by then, submit with the declared protocol in V-H and say the results will follow; or
   - drop V-H.
6. **What the declared lead measures.** SceneLift − ControlNet includes the decoder's object branch, which only SceneLift can feed.
   - The plan queued the validation same-decoder compares on 25 Nov (`method_vs_cn_samedec.json`, true and estimated geometry; CPU, seconds). They were never reported.
   - On validation, the branch alone gave +0.15 per actor, which includes 10k extra decoder steps; the clean local estimate was +0.13.
   - The choice: run the two compares and split the lead between tokens and branch, or describe C1 as the whole system, as the draft now does.
7. **Figures and licences.**
   - Teaser and qualitative grid: from Town05 or validation, never Town15.
   - nuScenes is CC BY-NC-SA 4.0 and IEEE asks for a copyright transfer. Check whether its images may be printed. Otherwise, use CARLA-only figures and show nuScenes only in the video, if even there.
   - Queen St photos: never.
8. **The ranking of the optional pages.** Ranks 1 and 2, the qualitative grid and the ablation table, are the main candidates for the first extra page. Swap them if the advisor values the ablation table more than a second qualitative figure.
9. **Town05 in the paper.** In the 6-page version, the GEN3C and ViewCrafter results appear only as a sentence. Their table is switch 4, and its 2x2 rows use the 27 Oct refiners.
10. **Release statement.** What is released:
    - code, the written declaration, the Town15 manifest and the evaluation scripts;
    - which licences bind: UniDepth CC BY-NC 4.0, nuScenes terms, Flash3D's licence.
11. **The 41-pixel statistic** in the introduction. It comes from the 52 Queen St photos (QA, never shown). Cite them as "52 street photos of our own", or drop the number.
12. **Authors, order and acknowledgment**, including compute on ASU Sol.
