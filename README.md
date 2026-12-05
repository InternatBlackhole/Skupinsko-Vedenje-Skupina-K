### Introducing collective motion models to MOT

We intend to use an existing Multiple-Object Tracking like OC-Sort (or ByteTrack) that utilizes Kalman filters for predictions and try to improve on that design using collective motion models. We expect that this could boost the original tracker's performance by a few percentage points on animal datasets like 3D-ZeF or SweetFish.

### Code

#### Setup
```bash
conda env create -f environment.yml      # creates the "mot" env and installs this package (editable)
conda activate mot
```
Datasets are read from `~/Desktop/Data/<dataset>` (override with `CMOT_DATA_ROOT`).

#### Layout
- `src/cmot/trackers/<tracker>/` - one folder per tracker (OC-SORT, ByteTrack, SORT, Hybrid-SORT), each matching its official implementation
- `src/cmot/motion/` - motion models shared by all trackers (the focus of the experiments): the Kalman filters and the interaction models (boids, zonal) that add a collective-motion acceleration to any tracker's prediction
- `src/cmot/datasets/` - SweetFish, 3D-ZeF (per camera view), AnimalTrack readers
- `src/cmot/detection/` - YOLO training / export, cached detections, or `gt_oracle` (noisy GT boxes)
- `src/cmot/evaluation/` - TrackEval (HOTA / MOTA / IDF1)
- `configs/` - datasets, detectors, trackers, motion models (`motion/`), interaction models (`interaction/`), experiments
- `weights/` (gitignored) - `<model>/<dataset>/<run_id>/weights/best.pt`
- `outputs/` (gitignored) - cached detections, `runs/<dataset>/<split>/<tracker>/<motion>/<run_id>/` plus `index.csv`; nothing is ever overwritten

#### Run
```bash
python scripts/train_detector.py configs/detectors/yolo11s_sweetfish.yaml
python scripts/export_detections.py weights/yolo11s/sweetfish/<run_id> --splits test_half
python scripts/run_tracking.py configs/experiments/ocsort_sweetfish_yolo.yaml detections.det_id=<det_id>
python scripts/run_tracking.py configs/experiments/ocsort_sweetfish_oracle.yaml tracker.overrides.inertia=0.1
python scripts/evaluate.py outputs/runs/sweetfish/test_half/ocsort/kf_cv_xysr/<run_id>   # re-evaluate an existing run
```

### Starting point 
- download the datasets
- implement one of the proposed trackers
- create an evaluation environment


### Milestones
#### 1st milestone
- data preparation
- baseline implementation and evaluation
- report available [here](Report.pdf) (LaTeX source in [report/](report/Research_mathematics.tex))

What we did:
- **Literature review** - tracking-by-detection and SORT-style trackers (SORT, DeepSORT, ByteTrack, OC-SORT), segmentation-based tracking (SAM 2/3), alternative motion models (constant acceleration, turn rate) and models of collective behaviour (Aoki, Reynolds' boids, Couzin; fitted to real fish by Katz et al. and Heras et al.). We found that collective motion models have so far not been used as the motion model of SORT-style trackers.
- **Data** - readers for SweetFish, 3D-ZeF and AnimalTrack. Findings and decisions:
  - SweetFish's actual resolution / FPS (2456x2058, 30 FPS) differ from what the original paper states.
  - The SweetFish GT file (`train_gt_mot.txt`) stores x and y swapped. We verified this against fish positions in the video (median error 68 px swapped vs 587 px as given) and fix it on load (`swap_xy: true`).
  - Only the SweetFish train video (10,000 frames, 10 fish, fixed 100x100 boxes) is annotated, so we split it in time MOT17-style: `train_half` (frames 1-5000) and `test_half` (5001-10000). The detector trains on frames 1-4500 and uses 4501-5000 for checkpoint selection, so tracking on `test_half` only sees unseen frames.
  - 3D-ZeF uses the official train / val / test splits (the test fish are a different, younger cohort). Each sequence is tracked per camera view as a separate 2D sequence (`-T` top, `-F` front).
  - The MOT17 pedestrian output filters (min box area, max aspect ratio) are disabled for the fish datasets.
- **Baseline** - OC-SORT reimplemented as a self-contained tracker (OCM, OCR, ORU, optional BYTE) with defaults from the official repository. It is a line-by-line port of the official `OCSort.update`, and with the default config its outputs match the official code. Its constant-velocity Kalman filter (`kf_cv_xysr`) and the ORU virtual trajectory sit behind pluggable interfaces (`MotionModel` / `InteractionModel`, `TRAJECTORIES`), so a collective motion model can be dropped in without touching association.
- **Detections** - YOLO11s training and detection export/caching for SweetFish and 3D-ZeF, plus a `gt_oracle` source (GT boxes with position/size noise and dropped detections) to evaluate the tracker independently of detector quality. The 3D-ZeF detector trains on the official train split and validates on val. Detections are cached per weights (`det_id`), so all motion-model variants see the same detections and any differences between runs come from tracking alone.
- **Evaluation** - TrackEval integration (HOTA, DetA, AssA, IDF1, IDSW, MOTA). Every run is stored with its resolved config, git info and metrics and logged to `index.csv`.
- **Method (report)** - formulated the collective motion model: each track sees neighbours within a radius `r_v` and field of view `phi`; cohesion, separation and alignment drives are weighted into an acceleration that enters the Kalman predict step as a control input `B a_i`. Without neighbours it reduces to the original constant-velocity model, and the covariance and update steps are unchanged. All accelerations are computed from the `t-1` estimates before any track is predicted, and the ORU replay runs without the control input.
- **Report** - introduction, methods (motion model, OC-SORT association) and experimental setup (datasets, metrics) written.

#### 2nd milestone
- implementation and evaluation of different collective motion models
- report (LaTeX source in [report/](report/Research_mathematics.tex))

What we did:
- Two collective motion models, boids and zonal, written as an acceleration that enters the Kalman predict step as a control input. Tracks with no neighbours are predicted exactly as before.
- Both models are integrated into four SORT-style trackers: SORT, ByteTrack, OC-SORT and Hybrid-SORT. Association is untouched in all of them, so only the predicted boxes differ between runs.
- Evaluation on the SweetFish test half and the 3D-ZeF test sequences (05-08, top view) with YOLO11s detections, using HOTA, DetA, AssA, MOTA, IDF1 and IDSW from TrackEval. Trackers use the defaults of their official implementations. Model parameters were chosen on the SweetFish tuning half only and are reused on every tracker and on 3D-ZeF.
- A simulated occlusion experiment on SweetFish (ground-truth boxes, one fish hidden for 30 frames) to find where the gains come from.

##### Results
SweetFish (test half). Bold marks the best of the three motion models per tracker (lower is better for IDSW).

For full results see [report](Report.pdf).

What the results show:
- On SweetFish the boids model raises HOTA in all four trackers: +2.0 (SORT), +6.4 (ByteTrack), +4.1 (OC-SORT) and +2.3 (Hybrid-SORT). The zonal model raises HOTA only in ByteTrack (+4.1), but gives the fewest identity switches in SORT, ByteTrack and OC-SORT.
- The gain comes from association. AssA and IDF1 rise in all four trackers, while DetA and MOTA move by less than 0.4 points.
- On 3D-ZeF, neither model moves the HOTA of SORT, ByteTrack or OC-SORT by more than 0.3 points, and both lower that of Hybrid-SORT (-2.2 boids, -1.2 zonal). DetA is lower than on SweetFish because the test fish are a different, smaller cohort.
- In the simulated occlusions, only the zonal model predicts a hidden fish better than constant velocity, and only after about ten frames. Most gaps in our runs last one or two frames, so long-occlusion prediction does not explain the gains. Most identity switches happen when two fish pass close together, where the assignment is nearly tied, and the small systematic shift from the acceleration can decide it.
- The gains are fragile. These events are few, a random acceleration of the same size changes HOTA by a similar amount, and strong settings that helped on the tuning half hurt on the test half. Only gentle parameters helped on unseen data.

#### 3rd milestone
Plans for the next report version.
- finish and clean up the report
- try other motion models next to boids and zonal
- possibly evaluate on further datasets with groups of animals
- possibly compare against newer segmentation-based trackers (SAM 3, DAM4SAM)
- aggregate the results into the final report


### Notes
- use an existing MOT tracker using Kalman filters like OC-Sort or ByteTrack
- look at how collective motion in MOT was already done
- test whether other Kalman motion models already improve performance -- by default constant velocity, we can try constant acceleration for example
- swap out Kalman for collective motion models
- evaluate on AnimalTrack/3D-ZeF/SweetFish
- AnimalTrack has the problem of camera motion which is not an area of focus for this work so it would be better to just focus on SweetFish and 3D-ZeF

### Github identities
- jp7316 -> Jure Pahor (63210230)
- InternatBlackhole -> Timotej Kroflič (63210171)
- jimocool2 -> Jure Dežman (63210223)

### References

#### Multiple-object tracking and trackers
- Luo et al., Multiple object tracking: A literature review, Artificial Intelligence 293, 2021 [https://doi.org/10.1016/j.artint.2020.103448]
- Dendorfer et al., MOTChallenge: A benchmark for single-camera multiple target tracking, IJCV 129, 2021
- Braso and Leal-Taixe, Learning a neural solver for multiple object tracking, CVPR 2020
- Kalman, A new approach to linear filtering and prediction problems, Journal of Basic Engineering 82, 1960
- Kuhn, The Hungarian method for the assignment problem, Naval Research Logistics Quarterly 2, 1955 [https://doi.org/10.1002/nav.3800020109]
- SORT: Bewley et al., Simple online and realtime tracking, ICIP 2016 [https://doi.org/10.1109/ICIP.2016.7533003]
- DeepSORT: Wojke et al., Simple online and realtime tracking with a deep association metric, ICIP 2017
- ByteTrack: Zhang et al., Multi-object tracking by associating every detection box, ECCV 2022 [https://arxiv.org/abs/2110.06864]
- OC-SORT: Cao et al., Observation-centric SORT: Rethinking SORT for robust multi-object tracking, CVPR 2023 [https://arxiv.org/abs/2203.14360]
- Hybrid-SORT: Yang et al., Weak cues matter for online multi-object tracking, AAAI 2024 [https://arxiv.org/abs/2308.00783]
- OA-SORT: Li et al., Occlusion-Aware SORT: Observing occlusion for robust multi-object tracking, CVPR 2026

#### Other motion models and segmentation-based tracking
- Xiao et al., A multi-fish tracking and behavior modeling framework for high-density cage aquaculture (SOD-SORT, turn-rate EKF), Sensors 26(1), 2026 [https://doi.org/10.3390/s26010256]
- Adari, ARC-SORT: Adaptive, robust, compensated multi-object tracking with interacting multiple models, arXiv:2610.22306, 2026
- Ravi et al., SAM 2: Segment anything in images and videos, ICLR 2025
- Carion et al., SAM 3: Segment anything with concepts, ICLR 2026
- Videnovic et al., A distractor-aware memory for visual object tracking with SAM 2 (DAM4SAM), CVPR 2025
- Pelhan et al., UGO: Unified architecture for general multi-object tracking by segmentation, arXiv:2609.37339, 2026

#### Collective motion
- Aoki, A simulation study on the schooling mechanism in fish, Nippon Suisan Gakkaishi 48(8), 1982 [https://doi.org/10.2331/suisan.48.1081]
- Reynolds, Flocks, herds and schools: A distributed behavioral model, SIGGRAPH 1987 [https://doi.org/10.1145/37401.37406]
- Reynolds, Steering behaviors for autonomous characters, Game Developers Conference 1999
- Couzin et al., Collective memory and spatial sorting in animal groups, Journal of Theoretical Biology 218, 2002 [https://doi.org/10.1006/jtbi.2002.3065]
- Katz et al., Inferring the structure and dynamics of interactions in schooling fish, PNAS 108(46), 2011 [https://doi.org/10.1073/pnas.1107583108]
- Heras et al., Deep attention networks reveal the rules of collective motion in zebrafish, PLOS Computational Biology 15(9), 2019 [https://doi.org/10.1371/journal.pcbi.1007354]
- Pellegrini et al., You'll never walk alone: Modeling social behavior for multi-target tracking, ICCV 2009 [https://doi.org/10.1109/ICCV.2009.5459260]

#### Datasets and detector
- SweetFish: Itoh et al., Fish Tracking Challenge 2024: A multi-object tracking competition with sweetfish schooling data [https://arxiv.org/abs/2409.00339]
- 3D-ZeF: Pedersen et al., A 3D zebrafish tracking benchmark dataset, CVPR 2020 [https://arxiv.org/abs/2006.08466]
- YOLO11 (Ultralytics) [https://github.com/ultralytics/ultralytics]
- Lin et al., Microsoft COCO: Common objects in context, ECCV 2014 [https://arxiv.org/abs/1405.0312]

#### Evaluation
- TrackEval: Luiten and Hoffhues [https://github.com/JonathonLuiten/TrackEval]
- HOTA: Luiten et al., A higher order metric for evaluating multi-object tracking, IJCV 129, 2021 [https://doi.org/10.1007/s11263-020-01375-2]
- CLEAR MOT: Bernardin and Stiefelhagen, Evaluating multiple object tracking performance: the CLEAR MOT metrics, EURASIP Journal on Image and Video Processing, 2008
- IDF1: Ristani et al., Performance measures and a data set for multi-target, multi-camera tracking, ECCV 2016
- Bashar et al., In pursuit of many: A review of modern multiple object tracking systems [https://arxiv.org/abs/2209.04796]

#### Earlier reading, not cited in the report
- Who are you with and where are you going? [https://ieeexplore.ieee.org/document/5995468]
- MotionTrack: Learning Robust Short-term and Long-term Motions for Multi-Object Tracking [https://arxiv.org/abs/2303.10404]
- AnimalTrack: A Benchmark for Multi-Animal Tracking in the Wild [https://arxiv.org/abs/2205.00158]
