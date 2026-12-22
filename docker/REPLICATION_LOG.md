---
venue: IROS
year: 2023
repo: STAR-Center__o-eFMT
url: https://github.com/STAR-Center/o-eFMT
commit: 7a663f1
paper: "Optimizing the Extended Fourier Mellin Transformation Algorithm (W. Jiang, C. Li, J. Cao, S. Schwertfeger), DOI 10.1109/IROS55552.2023.10341356, arXiv 2307.10015"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/reference/
base_image: ubuntu:20.04
gpu_required: "no"
data: "bundled: simulated circle (200 images) and analemma (300 images); downloaded: the authors' ShanghaiTech_Campus flight (350 images with RTK ground truth, zip, 2.2 GB); simulated ground truth read from the vector graphics of the paper's Fig. 7"
demo: image_main on the paper's three sequences, trajectory error (max, mean, median) with the authors' metric next to Tables I and II; the real flight runs when it is mounted
run_command: docker build -t oefmt . && docker run --rm oefmt
result: partial
result_detail: "FAIL against our criterion (mean ATE within 20 % or 0.3 m of the paper, theta chained): circle 3.02 m (paper 0.58), analemma 49.36 m (5.2), real flight 23.67 m (15.7). Summing dx, dy without the drifting theta, which follows the authors' Fig. 7 curves (composition chosen after the FAIL): 0.59, 4.50 and 7.55 m; the first two are close to Table II, the third is better than Table I"
fixes: spdlog installed (missing from the README); imageList.txt and timestamps.txt generated for the real dataset; own trajectory chaining and ATE script (the repository has none); no upstream file changed
image_size: 1.59 GB
build_minutes: 2
work_minutes: 25
date: "2026-12-22"
---

## Summary

o-eFMT is visual odometry for a down-looking camera, based on phase correlation. The repository builds on Ubuntu 20.04 without changes and runs on all three sequences of the paper: the two simulated ones it bundles and the authors' real flight, which is still online. The program only writes per-image motions, so I wrote the chaining and the error metric. The metric gives the paper's table values when applied to the authors' own Fig. 7 curves.

The result is `partial`. My criterion, written before the first run, chained the rotation `theta` that the program outputs, and all three sequences fail it. The optimised `theta` drifts by up to 72° on the simulated sequences, where the output before the optimisation shows no rotation (0.01° at most). If `theta` is left out and only `dx, dy` are added up, the step directions agree with the authors' curves to a fraction of a degree, and the mean errors are 0.59 m (paper 0.58), 4.50 m (5.2) and 7.55 m (15.7). I found this composition after the FAIL, so it does not change the verdict.

## Repository

- `src/image_main.cpp` is the only executable: `image_main <data_dir> <out_dir>`. It writes `tf_base.txt` (before the optimisation) and `tf_opt.txt` (after it), one `dx dy dz theta scale` line per image.
- `src/image_registration.cpp`, `image_dft.cpp`, `image_transforms.cpp`: registration, energy vectors, pattern matching. `src/optimizer.cpp`: Ceres optimisation over three frames.
- `dataset/circle_dataset` and `dataset/8_dataset`: the simulated sequences of Table II, without ground truth.
- No trajectory or evaluation script and no Dockerfile. The README does not say how to build a trajectory from `tf_opt.txt`, so the chaining used here is my own reading. An overload of `get_transform` that the program does not call (`image_registration.cpp:632-676`) updates a pose by adding `dx, dy` without applying the yaw.

## Steps

1. **Paper.** arXiv 2307.10015, text extracted. Target: the o-eFMT rows of Table I (real flight) and Table II (circle, analemma).
2. **Data.** The simulated images are bundled. The real dataset is at the address in the paper's footnote (`ShanghaiTech_Campus.zip`, 2,235,979,472 bytes, sha256 `02ac69da...`).
3. **Simulated ground truth.** It is not in the repository. Fig. 7 in the arXiv source is vector graphics with one marker per pose, so I read the ground truth and the authors' o-eFMT, eFMT and FMT curves from it and converted them with the axis ticks. Check: the ground truth of Fig. 7a equals the dataset's `gt.txt` rotated by 17.3°, with a largest difference below 0.1 mm.
4. **Metric.** The paper scales by path length, aligns the first pose, then "translates the entire trajectory to minimize the error". On the authors' curves the table values come out without that last translation: o-eFMT 1.01/0.58/0.58, 8.74/5.25/5.49 and 27.43/15.74/18.83 m (tables: 1.01/0.58/0.58, 8.7/5.2/5.4, 27.3/15.7/18.8). The eFMT and FMT rows also agree, except the eFMT circle maximum (55.07, table 55.7). I used the metric without the translation.
5. **Pass criterion**, copied as written before the image was built:

   Target: the three o-eFMT rows of Tables I and II (real campus flight, simulated circle, simulated analemma), max / mean / median ATE.

   - Metric = the authors' one, as confirmed on their own Fig. 7 curves: scale by the ratio of path lengths, first pose anchored to the ground truth, no rotation or translation fit, Euclidean error per frame.
   - Trajectory = tf_opt.txt (dx, dy, theta per step) chained with the program's own warp convention, scale column ignored.
   - Axes: real = image right -> x, image up -> y in the first camera frame; ground truth rotated by the constant angle between gt.txt and the Fig. 7a ground truth. Simulated = one axis-aligned sign convention (of 8), the same for both sequences, chosen from the heading of the first step only, never from the error.
   - PASS if the mean ATE of every sequence is within +-20 % of the paper, or within 0.3 m if that is wider: circle 0.58 m (0.28-0.88), analemma 5.2 m (4.16-6.24), real 15.7 m (12.56-18.84). Otherwise FAIL.

6. **Build.** First attempt failed on my own flag (`cannot find -lfmt`; Ubuntu 20.04's spdlog 1.5 bundles fmt). Without it the unmodified code builds. The runs below used an image that also passed `-lpthread` through a CMake variable. That flag turned out not to be needed and is not in this Dockerfile: an image built without it gives the same errors on the two simulated sequences (the real flight was not run again).
7. **First run (simulated): FAIL**, circle 3.02 m and analemma 49.36 m. The unoptimised output gave 1.27/0.55 m (max/mean) and 40.61/13.11/10.04 m.
8. **Deviation from the criterion's axis rule.** It asked for one sign convention for both simulated sequences. The first step selected y down for the circle and y up for the analemma. I kept the choice per sequence.
9. **Diagnosis.** The step directions of `tf_opt.txt` without `theta` agree with the authors' Fig. 7 curves within 0.07° (circle) and 0.19° (analemma) at worst, and within 0.3° for 90 % of the steps of the real flight. With `theta` chained, the real flight differs by -17° to +10° over the same range. So the published curves do not appear to accumulate the optimised `theta`. I added the row "theta ignored" to the demo and left the judged row and its limits as they were.
10. **Why `theta` drifts.** `getScaleRotation` gives `row_sigma` in degrees (`image_transforms.cpp:86`), `image_registration.cpp:207` and `:260` store it as `sigma_theta`, and `optimizer.cpp:81-82` uses it as the bound on `theta`, which is in radians. The bound is therefore 57 times too wide. In a separate test image I changed only those two lines to `rs_theta_sigma / 180 * M_PI`: the largest accumulated `theta` fell from 10.5° to 1.5° (circle), 71.8° to 2.1° (analemma) and 25.3° to 1.6° (real flight). This variant is not in the Dockerfile of this repository.
11. **Real flight**, run twice: FAIL, 23.67 m both times.

## Result

Full run with the real flight mounted:

```
[demo] circle: 200 frames, 36 s, 0.086 CPU s per registration
[demo]   paper table                  max   1.01  mean   0.58  median   0.58 m
[demo]   authors' Fig. 7 curve        max   1.01  mean   0.58  median   0.58 m
[demo]   before optimisation          max   1.27  mean   0.55  median   0.40 m   axes [[1, 0], [0, 1]]
[demo]   o-eFMT, theta ignored        max   1.60  mean   0.59  median   0.29 m   axes [[1, 0], [0, 1]]
[demo]   o-eFMT (judged)              max  11.23  mean   3.02  median   2.79 m   axes [[1, 0], [0, 1]]
[demo]   mean 3.02 m, accepted 0.28 to 0.88 m: outside
[demo] analemma: 300 frames, 56 s, 0.086 CPU s per registration
[demo]   paper table                  max   8.70  mean   5.20  median   5.40 m
[demo]   authors' Fig. 7 curve        max   8.74  mean   5.25  median   5.49 m
[demo]   before optimisation          max  40.61  mean  13.11  median  10.04 m   axes [[1, 0], [0, -1]]
[demo]   o-eFMT, theta ignored        max   8.08  mean   4.50  median   4.58 m   axes [[1, 0], [0, -1]]
[demo]   o-eFMT (judged)              max 126.04  mean  49.36  median  48.95 m   axes [[1, 0], [0, -1]]
[demo]   mean 49.36 m, accepted 4.16 to 6.24 m: outside
[demo] campus: 350 frames, 78 s, 0.075 CPU s per registration
[demo]   paper table                  max  27.30  mean  15.70  median  18.80 m
[demo]   authors' Fig. 7 curve        max  27.43  mean  15.74  median  18.83 m
[demo]   before optimisation          max 169.63  mean  85.21  median  90.74 m   axes [[1, 0], [0, -1]]
[demo]   o-eFMT, theta ignored        max  16.73  mean   7.55  median   5.20 m   axes [[1, 0], [0, -1]]
[demo]   o-eFMT (judged)              max  64.91  mean  23.67  median  26.73 m   axes [[1, 0], [0, -1]]
[demo]   mean 23.67 m, accepted 12.56 to 18.84 m: outside
[demo] RESULT: FAIL
```

Mean ATE in metres. The paper's values are from Table II (circle, analemma) and Table I (real flight):

| Sequence | Paper | Judged: `theta` chained | `theta` ignored (post hoc) | Before optimisation | Unit corrected, `theta` chained (test image) | Unit corrected, `theta` ignored (test image) |
| --- | --- | --- | --- | --- | --- | --- |
| Circle | 0.58 | 3.02 | 0.59 | 0.55 | 1.99 | 0.58 |
| Analemma | 5.2 | 49.36 | 4.50 | 13.11 | 4.07 | 3.04 |
| Real flight | 15.7 | 23.67 | 7.55 | 85.21 | 5.50 | 7.82 |

- With `theta` ignored, the maximum / median are 1.60 / 0.29 m (paper 1.01 / 0.58), 8.08 / 4.58 m (8.7 / 5.4) and 16.73 / 5.20 m (27.3 / 18.8).
- For comparison, the paper's eFMT has mean errors of 34.2, 51.4 and 27.5 m. eFMT was not run here.
- The simulated sequences were run five times and the real one twice, with the same errors to the printed precision.
- The program reports 0.074 to 0.087 CPU s per registration (paper: 0.1432 s on an i7-7700). Other jobs shared the machine, so this is only indicative.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/STAR-Center__o-eFMT.git
cd STAR-Center__o-eFMT
docker build -t oefmt .
docker run --rm oefmt                          # simulated sequences, about 1.5 minutes

# with the real flight (2.2 GB)
curl -LO https://robotics.shanghaitech.edu.cn/static/datasets/eFMT/ShanghaiTech_Campus.zip
unzip ShanghaiTech_Campus.zip -d <data>
docker run --rm -v <data>/ShanghaiTech_Campus:/data/campus:ro oefmt
```

The demo ends with `RESULT: FAIL` and exit code 1. That is the expected outcome for the published code.

## Limitations / notes

- CPU only.
- The simulated ground truth comes from a figure, not from a file released by the authors.
- Why is the real flight better here than in the paper when `theta` is ignored? The step directions agree with Fig. 7a, but the step lengths differ (0.56 to 1.60 times, after removing the overall scale). The authors may have used another version of the code; not confirmed.
- The `scale` column of `tf_opt.txt` is a pattern-matching index (`optimizer.cpp:146`), not a zoom, and is not used here.
- Uninitialised value, from reading the code only: `PatternMatching_scale`, called for every frame, sums into `err_sum`, which is never set to zero (`image_registration.cpp:594`). `tf_opt.txt` differed between runs in a few lines (one analemma line, in the last digit; four lines of the real flight). Whether this is the cause was not tested.
- eFMT, FMT, ORB-SLAM3 and DSO, the paper's baselines, were not run.

## Reviewer note (2026-12-22)

- Recomputed from the saved `tf_opt.txt` files with a separate script: real flight 7.55 m with `theta` ignored; with the unit corrected, 5.50 m (`theta` chained) and 7.82 / 3.04 / 0.58 m (`theta` ignored) for the real flight, analemma and circle. The largest accumulated `theta` values also agree. The separate script does not use the program's exact warp convention, so its other chained values differ somewhat.
- The unit mix-up is confirmed in the source: `res.theta = rotation / 180 * M_PI` is followed two lines later by `res.sigma_theta = rs_theta_sigma`, still in degrees; `image_registration.cpp:706-709` passes both to the optimiser, and `optimizer.cpp:81-82` uses the second as the bound of the first.
- The result stays `partial`: the pre-set criterion fails on all three sequences. The agreement with Table II when `theta` is ignored was found after the FAIL and is reported as such.
