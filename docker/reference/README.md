# Reference trajectories

Positions in metres (x y), one line per image. We read these points from the vector graphics of the paper's Fig. 7;
they are not the authors' original files.

- `*_gt.txt`: ground truth. `*_oefmt_fig7.txt`: the authors' o-eFMT curve.
- Source: the vector markers of Fig. 7 in the arXiv source of the paper (2307.10015: `images_exp/trajectory2D_c.pdf`,
  `trajectory2D_8.pdf`, `trajectory2D_real.pdf`), converted to metres with the axis ticks. The repository has no ground
  truth for the simulated sequences.
- Check 1: `campus_gt.txt` equals `gt.txt` of the ShanghaiTech_Campus dataset rotated by 17.3 degrees, to within 0.1 mm.
- Check 2: with the metric of `docker/run_demo.py`, the o-eFMT curves give Tables I and II (within 0.15 m).
