# Quality checks

`GET /api/jobs/{id}/quality?mode=seam` returns a vertical-join score for the finished result. `mode=diff` compares that result with a Lanczos resize of the input and writes a small `quality_diff.png` in the job directory. The scores come from `tileupscale.quality` (`strip_seam_score`, `diff_metrics`).

After a job finishes, the Advanced UI loads the seam score and shows it on the split-view canvas (`Seam · 0.xxx`).
