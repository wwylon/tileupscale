# Quality checks

`GET /api/jobs/{id}/quality` compares a finished result with a Lanczos resize of the input. It returns PSNR and mean difference, and writes a small `quality_diff.png` in the job directory. Large images are compared at a reduced size.

The numbers show how much the model changed the picture. They do not say which version looks better.
