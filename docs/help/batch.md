# Batch

Add many images by drop or picker. One settings set applies to all (scale shared; long edge / W×H per image). The strip shows thumbnails and progress. Outputs use the naming pattern; download individually or as a zip.

Batch runs use the **Scale** tab settings (model/classical method and filters). Use **Test** on a single image first if you need to compare models.

**CLI:** `tileupscale batch ./in ./out --scale 4` processes every image in `./in` (non-recursive).  
**Watch folder:** `tileupscale watch ./in ./out --scale 4` polls for new files, skips outputs that already exist, and stops on Ctrl+C. Add `--once` to process the current set and exit (cron / tests).
