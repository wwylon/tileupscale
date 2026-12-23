# Batch

Add many images by drop or picker. One settings set applies to all (scale shared; long edge / W×H per image). The strip shows thumbnails and progress. Outputs use the naming pattern; download individually or as a zip. Images are sent to the local server ahead of time, so a run goes on if you reload the page.

Batch runs use the **Scale** tab settings (model/classical method and filters). Use **Test** on a single image first if you need to compare models.

**All jobs** (next to History) lists waiting, running and finished jobs with the time left and the disk space they use. There you can cancel, download, open the folder or delete.

**CLI:** `tileupscale batch ./in ./out --scale 4` processes every image in `./in` ; add `--recursive` for subfolders.  
**Watch folder:** `tileupscale watch ./in ./out --scale 4` polls for new files, skips outputs that already exist, and stops on Ctrl+C. Add `--once` to process the current set and exit (cron / tests).
