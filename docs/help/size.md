# Size

On the **Scale** tab, choose how large the result should be:

- **Scale** — multiply width and height (2×, 4×, 8×, or custom).
- **Long edge** — set the longest side in pixels; the other side follows aspect ratio.
- **Width × height** — exact size with locked aspect ratio. In the CLI and API both numbers are used as given, so a different ratio stretches the image.
- **Print**: paper size in cm or inches at a DPI. The image is fitted inside the paper, which turns with the image, and the file is tagged with that DPI. CLI: `--print-size 60x90cm --dpi 300`.

**Draft** runs one model pass and resizes the rest. Above 4× it is much faster and a little softer.

The panel always shows output pixels, megapixels, and how many 4× model passes will run. Print size in cm and inches is shown at 72, 150, 300, and 600 DPI.
