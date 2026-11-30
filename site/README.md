# Public marketing site (`site/`)

Static landing for GitHub Pages → **https://tileupscale.dev/**.
**Not** the operator/help tree under `docs/`.

Public product, PyPI, import and CLI name: **tileupscale** (the old `upscale` command/import remain as deprecated aliases).

## Enable Pages (maintainer)

GitHub’s branch Source only allows `/` or `/docs` — not `/site`. This repo deploys
`site/` via `.github/workflows/pages.yml` (Actions).

1. Push `site/` + the workflow to public `main` (via house publish; ask before `--i-mean-it`).
2. Repo **Settings → Pages**: Source = **GitHub Actions**.
3. Confirm https://tileupscale.dev/ (and https://wwylon.github.io/tileupscale/ redirect) after DNS.
4. **Custom domain:** Settings → Pages → Custom domain = `tileupscale.dev` (enforces HTTPS).
   The `CNAME` file in this folder is also deployed for apex/www routing.
5. `gh repo edit wwylon/tileupscale --homepage https://tileupscale.dev/`
6. **Settings → Social preview**: upload `../docs/assets/social.jpg`.
7. [Google Search Console](https://search.google.com/search-console): add URL-prefix
   `https://tileupscale.dev/`, verify (HTML file under `site/` if previously issued for
   github.io — re-verify the custom host), submit `https://tileupscale.dev/sitemap.xml`,
   URL Inspection on `/`.

## DNS (human — registrar)

Point **`tileupscale.dev`** at GitHub Pages (no VPS):

| Host | Type | Value |
|------|------|--------|
| `@` (apex) | `A` | `185.199.108.153` |
| `@` | `A` | `185.199.109.153` |
| `@` | `A` | `185.199.110.153` |
| `@` | `A` | `185.199.111.153` |
| `www` | `CNAME` | `wwylon.github.io` |

Optional IPv6: GitHub’s current `AAAA` set in their [Pages custom domain docs](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site).
After DNS propagates, tick **Enforce HTTPS** in Pages settings.

Canonical site is `https://tileupscale.dev/`; `wwylon.github.io/tileupscale/` redirects there when the custom domain is set.

Assets (`hero.jpg`, `social.jpg`, `icon.png`, `brand-wordmark.jpg`, `ui-simple.png`,
`compare.png`, `compare-x8.png`, `compare-x16.png`, `compare-x32.png`, `llms.txt`)
are copies of / synced with `docs/assets/` (or root `llms.txt`) for Pages-relative URLs.
Compare panels: `scripts/build_compare_panel.py`. Web UI shot: `scripts/capture_ui_shot.py`.
`compare.png` is a copy of `compare-x8.png`.
