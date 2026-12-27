# Data directory (not redistributed)

The manga pages and annotations used by this project are third-party material
distributed under their own licenses. They are intentionally excluded from Git
through the rules in the repository's `.gitignore`; only this README is tracked.

Place a licensed copy of the dataset here with the following layout:

```text
data/
├── README.md
├── annotations_COO/          # or annotations/ for a single book
│   ├── RisingGirl.xml
│   ├── ARMS.xml
│   └── ...
└── images/
    ├── RisingGirl/
    │   ├── 000.jpg
    │   ├── 001.jpg
    │   └── ...
    ├── ARMS/
    │   ├── 000.jpg
    │   └── ...
    └── ...
```

- `annotations_COO/` is the layout shipped with the Manga109s release
  (`Manga109s_released_*`); `annotations/` is also supported. If both exist,
  `annotations_COO/` is preferred.
- Annotation XML files contain `<pages>` with one `<page>` per image and
  `<onomatopoeia>` elements whose `x0,y0,...` attributes define polygons.
- Images are expected as zero-padded three-digit JPEG filenames matching the
  page `index` attribute (`{index:03d}.jpg`) under `images/<book>/`.
- A single book (for example `RisingGirl`) can be placed directly under
  `annotations/` and `images/RisingGirl/` without the other volumes.

## Licenses

- **COO annotations** (polygon XML files) are licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite:
  Baek, Matsui, Aizawa. *COO: Comic Onomatopoeia Dataset for Recognizing
  Arbitrary or Truncated Texts.* ECCV 2022.
- **Manga109 / Manga109s images** are distributed for academic research under
  the Manga109 terms and are **not** included in this repository. Obtain them
  from <http://www.manga109.org/en/download.html> and follow the license in the
  release's `readme.txt` (including the restriction on publishing more than
  20% of the pages of any single volume).
- The official COO book-disjoint split lists are tracked separately under
  `splits/coo/` (also CC BY 4.0).
- The exploratory notebooks in `code/` have had their outputs removed so that
  embedded page renderings are not redistributed either.

Do not remove the `data/*` ignore rule unless you have confirmed that the
dataset license permits redistribution.
