# Data Contract: Contact Depth Field

**Producer:** `social-touch-semi-controlled` (the pipeline repo)
**Consumer:** this repo
**Schema version:** 2
**Contract written:** 2026-08-20
**Status of the data:** produced for all 11 sessions / 99 blocks

> **Update 2026-09-24 — interpolated contact depth field.** The parent repo's
> new terminal stage, `blocks_contact_interpolated/`, adds a second, *interpolated*
> field keyed by the CSV's positional row. Every receptive-field loader of this
> repo now reads contacts from it, not from the measured sidecar described first
> below. See [Interpolated contact depth field](#interpolated-contact-depth-field-blocks_contact_interpolated).

---

## What is newly available

Every contact frame now carries a **per-vertex penetration depth**, not just the single
`contact_depth` scalar the merged CSV has always held.

Until now the pipeline computed a signed distance at *every* forearm vertex inside the contact
patch, took `max()`, wrote that one number to `contact_depth`, and threw the rest away. That field is
now persisted as a **parquet sidecar** beside every stage CSV, and — as of 2026-08-19 — it is carried
through all five postprocessing spatial stages, so it arrives in the same frame as the coordinates
you already analyse.

One row per **(frame, contact vertex)**.

This is what makes depth-weighted analysis possible, e.g. the IFF weighting

```
w(depth_i) x RF_sensitivity(position_i)
```

which needs depth and receptive-field sensitivity expressed over the *same* vertices, in the *same*
space.

---

## The three things to know before you write any code

**1. `vertex_id` is the join key, not the coordinates.**
It is an integer index into the session's reference forearm PLY, and it is **invariant across the
post-projection spaces**. Join it against whichever forearm you want and read coordinates from there.
The `x/y/z` in the file are float32 and have been through several transforms with rounding at three
separate points; the vertex index has not.

**2. `coordinate_space` is metadata, never the directory name.**
Because of documented passthrough branches, the folder lies for **8 of 11 sessions**. Read
`coordinate_space` from the file's metadata and branch on that. Details in
[Coordinate space](#coordinate-space-the-one-real-trap) — this is the single most likely way to get
silently wrong answers.

**3. Join to a frame by `frame_index`, never by row position.**
The merged CSV is upsampled ~33x to the nerve rate and *not* uniformly. Row *i* of the sidecar has no
relationship to row *i* of the CSV.

---

## Where the files are

Each sidecar sits **in the same directory as the stage CSV it describes**, and differs from it only
in one name segment and the extension:

```
<block>_merged_data.csv            ->  <block>_contact_depth_field.parquet
<block>_merged_data_pca-xyz.csv    ->  <block>_contact_depth_field_pca-xyz.parquet
```

The rule is **substitution of the `_merged_data` marker with `_contact_depth_field`**, not stripping
a trailing suffix — that is what keeps it valid after the PCA stage renames the stem.

Under a session's merged output root:

| Directory | Stage | Sidecar? |
|---|---|---|
| `blocks_merged/` | merged, pre neural-quality filter | **no** |
| `blocks_filtered/` | after `filter_contact_depth_field_by_neural_quality` | yes |
| `blocks_registered/` | after ICP registration | yes |
| `blocks_deduped/` | after XY deduplication | yes |
| `blocks_projected/` | after contact projection | yes — **first with `vertex_id`** |
| `blocks_pca_calibrated/` | after PCA calibration | yes |
| `blocks_rf_centered/` | after RF centring | yes |

`blocks_merged/` has no sidecar by construction: it is written *before* the neural-quality filter,
whose output lands in `blocks_filtered/`. That is expected, not a missing file.

---

## Schema

Exactly two legal column layouts: the six required columns, or those six followed by `vertex_id`.
Names, order and dtypes are all exact — nothing is coerced on read.

| # | Column | dtype | Notes |
|---|---|---|---|
| 0 | `frame_index` | `int32` | Kinect frame. **The join key.** |
| 1 | `time_s` | `float64` | per-frame timestamp, repeated on every row of that frame |
| 2 | `x` | `float32` | |
| 3 | `y` | `float32` | |
| 4 | `z` | `float32` | in the space named by the metadata |
| 5 | `signed_depth_mm` | `float64` | **negative = penetrating** |
| 6 | `vertex_id` | `int32` | **optional** — present only from `blocks_projected/` onward |

`signed_depth_mm` is float64 on purpose: it must stay bit-identical to the value the CSV's
`contact_depth` was derived from. `x/y/z` are float32 because their CSV counterpart is already
quantised to 0.1 mm.

### Metadata keys

Parquet file-level metadata, all string-valued.

| Key | Always present | Meaning |
|---|---|---|
| `schema_version` | yes | `"1"` or `"2"`. v2 adds the optional `vertex_id` + reference-PLY provenance. A v2 file may legally carry no `vertex_id`. |
| `coordinate_space` | yes in practice | one of `kinect_space_1`, `icp_registered`, `pca_calibrated`, `rf_centered` |
| `units` | yes | always `mm` — there is no unit conversion anywhere in the pipeline |
| `sign_convention` | yes | always `negative_is_penetrating` |
| `source_recording` | yes | |
| `produced_by` | yes | |
| `pipeline_stage` | no | `merging` or `postprocessing`; absent on a raw Space-1 sidecar |
| `reference_ply` | from projection on | which forearm the `vertex_id` indexes |
| `reference_ply_vertex_count` | from projection on | **validate against your PLY before joining** |
| `dedup_epsilon` | from projection on | the epsilon that defined the vertex set |

---

## Coordinate space: the one real trap

The pipeline has two **passthrough** branches that copy their input unchanged rather than
transforming it. When that happens, the honest thing to declare is the space the data is *actually*
in — so the sidecar in `blocks_rf_centered/` may legitimately say `pca_calibrated`.

- **RF centring passthrough** — when no receptive-field cluster is found, `blocks_rf_centered/` is a
  byte-identical copy of `blocks_pca_calibrated/`. **The RF centre was not subtracted.** If your
  analysis assumes the origin is the RF centre, it is wrong for these sessions.
- **ICP passthrough** — when a session has no registration transforms, `blocks_registered/` (and
  therefore `blocks_deduped/` and `blocks_projected/`, which move no points) stays in
  `kinect_space_1`.

### What that means for the current dataset

Measured across all 11 sessions x 99 blocks (495 resolutions). **P** = passthrough.

| Session | Blocks | Ref. vertices | stages 1-3 | stage 4 | stage 5 (`blocks_rf_centered/`) |
|---|---|---|---|---|---|
| 2022-06-14_ST13-01 | 4 | 1 807 | `icp_registered` | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-14_ST13-02 | 8 | 13 271 | `icp_registered` | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-14_ST13-03 | 10 | 11 062 | `icp_registered` | `pca_calibrated` | `rf_centered` |
| 2022-06-15_ST14-01 | 9 | 10 483 | `icp_registered` | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-15_ST14-02 | 6 | 10 712 | `icp_registered` | `pca_calibrated` | `rf_centered` |
| 2022-06-15_ST14-04 | 3 | 11 840 | `icp_registered` | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-17_ST16-02 | 15 | 17 578 | `icp_registered` | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-17_ST16-03 | 5 | 17 852 | `icp_registered` | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-17_ST16-05 | 16 | 17 929 | `icp_registered` | `pca_calibrated` | `rf_centered` |
| **2022-06-22_ST18-01** | 16 | 1 094 | **`kinect_space_1` P** | `pca_calibrated` | `pca_calibrated` **P** |
| 2022-06-22_ST18-04 | 7 | 7 374 | `icp_registered` | `pca_calibrated` | `rf_centered` |

**Only 4 of 11 sessions are genuinely RF-centred.** Seven take the RF passthrough; ST18-01 takes both.

This is not only a depth-field concern — it applies equally to the CSV and the forearm PLY in those
directories, which this repo already loads. `forearm_rf_centered/*.ply` is likewise a copy of the PCA
one in a passthrough session.

---

## `vertex_id`: the space-independent join

`vertex_id` is the row index, in file order, into the session's reference forearm PLY. The three
post-projection forearm PLYs (`forearm_deduped/`, `forearm_pca_calibrated/`, `forearm_rf_centered/`)
are transformed **in place, in file order, with no reordering, filtering or count change** — so
vertex *i* is the same physical vertex in all of them.

Practical consequences:

- Join `vertex_id` against whichever forearm PLY matches the space you want to work in.
- You can aggregate across frames or blocks by `vertex_id` without any coordinate matching. (This
  also avoids a known failure mode: aggregating on float coordinate tuples parsed from the `%.1f`
  `contact_points` blob splits one physical vertex across several keys.)
- **Validate before joining.** Check `reference_ply_vertex_count` against `len(ply.points)`. A
  re-deduplication at a different epsilon renumbers every vertex, and nothing upstream would notice.
- `vertex_id` is **absent** before `blocks_projected/`. There is no fallback, and you should not
  invent one — nearest-vertex snapping on this data was measured overshooting 29 mm off-surface at
  touch boundaries.
- Two rows in one frame may address the same vertex; projection carries no uniqueness constraint. If
  you need one value per vertex, reduce explicitly (the pipeline's own viewer takes the deeper).

---

## Sign and units

- Storage is **signed**, millimetres, `negative = penetrating`. The sign comes from a raycasting scene
  built on the hand mesh and queried at forearm vertices: inside the hand is negative.
- For display or weighting use **`penetration_depth_mm = -signed_depth_mm`**, a positive magnitude.
  Negate **exactly once**, at the boundary of your code, over the whole column. Because negation
  reverses order, a colour range becomes `(-signed_max, -signed_min)` — not `(-min, -max)`.
- Values above `epsilon = 1e-5` mm positive exist and are grazing contacts, not errors.
- The pipeline rejects anything beyond 200 mm as implausible. A value of `0.03` where you expected
  `30` is the metres-vs-millimetres tell.

---

## Rules

**Do**

- Read `coordinate_space` from metadata and assert it is what you expect.
- Group by `frame_index`. Sort defensively — order is not promised by the schema.
- Treat a frame that is **absent from the file** as *no contact in that frame*.
- Validate `reference_ply_vertex_count` before any `vertex_id` join.

**Do not**

- Infer the space from the directory name.
- Join by row position, or assume the sidecar and the CSV are row-aligned.
- Forward-fill or interpolate across frames. The contact patch changes membership frame to frame, so
  row *i* of frame *n* is **not** the same vertex as row *i* of frame *n+1*.
- Re-derive `vertex_id` yourself from coordinates. The CSV holds float64 parsed from `%.1f` text
  while the parquet holds full float32, so a re-derivation picks *different* vertices.
- Confuse **zero rows** (no contact) with **a missing file** (the artifact was never produced).

---

## Invariants you can rely on

- Per frame, `max(abs(signed_depth_mm))` equals the CSV's `contact_depth` for that frame, to about
  one ULP of the CSV's decimal round trip (`rtol = atol = 1e-9`).
- `signed_depth_mm` is **bitwise unchanged** by ICP registration, projection, PCA calibration and RF
  centring. Depth is measured once, in preprocessing, and never recomputed.
- **Deduplication is the only stage that changes it**: when rows collapse, the survivor inherits the
  **deepest** (most negative) value of its group, taken verbatim. Row counts drop by roughly 35-45%;
  the per-frame maximum is unchanged.
- Sidecar and CSV agree on the contact-point count for every frame, at every stage.

A subtlety if you compute a range over a whole recording: the *shallow* end can differ slightly
between `blocks_registered/` and `blocks_deduped/`. That is dedup dropping the single row that
carried the shallow extremum — `min`/`max` are taken over a row set, and the set shrank. No depth
value changed.

---

## Worked example

```python
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import open3d as o3d

SESSION = "2022-06-15_ST14-02"
BLOCK   = "block-order-01"
root    = MERGED_ROOT / SESSION            # your data root

sidecar = (root / "blocks_rf_centered"
           / f"{SESSION}_semicontrolled_{BLOCK}_contact_depth_field_pca-xyz.parquet")

table = pq.read_table(sidecar)
meta  = {k.decode(): v.decode() for k, v in table.schema.metadata.items()}

# 1. Never infer the space from the folder.
space = meta["coordinate_space"]
if space != "rf_centered":
    # Passthrough session: RF centring copied its input, the origin is NOT the RF centre.
    ...  # handle or skip, but do not silently treat it as RF-centred

df = table.to_pandas()

# 2. Join to a frame by frame_index, never by row position.
frame = df.loc[df["frame_index"] == 1260]
penetration_mm = -frame["signed_depth_mm"].to_numpy()      # negate once

# 3. Resolve geometry through vertex_id, after validating provenance.
ply   = o3d.io.read_point_cloud(str(root / "forearm_rf_centered" / f"{SESSION}_forearm.ply"))
verts = np.asarray(ply.points)
assert len(verts) == int(meta["reference_ply_vertex_count"]), "wrong reference forearm"

xyz = verts[frame["vertex_id"].to_numpy()]                  # (N, 3) in `space`

# 4. Aggregate across frames by vertex, not by coordinate.
deepest_per_vertex = (
    df.assign(penetration_mm=lambda d: -d["signed_depth_mm"])
      .groupby("vertex_id")["penetration_mm"]
      .max()
)
```

**Size note.** There is no streaming reader anywhere in the producer — every read is a whole-file
`pq.read_table(...).to_pandas()`. Sidecars run roughly 5-90 MB per block. If you iterate over many
blocks, load lazily and bound residency rather than accumulating.

---

## Interpolated contact depth field (`blocks_contact_interpolated/`)

Produced by the parent repo's terminal postprocessing stage
(`code/src/postprocessing/contact_interpolation/`, branch `feature/contact-interpolation`),
read here by `data/contact_depth_field_interpolated_io.py` (strict, streaming) and
`data/interpolated_contacts.py` (the join every loader uses).

### What it adds

Between two **consecutive** Kinect frames (`frame_index` differs by exactly 1) that **both**
carry contact, every nerve-rate CSV row is filled with the contact morphed along the forearm
surface: each point is snapped to a real forearm-PLY vertex, and its depth is blended along
the morph (deepest wins where two morph paths land on one vertex). Onset, offset, frame-skip
and no-contact gaps are left **empty**; nothing is extrapolated. Rows with no `time_nerve`
get no entry.

Worked example, frames 10 and 11 in contact, frame 12 not:

| CSV row | entries |
|---|---|
| 330 (anchor of frame 10) | the measured sidecar rows of frame 10, verbatim, `is_measured=True` |
| 331 … 362 | the morph from frame 10 to frame 11, one step per row, `is_measured=False` |
| 363 (anchor of frame 11) | the measured rows of frame 11, `is_measured=True` |
| 364 … 396 | **none** — offset gap, no contact |

### Files, per session merged root `3_merged/<session>/`

| File | Content |
|---|---|
| `blocks_contact_interpolated/<block>_merged_data_pca-xyz.csv` | the `blocks_rf_centered` CSV byte for byte, plus a last column `contact_points_is_interpolated` (`True`/`False`). `contact_points` itself is unchanged: measured only, empty between Kinect frames |
| `blocks_contact_interpolated/<block>_contact_depth_field_pca-xyz.parquet` | byte copy of the measured sidecar (this document's first half) |
| `blocks_contact_interpolated/<block>_contact_depth_field_interpolated_pca-xyz.parquet` | the interpolated field, schema below |
| `<session>_semicontrolled_aggregated_session.csv` | carries `contact_points_is_interpolated`, `source_block_file`, `block_order_id` |
| `<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet` | the block parquets concatenated, plus `source_block_file` and `block_order_id` (string, e.g. `"04"`) |

The block parquet name is the CSV name with `_merged_data` replaced by
`_contact_depth_field_interpolated`. Its reference forearm is
`forearm_rf_centered/<session>_forearm.ply`, so `forearm_ply_path_for_sidecar` maps
`blocks_contact_interpolated` there.

### Schema — `contact_depth_field_interpolated`, version `3`

Columns exactly, in this order (nothing is cast on read):

| Column | Dtype | Meaning |
|---|---|---|
| `row` | int32 | 0-based position of the row in the **block CSV**, header excluded. The join key |
| `time_nerve` | float64 | the CSV's `time_nerve` on that row, s |
| `x`, `y`, `z` | float32 | measured: as in the sidecar; filled: the forearm vertex, mm |
| `signed_depth_mm` | float64 | negative = penetrating |
| `vertex_id` | int32 | index into the reference forearm PLY |
| `is_measured` | bool | `True` on a Kinect anchor row, `False` on a filled one |
| `touch_id` | int32 | the stage CSV's `in_valid_touch` on that row: the validated touch it belongs to, `0` = none |

Sorted by `row`. Measured rows keep duplicate `(row, vertex_id)` entries, each one contact
point; filled rows hold one entry per distinct `(row, vertex_id)`. Version `1` of the same
schema name is the standalone tool's output and is refused. Version `2` is the producer's
output before its Decision 54 (parent commit `23f4382`, 2026-09-24: no `touch_id`, and gaps
filled across touch boundaries; since then a gap is filled only when both anchor frames carry
the same `single_touch_id > 0`); it is refused with a message to recompute.

Required metadata: `coordinate_space`, `reference_ply`, `reference_ply_vertex_count`,
`dedup_epsilon`, `units` (`mm`), `sign_convention` (`negative_is_penetrating`),
`pipeline_stage`, `schema`, `schema_version`, `source_schema_version`, `produced_by`,
`source_commit`, `merged_csv`, `contact_mode` (`single`/`multi`/`none`), `gap_counts`
(JSON map of integer counts), plus `param_*`. `coordinate_space` is `rf_centered` or
`pca_calibrated` — 7 of the 11 sessions are `pca_calibrated` by design (RF-centring
passthrough). The session parquet (`contact_depth_field_interpolated_session`, version `2`; version `1`
is pre-Decision 54 and refused) carries the same carried keys plus `blocks` (JSON list of the blocks).

### Join rules

- **Key: `(block_order_id, row)`.** `row` is per block. On the aggregated session CSV,
  `row = csv.groupby("block_order_id", sort=False).cumcount()`, computed on the CSV **as
  read**, before any row is dropped. Preparation stores it as the column **`block_row`** of
  the prepared and series CSVs (`preparation/block_id.py::add_block_row_column`), and checks
  that every block is one contiguous run with a single `source_block_file`.
- **`block_order_id` is a string** (`"04"`). Read it with `dtype={"block_order_id": str}`
  everywhere a key is built; read as a number it becomes `4` and the join misses.
- The loaders open the block parquet named from the CSV's own `source_block_file` in the
  configured stage directory, and raise if the file's `block-order-NN` differs from the row's
  `block_order_id`. The configured directory is the one `parameters.contact_depth_field`
  block of each DAG config.
- **A row without entries has no contact.** Never forward-fill a previous row into it, and
  never re-snap anything to the mesh: the upstream stage already decided which gaps are
  interpolable. (The *Do not forward-fill* rule above still stands for consumers; the fill
  that now exists is upstream's geodesic morph, recorded row by row and flagged
  `is_measured=False`.)
- A whole-hand block holds 100-150 M entries. Read by row group and column subset:
  `read_block_rows` reads only the row groups whose `row` statistics intersect the wanted
  rows, and raises if a row group has no statistics.
- `contact_points_is_interpolated` is a bool column, which pandas counts as numeric; it is
  denylisted from every feature aggregation, as are `block_row` and `frame_index`.

### Consumers in this repo

| Loader | Reads |
|---|---|
| `touch_playback_data.load_playback_data` (single-touch RF maps, playback GUI) | position, `vertex_id`, `signed_depth_mm`, `is_measured` → `TouchEvent.frame_*` |
| `touch_population_data.load_population_data` (baseline, response fields, boundaries, tuning, grids, population GUI) | `vertex_id` |
| `rf_explorer_data.load_explorer_data` (feature-space explorer) | `vertex_id` |

`rf_cluster_pipeline` still parses `contact_points` from the aggregated CSV; see the
adoption plan (`docs/development/plans/active/contact-interpolation-adoption.md`, D10).

### Not verified here

The rules above are mirrored from the producer's code and its output contract; no real file
was read while adopting them (the database is out of bounds for this work). The first run on
real data is the first end-to-end check of the join (`block_row` versus `row`) and of the
metadata values.

---

## What has *not* been verified

Stated plainly so nobody builds on a false assumption:

- **The field has never been visually confirmed in any space after Kinect Space 1.** Its propagation
  is verified numerically — row-count agreement at every stage, bitwise depth preservation, and a
  `vertex_id`-to-PLY residual of 0.0999 mm on a translating session and 0.0499 mm on a passthrough
  one (exactly the ratio the two-vs-one rounding predicts). But no one has yet looked at the
  RF-centred patch sitting on the RF-centred forearm and confirmed it is anatomically where it
  should be.
- Verification covered 2 sessions end to end in depth; the space/coverage sweep above covers all 11.

If something looks spatially wrong downstream, treat it as an open question about the propagation,
not as a settled artifact.

---

## Provenance

In the producer repo, `social-touch-semi-controlled`:

| What | Where |
|---|---|
| Format, schema, validation | `code/src/preprocessing/motion_analysis/tactile_quantification/io/contact_depth_field_io.py` |
| Depth computation, sign convention | `.../tactile_quantification/model/contact_depth_field.py` |
| Stage transforms, sidecar path rule | `code/src/postprocessing/depth_field_stage_io.py` |
| A worked reader with a bounded cache | `code/src/merging/contact_depth_field_series.py` |
| Design record | `docs/development/plans/completed/propagate-contact-depth-field-through-postprocessing.md` |
| Motivation | `docs/development/brainstorms/per-vertex-contact-depth.md` |

`depth_field_path_for_csv()` in `depth_field_stage_io.py` implements the sidecar naming rule if you
would rather port it than reimplement it.

Interpolated field (branch `feature/contact-interpolation`):

| What | Where |
|---|---|
| Format, schemas, readers/writers | `code/src/postprocessing/contact_interpolation/interpolated_depth_field_io.py` |
| The stage (one block in, four files out) | `code/src/postprocessing/contact_interpolation/pipeline_stage.py` |
| Interpolated path rule | `interpolated_depth_field_path_for_csv()` in `code/src/postprocessing/depth_field_stage_io.py` |
