# Performance

Blender-NRP remains a correctness-first reference add-on, but its two most repeated
CPU paths now reuse optimizations proven in the sibling `nrp` project:

- Cycles Capture builds one world-space BVH from evaluated Blender geometry and
  instances, then reuses it for the static bake. If construction fails, it reports
  the reason in `bake_report.json` and falls back to `scene.ray_cast`.
- Exact GATHERLIGHT previews and the no-torch solver accumulate repeated pixel hits
  with `numpy.bincount`, following main NRP's S3 dense-reduction result, instead of
  the deliberately unbuffered `numpy.add.at` scatter.

## Measured fixture result

Measured on Apple Silicon, macOS 27.0, Blender 5.2.0 LTS, using the committed
`tests/fixtures/minimal_scene.blend` at 64x64, 16 paths/pixel, and 4 bounces:

| measurement | before | after | result |
|---|---:|---:|---:|
| Full background fixture bake | 3.62 s | 2.39 s | 1.51x faster (34.0% less wall time) |
| Profiled intersection dispatch | 1.673 s | 0.742 s | 2.25x faster |
| Exact gather, 4 million hit segments, one light | 0.284 s | 0.167 s | 1.70x faster |

The before/after Blender fixture produced the same 228,273 segments and 27,476
escape segments. The A/B validation light changed only at floating-point noise scale;
the post-change Cycles reference check remained 13.35 dB. The full Blender operator
smoke fixture remained at 34.29 dB and completed its bake, validation, preview,
interchange, and solver checks.

`bake_report.json` records `ray_cast_acceleration`, `bvh_vertices`, `bvh_polygons`,
`bvh_build_seconds`, and any `bvh_fallback_reason`, so production-scene results do
not have to infer which path ran.

## Reproducing the checks

From the repository root:

```bash
python -m pytest
python -m ruff check .
blender --background --factory-startup --python-exit-code 7 --python tests/blender_smoke.py
blender --background --factory-startup tests/fixtures/minimal_scene.blend \
  --python-exit-code 7 --python scripts/bake_fixture.py
```

Generated caches, reports, profiles, and benchmark scratch data belong under
gitignored `build/` directories.

## Remaining costs and deliberate tradeoffs

- Python still submits one BVH query per ray, so bake time scales with resolution,
  paths/pixel, bounce count, and scene intersection cost. A fused Cycles kernel hook
  or external vectorized tracer would be a larger architectural project.
- Compressed float64 cache writing became the largest single stage in the post-change
  fixture profile (0.464 s). Enabling **Packed Cache** reduced an isolated write of
  that fixture from a 0.472 s median and 8.08 MB to 0.145 s and 2.33 MB (3.26x faster,
  3.47x smaller). Packed fp16 + rgb9e5 is wire-compatible with main NRP, but remains
  opt-in because it trades numerical precision for storage and write throughput.
- Main NRP's S1 multi-light streamed gathering primarily amortizes repeated shard
  decompression. Blender-NRP already keeps its monolithic torch cache device-resident,
  so that sharded implementation was not transplanted without a Blender-specific
  training benchmark.
- A trained torch proxy remains the intended fast live-preview path. Exact cache
  gather is now cheaper, but its cost still grows with segment count and light count.
