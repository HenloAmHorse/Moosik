# Vendored `epaint 0.31.1`

Copied from crates.io `epaint-0.31.1` (SHA-256: `41fcc0f5a7c613afd2dee5e4b30c3e6acafb8ad6f0edb06068811f708a67c562`) to eliminate per-frame mesh/tessellation/text-layout heap churn in Moosik's Analyze and Listen views while preserving bit-for-bit identical output.

## Patches applied (search `MOOSIK PATCH`)

1. **`src/mesh.rs`**
   - `Mesh::clear`: preserve `vertices` capacity instead of overwriting `self.vertices = Default::default()` (upstream bug that freed vertex capacity on every clear), and reset `self.texture_id = TextureId::default()`.
   - `Mesh::add_rect_with_uv`: call `reserve_triangles(2)` and `reserve_vertices(4)` up front so single-quad meshes avoid `0 -> 4 -> 8` index reallocations.
2. **`src/texture_atlas.rs`**
   - `TextureAtlas::fill_prepared_discs(&self, out: &mut Vec<PreparedDisc>)`: refill a caller-owned `Vec` without allocating a fresh `Vec` per frame.
3. **`src/tessellator.rs`**
   - `Tessellator::reset_for_frame`: reset per-frame tessellator parameters while keeping `scratchpad_points`, `scratchpad_path`, and `prepared_discs` capacities.
   - `Tessellator::tessellate_shapes_reusing` & `recycle_primitives`: reuse cleared `Mesh` buffers from a bounded pool (capped at 64 meshes / 8 MiB total / 4 MiB single mesh) and fall back to previous frame slot capacities (`prev_caps`), eliminating per-frame `Vec` doubling reallocations (including the 273 KB -> 547 KB waveform mesh + playhead doubling realloc).
   - Unit test `test_tessellate_shapes_reusing_parity` asserting exact primitive equality across reused frames.
4. **`src/shape_transform.rs`**
   - `adjust_colors` (`Shape::Text` arm): skip `Arc::make_mut(galley)` (which deep-clones every row mesh) when no vertex color actually changes under `adjust_color` (e.g., `Color32::PLACEHOLDER` glyphs tinted by disabled-UI fade).
5. **`src/text/fonts.rs`**
   - `Fonts::layout_str`, `Fonts::layout_no_wrap_str`, `Fonts::layout_single_section`, and `GalleyCache::layout_single_section_cow`: hash single-section text jobs without allocating `String` or `Vec<LayoutSection>` on `GalleyCache` hits.
   - `Fonts::preserve_next_flush` / `GalleyCache::preserve_next_flush`: suppress one `flush_cache` eviction pass when a frame intentionally skips building UI (minimized or occluded) so restoring/uncovering hits cached galleys on Frame 1.
   - Unit test `single_section_hash_matches_layout_job_hash` asserting exact `u64` hash parity with `LayoutJob`.
