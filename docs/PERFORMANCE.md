# Performance

Moosik's rule: a player must stay light. These are the numbers, measured
offscreen with the real app (`egui_kittest`, wgpu, release build), so each
release can be compared. Run them with:

```
cargo test --release frame_budget -- --ignored --nocapture
cargo test --release track_load_cost -- --ignored --nocapture
MOOSIK_FLAC=path/to/song.flac cargo test --release playing_budget -- --ignored --nocapture
cargo test --release big_library_load_cost -- --ignored --nocapture
```

## 1.6.3 baseline (Windows 11, release build)

| What | Result |
|---|---|
| Start-up to first frame | 72 ms |
| Working set after start-up | 176 MB (peak 210 MB) |
| UI thread per frame, idle | 0.7–2.9 M cycles (settings drawer is the highest) |
| `Track::load` per file | 0.24–0.27 ms |
| Opening a 20 000-song library (load + albums) | 26.5 ms, once |

Process CPU while a FLAC plays (% of one core, ~3 s windows, in order):

| Mode | CPU |
|---|---|
| Listen, first seconds of the track | 215 % |
| Library | 2.3 % |
| Analyze | 1.6 % |
| Analyze with panels | 0.8 % |
| Listen again | 1.2 % |

The burst at the start of a track is the one-off whole-track analysis
(chords, beats, parts, waveform) running on worker threads; it ends within
seconds and is cached. Steady playback costs about 1–2 % of one core in
every mode.

## Memory

Covers are decoded at up to 1024 px (up to 4 MB each). The album wall used
to ask for every album's cover, on screen or not, and nothing was ever
forgotten: a 1 700-album library would have held gigabytes. Now only tiles
on screen ask, and over 256 covers the ones not drawn for 5 s are dropped.

## A big library

Measured with `big_album_wall_frame_cost` (20 000 songs, 1 733 albums;
`MOOSIK_WALL_SONGS` sets the count). It counts the UI thread's own cycles:
the test harness paces its steps at a fixed 5.55 ms of wall time whatever
the library holds, so an earlier wall-clock reading here measured the
harness, not the album wall.

| View, 20 000 songs (median Mcycles a frame) | Before | Now |
|---|---|---|
| Albums | 2.0–2.2 | 1.1 |
| Artists | 7.4–8.5 | 0.7 |
| Genres | 6.7–8.1 | 0.5–0.7 |
| Songs | 0.9–1.1 | 0.7–0.9 |

With 120 songs every view is 0.5–1.1. The album wall lays out only the rows
on screen and copies only those albums; Artists and Genres are counted once
per library (they were counted every frame) and lay out only the names on
screen; a genre's songs are picked once. The Songs search (6 ms over 20 000
songs) runs once per query and the smart lists once when opened.

## Decisions

- **No partial redraw.** Frames already cost a few million cycles and the
  idle window draws nothing; there is nothing for cached layers to save.
- **The library loads on the UI thread.** 26 ms once, for 20 000 songs, is
  under two frames; a background load would add a state to every library
  view for no visible gain.
