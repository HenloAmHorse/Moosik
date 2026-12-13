# Moosik AAC-LC presentation span

Based on the published Symphonia 0.5.5 package. The patch handles
non-fragmented, 1024-sample AAC-LC with a coherent sample table. It takes a
single normal-rate edit, or a consistent single-track Apple iTunSMPB tag.
It leaves unsupported and ambiguous descriptions on the existing path.

The demuxer tags decoded-input packets with the portion to keep. A wholly
trimmed AAC packet is still decoded, so encoder priming initializes the
decoder. The public timestamps and track length use presentation samples.
The paired AAC decoder patch applies the trims after decoding.

Plausibility: the mapping removes at most four packets of priming and two
packets of tail padding. An edit or tag that would cut more is cutting audio,
not encoder delay, and the track keeps its untrimmed decode. When the span
applies, the track's codec parameters state it as `delay` and `padding`
(decoded frames removed before and after), which Moosik's cache identity reads.
