//! Moosik's restricted gapless mapping for non-fragmented AAC-LC.
//! This module is available under the Mozilla Public License, v. 2.0.
use symphonia_core::{
    codecs::{CodecParameters, CODEC_TYPE_AAC},
    meta::{MetadataRevision, Value},
};
use std::convert::TryFrom;

use crate::atoms::TrakAtom;

const BLOCK: u64 = 1024;
/// The most encoder priming this mapping removes: four packets. Known AAC-LC
/// encoders prime with 1024 (FFmpeg, FAAC, FDK) to 2112 (Apple) samples.
const MAX_PRIMING: u64 = 4 * BLOCK;
/// The most tail padding this mapping removes: two packets. An edit or tag
/// that would cut more than that is cutting audio, not encoder padding, so
/// the track keeps its untrimmed decode.
const MAX_PADDING: u64 = 2 * BLOCK;

fn distance(a: u128, b: u128) -> u128 { a.max(b) - a.min(b) }

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Span {
    pub start: u64,
    pub end: u64,
}

impl Span {
    pub(crate) fn len(self) -> u64 { self.end - self.start }

    pub(crate) fn packet(self, ts: u64) -> (u64, u64, u32, u32) {
        let head = self.start.saturating_sub(ts).min(BLOCK);
        let tail = ts.saturating_add(BLOCK).saturating_sub(self.end).min(BLOCK - head);
        ((ts + head).saturating_sub(self.start), BLOCK - head - tail, head as u32, tail as u32)
    }
}

/// The exact freeform tag on a movie with just one track. Duplicate tags are
/// ambiguous even if they look plausible, and leave playback unmodified.
pub(crate) fn tag(metadata: &MetadataRevision) -> Option<(Span, u64)> {
    let mut tags = metadata.tags().iter().filter(|tag| tag.key == "com.apple.iTunes:iTunSMPB");
    let value = match &tags.next()?.value {
        Value::String(value) => value,
        _ => return None,
    };
    if tags.next().is_some() { return None; }
    let mut fields = value.split_ascii_whitespace();
    let word = |s: &str| u64::from_str_radix(s, 16).ok();
    let _ = word(fields.next()?)?;
    let start = word(fields.next()?)?;
    let padding = word(fields.next()?)?;
    let length = word(fields.next()?)?;
    if length == 0 { return None; }
    Some((Span { start, end: start.checked_add(length)? }, padding))
}

pub(crate) fn range(trak: &TrakAtom, params: &CodecParameters, movie_rate: u32, smpb: Option<(Span, u64)>) -> Option<Span> {
    if params.codec != CODEC_TYPE_AAC || params.sample_rate != Some(trak.mdia.mdhd.timescale) {
        return None;
    }
    let config = params.extra_data.as_ref()?;
    let (&a, &b) = (config.first()?, config.get(1)?);
    // Simple AAC-LC AudioSpecificConfig: reject explicit frequency and
    // 960-sample frames. The current AAC-LC decoder uses 1024 samples.
    if a >> 3 != 2 || ((a & 7) << 1 | b >> 7) == 15 || b & 0x04 != 0 {
        return None;
    }
    let table = &trak.mdia.minf.stbl;
    let samples = u64::from(table.stsz.sample_count);
    let complete = samples.checked_mul(BLOCK)?;
    let entries = &table.stts.entries;
    let (last, prior) = entries.split_last()?;
    if prior.iter().any(|e| u64::from(e.sample_delta) != BLOCK)
        || last.sample_delta == 0 || u64::from(last.sample_delta) > BLOCK
        || (u64::from(last.sample_delta) < BLOCK && last.sample_count != 1)
        || entries.iter().map(|e| u64::from(e.sample_count)).sum::<u64>() != samples
    {
        return None;
    }
    let tagged = match smpb {
        Some((span, padding)) if span.end.checked_add(padding) == Some(complete) => Some(span),
        Some(_) => return None,
        None => None,
    };
    let chosen = if let Some(edts) = &trak.edts {
        let (duration, start) = edts.elst.as_ref()?.single_rate_one()?;
        let media_rate = u64::from(trak.mdia.mdhd.timescale);
        let scaled = u128::from(duration) * u128::from(media_rate);
        let movie_rate = u64::from(movie_rate);
        if movie_rate == 0 || media_rate == 0 { return None; }
        let movie_rate_u128 = u128::from(movie_rate);
        if let Some(tag) = tagged {
            // The sample count tag is exact. An edit duration can round to
            // the movie timebase, but both sources must start at the same sample.
            if tag.start != start || distance(u128::from(tag.len()) * movie_rate_u128, scaled) >= u128::from(media_rate) {
                return None;
            }
            tag
        } else if movie_rate % media_rate == 0 {
            if scaled % movie_rate_u128 != 0 { return None; }
            Span { start, end: start.checked_add(u64::try_from(scaled / movie_rate_u128).ok()?)? }
        } else {
            // With a coarse movie clock, the final packet's media-clock
            // duration can pin the intended endpoint of a simple end edit.
            let end = table.stts.total_duration;
            let precise = u128::from(end.checked_sub(start)?) * movie_rate_u128;
            if precise != scaled && (u64::from(last.sample_delta) == BLOCK
                || distance(precise, scaled) >= u128::from(media_rate)) {
                return None;
            }
            Span { start, end }
        }
    } else {
        tagged?
    };
    if chosen.start < chosen.end && chosen.end <= table.stts.total_duration && chosen.end <= complete
        && chosen.start <= MAX_PRIMING && complete - chosen.end <= MAX_PADDING
    {
        Some(chosen)
    } else {
        None
    }
}

/// The decoded frames a span removes before and after it, for the codec
/// parameters' `delay` and `padding`: what a reader can see of the trim.
pub(crate) fn delay_and_padding(trak: &TrakAtom, span: Span) -> (u32, u32) {
    let complete = u64::from(trak.mdia.minf.stbl.stsz.sample_count) * BLOCK;
    let clamp = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    (clamp(span.start), clamp(complete.saturating_sub(span.end)))
}
