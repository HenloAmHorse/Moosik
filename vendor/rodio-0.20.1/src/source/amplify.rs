use std::time::Duration;

use crate::{Sample, Source};

use super::SeekError;

/// Internal function that builds a `Amplify` object.
pub fn amplify<I>(input: I, factor: f32) -> Amplify<I>
where
    I: Source,
    I::Item: Sample,
{
    Amplify { input, factor, replay_gain: None }
}

/// Filter that modifies each sample by a given value.
#[derive(Clone, Debug)]
pub struct Amplify<I> {
    input: I,
    factor: f32,
    replay_gain: Option<GainRamp>,
}

#[derive(Clone, Debug)]
struct GainRamp {
    current: f32,
    start: f32,
    target: f32,
    left: u32,
    frames: u32,
    channel: u16,
    channels: u16,
}

impl<I: Source> Amplify<I>
where
    I::Item: Sample,
{
    pub(crate) fn set_replay_gain(&mut self, target: f32) {
        let frames = (self.input.sample_rate() / 100).max(1);
        let channels = self.input.channels().max(1);
        let gain = self.replay_gain.get_or_insert(GainRamp {
            current: target, start: target, target, left: 0, frames, channel: 0, channels,
        });
        if gain.channels != channels {
            gain.channel = 0;
            gain.channels = channels;
        }
        if gain.target != target {
            gain.start = gain.current;
            gain.target = target;
            gain.frames = frames;
            gain.left = frames;
        }
    }
}

impl<I> Amplify<I> {
    /// Modifies the amplification factor.
    #[inline]
    pub fn set_factor(&mut self, factor: f32) {
        self.factor = factor;
    }

    /// Returns a reference to the inner source.
    #[inline]
    pub fn inner(&self) -> &I {
        &self.input
    }

    /// Returns a mutable reference to the inner source.
    #[inline]
    pub fn inner_mut(&mut self) -> &mut I {
        &mut self.input
    }

    /// Returns the inner source.
    #[inline]
    pub fn into_inner(self) -> I {
        self.input
    }
}

impl<I> Iterator for Amplify<I>
where
    I: Source,
    I::Item: Sample,
{
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        let value = self.input.next()?;
        let factor = if let Some(gain) = &mut self.replay_gain {
            if gain.channel == 0 && gain.left > 0 {
                gain.left -= 1;
                gain.current = if gain.left == 0 {
                    gain.target
                } else {
                    let progress = (gain.frames - gain.left) as f32 / gain.frames as f32;
                    gain.start + (gain.target - gain.start) * progress
                };
            }
            gain.channel += 1;
            if gain.channel == gain.channels {
                gain.channel = 0;
            }
            self.factor * gain.current
        } else {
            self.factor
        };
        Some(value.amplify(factor))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.input.size_hint()
    }
}

impl<I> ExactSizeIterator for Amplify<I>
where
    I: Source + ExactSizeIterator,
    I::Item: Sample,
{
}

impl<I> Source for Amplify<I>
where
    I: Source,
    I::Item: Sample,
{
    #[inline]
    fn current_frame_len(&self) -> Option<usize> {
        self.input.current_frame_len()
    }

    #[inline]
    fn channels(&self) -> u16 {
        self.input.channels()
    }

    #[inline]
    fn sample_rate(&self) -> u32 {
        self.input.sample_rate()
    }

    #[inline]
    fn total_duration(&self) -> Option<Duration> {
        self.input.total_duration()
    }

    #[inline]
    fn try_seek(&mut self, pos: Duration) -> Result<(), SeekError> {
        self.input.try_seek(pos)?;
        if let Some(gain) = &mut self.replay_gain {
            gain.channel = 0;
        }
        Ok(())
    }
}
