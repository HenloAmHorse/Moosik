# Upsampling (1.6.3)

Moosik can raise a song's sample rate through a filter whose behaviour is
proven, not just measured: for every input, the passband stays within
±0.0001 dB of flat and the stopband at least 150 dB down. The proof runs on
the filter's actual coefficients, rounding included. A filter that cannot be
proven is not offered.

## Where

- **To a file:** right-click a song → Upsample to a file…: WAV 24-bit
  (dithered or rounded), 32-bit float, or 16-bit (noise shaped above 20 kHz
  at 88.2 kHz and up). A file loud enough to clip between its samples is
  turned down by exactly enough, never clipped.
- **While playing:** Settings → Sound → Output turns the upsampler on (off by
  default). **Upsampled output** (there, or at the top of the output
  badge's menu) picks the DAC's rate: ×2, Highest, or a fixed rate from the
  list the DAC supports. Moosik opens the DAC itself, exclusively, at that
  rate; no Windows sound setting needs changing. It never goes below the
  song's own rate. Songs in the same rate family stay gapless; a change of
  family reopens the device. If the DAC refuses, playback falls back to the
  Windows mixer and the menu says why.
- **Bit-perfect** takes precedence: when it is on, the file is sent as it is
  and Upsampled output is unavailable.

## Filters

At 44.1 kHz, for example:

| Choice | Passband | Stopband from | What it is for |
|---|---|---|---|
| **Stopband** (default) | to 20 kHz | 22.05 kHz (half the source rate) | Every image above half the source rate is 150 dB down. All 43 supported rate pairs are proven. |
| **Originals** | to 20 kHz | 24.1 kHz | An output that falls on an original sample's time is that sample, bit for bit. The band from 22.05 to 24.1 kHz is not fully suppressed. |
| **Apodizing** | to about 19 kHz | 20 kHz | Also removes the band where a recording's own filter may ring, so that ringing goes too. 19–20 kHz begins to roll off. |

**Phase:** linear phase delays every frequency equally and keeps the
waveform's shape, with a little ringing on both sides of a sharp attack.
Minimum phase moves all the ringing after the attack and has less delay;
the highest frequencies arrive very slightly later than the rest. Both have
the same proven frequency response. Minimum phase is offered with Stopband
only, and only where its proof holds (12 rate pairs, such as 44.1→88.2 and
48→96 kHz); elsewhere the choice gives way to linear phase, and the menu
says why.

## Limits

- A filter is built in the background the first time a rate pair is used;
  until it is ready, playback goes on as before.
- The proof covers band-limited frequency accuracy. It says nothing about
  latency, CPU cost or the peaks between samples.
- Exclusive output holds the DAC while Moosik is playing or paused, as
  bit-perfect does; Stop releases it.
