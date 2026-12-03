# Library (1.6.3)

**Library → LIBRARY** browses the music in the folders you choose, next to
the playlists and YouTube.

## Music folders

**Settings → Library → Add a music folder…** adds a folder; **Remove** takes
one away; **Rescan** reads them again now. Moosik also reads them once each
session, in the background, when it starts.

A scan walks every folder (following subfolders, never round a link loop),
keeps a song whose size and modified time are unchanged exactly as it was,
reads a new or changed one, and drops one that is gone. It reads the same
tags the playlist does. The library is one file, `~/.moosik/library.json`,
written aside and moved into place. Nothing in the music folders is ever
changed.

## Browsing

- **Albums** — a wall of covers, by album artist and album name. An album's
  page shows its songs in track order, its year and length, **Play** (the
  album replaces the queue) and **Queue** (it is added after the queue).
  Clicking a song plays the album from there.
- **Artists** — every artist with a song count; an artist's page shows their
  albums.
- **Genres** — every genre with a song count (songs without one under *No
  genre*); a genre's page lists its songs.
- **Songs** — every song, searched by words in the title, artist or album
  (all words must match). Clicking one plays from it, with up to 99 songs
  after it.
- **Smart lists** — **Most played** (by play count), **Recently added** (when
  a song first appeared in the library), **Never played**, **Recently
  played**, **Forgotten favourites** (played five times or more, but not in
  the last three months) and **On this day** (heard on today's date in an
  earlier year), up to 100 songs each, with **Play all**.
- **Your year** — what the listen log adds up to, for a year or all time:
  songs, hours, days with music, the longest run of days, top artists, songs
  and albums, and the hours of the day you listen at. A song counts once half
  of it (or four minutes) has played, as ListenBrainz counts; the log is
  `~/.moosik/listens.jsonl` and never leaves the computer.

## Right-click a song

In the library: **Play next**, **Add to the queue**, **Play songs like
this**, **Go to album**, **Go to artist**, **Show in folder**. In the queue
the same, with **Remove** in place of Add (several at once when several are
selected; never the song playing), and **Undo** in the queue's header (or
Ctrl+Z) to take back a removal or Clear All.

**Play songs like this** makes a queue of the song and up to thirty from the
library with the same genre, the same artist, a near year, and, where Moosik
has worked out the beats before, a near tempo (half and double time count).
No artist fills more than a quarter of it, and the song's own album is
passed over. Started from the song playing, it plays on.

In a narrow window, where the sidebar is hidden, **Queue / Albums / YouTube**
sits above the list.

## Limits

- The library notices changes when it is scanned (at start and on Rescan),
  not the moment a file changes.
- Albums are grouped by the album artist tag Moosik reads; where a file has
  none, its track artist is used, so a compilation without album artist tags
  splits by artist.
