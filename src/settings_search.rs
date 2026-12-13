//! Settings search: every option in the settings drawer (and a few that live
//! in the header) with the words people might look for it by, and a small
//! scorer that forgives typos and finds Chinese without word breaks.
//!
//! No model, no allocation-heavy index: the entries are a static table,
//! prepared once (lowercased, split into words), and a query is scored
//! against all of them in well under a millisecond.
//!
//! Scoring, per query word, best over an entry's name, keywords, section and
//! description (weighted in that order):
//! - exact word 1.0, same stem ("darker" / "dark") 0.92, prefix up to 0.95;
//! - a typo within Damerau-Levenshtein 1 (4–5 letters) or 2 (6 and more);
//! - a mistyped prefix ("equaliz" / "eqauliz"), a substring ("gain" in
//!   "replaygain"), letters in order ("rplgn"), initials ("rg");
//! - Chinese (and other CJK) by substring, and for a longer phrase by how
//!   much of it the entry's terms cover ("我的耳機聽起來很糟" finds AutoEq
//!   by 耳機 and 很糟). Simplified characters are folded to Traditional.
//!
//! The words' scores average; words that match nothing pull the entry down,
//! small words ("my", "the", "it") that match nothing are left out.

use std::sync::OnceLock;

/// What a result does besides opening its section.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Act {
    /// Opens the section and lights it up.
    Go,
    /// Also opens the AutoEq window.
    HeadphoneEq,
    /// Also opens the keyboard shortcuts sheet.
    Shortcuts,
    /// Goes to Analyze with its Controls (the full EQ) open; the drawer closes.
    AnalyzeEq,
    /// Switches to the mini player.
    MiniPlayer,
}

/// One option in the index.
pub(crate) struct Entry {
    /// What it is called (as near the label in the app as reads well).
    pub name: &'static str,
    /// The settings card it is on (a title in the drawer's sections).
    pub section: &'static str,
    /// One line: what it does.
    pub desc: &'static str,
    /// Other words for it, `;` between phrases: synonyms, Traditional
    /// Chinese, other players' terms, ways of saying what is wrong.
    pub keys: &'static str,
    /// A collapsing header inside the section to open (its id salt).
    pub expand: Option<&'static str>,
    pub act: Act,
}

const fn e(name: &'static str, section: &'static str, desc: &'static str, keys: &'static str) -> Entry {
    Entry { name, section, desc, keys, expand: None, act: Act::Go }
}

impl Entry {
    const fn expand(self, salt: &'static str) -> Entry {
        Entry { expand: Some(salt), ..self }
    }
    const fn act(self, act: Act) -> Entry {
        Entry { act, ..self }
    }
}

pub(crate) static ENTRIES: &[Entry] = &[
    // ── Playback ───────────────────────────────────────────────
    e("Play, pause, next and previous", "Playback",
        "The transport buttons, here when the player bar is too narrow for them.",
        "transport; play; pause; resume; stop; skip; next song; previous song; back; 播放; 暫停; 停止; 下一首; 上一首; 跳過"),
    e("Loop mode (Repeat)", "Playback",
        "Sequential, Repeat All or Repeat One; the L key cycles them.",
        "repeat; repeat one; repeat all; loop; loop song; loop playlist; sequential; replay song; 循環; 重複; 重複播放; 單曲循環; 列表循環; 循環播放; 順序播放; 一直播同一首"),
    e("A-B repeat", "Playback",
        "Loop between two points of the song: click once for A, again for B.",
        "a-b; ab repeat; ab loop; a b loop; loop section; loop part; repeat section; 區段重複; 區段循環; ab循環; ab 重複; 段落循環"),
    e("Bookmarks", "Playback",
        "Remember a position in the current track and jump back to it.",
        "bookmark; mark position; cue point; save position; resume position; 書籤; 標記; 記住位置; 跳回"),
    e("Sleep timer", "Playback",
        "Stop after 15 to 90 minutes, or at the end of the track.",
        "sleep; sleep timer; timer; stop after; stop at end of track; stop at end of album; stop playing later; auto stop; fall asleep; bedtime; 睡眠; 睡眠定時; 定時; 定時關閉; 定時停止; 自動停止; 睡覺; 播完停止"),
    // ── Output ────────────────────────────────────────────────
    e("Bit-perfect output", "Output",
        "Send the file's samples to the device untouched, in exclusive mode; the header badge reports it.",
        "bitperfect; bit perfect; bit-perfect; exclusive; exclusive mode; wasapi; wasapi exclusive; asio; kernel streaming; direct output; bypass mixer; bypass windows mixer; untouched; lossless output; audiophile; purist; 位元完美; 獨佔; 獨佔模式; 獨占; 原音輸出; 直通; 無損輸出; 繞過混音器"),
    e("Output device", "Output",
        "Which device bit-perfect playback opens: the system default or a DAC you pick.",
        "device; output device; dac; usb dac; sound card; audio interface; speakers; headphone amp; amp; choose output; select device; no sound; wrong device; rescan devices; 輸出裝置; 裝置; 音效卡; 解碼器; 耳擴; 外接; 喇叭; 沒有聲音; 選擇輸出"),
    e("When exact output is impossible", "Output",
        "Strict, Automatic or HQ: stop and say why, or play the best processed route.",
        "fallback; output policy; policy; strict; automatic; hq; high quality processed; cannot play bit perfect; 嚴格; 自動; 備援; 退回; 輸出策略"),
    e("Native DSD (ASIO)", "Output",
        "Play DSD files as raw DSD through an ASIO driver instead of DoP.",
        "dsd; native dsd; dop; dsd over pcm; dsf; dff; sacd; asio; 原生dsd; 原生 dsd; dsd 輸出"),
    e("Upsampling", "Output",
        "Off, Stopband, Keep originals or Apodizing: how the rate is converted when the output runs faster than the song.",
        "upsample; upsampling; oversampling; oversample; resample; resampler; resampling; sample rate conversion; src; sox; soxr; hqplayer; pggb; sinc; filter; reconstruction filter; apodizing; apodising; stopband; keep originals; 升頻; 升取樣; 超取樣; 重取樣; 取樣率轉換; 濾波器; 變頻"),
    e("Minimum phase filter", "Output",
        "The upsampler's filter rings after a transient instead of before (Stopband only).",
        "minimum phase; min phase; minphase; linear phase; pre-ringing; pre ringing; ringing; filter phase; impulse; 最小相位; 線性相位; 預振鈴; 振鈴; 相位"),
    e("Upsampled output rate", "Output",
        "Off, ×2, Highest or a fixed rate: Moosik opens the device at that rate itself.",
        "output sample rate; sample rate; output rate; hi-res; hi res; high resolution; 88.2; 96k; 96 khz; 176.4; 192k; 192 khz; 352.8; 384k; double rate; khz; 取樣率; 輸出取樣率; 高解析; 高解析度; 高清"),
    e("Gapless playback", "Output",
        "Always on: the next song is queued a few seconds early and joins without a gap.",
        "gapless; no gap; gap between songs; silence between tracks; seamless; crossfade; cross fade; fade between songs; live album; 無縫; 無縫播放; 無間隙; 歌曲間隔; 淡入淡出; 交叉淡化"),
    // ── Loudness ──────────────────────────────────────────────
    e("ReplayGain (loudness normalization)", "Loudness",
        "Off, Track or Album: play every song at a similar loudness, from its tags or measured.",
        "replaygain; replay gain; rg; normalization; normalisation; normalize; volume leveling; volume levelling; level volume; sound check; soundcheck; loudness; lufs; ebu r128; r128; track gain; album gain; too loud; too quiet; some songs louder; volume jumps; same volume; uneven volume; 重播增益; 響度; 響度標準化; 音量標準化; 音量平衡; 音量均衡; 響度均衡; 音量忽大忽小; 太大聲; 太小聲; 音量不一致"),
    e("Prevent clipping", "Loudness",
        "Caps ReplayGain's boost by the song's peak so it never clips.",
        "clipping; clip; prevent clipping; peak; distortion; crackle; distorted; overload; 削波; 爆音; 破音; 失真; 峰值; 防止削波"),
    // ── Headphones ────────────────────────────────────────────
    e("Headphone EQ (AutoEq)", "Headphones",
        "Find your headphones and apply AutoEq's correction in Moosik's EQ, or save it for other apps.",
        "autoeq; auto eq; headphone eq; headphone correction; headphone profile; oratory1990; crinacle; harman; harman target; target curve; frequency response; my headphones sound bad; headphones sound bad; headphones sound wrong; make headphones sound better; find my headphones; sennheiser; iem; earphones; earbuds; 耳機; 耳機校正; 耳機等化; 耳機 eq; 耳機eq; 耳機聽起來很糟; 很糟; 難聽; 頻響; 頻率響應; 目標曲線; 入耳式; 耳塞"),
    e("Crossfeed", "Headphones",
        "Each ear also hears a little of the other channel, as from speakers in front.",
        "crossfeed; cross feed; cross-feed; bs2b; meier; speaker simulation; speakers in front; soundstage; hard panned; headphone fatigue; tiring; out of head; 交叉饋送; 串音; 聲場; 耳機疲勞; 左右分離; 喇叭模擬; 頭中效應"),
    e("Room correction", "Headphones",
        "Load an impulse response (from REW or another measurement tool) and convolve it after the EQ.",
        "room correction; impulse response; ir; convolution; convolver; fir; rew; room eq wizard; dirac; speaker correction; room; 房間校正; 房間修正; 脈衝響應; 摺積; 卷積; 室內校正"),
    // ── Practice ──────────────────────────────────────────────
    e("Tempo (speed)", "Practice",
        "Play slower or faster without changing the key; for this session only.",
        "tempo; speed; playback speed; slow down; speed up; faster; slower; time stretch; half speed; 0.5x; 1.5x; 速度; 播放速度; 變速; 慢速; 加速; 倍速; 放慢; 調速"),
    e("Key (transpose)", "Practice",
        "Move the song up or down by semitones without changing the tempo.",
        "key; pitch; transpose; pitch shift; semitone; semitones; key change; karaoke; change key; 音高; 移調; 升降調; 轉調; 變調; 半音; 調性; 卡拉ok"),
    e("Loop a part", "Practice",
        "Loop one section the analysis found (verse, chorus…) with the A-B repeat.",
        "loop a part; loop section; verse; chorus; bridge; practice; practise; rehearse; learn song; 段落; 副歌; 主歌; 練習; 練歌; 循環段落"),
    // ── Labs ──────────────────────────────────────────────────
    e("Safety limiter", "Labs",
        "Turns down only the loudest peaks so nothing leaving Labs passes the ceiling.",
        "limiter; safety limiter; peak limiter; ceiling; brickwall; brick wall; compressor; protect ears; protect speakers; too loud peaks; 限幅器; 限制器; 壓限; 壓縮器; 削峰; 上限; 保護耳朵"),
    e("Mono", "Labs",
        "Plays the same mix of left and right on both sides.",
        "mono; mono downmix; downmix; one earbud; one ear; single earphone; hearing in one ear; 單聲道; 單耳; 一邊耳機; 混成單聲道"),
    e("Balance", "Labs",
        "Turn one side down to move the sound left or right.",
        "balance; left right balance; pan; panning; channel balance; louder on one side; one side louder; left louder; right louder; 平衡; 左右平衡; 聲道平衡; 一邊比較大聲; 左右音量"),
    e("Stereo width", "Labs",
        "Narrow or widen the stereo image; 1 is as recorded, 0 is mono.",
        "stereo width; width; widen; wider; narrow; stereo enhancer; stereo expansion; spatial; 立體聲寬度; 寬度; 聲場寬度; 立體聲擴展; 擴展; 變寬"),
    e("Bass mono", "Labs",
        "Sends the deep bass to both ears equally, so bass panned to one side stops pulling.",
        "bass mono; mono bass; low frequency mono; elliptical filter; vinyl bass; crossover; 低頻單聲道; 低音單聲道; 低頻; 低音"),
    e("Tube color", "Labs",
        "Adds a valve amplifier's warmth: mostly the second harmonic and a gentle rounding of peaks.",
        "tube; tube color; tube colour; valve; tube sound; tube amp; warmth; warm; harmonics; saturation; analog; 真空管; 管味; 膽機; 溫暖; 諧波; 類比"),
    e("Early-digital color", "Labs",
        "Fewer bits without dither, like early digital audio.",
        "digital; digital color; digital colour; digital sound; bit depth; bitcrush; bit crusher; lo-fi; 8 bit; 12 bit; quantization; 數位味; 數位; 位元; 低位元; 量化"),
    e("Loudness compensation at low volume", "Labs",
        "Adds back the bass and treble that ears lose when the volume is turned down.",
        "loudness compensation; loudness contour; loudness button; fletcher munson; equal loudness; iso 226; quiet listening; low volume; night listening; thin at low volume; 響度補償; 等響曲線; 小音量; 低音量; 夜間聆聽; 小聲時低音不夠"),
    e("Live meters", "Labs",
        "Shows how loud the music is (LUFS) and how alike the left and right channels are.",
        "meters; live meters; lufs meter; loudness meter; level meter; vu meter; vu; correlation; phase meter; goniometer; 響度表; 電平表; 音量表; 相關性; 相位表; 儀表"),
    // ── Visuals and motion ────────────────────────────────────
    e("Animations", "Visuals and motion",
        "Turn the shell's motion on or off.",
        "animations; animation; motion; reduce motion; reduced motion; less motion; too much movement; stop moving; transitions; effects; 動畫; 動態; 減少動態; 關閉動畫; 特效; 過場"),
    e("Animation length", "Visuals and motion",
        "How long the motion takes: further right is slower, left quicker.",
        "duration; animation speed; animation length; animation duration; slower animations; faster animations; speed up animations; 動畫速度; 動畫時間; 動畫長度; 動畫快慢"),
    e("Effect intensity", "Visuals and motion",
        "How strong the springs, wobbles and bursts are.",
        "intensity; effect intensity; effects strength; subtle; calmer; 強度; 特效強度; 效果強度"),
    e("Match the screen's refresh rate", "Visuals and motion",
        "Smoother motion on fast screens; uses more CPU and GPU.",
        "refresh rate; 120hz; 144hz; 165hz; 240hz; high refresh; fps; frame rate; smooth; smoother; laggy animation; choppy; vsync; 更新率; 刷新率; 幀率; 流暢; 高刷"),
    e("Cover backdrop", "Visuals and motion",
        "The album cover blurred behind the page, with its strength and drift.",
        "backdrop; ambient; background; cover background; album art background; blur; blurred cover; drift; backdrop strength; 背景; 封面背景; 專輯背景; 模糊; 背景模糊"),
    e("Flowing colors", "Visuals and motion",
        "The cover's colors flow into each other behind the page while playing.",
        "flowing colours; flowing colors; flow; gradient; mesh gradient; moving background; colour flow; color flow; 流動; 流動色彩; 漸層; 動態背景; 色彩流動"),
    e("Shader backdrop", "Visuals and motion",
        "The graphics card draws the backdrop as a soft, slowly moving mesh gradient of the cover's colors.",
        "shader; shader backdrop; gpu backdrop; gpu background; opengl; mesh gradient; animated background; smooth gradient; banding; grain; 著色器; 著色器背景; GPU背景; 顯示卡背景; 網格漸層; 動態漸層; 色帶"),
    e("Cover-tinted colors", "Visuals and motion",
        "Panels, lines and secondary text take a little of the playing cover's color, kept readable.",
        "cover tint; tinted; tint; theme colour; theme color; cover-tinted colours; dynamic theme; material you; palette; surfaces; panels; contrast; 封面色調; 染色; 主題色; 動態主題; 配色; 對比"),
    e("Fade colors between tracks", "Visuals and motion",
        "A new cover's color fades in over about half a second instead of jumping.",
        "fade; colour fade; color fade; fade colours; transition; smooth colour; smooth color; accent fade; crossfade colours; crossfade colors; 漸變; 顏色過渡; 淡入; 色彩過渡; 平滑"),
    e("Cover glow", "Visuals and motion",
        "A glow in the cover's colors around it.",
        "glow; cover glow; halo; shadow; 光暈; 發光; 封面光暈"),
    e("Follow the beat", "Visuals and motion",
        "The page pulses with the music's beat.",
        "beat; beat pulse; pulse; follow the beat; bounce; rhythm; 節拍; 跟隨節拍; 律動; 跳動"),
    e("Spectrum ribbon (Listen)", "Visuals and motion",
        "A live spectrum ribbon on the Listen page.",
        "ribbon; spectrum ribbon; spectrum; waveform; bars; 頻譜; 頻譜帶"),
    e("Spectrum round the cover (Listen)", "Visuals and motion",
        "Spectrum bars standing out from the cover's edge on the Listen page.",
        "ring; spectrum ring; circle; around the cover; round the cover; cover visualizer; bars around cover; 環形; 環形頻譜; 封面頻譜; 封面周圍"),
    e("Title, scrolling and format chips (Listen)", "Visuals and motion",
        "Under the Listen cover: a long title scrolls gently while playing, title and artist slide with the cover on a new song, and the format (FLAC · 24/96 kHz · Hi-Res) shows as small chips.",
        "title; marquee; scrolling title; long title; format; chips; badge; hi-res; bit depth; sample rate; flac; 標題; 跑馬燈; 捲動標題; 格式; 標籤; 高解析; 取樣率; 位元深度"),
    e("Visualizer (Listen)", "Visuals and motion",
        "A full-window visualizer on the Listen page: bars round the cover, flowing waves or an aurora, colored from the cover. The Visualize button on the cover or I opens it, Esc leaves.",
        "visualizer; visualiser; music visualizer; full screen visualizer; visualize; milkdrop; winamp; aurora; waves; halo; radial bars; 視覺化; 音樂視覺化; 全螢幕視覺化; 視覺效果; 極光; 波浪; 光環"),
    e("Up next (Listen)", "Visuals and motion",
        "In the last 15 seconds of a song the next one's name and cover fade in under the title.",
        "up next; next song; next track; coming up; queue; 下一首; 即將播放; 接下來"),
    e("Polished song rows", "Visuals and motion",
        "Song lists ease their hover in and out; the playing song is tinted, with three little dancing bars for its number; times line up.",
        "song rows; rows; list; track list; hover; highlight; playing row; now playing; dancing bars; playing bars; zebra; separators; tabular; 歌曲列表; 清單; 列; 懸停; 高亮; 正在播放; 跳動; 等化器圖示; 分隔線"),
    e("Immersive lyrics (Listen)", "Visuals and motion",
        "On the Listen page the sung line is larger and the others fade with their distance from it.",
        "immersive lyrics; lyrics focus; fade lyrics; apple music lyrics; big lyrics; 沉浸; 沉浸式歌詞; 歌詞聚焦; 歌詞淡出"),
    e("Lyrics over the spectrum (Analyze)", "Visuals and motion",
        "Shows the lyrics over the analyzer, at the opacity you set.",
        "lyrics overlay; lyrics over spectrum; overlay; opacity; transparency; 歌詞疊加; 歌詞覆蓋; 透明度; 不透明度"),
    e("Gradient under the curve (Analyze)", "Visuals and motion",
        "Line and Filled styles: the curve's color fading down to the floor of the plot.",
        "gradient; fill; area fill; gradient fill; under the curve; spectrum fill; shading; 漸層; 漸變; 填充; 曲線下方; 頻譜填充"),
    e("Glow along the curve (Analyze)", "Visuals and motion",
        "Line and Filled styles: a soft glow under the spectrum line.",
        "glow; line glow; neon; soft line; bloom; spectrum glow; 光暈; 發光; 霓虹; 線條光暈; 頻譜光暈"),
    e("Soft peak caps (Analyze)", "Visuals and motion",
        "Bars: the peak-hold markers drawn soft-edged, gliding smoothly and falling slowly.",
        "peak caps; peak hold; peak markers; falling peaks; smooth peaks; caps; 峰值; 峰值保持; 峰值帽; 緩降; 柔和峰值"),
    e("Loading shimmer and empty pictures", "Visuals and motion",
        "While covers, lyrics and searches load, shimmering placeholders in their shape; where there is nothing yet, a small picture and one clear action.",
        "skeleton; shimmer; loading; placeholder; spinner; empty state; empty page; no results; illustration; 載入; 載入中; 骨架; 骨架屏; 閃爍; 佔位; 空白; 空狀態; 插圖"),
    e("Scroll edge fades", "Visuals and motion",
        "Soft top and bottom fade masks on scrollable lists and the settings drawer when more items sit off-screen.",
        "scroll fade; scroll fades; edge fade; scroll shadow; overflow gradient; fade mask; 捲動漸隱; 邊緣漸隱; 邊緣漸層; 捲軸漸隱; 陰影"),
    e("Buttons spring and ripple", "Visuals and motion",
        "Buttons squish when pressed and send out a ripple.",
        "button animation; buttons; ripple; spring; squish; bouncy buttons; 按鈕; 漣漪; 彈跳; 按鈕動畫"),
    e("Lively seek bar and volume", "Visuals and motion",
        "The seek thumb swells under the pointer and springs after a drag, the played part glows, floating bubbles show the time and the level, and play twists into pause.",
        "seek bar; seekbar; progress bar; scrubber; thumb; knob; volume slider; time bubble; tooltip; glow; play pause animation; morph; 進度條; 拖動; 音量; 音量條; 滑桿; 時間提示; 發光; 播放暫停動畫"),
    e("Confetti from buttons", "Visuals and motion",
        "A little confetti from some buttons.",
        "confetti; particles; celebration; party; 彩帶; 紙花; 五彩紙屑; 粒子"),
    e("Drawn icons", "Visuals and motion",
        "The header, settings and Library draw their icons as clean lines instead of emoji and font symbols.",
        "icons; vector icons; line icons; emoji; symbols; glyphs; crisp icons; icon style; 圖示; 圖標; 向量圖示; 線條圖示; 表情符號; 符號"),
    e("Frosted panels and switches", "Visuals and motion",
        "Settings cards, menus and popups as frosted glass, and switches instead of tick boxes.",
        "frosted; glass; blur; acrylic; mica; translucent; shadows; rounded corners; cards; switches; toggles; checkboxes; tick boxes; popups; menus; dialogs; 毛玻璃; 磨砂; 半透明; 陰影; 圓角; 卡片; 開關; 切換; 勾選框; 選單; 彈出視窗; 對話框"),
    e("Springy notes", "Visuals and motion",
        "Notes (toasts) spring up and sink away, with a line for the time they have left.",
        "toasts; notifications; notes; popups; spring; bounce; progress line; timer; 通知; 提示; 彈出提示; 彈跳; 進度線; 計時"),
    e("Album tile size", "Visuals and motion",
        "Library → Albums: the size of each album's cover.",
        "album tiles; tile size; album size; cover size; grid size; thumbnail; thumbnails; bigger covers; smaller covers; 專輯大小; 封面大小; 縮圖; 格子大小"),
    e("Album wall motion", "Visuals and motion",
        "Library → Albums: tiles lift with a shadow under the pointer, covers fade in as they load, and the tiles rise in when the wall opens.",
        "album wall; album grid; hover lift; tile shadow; cover fade; fade in; stagger; grid animation; 專輯牆; 專輯動畫; 封面淡入; 懸停; 浮起; 陰影"),
    e("Playing album badge", "Visuals and motion",
        "Library → Albums: the playing album's tile gets an accent ring and a little equalizer, still when paused.",
        "playing album; now playing badge; equaliser badge; equalizer icon; accent ring; highlight playing; 正在播放; 播放中專輯; 等化器圖示; 播放標記; 外框"),
    e("Album page cover size", "Visuals and motion",
        "The cover at the top of an album's own page.",
        "album page cover; album cover; big cover; artwork size; 專輯頁封面; 封面"),
    e("Album page header", "Visuals and motion",
        "An album's page opens with its cover's colours behind a big title, artist, year and length, and Play, Shuffle and Queue buttons.",
        "album header; album hero; album page; hero; shuffle album; album colours; 專輯頁; 專輯標題; 專輯頁頁首; 隨機播放專輯; 專輯背景"),
    e("Song list text size", "Visuals and motion",
        "Library → Songs, Genres and the smart lists: the size of the rows' text.",
        "song list text; list text; row text; list font size; track list; 列表字體; 歌曲列表字體; 列表文字大小"),
    e("Left column width", "Visuals and motion",
        "How wide the left column (sidebar) is.",
        "left column; sidebar; side bar; navigation width; 側邊欄; 左欄; 左側寬度"),
    e("Right panel width", "Visuals and motion",
        "How wide the right panel and its cover are.",
        "right panel; inspector; side panel; now playing panel; 右側面板; 右欄; 右側寬度"),
    e("Reset visuals", "Visuals and motion",
        "↺ in the section's header puts its switches back as they came.",
        "reset; defaults; default settings; restore defaults; factory; undo changes; 重設; 重置; 恢復預設; 預設值; 還原"),
    // ── Appearance ────────────────────────────────────────────
    e("1.6.0 layout (classic)", "Appearance",
        "Off goes back to the classic window layout.",
        "classic; classic layout; old layout; old ui; legacy; old version; new layout; modern; 經典; 舊版; 舊版介面; 舊介面; 新介面; 版面"),
    e("Theme (dark or light)", "Appearance",
        "Dark or light; the sun or moon in the header switches it too.",
        "theme; dark; dark mode; dark theme; light; light mode; light theme; night mode; black theme; make it darker; too bright; make it brighter; too dark; 主題; 深色; 深色模式; 暗色; 暗黑; 夜間模式; 淺色; 亮色; 淺色模式; 太亮; 太暗; 黑色"),
    e("Font", "Appearance",
        "The interface font; CJK fallbacks stay active whatever you pick.",
        "font; typeface; font family; fonts; chinese font; cjk; text style; 字體; 字型; 中文字體; 字體選擇; 微軟正黑體"),
    e("Text size (zoom)", "Appearance",
        "Scales the whole interface, text and all.",
        "text size; zoom; ui scale; scale; scaling; interface size; bigger text; larger text; smaller text; text too small; too small; dpi; magnify; font size; 縮放; 文字大小; 字體大小; 字太小; 字太大; 放大; 縮小; 介面大小; 介面縮放"),
    e("Tint with the album-art accent", "Appearance",
        "The interface takes its accent color from the playing cover; off keeps the brand accent.",
        "accent; accent colour; accent color; colour; color; tint; dynamic colour; dynamic color; album colors; palette; 強調色; 顏色; 主題色; 配色; 動態顏色; 色彩"),
    e("Show play counts", "Appearance",
        "Shows how often each song was played in the playlist.",
        "play count; play counts; plays; statistics; stats; listen count; 播放次數; 統計; 次數"),
    e("Debug console window", "Appearance",
        "Shows what Moosik prints while it runs, in a console window.",
        "console; debug; debugging; terminal; command prompt; output log; developer; 主控台; 除錯; 終端機; 偵錯; 命令列"),
    e("Mini player", "Appearance",
        "A small player that stays on top of other windows (Ctrl+M).",
        "mini player; miniplayer; mini; compact; small window; always on top; on top; floating; widget; 迷你播放器; 小視窗; 置頂; 最上層; 縮小視窗; 迷你")
        .act(Act::MiniPlayer),
    // ── Silly extras ──────────────────────────────────────────
    e("Silly extras", "Silly extras",
        "Easter eggs and toys; locked ones open once they have happened.",
        "toys; easter eggs; easter egg; fun; secrets; secret; hidden; achievements; trophy; games; 彩蛋; 小玩意; 趣味; 隱藏; 成就; 秘密; 好玩"),
    // ── Library ───────────────────────────────────────────────
    e("Music folders", "Library",
        "The folders the Library reads; add one or remove it.",
        "music folders; folders; library folder; add folder; watch folder; music location; collection; media library; where is my music; import music; 音樂資料夾; 資料夾; 媒體庫; 音樂庫; 曲庫; 加入資料夾; 音樂位置"),
    e("Rescan the library", "Library",
        "Read new and changed files, drop deleted ones.",
        "rescan; scan; refresh library; update library; reindex; new songs not showing; missing songs; songs not showing; 重新掃描; 掃描; 更新音樂庫; 刷新; 歌曲沒出現; 找不到歌"),
    // ── YouTube ───────────────────────────────────────────────
    e("YouTube download folder", "YouTube",
        "Where downloads from YouTube are saved.",
        "download folder; downloads; download location; save location; where downloads go; youtube downloads; 下載; 下載位置; 下載資料夾; 存放位置"),
    e("Played from YouTube (cache)", "YouTube",
        "Audio played from YouTube kept on this computer; Clear deletes what is not on the playlist.",
        "youtube cache; streaming cache; played from youtube; clear youtube; 快取; youtube 快取; 串流快取; 清除快取"),
    e("YouTube sign-in", "YouTube",
        "Use your browser's YouTube account or a cookies.txt, for age-restricted, members-only and private videos.",
        "sign in; login; log in; account; cookies; cookies.txt; age restricted; members only; private video; my playlists; premium; 登入; 帳號; 帳戶; 年齡限制; 會員; 私人影片; 我的播放清單"),
    e("Music video quality", "YouTube",
        "480p to 2160p (4K) for music videos from YouTube.",
        "video quality; quality; resolution; 480p; 720p; 1080p; 1440p; 2160p; 2k; 4k; hd; full hd; 畫質; 解析度; 影片畫質; 清晰度; 高畫質"),
    e("Videos kept", "YouTube",
        "How many of the last videos played from YouTube stay on this computer.",
        "keep videos; videos kept; keep the last; video cache; how many videos; 保留影片; 影片數量; 影片快取"),
    e("Video behind Listen and the spectrum", "YouTube",
        "Plays the music video behind the Listen page or the spectrum.",
        "music video; mv; video background; background video; video behind; show video; 音樂影片; 背景影片; 影片背景; 顯示影片"),
    e("Video brightness", "YouTube",
        "How bright the video behind the page is.",
        "video brightness; brightness; dim video; darker video; 亮度; 影片亮度; 調暗"),
    e("Decode video on the processor", "YouTube",
        "Leave the graphics card out of it if videos look wrong; costs more of the processor.",
        "software decode; software decoding; hardware acceleration; hardware decoding; gpu decode; cpu decode; video glitch; video looks wrong; green video; black video; 軟體解碼; 硬體加速; 硬體解碼; 影片異常; 花屏"),
    e("yt-dlp and Deno", "YouTube",
        "The YouTube components in your Moosik folder: their versions, or remove them.",
        "yt-dlp; ytdlp; youtube-dl; deno; youtube components; update yt-dlp; youtube broken; 元件; 下載工具; 移除元件"),
    // ── Scrobbling ────────────────────────────────────────────
    e("ListenBrainz scrobbling", "Scrobbling",
        "Send what you listen to to ListenBrainz with your token.",
        "scrobble; scrobbling; listenbrainz; last.fm; lastfm; last fm; listening history; listen history; history; token; 記錄播放; 聽歌紀錄; 播放紀錄; 歷史"),
    // ── Files ─────────────────────────────────────────────────
    e("Add files and load a folder", "Files",
        "Add songs to the queue from files or a whole folder.",
        "add files; open file; open files; load folder; import; queue; playlist; drag and drop; browse; 開啟檔案; 加入檔案; 開啟資料夾; 匯入; 加入歌曲; 播放清單; 佇列"),
    // ── Storage ───────────────────────────────────────────────
    e("Storage and cache", "Storage",
        "What Moosik keeps on disk (analyses, YouTube, models, downloads) and what can be cleared.",
        "storage; disk; disk space; space; cache; clear cache; clean up; cleanup; free space; delete; too much space; taking space; analyses cache; size; 儲存; 儲存空間; 磁碟; 硬碟; 容量; 空間; 快取; 清除; 清理; 刪除; 佔空間"),
    e("Smaller analysis files", "Storage",
        "Store new analyses losslessly in about two thirds of the space (on by default).",
        "smaller analysis files; compact cache; compress; compression; v5; smaller files; cache size; 壓縮; 縮小快取; 快取大小; 小檔案"),
    e("Limit the space analyses take", "Storage",
        "A size limit for analyses: past it, the ones opened longest ago are removed.",
        "limit; budget; cache budget; size limit; max size; trim; trim now; evict; unlimited; 上限; 容量上限; 快取上限; 限制; 修剪"),
    e("Translation models", "Storage",
        "Lyrics translation models downloaded on this computer; remove ones you no longer use.",
        "translation models; models; ai model; local ai; lyrics translation; translate; remove model; 翻譯模型; 模型; 翻譯; 歌詞翻譯; 人工智慧"),
    // ── Pro tools ─────────────────────────────────────────────
    e("Measure this song", "Pro tools",
        "Loudness, true peak, dynamic range (DR), clipping, the bits it uses and FLAC's check.",
        "measure; measurement; analyze song; dynamic range; dr; dr meter; true peak; lufs; loudness war; clipping check; real bit depth; fake hi-res; fake hi res; upscaled; lossy; transcode; master; compare masters; flac check; 量測; 測量; 動態範圍; 真峰值; 假無損; 假高解析; 母帶; 比較版本"),
    e("Equalizer", "Pro tools",
        "The full parametric EQ is in Analyze → Controls; the header's EQ chip turns it on or off.",
        "eq; equalizer; equaliser; equalisation; equalization; parametric eq; peq; graphic eq; 32 bands; bands; dsp; tone; bass; bass boost; more bass; too bassy; treble; too bright; tone control; 等化器; 均衡器; 等化; 低音; 重低音; 高音; 音色; 調音; 增強低音")
        .act(Act::AnalyzeEq),
    e("BPM, beats and sections", "Pro tools",
        "Opens Analyze with the Harmony panel: tempo, beats, sections and chords.",
        "bpm; beats; beat detection; tempo detection; sections; harmony; chords; chord; key detection; analysis; 節拍; 拍速; 每分鐘拍數; 和弦; 和聲; 段落分析; 調性分析"),
    e("Test signals", "Pro tools",
        "Tones for checking channels and how high you hear, capped and quiet to start.",
        "test signals; test tone; tone; sine; sine wave; sweep; channel test; left right test; hearing test; high frequency hearing; how high can i hear; 測試訊號; 測試音; 正弦波; 掃頻; 聲道測試; 左右聲道; 聽力測試; 聽力")
        .expand("test_signals"),
    e("Check the whole library", "Pro tools",
        "Measures every song in the Library and lists damaged FLAC, clipping and the same master twice.",
        "library check; check library; damaged; corrupt; corrupted; broken files; bad flac; duplicates; duplicate; same master; csv; audit; 檢查曲庫; 檢查音樂庫; 損壞; 壞檔; 重複; 重複歌曲")
        .expand("library_check"),
    e("EQ blind test", "Pro tools",
        "Can you hear two EQs apart? Loudness matched, then which one an unknown X is.",
        "blind test; abx; double blind; ab test; compare eq; hear the difference; placebo; 盲測; 雙盲; 盲聽; 比較; 聽得出差別")
        .expand("eq_blind_test"),
    // ── Track ─────────────────────────────────────────────────
    e("Track info", "Track",
        "The playing track's file, format and tags in a window.",
        "info; track info; file info; properties; details; now playing; 資訊; 歌曲資訊; 檔案資訊; 屬性"),
    e("Lyrics window", "Track",
        "Lyrics for the playing track: from a .lrc, the file's tags or online.",
        "lyrics; lyric; words; song text; lrc; synced lyrics; karaoke; 歌詞; 歌詞視窗; 同步歌詞; 顯示歌詞"),
    e("Tag editor", "Track",
        "Edit the playing track's tags and see every tag it carries.",
        "tags; tag editor; edit tags; metadata; id3; vorbis comment; title artist album; rename; mp3tag; 標籤; 編輯標籤; 中繼資料; 後設資料; 歌曲資訊"),
    e("Find lyrics automatically", "Track",
        "A song without lyrics is looked up online as it starts (LRCLIB, NetEase, QQ Music).",
        "find lyrics automatically; auto lyrics; download lyrics; lyrics online; lrclib; netease; qq music; synced lyrics; missing lyrics; no lyrics; 自動歌詞; 自動找歌詞; 下載歌詞; 網易; 網易雲; qq音樂; 沒有歌詞; 歌詞"),
    e("Session log", "Track",
        "Open this session's log file, for a bug report.",
        "log; logs; session log; log file; bug report; crash; error; diagnostics; 日誌; 紀錄檔; 記錄檔; 錯誤; 當機; 回報問題"),
    e("Keyboard shortcuts", "Track",
        "Every keyboard shortcut (or press ?).",
        "shortcuts; keyboard shortcuts; hotkeys; hot keys; keybindings; key bindings; keys; keyboard; 快捷鍵; 熱鍵; 鍵盤; 按鍵")
        .act(Act::Shortcuts),
    // ── Signal ────────────────────────────────────────────────
    e("Signal format", "Signal",
        "The playing stream: sample rate, bitrate or DSD route, and momentary loudness.",
        "format; codec; bit depth; bitrate; bit rate; kbps; sample rate now; 24 bit; 16 bit; what is playing; 格式; 位元深度; 位元率; 取樣率; 編碼; 位元"),
];

// ── Matching ─────────────────────────────────────────────────

/// Field weights: the name counts most, then the keywords.
const W_NAME: f32 = 1.0;
const W_KEYS: f32 = 0.9;
const W_SECTION: f32 = 0.6;
const W_DESC: f32 = 0.45;

/// Small words: left out when they match nothing.
const STOP: &[&str] = &[
    "a", "an", "the", "my", "me", "i", "it", "its", "is", "are", "to", "of", "in", "on", "at", "for", "and", "or",
    "how", "do", "does", "can", "make", "want", "with", "this", "that", "be", "so", "too", "very", "please", "setting",
    "settings", "option", "where",
];

/// Simplified characters a query may hold, each beside its Traditional form.
const S2T: &str = "乐樂设設频頻谱譜机機动動显顯体體词詞声聲响響线線时時钟鐘缓緩储儲层層网網载載输輸备備独獨无無缝縫补補偿償观觀题題颜顏浅淺节節调調键鍵盘盤视視帐帳号號录錄记記统統计計测測试試码碼专專业業样樣转轉换換滤濾档檔夹夾库庫单單环環宽寬压壓电電脑腦缩縮画畫门門开開关關闭閉软軟处處质質准準确確实實验驗听聽对對级級别別认認识識后後导導进進阶階览覽长長间間区區复複戏戲馈饋场場离離拟擬滤濾带帶纸紙适適应應";

fn fold(c: char) -> char {
    let mut it = S2T.chars();
    while let (Some(s), Some(t)) = (it.next(), it.next()) {
        if s == c {
            return t;
        }
    }
    c
}

pub(crate) fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xAC00..=0xD7AF)
}

/// Lowercased, Simplified folded to Traditional, and anything that is not a
/// letter, digit or CJK character turned into a space.
fn normalize(s: &str) -> String {
    s.chars()
        .flat_map(char::to_lowercase)
        .map(|c| if is_cjk(c) { fold(c) } else if c.is_alphanumeric() { c } else { ' ' })
        .collect()
}

/// A normalized text's Latin words and CJK runs.
fn split(s: &str) -> (Vec<Vec<char>>, Vec<Vec<char>>) {
    let (mut words, mut runs) = (Vec::new(), Vec::new());
    for piece in s.split_whitespace() {
        let mut cur: Vec<char> = Vec::new();
        let mut cur_cjk = false;
        for c in piece.chars() {
            let k = is_cjk(c);
            if !cur.is_empty() && k != cur_cjk {
                if cur_cjk { runs.push(std::mem::take(&mut cur)) } else { words.push(std::mem::take(&mut cur)) }
            }
            cur_cjk = k;
            cur.push(c);
        }
        if !cur.is_empty() {
            if cur_cjk { runs.push(cur) } else { words.push(cur) }
        }
    }
    (words, runs)
}

/// One phrase of an entry, ready to match.
struct Phrase {
    w: f32,
    text: String,
    words: Vec<Vec<char>>,
    /// The words run together ("replay gain" → "replaygain"), and their
    /// initials ("rg"), when there are two or more.
    compact: Option<Vec<char>>,
    initials: Option<Vec<char>>,
    runs: Vec<Vec<char>>,
}

fn phrase(w: f32, raw: &str) -> Phrase {
    let text = normalize(raw).split_whitespace().collect::<Vec<_>>().join(" ");
    let (words, runs) = split(&text);
    let multi = words.len() >= 2;
    Phrase {
        w,
        compact: multi.then(|| words.concat()),
        initials: multi.then(|| words.iter().map(|x| x[0]).collect()),
        text,
        words,
        runs,
    }
}

fn prepared() -> &'static [Vec<Phrase>] {
    static P: OnceLock<Vec<Vec<Phrase>>> = OnceLock::new();
    P.get_or_init(|| {
        ENTRIES.iter().map(|en| {
            let mut v = vec![phrase(W_NAME, en.name), phrase(W_SECTION, en.section)];
            v.extend(en.keys.split(';').map(|k| phrase(W_KEYS, k)).filter(|p| !p.text.is_empty()));
            let mut d = phrase(W_DESC, en.desc);
            d.words.retain(|x| x.len() >= 3 && !is_stop(x));
            d.compact = None;
            d.initials = None;
            v.push(d);
            v
        }).collect()
    })
}

fn is_stop(w: &[char]) -> bool {
    STOP.iter().any(|s| s.chars().eq(w.iter().copied()))
}

/// Optimal string alignment distance (Damerau-Levenshtein with adjacent
/// transpositions), for short words.
pub(crate) fn osa(a: &[char], b: &[char]) -> usize {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return n.max(m);
    }
    // Three rows: two back, one back, this one.
    let mut pp = vec![0usize; m + 1];
    let mut p: Vec<usize> = (0..=m).collect();
    let mut c = vec![0usize; m + 1];
    for i in 1..=n {
        c[0] = i;
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut v = (p[j] + 1).min(c[j - 1] + 1).min(p[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(pp[j - 2] + 1);
            }
            c[j] = v;
        }
        std::mem::swap(&mut pp, &mut p);
        std::mem::swap(&mut p, &mut c);
    }
    p[m]
}

/// A word without a common English ending ("darker" → "dark").
fn stem(w: &[char]) -> &[char] {
    for suf in ["ing", "ers", "er", "ed", "es", "s", "ly"] {
        let n = suf.chars().count();
        if w.len() >= n + 3 && w[w.len() - n..].iter().copied().eq(suf.chars()) {
            return &w[..w.len() - n];
        }
    }
    w
}

fn is_subsequence(q: &[char], c: &[char]) -> bool {
    let mut it = c.iter();
    q.iter().all(|x| it.any(|y| y == x))
}

/// How well one query word matches one candidate word, 0 to 1.
pub(crate) fn word_score(q: &[char], c: &[char]) -> f32 {
    if q.is_empty() || c.is_empty() {
        return 0.0;
    }
    if q == c {
        return 1.0;
    }
    let (ql, cl) = (q.len(), c.len());
    let mut best: f32 = 0.0;
    if ql >= 3 && cl >= 3 && stem(q) == stem(c) {
        best = 0.92;
    }
    if c.starts_with(q) {
        best = best.max(match ql {
            1 => 0.25,
            2 => 0.55,
            _ => 0.75 + 0.2 * ql as f32 / cl as f32,
        });
    } else if ql >= 4 && c.windows(ql).any(|w| w == q) {
        best = best.max(0.65);
    }
    let allowed = match ql {
        0..=3 => 0,
        4..=5 => 1,
        _ => 2,
    };
    if allowed > 0 {
        if cl.abs_diff(ql) <= allowed {
            let d = osa(q, c);
            if d <= allowed {
                best = best.max(if d <= 1 { 0.8 } else { 0.65 });
            }
        }
        // A mistyped start of a longer word: "eqauliz" for "equalizer".
        if cl > ql && (q[0] == c[0] || q[1] == c[1]) {
            let d = (ql - 1..=(ql + 1).min(cl)).map(|k| osa(q, &c[..k])).min().unwrap_or(usize::MAX);
            if d <= allowed {
                best = best.max(if d <= 1 { 0.6 } else { 0.5 });
            }
        }
    }
    if ql >= 3 && q[0] == c[0] && ql < cl && is_subsequence(q, c) {
        best = best.max(0.35 + 0.3 * ql as f32 / cl as f32);
    }
    best
}

/// A Latin query word against an entry.
fn latin_score(q: &[char], phrases: &[Phrase]) -> f32 {
    let mut best: f32 = 0.0;
    for p in phrases {
        let mut s = p.words.iter().map(|c| word_score(q, c)).fold(0.0, f32::max);
        if let Some(c) = &p.compact {
            s = s.max(word_score(q, c));
        }
        if let Some(i) = &p.initials
            && q.len() >= 2
            && q == i.as_slice()
        {
            s = s.max(0.8);
        }
        best = best.max(s * p.w);
    }
    best
}

fn contains(hay: &[char], needle: &[char]) -> bool {
    needle.len() <= hay.len() && hay.windows(needle.len()).any(|w| w == needle)
}

/// A CJK query run against an entry: by substring either way, and for a
/// longer run by how much of it the entry's terms cover.
fn cjk_score(t: &[char], phrases: &[Phrase]) -> f32 {
    let n = t.len();
    let mut best: f32 = 0.0;
    let mut strong = vec![false; n];
    let mut weak = vec![false; n];
    for p in phrases {
        for r in &p.runs {
            if r.as_slice() == t {
                best = best.max(p.w);
            } else if contains(r, t) {
                best = best.max(p.w * if n >= 2 { 0.85 } else { 0.35 });
            }
            if r.len() >= 2 && r.len() < n {
                for i in 0..=n - r.len() {
                    if &t[i..i + r.len()] == r.as_slice() {
                        strong[i..i + r.len()].iter_mut().for_each(|x| *x = true);
                    }
                }
            }
            if n >= 3 {
                for i in 0..n - 1 {
                    if contains(r, &t[i..i + 2]) {
                        weak[i] = true;
                        weak[i + 1] = true;
                    }
                }
            }
        }
    }
    let frac = |v: &[bool]| v.iter().filter(|x| **x).count() as f32 / n as f32;
    let (fs, fw) = (frac(&strong[..]), frac(&weak[..]).max(frac(&strong[..])));
    if fs > 0.0 {
        best = best.max(W_KEYS * (0.55 + 0.4 * fs));
    }
    if fw >= 0.5 {
        best = best.max(W_KEYS * 0.6 * fw);
    }
    best
}

/// One query, ready to score.
struct Query {
    text: String,
    words: Vec<(Vec<char>, bool)>,
    runs: Vec<Vec<char>>,
}

fn query(q: &str) -> Query {
    let text = normalize(q).split_whitespace().collect::<Vec<_>>().join(" ");
    let (words, runs) = split(&text);
    let all_stop = words.iter().all(|w| is_stop(w)) && runs.is_empty();
    let words = words.into_iter().map(|w| {
        let stop = !all_stop && is_stop(&w);
        (w, stop)
    }).collect();
    Query { text, words, runs }
}

fn entry_score(q: &Query, phrases: &[Phrase]) -> f32 {
    let (mut sum, mut den, mut need, mut hit) = (0.0f32, 0usize, 0usize, 0usize);
    for (w, stop) in &q.words {
        let s = latin_score(w, phrases);
        if *stop && s < 0.5 {
            continue;
        }
        sum += s;
        den += 1;
        if !*stop {
            need += 1;
            hit += usize::from(s >= 0.3);
        }
    }
    for r in &q.runs {
        let s = cjk_score(r, phrases);
        sum += s;
        den += 1;
        need += 1;
        hit += usize::from(s >= 0.3);
    }
    if den == 0 {
        return 0.0;
    }
    let mut score = sum / den as f32;
    if need > 0 {
        let k = hit as f32 / need as f32;
        score *= k * k;
    }
    // The whole query as written: in the name, or in one keyword phrase.
    if score > 0.0 && q.text.chars().count() >= 3 && (q.words.len() + q.runs.len() >= 2 || !q.runs.is_empty()) {
        if phrases[0].text.contains(&q.text) {
            score += 0.25;
        } else if phrases.iter().any(|p| p.w == W_KEYS && p.text.contains(&q.text)) {
            score += 0.2;
        }
    }
    if phrases[0].text == q.text {
        score += 0.3;
    } else if score > 0.0 && phrases.iter().any(|p| p.w == W_KEYS && p.text == q.text) {
        score += 0.15;
    }
    score
}

/// Results below this are noise.
pub(crate) const MIN_SCORE: f32 = 0.3;

/// The best `n` entries for a query, best first: (index into `ENTRIES`, score).
pub(crate) fn search(q: &str, n: usize) -> Vec<(usize, f32)> {
    let q = query(q);
    if q.words.is_empty() && q.runs.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<(usize, f32)> = prepared().iter().enumerate()
        .map(|(i, p)| (i, entry_score(&q, p)))
        .filter(|(_, s)| *s >= MIN_SCORE)
        .collect();
    // Stable: equal scores keep the drawer's order.
    hits.sort_by(|a, b| b.1.total_cmp(&a.1));
    hits.truncate(n);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(q: &str, n: usize) -> Vec<&'static str> {
        search(q, n).into_iter().map(|(i, _)| ENTRIES[i].name).collect()
    }

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    /// (query, expected entry, within the top k)
    const CASES: &[(&str, &str, usize)] = &[
        // English, as labelled or as other players call it
        ("bit perfect", "Bit-perfect output", 1),
        ("visualizer", "Visualizer (Listen)", 1),
        ("音樂視覺化", "Visualizer (Listen)", 1),
        ("exclusive mode", "Bit-perfect output", 1),
        ("wasapi", "Bit-perfect output", 1),
        ("replaygain", "ReplayGain (loudness normalization)", 1),
        ("gapless", "Gapless playback", 1),
        ("crossfeed", "Crossfeed", 1),
        ("resampler", "Upsampling", 1),
        ("sox", "Upsampling", 1),
        ("dsp", "Equalizer", 3),
        ("eq", "Equalizer", 1),
        ("sleep timer", "Sleep timer", 1),
        ("dark mode", "Theme (dark or light)", 1),
        ("font", "Font", 1),
        ("scrobble", "ListenBrainz scrobbling", 1),
        ("abx", "EQ blind test", 1),
        ("hotkeys", "Keyboard shortcuts", 1),
        ("rg", "ReplayGain (loudness normalization)", 1),
        // natural phrasings
        ("too loud", "ReplayGain (loudness normalization)", 1),
        ("make it darker", "Theme (dark or light)", 1),
        ("stop at end of album", "Sleep timer", 1),
        ("my headphones sound bad", "Headphone EQ (AutoEq)", 1),
        ("text too small", "Text size (zoom)", 1),
        ("more bass", "Equalizer", 1),
        ("one side louder", "Balance", 1),
        ("clear cache", "Storage and cache", 3),
        // typos
        ("replaygian", "ReplayGain (loudness normalization)", 1),
        ("equaliser", "Equalizer", 1),
        ("eqaulizer", "Equalizer", 1),
        ("crosfeed", "Crossfeed", 1),
        ("upsamplng", "Upsampling", 1),
        ("bitperfct", "Bit-perfect output", 1),
        ("shortcust", "Keyboard shortcuts", 1),
        ("anmations", "Animations", 1),
        ("lyrcs", "Lyrics window", 3),
        // Traditional Chinese
        ("等化器", "Equalizer", 1),
        ("音量平衡", "ReplayGain (loudness normalization)", 1),
        ("無縫", "Gapless playback", 1),
        ("升頻", "Upsampling", 1),
        ("位元完美", "Bit-perfect output", 1),
        ("獨佔", "Bit-perfect output", 1),
        ("歌詞", "Lyrics window", 3),
        ("主題", "Theme (dark or light)", 1),
        ("深色", "Theme (dark or light)", 1),
        ("頻譜", "Spectrum ribbon (Listen)", 1),
        ("耳機", "Headphone EQ (AutoEq)", 1),
        ("快取", "Storage and cache", 3),
        ("字體", "Font", 1),
        ("縮放", "Text size (zoom)", 1),
        ("睡眠定時", "Sleep timer", 1),
        ("響度", "ReplayGain (loudness normalization)", 1),
        ("重播增益", "ReplayGain (loudness normalization)", 1),
        ("快捷鍵", "Keyboard shortcuts", 1),
        ("我的耳機聽起來很糟", "Headphone EQ (AutoEq)", 1),
        ("單曲循環", "Loop mode (Repeat)", 1),
        ("播放速度", "Tempo (speed)", 1),
        // Simplified folds to Traditional
        ("均衡器", "Equalizer", 1),
        ("无缝播放", "Gapless playback", 1),
        ("快捷键", "Keyboard shortcuts", 1),
        // mixed
        ("耳機 eq", "Headphone EQ (AutoEq)", 1),
        ("dsd 輸出", "Native DSD (ASIO)", 1),
    ];

    #[test]
    fn realistic_queries_find_their_setting() {
        let mut bad = Vec::new();
        for &(q, want, k) in CASES {
            let got = names(q, k);
            if !got.contains(&want) {
                bad.push(format!("{q:?}: wanted {want:?} in the top {k}, got {:?}", names(q, 5)));
            }
        }
        assert!(bad.is_empty(), "{} of {} missed:\n{}", bad.len(), CASES.len(), bad.join("\n"));
    }

    #[test]
    fn every_name_finds_itself_first() {
        for en in ENTRIES {
            assert_eq!(names(en.name, 1), vec![en.name], "{:?}", en.name);
        }
    }

    #[test]
    fn names_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for en in ENTRIES {
            assert!(seen.insert(en.name), "{:?} twice", en.name);
        }
    }

    #[test]
    fn empty_and_noise_find_nothing() {
        assert!(search("", 5).is_empty());
        assert!(search("   ", 5).is_empty());
        assert!(search("!!!", 5).is_empty());
        assert!(search("zqxwvj", 5).is_empty(), "{:?}", names("zqxwvj", 5));
        assert!(search("xylophone", 5).is_empty(), "{:?}", names("xylophone", 5));
    }

    #[test]
    fn results_are_ranked_and_capped() {
        let r = search("eq", 4);
        assert!(r.len() <= 4);
        assert!(r.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!(r.iter().all(|(_, s)| *s >= MIN_SCORE));
    }

    #[test]
    fn case_and_punctuation_do_not_matter() {
        assert_eq!(names("BIT-PERFECT", 1), names("bit perfect", 1));
        assert_eq!(names("Replay  Gain!", 1), names("replay gain", 1));
    }

    #[test]
    fn osa_counts_edits_and_transpositions() {
        assert_eq!(osa(&chars("gain"), &chars("gain")), 0);
        assert_eq!(osa(&chars("gian"), &chars("gain")), 1);
        assert_eq!(osa(&chars("gan"), &chars("gain")), 1);
        assert_eq!(osa(&chars("gaiin"), &chars("gain")), 1);
        assert_eq!(osa(&chars("kitten"), &chars("sitting")), 3);
        assert_eq!(osa(&chars(""), &chars("abc")), 3);
    }

    #[test]
    fn word_score_orders_exact_prefix_typo_subsequence() {
        let s = |q: &str, c: &str| word_score(&chars(q), &chars(c));
        assert_eq!(s("gain", "gain"), 1.0);
        assert!(s("dark", "darker") > 0.9, "a shared stem");
        assert!(s("equal", "equalizer") > s("eqaul", "equalizer"), "prefix beats mistyped prefix");
        assert!(s("eqaul", "equalizer") > 0.0, "a mistyped prefix still counts");
        assert!(s("rplgn", "replaygain") > 0.0, "letters in order");
        assert_eq!(s("abc", "abd"), 0.0, "no typos allowed in three letters");
        assert_eq!(s("e", "eq"), 0.25);
        assert!(s("gain", "replaygain") > 0.6, "a substring");
        assert_eq!(s("zzzz", "gain"), 0.0);
        assert!(s("crosfeed", "crossfeed") >= 0.8);
        assert!(s("equalizre", "equalizer") >= 0.8, "a transposition");
    }

    #[test]
    fn initials_match_multiword_names() {
        assert_eq!(names("lm", 1), vec!["Live meters"]);
    }

    #[test]
    fn cjk_runs_split_from_latin_and_fold() {
        let (w, r) = split(&normalize("耳機EQ 设置"));
        assert_eq!(w, vec![chars("eq")]);
        assert_eq!(r, vec![chars("耳機"), chars("設置")]);
    }

    #[test]
    fn a_single_cjk_character_is_weak() {
        // 色 alone is in many terms; nothing should look like a sure hit.
        for (_, s) in search("色", 5) {
            assert!(s < 0.5, "{s}");
        }
    }

    #[test]
    fn unmatched_words_pull_an_entry_down() {
        let one = search("crossfeed", 1)[0].1;
        let two = search("crossfeed zzzzzz", 1).first().map_or(0.0, |r| r.1);
        assert!(two < one * 0.5, "{two} vs {one}");
    }

    #[test]
    fn a_keystroke_is_quick() {
        let _ = search("warm up", 8);
        let qs = ["b", "bi", "bit", "bit p", "bit pe", "bit perf", "等化", "my headphones sound bad", "eqaulizer"];
        let t = std::time::Instant::now();
        for _ in 0..20 {
            for q in qs {
                std::hint::black_box(search(q, 8));
            }
        }
        let per = t.elapsed().as_secs_f64() * 1000.0 / (20 * qs.len()) as f64;
        // Under a millisecond in release; generous for a debug build.
        assert!(per < 20.0, "{per:.2} ms a query");
    }
}
