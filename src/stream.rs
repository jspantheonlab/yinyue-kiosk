//! Real-time 25 fps audio/video frame clock shared by the WebRTC stream (desktop) and native Rune window (desktop + iOS).
//! A single frame clock drives everything: frame `t` shows avatar loop frame `t % len`; a speech segment is
//! scheduled to start at some future frame, lip-synced against exactly the loop frames it will be shown on,
//! and its audio is sent on the same clock (1920 samples at 48 kHz per frame), so picture, loop and sound stay aligned.
#[cfg(not(target_os = "ios"))]
use crate::lipsync::Avatar;
use crate::lipsync::FPS;
use anyhow::Result;
use image::RgbImage;
#[cfg(not(target_os = "ios"))]
use rtc::interceptor::Registry;
#[cfg(not(target_os = "ios"))]
use rtc::media::Sample;
#[cfg(not(target_os = "ios"))]
use rtc::media_stream::MediaStreamTrack;
#[cfg(not(target_os = "ios"))]
use rtc::peer_connection::configuration::interceptor_registry::register_default_interceptors;
#[cfg(not(target_os = "ios"))]
use rtc::peer_connection::configuration::media_engine::{MediaEngine, MIME_TYPE_H264, MIME_TYPE_OPUS};
#[cfg(not(target_os = "ios"))]
use rtc::peer_connection::configuration::RTCConfigurationBuilder;
#[cfg(not(target_os = "ios"))]
use rtc::peer_connection::sdp::RTCSessionDescription;
#[cfg(not(target_os = "ios"))]
use rtc::rtp_transceiver::rtp_sender::{RTCRtpCodec, RTCRtpCodecParameters, RTCRtpCodingParameters, RTCRtpEncodingParameters, RtpCodecKind};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(not(target_os = "ios"))]
use webrtc::media_stream::track_local::static_sample::TrackLocalStaticSample;
#[cfg(not(target_os = "ios"))]
use webrtc::media_stream::track_local::TrackLocal;
#[cfg(not(target_os = "ios"))]
use webrtc::peer_connection::{PeerConnection, PeerConnectionBuilder, PeerConnectionEventHandler, RTCIceGatheringState, RTCPeerConnectionState};

pub const SR: u32 = 48_000;
pub const SPF: usize = SR as usize / FPS; // audio samples per video frame
/// Frames between scheduling a segment and showing it: the lip-sync head start (first batch of 8 takes ~200 ms).
const LEAD: u64 = 8;
pub const FRAME: Duration = Duration::from_millis(1000 / FPS as u64);

/// The lip-synced face region of one frame, pasted over the loop frame it was rendered from.
pub struct Patch {
    pub x: u32,
    pub y: u32,
    pub img: RgbImage,
}

/// One spoken sentence: audio plus lip-sync patches, which arrive while it is already playing.
pub struct Seg {
    pub start: u64, // frame clock tick of its first frame
    audio: Vec<f32>,
    patches: Mutex<Vec<Patch>>,
}

impl Seg {
    pub fn frames(&self) -> u64 {
        self.audio.len().div_ceil(SPF) as u64
    }

    /// Store a pre-cropped lip-sync patch for the next frame of this segment.
    pub fn push_patch(&self, patch: Patch) {
        self.patches.lock().unwrap().push(patch);
    }

    /// Store frame `idx` of this segment (a full composited frame), keeping only the face box.
    #[allow(dead_code)]
    pub fn push(&self, frame: &RgbImage, b: [u32; 4]) {
        let img = image::imageops::crop_imm(frame, b[0], b[1], b[2] - b[0], b[3] - b[1]).to_image();
        self.push_patch(Patch { x: b[0], y: b[1], img });
    }
}

/// Per-visitor schedule shared by the turn (producer) and the media thread (consumer).
#[derive(Default)]
pub struct Player {
    now: AtomicU64,
    queue: Mutex<VecDeque<Arc<Seg>>>,
}

impl Player {
    /// Queue 48 kHz speech right after whatever is already queued (or LEAD frames from now).
    pub fn schedule(&self, audio: Vec<f32>) -> Arc<Seg> {
        let mut q = self.queue.lock().unwrap();
        let soonest = self.now.load(Ordering::Relaxed) + LEAD;
        let start = q.back().map_or(soonest, |s| (s.start + s.frames()).max(soonest));
        let seg = Arc::new(Seg { start, audio, patches: Mutex::new(Vec::new()) });
        q.push_back(seg.clone());
        seg
    }

    pub fn now(&self) -> u64 {
        self.now.load(Ordering::Relaxed)
    }

    /// Barge-in: drop everything queued; the stream falls back to the idle loop on the next frame.
    pub fn clear(&self) {
        self.queue.lock().unwrap().clear();
    }

    /// Segment covering tick `t`, dropping finished ones.
    fn at(&self, t: u64) -> Option<Arc<Seg>> {
        let mut q = self.queue.lock().unwrap();
        while q.front().is_some_and(|s| s.start + s.frames() <= t) {
            q.pop_front();
        }
        q.front().filter(|s| s.start <= t).cloned()
    }
}

#[cfg(not(target_os = "ios"))]
#[derive(Clone)]
struct Events {
    gathered: tokio::sync::watch::Sender<bool>,
    connected: tokio::sync::watch::Sender<Option<bool>>, // Some(true) connected, Some(false) gone
}

#[cfg(not(target_os = "ios"))]
#[async_trait::async_trait]
impl PeerConnectionEventHandler for Events {
    async fn on_ice_gathering_state_change(&self, s: RTCIceGatheringState) {
        if s == RTCIceGatheringState::Complete {
            let _ = self.gathered.send(true);
        }
    }
    async fn on_connection_state_change(&self, s: RTCPeerConnectionState) {
        let up = match s {
            RTCPeerConnectionState::Connected => Some(true),
            RTCPeerConnectionState::Failed | RTCPeerConnectionState::Disconnected | RTCPeerConnectionState::Closed => Some(false),
            _ => return,
        };
        let _ = self.connected.send(up);
    }
}

/// A live WebRTC session; dropping it stops the media thread and closes the connection.
#[cfg(not(target_os = "ios"))]
pub struct Peer {
    pc: Arc<dyn PeerConnection>,
    stop: Arc<AtomicBool>,
}

#[cfg(not(target_os = "ios"))]
impl Drop for Peer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let pc = self.pc.clone();
        tokio::spawn(async move { drop(pc.close().await) });
    }
}

#[cfg(not(target_os = "ios"))]
fn codec(kind: RtpCodecKind) -> RTCRtpCodecParameters {
    let (mime, rate, ch, fmtp, pt) = match kind {
        RtpCodecKind::Audio => (MIME_TYPE_OPUS, 48_000, 2, "minptime=10;useinbandfec=1", 111),
        _ => (MIME_TYPE_H264, 90_000, 0, "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f", 102),
    };
    RTCRtpCodecParameters {
        rtp_codec: RTCRtpCodec { mime_type: mime.into(), clock_rate: rate, channels: ch, sdp_fmtp_line: fmtp.into(), rtcp_feedback: vec![] },
        payload_type: pt,
        ..Default::default()
    }
}

#[cfg(not(target_os = "ios"))]
fn track(kind: RtpCodecKind, ssrc: u32) -> Result<Arc<TrackLocalStaticSample>> {
    let enc = RTCRtpEncodingParameters {
        rtp_coding_parameters: RTCRtpCodingParameters { ssrc: Some(ssrc), ..Default::default() },
        codec: codec(kind).rtp_codec,
        ..Default::default()
    };
    // same stream id for both tracks, so the browser lip-syncs them as one MediaStream
    let t = MediaStreamTrack::new("avatar".into(), format!("avatar-{kind}"), format!("avatar-{kind}"), kind, vec![enc]);
    Ok(Arc::new(TrackLocalStaticSample::new(Instant::now(), t)?))
}

/// Answer the browser's offer (non-trickle: the answer carries all our candidates) and start streaming once connected.
/// `on_speaking` is called from the media thread when speech starts/stops being shown.
#[cfg(not(target_os = "ios"))]
pub async fn answer(offer: RTCSessionDescription, av: Arc<Avatar>, player: Arc<Player>, on_speaking: impl Fn(bool) + Send + 'static) -> Result<(Peer, RTCSessionDescription)> {
    let mut me = MediaEngine::default();
    me.register_codec(codec(RtpCodecKind::Audio), RtpCodecKind::Audio)?;
    me.register_codec(codec(RtpCodecKind::Video), RtpCodecKind::Video)?;
    let registry = register_default_interceptors(Registry::new(), &mut me)?;
    let (gathered, mut gathered_rx) = tokio::sync::watch::channel(false);
    let (connected, mut connected_rx) = tokio::sync::watch::channel(None);
    // no STUN/TURN: kiosk and visitors are on the local network (host candidates only, nothing leaves the LAN)
    let pc: Arc<dyn PeerConnection> = Arc::new(
        PeerConnectionBuilder::new()
            .with_configuration(RTCConfigurationBuilder::new().build())
            .with_media_engine(me)
            .with_interceptor_registry(registry)
            .with_handler(Arc::new(Events { gathered, connected }))
            .with_udp_addrs(vec!["0.0.0.0:0"])
            .build()
            .await?,
    );
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.subsec_nanos() ^ std::process::id().rotate_left(16);
    let (vssrc, assrc) = (seed | 1, seed.rotate_left(13) | 2);
    let (vt, at) = (track(RtpCodecKind::Video, vssrc)?, track(RtpCodecKind::Audio, assrc)?);
    let vs = pc.add_track(vt.clone() as Arc<dyn TrackLocal>).await?;
    let asd = pc.add_track(at.clone() as Arc<dyn TrackLocal>).await?;
    pc.set_remote_description(offer).await?;
    let ans = pc.create_answer(None).await?;
    pc.set_local_description(ans).await?;
    let _ = tokio::time::timeout(Duration::from_secs(3), gathered_rx.wait_for(|g| *g)).await;
    let local = pc.local_description().await.ok_or_else(|| anyhow::anyhow!("no local description"))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop1 = stop.clone();
    let rt = tokio::runtime::Handle::current();
    tokio::spawn(async move {
        if !matches!(connected_rx.wait_for(|c| c.is_some()).await.map(|c| *c), Ok(Some(true))) {
            return;
        }
        // the browser picks the payload type numbers; use what was negotiated
        let pt = |p: Option<rtc::rtp_transceiver::rtp_sender::RTCRtpCodecParameters>, d: u8| p.map_or(d, |c| c.payload_type);
        let vpt = pt(vs.get_parameters().await.ok().and_then(|p| p.rtp_parameters.codecs.first().cloned()), 102);
        let apt = pt(asd.get_parameters().await.ok().and_then(|p| p.rtp_parameters.codecs.first().cloned()), 111);
        let send = move |video: Vec<u8>, audio: [Vec<u8>; 2]| {
            rt.block_on(async {
                let now = Instant::now();
                let _ = vt.sample_writer(vssrc, vpt).write_sample(&Sample { data: video.into(), duration: FRAME, ..Sample::new(now) }).await;
                for a in audio {
                    let _ = at.sample_writer(assrc, apt).write_sample(&Sample { data: a.into(), duration: FRAME / 2, ..Sample::new(now) }).await;
                }
            })
        };
        std::thread::spawn(move || {
            if let Err(e) = media_loop(&av, &player, &stop1, send, on_speaking) {
                crate::log!("media loop: {e}");
            }
        });
    });
    Ok((Peer { pc, stop }, local))
}

/// Real-time loop: every 40 ms compose frame t, encode it plus 2x20 ms of Opus, send.
#[cfg(not(target_os = "ios"))]
fn media_loop(av: &Avatar, player: &Player, stop: &AtomicBool, send: impl Fn(Vec<u8>, [Vec<u8>; 2]), on_speaking: impl Fn(bool)) -> Result<()> {
    use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, IntraFramePeriod, UsageType};
    use openh264::formats::{RgbSliceU8, YUVBuffer};
    let (w, h) = av.pic_size();
    let (cw, ch) = av.canvas_size(); // picture, plus the cut-out mask strip below it with alpha; the page recombines them (WebGL)
    let cfg = EncoderConfig::new()
        .bitrate(BitRate::from_bps((cw * ch) as u32 * FPS as u32 / 8)) // ~0.12 bit/pixel: 12 Mbps at 2K
        .max_frame_rate(FrameRate::from_hz(FPS as f32))
        .usage_type(UsageType::CameraVideoRealTime)
        .intra_frame_period(IntraFramePeriod::from_num_frames(2 * FPS as u32)); // keyframe every 2 s so late joiners recover
    let mut h264 = Encoder::with_api_config(openh264::OpenH264API::from_source(), cfg)?;
    let mut opus = opus::Encoder::new(SR, opus::Channels::Mono, opus::Application::Voip)?;
    let mut out = Vec::with_capacity((cw * ch * 3) as usize);
    let mut yuv = YUVBuffer::new(cw as usize, ch as usize);
    clock_loop(player, stop, on_speaking, |t, patch, pcm| {
        out.clear();
        out.extend_from_slice(av.canvas(t as usize));
        if let Some(p) = patch {
            let pw = p.img.width().min(w.saturating_sub(p.x)) as usize * 3;
            for r in 0..p.img.height().min(h.saturating_sub(p.y)) as usize {
                let o = ((p.y as usize + r) * w as usize + p.x as usize) * 3;
                out[o..o + pw].copy_from_slice(&p.img.as_raw()[r * p.img.width() as usize * 3..][..pw]);
            }
        }
        yuv.read_rgb8(RgbSliceU8::new(&out, (cw as usize, ch as usize)));
        let video = h264.encode(&yuv)?.to_vec();
        let mut buf = [0u8; 1500];
        let mut half = |p: &[f32]| -> Result<Vec<u8>> {
            let n = opus.encode_float(p, &mut buf)?;
            Ok(buf[..n].to_vec())
        };
        let audio = [half(&pcm[..SPF / 2])?, half(&pcm[SPF / 2..])?];
        send(video, audio);
        Ok(())
    })
}

static SILENCE: [f32; SPF] = [0.0; SPF];

/// The frame clock shared by every output (WebRTC stream, native window): every 40 ms, `frame(t, patch, pcm)` gets
/// tick t, the lip-sync patch to paste over loop frame t (None: idle, or the patch is late), and that frame's 1920
/// samples of 48 kHz audio. Falls back to the plain loop frame when a patch is late rather than stalling the audio.
pub fn clock_loop(player: &Player, stop: &AtomicBool, on_speaking: impl Fn(bool), mut frame: impl FnMut(u64, Option<&Patch>, &[f32]) -> Result<()>) -> Result<()> {
    let mut t0 = Instant::now();
    let mut speaking = false;
    #[cfg(not(target_os = "ios"))]
    let m = crate::telemetry::m();
    #[cfg(not(target_os = "ios"))]
    let stream_id = [opentelemetry::KeyValue::new("stream", format!("{:x}", t0.elapsed().as_nanos() as u32 ^ std::process::id()))];
    #[cfg(not(target_os = "ios"))]
    m.viewers.add(1, &[]);
    let mut late = (0u64, 0u64, None::<u64>); // (segment start, frames shown without lip-sync, first such frame)
    let (mut win, mut slowest, mut lag) = (Instant::now(), Duration::ZERO, Duration::ZERO); // fps log window
    let mut res = Ok(());
    let mut pcm = [0f32; SPF];
    for t in 0u64.. {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let work = Instant::now();
        player.now.store(t, Ordering::Relaxed);
        let seg = player.at(t);
        if seg.is_some() != speaking {
            speaking = seg.is_some();
            on_speaking(speaking);
        }
        let r = if let Some(s) = &seg {
            let k = (t - s.start) as usize;
            let a = &s.audio[(k * SPF).min(s.audio.len())..((k + 1) * SPF).min(s.audio.len())];
            let audio: &[f32] = if a.len() == SPF {
                a
            } else {
                pcm[..a.len()].copy_from_slice(a);
                pcm[a.len()..].fill(0.0);
                &pcm
            };
            let patches = s.patches.lock().unwrap();
            #[cfg(not(target_os = "ios"))]
            m.frames.add(1, &[opentelemetry::KeyValue::new("lipsync", if patches.len() > k { "ok" } else { "late" })]);
            if patches.get(k).is_none() {
                if late.0 != s.start {
                    late = (s.start, 0, None);
                }
                late.1 += 1;
                late.2.get_or_insert(k as u64);
            }
            if k as u64 + 1 == s.frames() && late.0 == s.start && late.1 > 0 {
                crate::log!("stream: {} of {} frames shown without lip-sync (late), first at frame {}", late.1, s.frames(), late.2.unwrap());
            }
            frame(t, patches.get(k), audio)
        } else {
            frame(t, None, &SILENCE)
        };
        if let Err(e) = r {
            res = Err(e);
            break;
        }
        slowest = slowest.max(work.elapsed());
        #[cfg(not(target_os = "ios"))]
        m.frame_time.record(work.elapsed().as_secs_f64() * 1000.0, &[]);
        let behind = Instant::now().saturating_duration_since(t0 + FRAME * (t + 1) as u32);
        lag = lag.max(behind);
        if behind > FRAME * 3 {
            t0 += behind; // fell behind (CPU starved): carry on from now instead of bursting frames to catch up
        }
        if (t + 1) % (10 * FPS as u64) == 0 {
            #[cfg(not(target_os = "ios"))]
            {
                m.fps.record((10 * FPS) as f64 / win.elapsed().as_secs_f64(), &stream_id);
                m.behind.record(lag.as_secs_f64() * 1000.0, &stream_id);
            }
            crate::log!("stream: {:.1} fps, slowest frame {} ms, {} ms behind the clock", (10 * FPS) as f32 / win.elapsed().as_secs_f32(), slowest.as_millis(), lag.as_millis());
            (win, slowest, lag) = (Instant::now(), Duration::ZERO, Duration::ZERO);
        }
        let next = t0 + FRAME * (t + 1) as u32;
        if let Some(d) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
    }
    #[cfg(not(target_os = "ios"))]
    m.viewers.add(-1, &[]);
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seg_push_patch_and_push_crop() {
        let player = Player::default();
        let seg = player.schedule(vec![0.25; SPF + 100]);
        assert_eq!(seg.frames(), 2);

        let direct = RgbImage::from_pixel(12, 16, image::Rgb([1, 2, 3]));
        seg.push_patch(Patch { x: 5, y: 7, img: direct });
        let full = RgbImage::from_pixel(40, 40, image::Rgb([9, 8, 7]));
        seg.push(&full, [10, 12, 22, 28]);

        let patches = seg.patches.lock().unwrap();
        assert_eq!(patches.len(), 2);
        assert_eq!((patches[0].x, patches[0].y, patches[0].img.dimensions()), (5, 7, (12, 16)));
        assert_eq!((patches[1].x, patches[1].y, patches[1].img.dimensions()), (10, 12, (12, 16)));
        assert_eq!(*patches[1].img.get_pixel(0, 0), image::Rgb([9, 8, 7]));
    }
}
