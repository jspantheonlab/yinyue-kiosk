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
use rtc::peer_connection::configuration::media_engine::{MediaEngine, MIME_TYPE_AV1, MIME_TYPE_H264, MIME_TYPE_OPUS};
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VideoBackend {
    Av1Vaapi,
    H264Vaapi,
    OpenH264,
}

#[cfg(not(target_os = "ios"))]
impl VideoBackend {
    fn is_av1(self) -> bool {
        matches!(self, VideoBackend::Av1Vaapi)
    }

    fn label(self) -> &'static str {
        match self {
            VideoBackend::Av1Vaapi => "AV1 (VAAPI HW)",
            VideoBackend::H264Vaapi => "H.264 (VAAPI HW)",
            VideoBackend::OpenH264 => "H.264 (OpenH264 CPU)",
        }
    }
}

#[cfg(not(target_os = "ios"))]
struct VaapiCaps {
    ffmpeg: String,
    device: String,
    av1: bool,
    h264: bool,
}

#[cfg(not(target_os = "ios"))]
fn find_ffmpeg() -> Option<String> {
    if let Ok(p) = std::env::var("VIDEO_FFMPEG") {
        let p = p.trim();
        if !p.is_empty() {
            return Some(p.to_string());
        }
    }
    let probe = |bin: &str| {
        std::process::Command::new(bin)
            .arg("-version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    };
    if probe("ffmpeg") {
        return Some("ffmpeg".into());
    }
    if let Ok(home) = std::env::var("HOME") {
        let mise = format!("{home}/.local/share/mise/shims/ffmpeg");
        if probe(&mise) {
            return Some(mise);
        }
    }
    None
}

#[cfg(not(target_os = "ios"))]
fn probe_vaapi_encoder(ffmpeg: &str, device: &str, enc: &str) -> bool {
    std::process::Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-vaapi_device",
            device,
            "-f",
            "lavfi",
            "-i",
            "color=black:s=128x128:r=25:d=0.04",
            "-vf",
            "format=nv12,hwupload",
            "-c:v",
            enc,
            "-bf",
            "0",
            "-f",
            "null",
            "-",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(not(target_os = "ios"))]
fn vaapi_caps() -> Option<&'static VaapiCaps> {
    static CAPS: std::sync::OnceLock<Option<VaapiCaps>> = std::sync::OnceLock::new();
    CAPS.get_or_init(|| {
        if !cfg!(target_os = "linux") {
            return None;
        }
        let device = crate::env("VAAPI_DEVICE", "/dev/dri/renderD128");
        if device.trim().is_empty() || !std::path::Path::new(&device).exists() {
            return None;
        }
        let ffmpeg = find_ffmpeg()?;
        let av1 = probe_vaapi_encoder(&ffmpeg, &device, "av1_vaapi");
        let h264 = probe_vaapi_encoder(&ffmpeg, &device, "h264_vaapi");
        if !av1 && !h264 {
            return None;
        }
        crate::log!("stream: VAAPI hardware encoder ready on {device} (av1={av1}, h264={h264})");
        Some(VaapiCaps { ffmpeg, device, av1, h264 })
    })
    .as_ref()
}

/// Inspect the browser's SDP offer `m=video` section for AV1/90000 Main profile (profile=0 or unspecified).
/// Returns `Some(sdp_fmtp_line)` when the client supports decoding AV1 profile 0.
#[cfg(not(target_os = "ios"))]
fn offer_av1_fmtp(sdp: &str) -> Option<String> {
    let mut in_video = false;
    let mut av1_pts: Vec<String> = Vec::new();
    let mut fmtps: Vec<(String, String)> = Vec::new();
    for raw in sdp.lines() {
        let line = raw.trim();
        if line.starts_with("m=") {
            in_video = line.starts_with("m=video ");
            continue;
        }
        if !in_video {
            continue;
        }
        if let Some(rest) = line.strip_prefix("a=rtpmap:") {
            if let Some((pt, codec)) = rest.split_once(' ') {
                if codec.eq_ignore_ascii_case("AV1/90000") || codec.to_ascii_lowercase().starts_with("av1/90000/") {
                    av1_pts.push(pt.to_string());
                }
            }
        } else if let Some(rest) = line.strip_prefix("a=fmtp:") {
            if let Some((pt, params)) = rest.split_once(' ') {
                fmtps.push((pt.to_string(), params.trim().to_string()));
            }
        }
    }
    for pt in av1_pts {
        let fmtp = fmtps.iter().find(|(p, _)| *p == pt).map(|(_, v)| v.as_str()).unwrap_or("");
        let non_main_profile = fmtp.split(';').map(str::trim).any(|kv| {
            if let Some((k, v)) = kv.split_once('=') {
                (k.eq_ignore_ascii_case("profile") || k.eq_ignore_ascii_case("profile-id")) && v.trim() != "0"
            } else {
                false
            }
        });
        if !non_main_profile {
            return Some(fmtp.to_string());
        }
    }
    None
}

#[cfg(not(target_os = "ios"))]
fn pick_video_backend(offer_sdp: &str, caps: Option<&VaapiCaps>) -> (VideoBackend, Option<String>) {
    let pref = crate::env("VIDEO_CODEC", "auto").trim().to_ascii_lowercase();
    let av1_fmtp = offer_av1_fmtp(offer_sdp);
    if pref == "openh264" {
        return (VideoBackend::OpenH264, None);
    }
    if let Some(c) = caps {
        if pref == "av1" && c.av1 && av1_fmtp.is_some() {
            return (VideoBackend::Av1Vaapi, av1_fmtp);
        }
        if pref == "h264" && c.h264 {
            return (VideoBackend::H264Vaapi, None);
        }
        if pref == "auto" {
            if c.av1 && av1_fmtp.is_some() {
                return (VideoBackend::Av1Vaapi, av1_fmtp);
            }
            if c.h264 {
                return (VideoBackend::H264Vaapi, None);
            }
        }
    }
    (VideoBackend::OpenH264, None)
}

#[cfg(not(target_os = "ios"))]
fn audio_codec() -> RTCRtpCodecParameters {
    RTCRtpCodecParameters {
        rtp_codec: RTCRtpCodec {
            mime_type: MIME_TYPE_OPUS.into(),
            clock_rate: 48_000,
            channels: 2,
            sdp_fmtp_line: "minptime=10;useinbandfec=1".into(),
            rtcp_feedback: vec![],
        },
        payload_type: 111,
        ..Default::default()
    }
}

#[cfg(not(target_os = "ios"))]
fn video_codec(backend: VideoBackend, av1_fmtp: Option<&str>) -> RTCRtpCodecParameters {
    if backend.is_av1() {
        RTCRtpCodecParameters {
            rtp_codec: RTCRtpCodec {
                mime_type: MIME_TYPE_AV1.into(),
                clock_rate: 90_000,
                channels: 0,
                sdp_fmtp_line: av1_fmtp.unwrap_or("").into(),
                rtcp_feedback: vec![],
            },
            payload_type: 41,
            ..Default::default()
        }
    } else {
        RTCRtpCodecParameters {
            rtp_codec: RTCRtpCodec {
                mime_type: MIME_TYPE_H264.into(),
                clock_rate: 90_000,
                channels: 0,
                sdp_fmtp_line: "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f".into(),
                rtcp_feedback: vec![],
            },
            payload_type: 102,
            ..Default::default()
        }
    }
}

#[cfg(not(target_os = "ios"))]
fn track(kind: RtpCodecKind, ssrc: u32, params: RTCRtpCodecParameters) -> Result<Arc<TrackLocalStaticSample>> {
    let enc = RTCRtpEncodingParameters {
        rtp_coding_parameters: RTCRtpCodingParameters { ssrc: Some(ssrc), ..Default::default() },
        codec: params.rtp_codec,
        ..Default::default()
    };
    // same stream id for both tracks, so the browser lip-syncs them as one MediaStream
    let t = MediaStreamTrack::new("avatar".into(), format!("avatar-{kind}"), format!("avatar-{kind}"), kind, vec![enc]);
    Ok(Arc::new(TrackLocalStaticSample::new(Instant::now(), t)?))
}

/// Answer the browser's offer (non-trickle: the answer carries all our candidates) and start streaming once connected.
/// Automatically negotiates hardware AV1 (VAAPI) when supported by both client and Intel GPU, falling back to
/// hardware H.264 (VAAPI) and then CPU OpenH264. `on_speaking` is called from the media thread when speech starts/stops.
#[cfg(not(target_os = "ios"))]
pub async fn answer(offer: RTCSessionDescription, av: Arc<Avatar>, player: Arc<Player>, on_speaking: impl Fn(bool) + Send + 'static) -> Result<(Peer, RTCSessionDescription)> {
    let caps = vaapi_caps();
    let (backend, av1_fmtp) = pick_video_backend(&offer.sdp, caps);
    let ac = audio_codec();
    let vc = video_codec(backend, av1_fmtp.as_deref());
    let default_vpt = vc.payload_type;

    let mut me = MediaEngine::default();
    me.register_codec(ac.clone(), RtpCodecKind::Audio)?;
    me.register_codec(vc.clone(), RtpCodecKind::Video)?;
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
    let (vt, at) = (track(RtpCodecKind::Video, vssrc, vc)?, track(RtpCodecKind::Audio, assrc, ac)?);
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
        let vpt = pt(vs.get_parameters().await.ok().and_then(|p| p.rtp_parameters.codecs.first().cloned()), default_vpt);
        let apt = pt(asd.get_parameters().await.ok().and_then(|p| p.rtp_parameters.codecs.first().cloned()), 111);
        crate::log!("stream: connected using {} (vpt={vpt}, apt={apt})", backend.label());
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
            if let Err(e) = media_loop(&av, &player, &stop1, backend, send, on_speaking) {
                crate::log!("media loop: {e}");
            }
        });
    });
    Ok((Peer { pc, stop }, local))
}

/// Fast BT.601 RGB24 -> NV12 conversion (even `w` and `h`) into a pre-allocated buffer (`w * h * 3 / 2` bytes).
#[cfg(not(target_os = "ios"))]
fn rgb24_to_nv12(rgb: &[u8], w: usize, h: usize, dst: &mut Vec<u8>) {
    debug_assert_eq!(w % 2, 0);
    debug_assert_eq!(h % 2, 0);
    let y_len = w * h;
    dst.resize(y_len + y_len / 2, 0);
    let (y_plane, uv_plane) = dst.split_at_mut(y_len);
    let stride = w * 3;

    for row in (0..h).step_by(2) {
        let r0 = &rgb[row * stride..(row + 1) * stride];
        let r1 = &rgb[(row + 1) * stride..(row + 2) * stride];
        let (y0, y1) = y_plane[row * w..(row + 2) * w].split_at_mut(w);
        let uv = &mut uv_plane[(row / 2) * w..(row / 2 + 1) * w];

        for col in (0..w).step_by(2) {
            let i0 = col * 3;
            let (r00, g00, b00) = (r0[i0] as i32, r0[i0 + 1] as i32, r0[i0 + 2] as i32);
            let (r01, g01, b01) = (r0[i0 + 3] as i32, r0[i0 + 4] as i32, r0[i0 + 5] as i32);
            let (r10, g10, b10) = (r1[i0] as i32, r1[i0 + 1] as i32, r1[i0 + 2] as i32);
            let (r11, g11, b11) = (r1[i0 + 3] as i32, r1[i0 + 4] as i32, r1[i0 + 5] as i32);

            y0[col] = (((66 * r00 + 129 * g00 + 25 * b00 + 128) >> 8) + 16).clamp(0, 255) as u8;
            y0[col + 1] = (((66 * r01 + 129 * g01 + 25 * b01 + 128) >> 8) + 16).clamp(0, 255) as u8;
            y1[col] = (((66 * r10 + 129 * g10 + 25 * b10 + 128) >> 8) + 16).clamp(0, 255) as u8;
            y1[col + 1] = (((66 * r11 + 129 * g11 + 25 * b11 + 128) >> 8) + 16).clamp(0, 255) as u8;

            let r = (r00 + r01 + r10 + r11 + 2) >> 2;
            let g = (g00 + g01 + g10 + g11 + 2) >> 2;
            let b = (b00 + b01 + b10 + b11 + 2) >> 2;
            uv[col] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
            uv[col + 1] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8;
        }
    }
}

/// Extract Annex-B (`00 00 00 01 ...`) SPS and PPS NALUs plus NALU length field width from an AVCDecoderConfigurationRecord.
#[cfg(not(target_os = "ios"))]
fn parse_avcc_config(avcc: &[u8]) -> Option<(Vec<u8>, usize)> {
    if avcc.len() < 7 {
        return None;
    }
    let nal_len_size = ((avcc[4] & 0x03) as usize) + 1;
    let mut pos = 5usize;
    let num_sps = (avcc[pos] & 0x1f) as usize;
    pos += 1;
    let mut annex_b = Vec::new();
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return None;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return None;
        }
        annex_b.extend_from_slice(&[0, 0, 0, 1]);
        annex_b.extend_from_slice(&avcc[pos..pos + len]);
        pos += len;
    }
    if pos >= avcc.len() {
        return None;
    }
    let num_pps = avcc[pos] as usize;
    pos += 1;
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return None;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return None;
        }
        annex_b.extend_from_slice(&[0, 0, 0, 1]);
        annex_b.extend_from_slice(&avcc[pos..pos + len]);
        pos += len;
    }
    Some((annex_b, nal_len_size))
}

/// Convert length-prefixed AVCC NALUs (from an FLV video tag) into Annex-B (`00 00 00 01`) for WebRTC H.264 RTP.
#[cfg(not(target_os = "ios"))]
fn avcc_to_annex_b(mut src: &[u8], nal_len_size: usize, keyframe: bool, sps_pps: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() + if keyframe { sps_pps.len() } else { 0 } + 16);
    if keyframe {
        out.extend_from_slice(sps_pps);
    }
    while src.len() >= nal_len_size {
        let mut len = 0usize;
        for &b in &src[..nal_len_size] {
            len = (len << 8) | (b as usize);
        }
        src = &src[nal_len_size..];
        if len == 0 || len > src.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&src[..len]);
        src = &src[len..];
    }
    out
}

#[cfg(not(target_os = "ios"))]
fn read_ivf_stream<R: std::io::Read>(mut r: R, audio_rx: std::sync::mpsc::Receiver<[Vec<u8>; 2]>, send: impl Fn(Vec<u8>, [Vec<u8>; 2])) {
    let mut hdr = [0u8; 32];
    if r.read_exact(&mut hdr).is_err() || &hdr[..4] != b"DKIF" {
        return;
    }
    let mut fhdr = [0u8; 12];
    while r.read_exact(&mut fhdr).is_ok() {
        let sz = u32::from_le_bytes([fhdr[0], fhdr[1], fhdr[2], fhdr[3]]) as usize;
        let mut video = vec![0u8; sz];
        if r.read_exact(&mut video).is_err() {
            break;
        }
        let Ok(audio) = audio_rx.recv() else { break };
        send(video, audio);
    }
}

#[cfg(not(target_os = "ios"))]
fn read_flv_h264_stream<R: std::io::Read>(mut r: R, audio_rx: std::sync::mpsc::Receiver<[Vec<u8>; 2]>, send: impl Fn(Vec<u8>, [Vec<u8>; 2])) {
    let mut hdr = [0u8; 13];
    if r.read_exact(&mut hdr).is_err() || &hdr[..3] != b"FLV" {
        return;
    }
    let mut sps_pps = Vec::new();
    let mut nal_len_size = 4usize;
    let mut thdr = [0u8; 11];
    let mut prev = [0u8; 4];
    while r.read_exact(&mut thdr).is_ok() {
        let tag_type = thdr[0];
        let sz = ((thdr[1] as usize) << 16) | ((thdr[2] as usize) << 8) | (thdr[3] as usize);
        let mut payload = vec![0u8; sz];
        if r.read_exact(&mut payload).is_err() || r.read_exact(&mut prev).is_err() {
            break;
        }
        if tag_type != 9 || payload.len() < 5 {
            continue;
        }
        let keyframe = (payload[0] >> 4) == 1;
        match payload[1] {
            0 => {
                if let Some((cfg, nsz)) = parse_avcc_config(&payload[5..]) {
                    sps_pps = cfg;
                    nal_len_size = nsz;
                }
            }
            1 => {
                let video = avcc_to_annex_b(&payload[5..], nal_len_size, keyframe, &sps_pps);
                let Ok(audio) = audio_rx.recv() else { break };
                if !video.is_empty() {
                    send(video, audio);
                }
            }
            _ => {}
        }
    }
}

#[cfg(not(target_os = "ios"))]
fn spawn_vaapi_pipe(backend: VideoBackend, cw: u32, ch: u32) -> Result<std::process::Child> {
    let caps = vaapi_caps().ok_or_else(|| anyhow::anyhow!("VAAPI unavailable"))?;
    let mut cmd = std::process::Command::new(&caps.ffmpeg);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-probesize",
        "32",
        "-analyzeduration",
        "0",
        "-vaapi_device",
        &caps.device,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "nv12",
        "-s",
        &format!("{cw}x{ch}"),
        "-r",
        &FPS.to_string(),
        "-i",
        "pipe:0",
        "-vf",
        "hwupload",
    ]);
    let gop = (2 * FPS).to_string(); // keyframe every 2 s so late joiners recover cleanly
    if backend.is_av1() {
        let bps = ((cw * ch) as u32 * FPS as u32 / 14).clamp(1_500_000, 6_000_000);
        let rate = bps.to_string();
        cmd.args([
            "-c:v", "av1_vaapi", "-bf", "0", "-g", &gop, "-async_depth", "1",
            "-rc_mode", "CBR", "-b:v", &rate, "-maxrate", &rate, "-bufsize", &rate,
            "-flush_packets", "1", "-f", "ivf", "pipe:1",
        ]);
    } else {
        let bps = ((cw * ch) as u32 * FPS as u32 / 8).clamp(2_000_000, 12_000_000);
        let rate = bps.to_string();
        cmd.args([
            "-c:v", "h264_vaapi", "-profile:v", "constrained_baseline", "-bf", "0", "-g", &gop, "-async_depth", "1",
            "-rc_mode", "CBR", "-b:v", &rate, "-maxrate", &rate, "-bufsize", &rate,
            "-flush_packets", "1", "-flvflags", "no_duration_filesize", "-f", "flv", "pipe:1",
        ]);
    }
    cmd.stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit());
    Ok(cmd.spawn()?)
}

/// Real-time loop: every 40 ms compose frame t, encode it (hardware VAAPI AV1/H.264 or CPU OpenH264) plus 2x20 ms Opus, send.
#[cfg(not(target_os = "ios"))]
fn media_loop(
    av: &Avatar,
    player: &Player,
    stop: &AtomicBool,
    backend: VideoBackend,
    send: impl Fn(Vec<u8>, [Vec<u8>; 2]) + Send + 'static,
    on_speaking: impl Fn(bool),
) -> Result<()> {
    let (w, h) = av.pic_size();
    let (cw, ch) = av.canvas_size(); // picture, plus the cut-out mask strip below it with alpha; the page recombines them (WebGL)
    let mut opus = opus::Encoder::new(SR, opus::Channels::Mono, opus::Application::Voip)?;
    let mut out = Vec::with_capacity((cw * ch * 3) as usize);

    // Hardware VAAPI path (Intel QuickSync Media Engine): ~3-5 ms/frame, near-zero CPU, exact 1-to-1 A/V pairing.
    if matches!(backend, VideoBackend::Av1Vaapi | VideoBackend::H264Vaapi) {
        match spawn_vaapi_pipe(backend, cw, ch) {
            Ok(mut child) => {
                use std::io::Write;
                let mut stdin = child.stdin.take().unwrap();
                let stdout = child.stdout.take().unwrap();
                let (audio_tx, audio_rx) = std::sync::mpsc::sync_channel::<[Vec<u8>; 2]>(8);
                let reader = std::thread::spawn(move || {
                    if backend.is_av1() {
                        read_ivf_stream(stdout, audio_rx, send);
                    } else {
                        read_flv_h264_stream(stdout, audio_rx, send);
                    }
                });
                let mut nv12 = Vec::with_capacity((cw * ch * 3 / 2) as usize);
                let res = clock_loop(player, stop, on_speaking, |t, patch, pcm| {
                    out.clear();
                    out.extend_from_slice(av.canvas(t as usize));
                    if let Some(p) = patch {
                        let pw = p.img.width().min(w.saturating_sub(p.x)) as usize * 3;
                        for r in 0..p.img.height().min(h.saturating_sub(p.y)) as usize {
                            let o = ((p.y as usize + r) * w as usize + p.x as usize) * 3;
                            out[o..o + pw].copy_from_slice(&p.img.as_raw()[r * p.img.width() as usize * 3..][..pw]);
                        }
                    }
                    rgb24_to_nv12(&out, cw as usize, ch as usize, &mut nv12);
                    let mut buf = [0u8; 1500];
                    let mut half = |p: &[f32]| -> Result<Vec<u8>> {
                        let n = opus.encode_float(p, &mut buf)?;
                        Ok(buf[..n].to_vec())
                    };
                    let audio = [half(&pcm[..SPF / 2])?, half(&pcm[SPF / 2..])?];
                    if audio_tx.send(audio).is_err() {
                        anyhow::bail!("VAAPI encoder reader exited");
                    }
                    stdin.write_all(&nv12)?;
                    stdin.flush()?;
                    Ok(())
                });
                drop(stdin);
                drop(audio_tx);
                let _ = reader.join();
                let _ = child.kill();
                let _ = child.wait();
                return res;
            }
            Err(e) => {
                if backend.is_av1() {
                    anyhow::bail!("AV1 VAAPI encoder spawn failed: {e}");
                }
                crate::log!("stream: H.264 VAAPI spawn failed ({e}); falling back to OpenH264 CPU");
            }
        }
    }

    // Software fallback: OpenH264 CPU
    use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, IntraFramePeriod, UsageType};
    use openh264::formats::{RgbSliceU8, YUVBuffer};
    let cfg = EncoderConfig::new()
        .bitrate(BitRate::from_bps((cw * ch) as u32 * FPS as u32 / 8)) // ~0.12 bit/pixel: 12 Mbps at 2K
        .max_frame_rate(FrameRate::from_hz(FPS as f32))
        .usage_type(UsageType::CameraVideoRealTime)
        .intra_frame_period(IntraFramePeriod::from_num_frames(2 * FPS as u32)); // keyframe every 2 s so late joiners recover
    let mut h264 = Encoder::with_api_config(openh264::OpenH264API::from_source(), cfg)?;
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

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn parses_av1_sdp_and_selects_optimal_backend() {
        let chrome_sdp = "\
v=0\r\n\
m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n\
a=rtpmap:111 opus/48000/2\r\n\
m=video 9 UDP/TLS/RTP/SAVPF 96 45 47 102\r\n\
a=rtpmap:96 VP8/90000\r\n\
a=rtpmap:45 AV1/90000\r\n\
a=fmtp:45 level-idx=5;profile=0;tier=0\r\n\
a=rtpmap:47 AV1/90000\r\n\
a=fmtp:47 level-idx=5;profile=1;tier=0\r\n\
a=rtpmap:102 H264/90000\r\n";
        assert_eq!(offer_av1_fmtp(chrome_sdp).as_deref(), Some("level-idx=5;profile=0;tier=0"));

        let bare_av1 = "m=video 9 UDP/TLS/RTP/SAVPF 41\r\na=rtpmap:41 AV1/90000\r\n";
        assert_eq!(offer_av1_fmtp(bare_av1).as_deref(), Some(""));

        let profile1_only = "m=video 9 UDP/TLS/RTP/SAVPF 47\r\na=rtpmap:47 AV1/90000\r\na=fmtp:47 profile=1\r\n";
        assert_eq!(offer_av1_fmtp(profile1_only), None);

        let h264_only = "m=video 9 UDP/TLS/RTP/SAVPF 102\r\na=rtpmap:102 H264/90000\r\n";
        assert_eq!(offer_av1_fmtp(h264_only), None);

        let full_caps = VaapiCaps { ffmpeg: "ffmpeg".into(), device: "/dev/dri/renderD128".into(), av1: true, h264: true };
        assert_eq!(pick_video_backend(chrome_sdp, Some(&full_caps)).0, VideoBackend::Av1Vaapi);
        assert_eq!(pick_video_backend(h264_only, Some(&full_caps)).0, VideoBackend::H264Vaapi);
        assert_eq!(pick_video_backend(chrome_sdp, None).0, VideoBackend::OpenH264);
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn converts_rgb24_to_nv12_and_avcc_to_annex_b() {
        let mut nv12 = Vec::new();
        // 2x2 black + white
        let black = vec![0u8; 2 * 2 * 3];
        rgb24_to_nv12(&black, 2, 2, &mut nv12);
        assert_eq!(nv12, vec![16, 16, 16, 16, 128, 128]);
        let white = vec![255u8; 2 * 2 * 3];
        rgb24_to_nv12(&white, 2, 2, &mut nv12);
        assert_eq!(nv12, vec![235, 235, 235, 235, 128, 128]);

        // AVCDecoderConfigurationRecord with 1 SPS (3 bytes) + 1 PPS (2 bytes), 4-byte NALU len
        let avcc = [1, 0x42, 0xe0, 0x1f, 0xff, 0xe1, 0x00, 0x03, 0x67, 0x42, 0x00, 0x01, 0x00, 0x02, 0x68, 0xce];
        let (sps_pps, nsz) = parse_avcc_config(&avcc).unwrap();
        assert_eq!(nsz, 4);
        assert_eq!(sps_pps, vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0, 0, 0, 1, 0x68, 0xce]);
        let idr = [0, 0, 0, 3, 0x65, 0x88, 0x80];
        let key_out = avcc_to_annex_b(&idr, nsz, true, &sps_pps);
        assert_eq!(key_out, vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65, 0x88, 0x80]);
        let inter_out = avcc_to_annex_b(&idr, nsz, false, &sps_pps);
        assert_eq!(inter_out, vec![0, 0, 0, 1, 0x65, 0x88, 0x80]);
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn vaapi_av1_and_h264_encode_and_rtp_packetize() {
        let Some(caps) = vaapi_caps() else {
            return; // skip on CI / hosts without Intel VAAPI hardware
        };
        if !std::path::Path::new("assets/fox9.json").is_file() {
            return;
        }
        let av = Avatar::load("assets/fox9.json").unwrap();
        let (cw, ch) = av.canvas_size();
        let n_frames = if std::env::var("BENCH_STREAM").is_ok() { 50usize } else { 10usize };
        let bench = std::env::var("BENCH_STREAM").is_ok();

        for (backend, enabled) in [(VideoBackend::Av1Vaapi, caps.av1), (VideoBackend::H264Vaapi, caps.h264)] {
            if !enabled {
                continue;
            }
            use std::io::Write;
            let mut child = spawn_vaapi_pipe(backend, cw, ch).unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let stdout = child.stdout.take().unwrap();
            let (audio_tx, audio_rx) = std::sync::mpsc::sync_channel::<[Vec<u8>; 2]>(64);
            let packets = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
            let packets_r = packets.clone();
            let reader = std::thread::spawn(move || {
                let push = move |v: Vec<u8>, _: [Vec<u8>; 2]| packets_r.lock().unwrap().push(v);
                if backend.is_av1() {
                    read_ivf_stream(stdout, audio_rx, push);
                } else {
                    read_flv_h264_stream(stdout, audio_rx, push);
                }
            });
            let mut nv12 = Vec::with_capacity((cw * ch * 3 / 2) as usize);
            // Warm avatar canvas before timing
            for i in 0..n_frames {
                let _ = av.canvas(i);
            }
            let t0 = Instant::now();
            let mut write_ms = Vec::with_capacity(n_frames);
            for i in 0..n_frames {
                let tw = Instant::now();
                rgb24_to_nv12(av.canvas(i), cw as usize, ch as usize, &mut nv12);
                audio_tx.send([vec![0u8; 2], vec![0u8; 2]]).unwrap();
                stdin.write_all(&nv12).unwrap();
                stdin.flush().unwrap();
                write_ms.push(tw.elapsed().as_secs_f64() * 1000.0);
            }
            drop(stdin);
            drop(audio_tx);
            reader.join().unwrap();
            let _ = child.wait();
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let pkts = packets.lock().unwrap();
            assert_eq!(pkts.len(), n_frames, "{}: expected {n_frames} frames, got {}", backend.label(), pkts.len());
            let mut payloader = video_codec(backend, None).rtp_codec.payloader().unwrap();
            let mut total_bytes = 0usize;
            for (i, frame) in pkts.iter().enumerate() {
                total_bytes += frame.len();
                let rtp = payloader.payload(1200, &bytes::Bytes::copy_from_slice(frame)).unwrap();
                assert!(!rtp.is_empty(), "{}: empty RTP packets for frame {i}", backend.label());
            }
            if bench {
                write_ms.sort_by(|a, b| a.total_cmp(b));
                let p50 = write_ms[write_ms.len() / 2];
                let mbps = (total_bytes * 8) as f64 / (n_frames as f64 / FPS as f64) / 1e6;
                eprintln!(
                    "BENCH {}: {n_frames} frames ({cw}x{ch}) total={total_ms:.1}ms ({:.2}ms/f), cpu_loop_p50={p50:.2}ms, bitrate={mbps:.2}Mbps, key0={}B",
                    backend.label(),
                    total_ms / n_frames as f64,
                    pkts[0].len()
                );
            }
        }

        if bench {
            use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, IntraFramePeriod, UsageType};
            use openh264::formats::{RgbSliceU8, YUVBuffer};
            let cfg = EncoderConfig::new()
                .bitrate(BitRate::from_bps((cw * ch) as u32 * FPS as u32 / 8))
                .max_frame_rate(FrameRate::from_hz(FPS as f32))
                .usage_type(UsageType::CameraVideoRealTime)
                .intra_frame_period(IntraFramePeriod::from_num_frames(2 * FPS as u32));
            let mut h264 = Encoder::with_api_config(openh264::OpenH264API::from_source(), cfg).unwrap();
            let mut yuv = YUVBuffer::new(cw as usize, ch as usize);
            let mut frame_ms = Vec::with_capacity(n_frames);
            let mut total_bytes = 0usize;
            let mut key0 = 0usize;
            let t0 = Instant::now();
            for i in 0..n_frames {
                let tf = Instant::now();
                yuv.read_rgb8(RgbSliceU8::new(av.canvas(i), (cw as usize, ch as usize)));
                let bs = h264.encode(&yuv).unwrap().to_vec();
                frame_ms.push(tf.elapsed().as_secs_f64() * 1000.0);
                if i == 0 {
                    key0 = bs.len();
                }
                total_bytes += bs.len();
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            frame_ms.sort_by(|a, b| a.total_cmp(b));
            let p50 = frame_ms[frame_ms.len() / 2];
            let mbps = (total_bytes * 8) as f64 / (n_frames as f64 / FPS as f64) / 1e6;
            eprintln!(
                "BENCH H.264 (OpenH264 CPU): {n_frames} frames ({cw}x{ch}) total={total_ms:.1}ms ({:.2}ms/f), cpu_loop_p50={p50:.2}ms, bitrate={mbps:.2}Mbps, key0={key0}B",
                total_ms / n_frames as f64
            );
        }
    }
}
