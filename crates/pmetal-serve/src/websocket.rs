//! Pure-Rust RFC 6455 WebSocket handshake and frame transport (no `unsafe`, no
//! external WebSocket crate dependencies).

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use base64::Engine as _;
use std::fmt;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
/// Maximum total payload size for a single WebSocket message, including all
/// continuation frames combined (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// RFC 6455 §5.5 maximum payload length for control frames (Close, Ping, Pong).
pub const MAX_CONTROL_PAYLOAD_BYTES: usize = 125;
/// Default read/idle timeout applied to WebSocket frame reads.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(60);
/// Incremental chunk size for reading payload bytes so an untrusted length
/// prefix cannot allocate `MAX_FRAME_BYTES` upfront before bytes arrive.
const READ_CHUNK_BYTES: usize = 64 * 1024;

/// RFC 6455 §7.4.1 Close status: normal closure.
pub const CLOSE_NORMAL: u16 = 1000;
/// RFC 6455 §7.4.1 Close status: protocol error (e.g. unmasked client frame).
pub const CLOSE_PROTOCOL_ERROR: u16 = 1002;
/// RFC 6455 §7.4.1 Close status: message too big (exceeds [`MAX_FRAME_BYTES`]).
pub const CLOSE_MESSAGE_TOO_BIG: u16 = 1009;

/// Error returned while reading a WebSocket frame.
#[derive(Debug)]
pub enum WsError {
    /// RFC 6455 protocol or limit violation with the exact Close code to send.
    Protocol { code: u16, reason: &'static str },
    /// No frame started within the idle timeout while between messages
    /// (zero bytes consumed; the stream remains aligned for further reads).
    IdleTimeout,
    /// Mid-frame or mid-fragmented-message slowloris read timeout (stream
    /// position may be mid-frame and the connection must be closed).
    Timeout,
    /// Underlying transport I/O error.
    Io(std::io::Error),
}

impl fmt::Display for WsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Protocol { code, reason } => {
                write!(f, "WebSocket protocol error (close {code}): {reason}")
            }
            Self::IdleTimeout => write!(f, "WebSocket idle timeout between frames"),
            Self::Timeout => write!(f, "WebSocket read timed out mid-frame"),
            Self::Io(err) => write!(f, "WebSocket I/O error: {err}"),
        }
    }
}

impl std::error::Error for WsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for WsError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<WsError> for std::io::Error {
    fn from(err: WsError) -> Self {
        match err {
            WsError::Protocol { code, reason } => Self::new(
                std::io::ErrorKind::InvalidData,
                format!("WebSocket close {code}: {reason}"),
            ),
            WsError::IdleTimeout => {
                Self::new(std::io::ErrorKind::TimedOut, "WebSocket idle timeout")
            }
            WsError::Timeout => Self::new(std::io::ErrorKind::TimedOut, "WebSocket read timed out"),
            WsError::Io(io) => io,
        }
    }
}

/// Persistent fragmented-message assembly state preserved across interleaved
/// RFC 6455 control frames (`Ping`, `Pong`, `Close`).
#[derive(Debug, Default)]
pub struct FragmentState {
    opcode: Option<Opcode>,
    assembled: Vec<u8>,
}

impl FragmentState {
    /// Whether a fragmented text or binary message is currently in progress.
    pub fn in_progress(&self) -> bool {
        self.opcode.is_some()
    }

    /// Number of bytes buffered so far for the active fragmented message.
    pub fn buffered_len(&self) -> usize {
        self.assembled.len()
    }
}

/// WebSocket opcodes defined by RFC 6455 §5.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    Continuation,
    Text,
    Binary,
    Close,
    Ping,
    Pong,
}

impl Opcode {
    fn from_u8(byte: u8) -> Option<Self> {
        match byte & 0x0f {
            0x0 => Some(Self::Continuation),
            0x1 => Some(Self::Text),
            0x2 => Some(Self::Binary),
            0x8 => Some(Self::Close),
            0x9 => Some(Self::Ping),
            0xa => Some(Self::Pong),
            _ => None,
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            Self::Continuation => 0x0,
            Self::Text => 0x1,
            Self::Binary => 0x2,
            Self::Close => 0x8,
            Self::Ping => 0x9,
            Self::Pong => 0xa,
        }
    }
}

/// FIPS 180-4 SHA-1 digest used exclusively for RFC 6455 `Sec-WebSocket-Accept`
/// handshake validation (required by RFC 6455 §1.3, not for security signing).
pub fn sha1_digest(input: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((input.len() + 9).div_ceil(64) * 64);
    msg.extend_from_slice(input);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (dst, word) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([h0, h1, h2, h3, h4])
    {
        dst.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Compute `Sec-WebSocket-Accept` response header for a client's `Sec-WebSocket-Key`.
pub fn accept_key(client_key: &str) -> String {
    let mut combined = String::with_capacity(client_key.len() + WS_GUID.len());
    combined.push_str(client_key.trim());
    combined.push_str(WS_GUID);
    base64::engine::general_purpose::STANDARD.encode(sha1_digest(combined.as_bytes()))
}

/// Whether HTTP headers carry a valid RFC 6455 WebSocket upgrade request.
pub fn is_upgrade_request(headers: &HeaderMap) -> bool {
    let upgrade = headers
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    let connection = headers
        .get(header::CONNECTION)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("upgrade"));
    let key = headers
        .get("sec-websocket-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| !v.trim().is_empty());
    upgrade && connection && key
}

/// Build the `101 Switching Protocols` response after detaching `hyper::upgrade::on`.
pub fn switching_protocols_response(client_key: &str) -> Response<Body> {
    Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header(header::UPGRADE, "websocket")
        .header(header::CONNECTION, "Upgrade")
        .header("sec-websocket-accept", accept_key(client_key))
        .body(Body::empty())
        .expect("valid 101 response")
}

/// A decoded WebSocket frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub opcode: Opcode,
    pub payload: Vec<u8>,
}

async fn read_exact_timeout<R: AsyncReadExt + Unpin>(
    reader: &mut R,
    buf: &mut [u8],
    timeout: Duration,
) -> Result<(), WsError> {
    tokio::time::timeout(timeout, reader.read_exact(buf))
        .await
        .map_err(|_| WsError::Timeout)?
        .map_err(WsError::Io)?;
    Ok(())
}

/// Core RFC 6455 frame reader preserving `state` across interleaved control
/// frames, enforcing cumulative fragmented message size limits before
/// allocating, enforcing client masking when `require_masked` is `true`, and
/// applying `read_timeout` to every I/O wait.
async fn read_frame_inner<R: AsyncReadExt + Unpin>(
    reader: &mut R,
    state: &mut FragmentState,
    require_masked: bool,
    read_timeout: Duration,
) -> Result<Option<Frame>, WsError> {
    loop {
        let mut head = [0u8; 2];
        match tokio::time::timeout(read_timeout, reader.read(&mut head[..1])).await {
            Ok(Ok(0)) if state.opcode.is_none() => return Ok(None),
            Ok(Ok(0)) => {
                return Err(WsError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF mid-fragmented WebSocket message",
                )));
            }
            Ok(Ok(_)) => {}
            Ok(Err(err)) => return Err(WsError::Io(err)),
            Err(_) if state.opcode.is_none() => return Err(WsError::IdleTimeout),
            Err(_) => return Err(WsError::Timeout),
        }
        read_exact_timeout(reader, &mut head[1..], read_timeout).await?;

        // RFC 6455 §5.2: RSV1/RSV2/RSV3 must be 0 when no extension is negotiated.
        if (head[0] & 0x70) != 0 {
            return Err(WsError::Protocol {
                code: CLOSE_PROTOCOL_ERROR,
                reason: "non-zero WebSocket RSV bits",
            });
        }

        let fin = (head[0] & 0x80) != 0;
        let opcode = Opcode::from_u8(head[0]).ok_or(WsError::Protocol {
            code: CLOSE_PROTOCOL_ERROR,
            reason: "invalid WebSocket opcode",
        })?;
        let masked = (head[1] & 0x80) != 0;
        if require_masked && !masked {
            return Err(WsError::Protocol {
                code: CLOSE_PROTOCOL_ERROR,
                reason: "client WebSocket frames must be masked (RFC 6455 section 5.1)",
            });
        }

        let len7 = (head[1] & 0x7f) as usize;
        let payload_len = match len7 {
            0..=125 => len7,
            126 => {
                let mut ext = [0u8; 2];
                read_exact_timeout(reader, &mut ext, read_timeout).await?;
                u16::from_be_bytes(ext) as usize
            }
            _ => {
                let mut ext = [0u8; 8];
                read_exact_timeout(reader, &mut ext, read_timeout).await?;
                let raw_len = u64::from_be_bytes(ext);
                // RFC 6455 §5.2: the most significant bit MUST be 0.
                if (raw_len & (1u64 << 63)) != 0 {
                    return Err(WsError::Protocol {
                        code: CLOSE_PROTOCOL_ERROR,
                        reason: "invalid 64-bit WebSocket payload length",
                    });
                }
                usize::try_from(raw_len).map_err(|_| WsError::Protocol {
                    code: CLOSE_MESSAGE_TOO_BIG,
                    reason: "WebSocket frame exceeds 16 MiB cap",
                })?
            }
        };

        let is_control = matches!(opcode, Opcode::Close | Opcode::Ping | Opcode::Pong);
        if is_control {
            // RFC 6455 §5.5: control frames MUST NOT be fragmented and MUST have
            // payload length <= 125 bytes.
            if !fin || payload_len > MAX_CONTROL_PAYLOAD_BYTES {
                return Err(WsError::Protocol {
                    code: CLOSE_PROTOCOL_ERROR,
                    reason: "invalid WebSocket control frame",
                });
            }
        } else {
            if payload_len > MAX_FRAME_BYTES {
                return Err(WsError::Protocol {
                    code: CLOSE_MESSAGE_TOO_BIG,
                    reason: "WebSocket frame exceeds 16 MiB cap",
                });
            }
            match opcode {
                Opcode::Continuation => {
                    if state.opcode.is_none() {
                        return Err(WsError::Protocol {
                            code: CLOSE_PROTOCOL_ERROR,
                            reason: "unexpected continuation frame without initial data frame",
                        });
                    }
                    // Enforce cumulative cap BEFORE allocating or reading payload.
                    let total = state.assembled.len().checked_add(payload_len).ok_or(
                        WsError::Protocol {
                            code: CLOSE_MESSAGE_TOO_BIG,
                            reason: "assembled WebSocket message exceeds 16 MiB cap",
                        },
                    )?;
                    if total > MAX_FRAME_BYTES {
                        return Err(WsError::Protocol {
                            code: CLOSE_MESSAGE_TOO_BIG,
                            reason: "assembled WebSocket message exceeds 16 MiB cap",
                        });
                    }
                }
                Opcode::Text | Opcode::Binary => {
                    if state.opcode.is_some() {
                        return Err(WsError::Protocol {
                            code: CLOSE_PROTOCOL_ERROR,
                            reason: "new data frame started before prior fragmented message ended",
                        });
                    }
                }
                Opcode::Close | Opcode::Ping | Opcode::Pong => unreachable!(),
            }
        }

        let mask = if masked {
            let mut m = [0u8; 4];
            read_exact_timeout(reader, &mut m, read_timeout).await?;
            Some(m)
        } else {
            None
        };

        // Read payload incrementally using a heap-allocated scratch chunk so
        // (a) a peer declaring a huge frame and then stalling cannot force a
        // 16 MiB upfront allocation, and (b) active WS task futures do not hold
        // a 64 KiB array on the async state machine across `.await`.
        let mut payload = Vec::with_capacity(payload_len.min(READ_CHUNK_BYTES));
        let mut remaining = payload_len;
        let mut chunk = if remaining > 0 {
            vec![0u8; remaining.min(READ_CHUNK_BYTES)]
        } else {
            Vec::new()
        };
        while remaining > 0 {
            let to_read = remaining.min(chunk.len());
            let n = tokio::time::timeout(read_timeout, reader.read(&mut chunk[..to_read]))
                .await
                .map_err(|_| WsError::Timeout)?
                .map_err(WsError::Io)?;
            if n == 0 {
                return Err(WsError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated WebSocket frame payload",
                )));
            }
            payload.extend_from_slice(&chunk[..n]);
            remaining -= n;
        }
        if let Some(m) = mask {
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= m[i % 4];
            }
        }

        match opcode {
            Opcode::Close | Opcode::Ping | Opcode::Pong => {
                // Control frames may be interleaved inside a fragmented message;
                // `state` stays intact for subsequent continuation frames.
                return Ok(Some(Frame { opcode, payload }));
            }
            Opcode::Continuation => {
                state.assembled.extend_from_slice(&payload);
                if fin {
                    let op = state.opcode.take().unwrap_or(Opcode::Text);
                    let assembled = std::mem::take(&mut state.assembled);
                    return Ok(Some(Frame {
                        opcode: op,
                        payload: assembled,
                    }));
                }
            }
            Opcode::Text | Opcode::Binary => {
                if fin {
                    return Ok(Some(Frame { opcode, payload }));
                }
                state.opcode = Some(opcode);
                state.assembled = payload;
            }
        }
    }
}

/// Read the next client-to-server WebSocket frame (RFC 6455 masking required),
/// preserving fragmented message assembly across interleaved control frames.
pub async fn read_client_frame<R: AsyncReadExt + Unpin>(
    reader: &mut R,
    state: &mut FragmentState,
    read_timeout: Duration,
) -> Result<Option<Frame>, WsError> {
    read_frame_inner(reader, state, true, read_timeout).await
}

/// Read the next server-to-client WebSocket frame (unmasked frames allowed),
/// preserving fragmented message assembly across interleaved control frames.
pub async fn read_server_frame<R: AsyncReadExt + Unpin>(
    reader: &mut R,
    state: &mut FragmentState,
    read_timeout: Duration,
) -> Result<Option<Frame>, WsError> {
    read_frame_inner(reader, state, false, read_timeout).await
}

/// Read the next masked client WebSocket frame from `reader` with
/// [`DEFAULT_READ_TIMEOUT`], returning `Ok(None)` on clean EOF.
///
/// For long-lived connections that may interleave control frames inside
/// fragmented messages or need exact RFC 6455 Close codes, prefer
/// [`read_client_frame`] with a persistent [`FragmentState`].
pub async fn read_frame<R: AsyncReadExt + Unpin>(reader: &mut R) -> std::io::Result<Option<Frame>> {
    let mut state = FragmentState::default();
    read_client_frame(reader, &mut state, DEFAULT_READ_TIMEOUT)
        .await
        .map_err(Into::into)
}

/// Write a single unmasked server-to-client WebSocket frame.
pub async fn write_frame<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    opcode: Opcode,
    payload: &[u8],
) -> std::io::Result<()> {
    let mut header = Vec::with_capacity(10);
    header.push(0x80 | opcode.as_u8());
    let len = payload.len();
    if len <= 125 {
        header.push(len as u8);
    } else if len <= u16::MAX as usize {
        header.push(126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    writer.write_all(&header).await?;
    writer.write_all(payload).await?;
    writer.flush().await
}

/// Write an RFC 6455 Close frame carrying a 2-byte status code and optional
/// UTF-8 reason (truncated to fit RFC 6455's 125-byte control payload limit).
pub async fn write_close<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    code: u16,
    reason: &str,
) -> std::io::Result<()> {
    let max_reason = MAX_CONTROL_PAYLOAD_BYTES - 2;
    let mut reason_len = reason.len().min(max_reason);
    while reason_len > 0 && !reason.is_char_boundary(reason_len) {
        reason_len -= 1;
    }
    let mut payload = Vec::with_capacity(2 + reason_len);
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(&reason.as_bytes()[..reason_len]);
    write_frame(writer, Opcode::Close, &payload).await
}

/// Write a UTF-8 JSON text frame.
pub async fn write_text<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    text: &str,
) -> std::io::Result<()> {
    write_frame(writer, Opcode::Text, text.as_bytes()).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_masked_frame(fin: bool, opcode: Opcode, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
        let mut wire = Vec::with_capacity(14 + payload.len());
        wire.push(if fin { 0x80 } else { 0x00 } | opcode.as_u8());
        let len = payload.len();
        if len <= 125 {
            wire.push(0x80 | (len as u8));
        } else if len <= u16::MAX as usize {
            wire.push(0x80 | 126);
            wire.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            wire.push(0x80 | 127);
            wire.extend_from_slice(&(len as u64).to_be_bytes());
        }
        wire.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            wire.push(b ^ mask[i % 4]);
        }
        wire
    }

    #[test]
    fn rfc_6455_handshake_accept_vector() {
        // Normative test vector from RFC 6455 Section 1.3.
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[tokio::test]
    async fn frame_roundtrip_server_unmasked_and_client_masked() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        write_text(&mut server, r#"{"type":"response.created"}"#)
            .await
            .unwrap();
        let mut client_state = FragmentState::default();
        let frame = read_server_frame(&mut client, &mut client_state, DEFAULT_READ_TIMEOUT)
            .await
            .unwrap()
            .expect("frame");
        assert_eq!(frame.opcode, Opcode::Text);
        assert_eq!(
            String::from_utf8(frame.payload).unwrap(),
            r#"{"type":"response.created"}"#
        );

        let payload = b"{\"type\":\"response.create\"}";
        let wire = encode_masked_frame(true, Opcode::Text, payload, [0x37, 0xfa, 0x21, 0x3d]);
        client.write_all(&wire).await.unwrap();
        let decoded = read_frame(&mut server).await.unwrap().expect("masked");
        assert_eq!(decoded.opcode, Opcode::Text);
        assert_eq!(decoded.payload, payload);
    }

    #[tokio::test]
    async fn unmasked_client_frame_rejected_with_close_1002() {
        let (mut client, mut server) = tokio::io::duplex(1024);
        // Unmasked text frame (FIN=1, opcode=1, MASK=0, len=5).
        let wire = [0x81u8, 0x05, b'h', b'e', b'l', b'l', b'o'];
        client.write_all(&wire).await.unwrap();

        let mut state = FragmentState::default();
        let err = read_client_frame(&mut server, &mut state, Duration::from_secs(1))
            .await
            .expect_err("unmasked client frame must fail");
        match err {
            WsError::Protocol { code, .. } => assert_eq!(code, CLOSE_PROTOCOL_ERROR),
            other => panic!("expected Close 1002 protocol error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn fragmented_message_preserved_across_interleaved_ping_and_pong() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let mask = [0x11, 0x22, 0x33, 0x44];
        // Fragment 1 (FIN=0, Text): "hello "
        client
            .write_all(&encode_masked_frame(false, Opcode::Text, b"hello ", mask))
            .await
            .unwrap();
        // Interleaved Ping (FIN=1, Ping): "keepalive"
        client
            .write_all(&encode_masked_frame(true, Opcode::Ping, b"keepalive", mask))
            .await
            .unwrap();
        // Interleaved Pong (FIN=1, Pong): ""
        client
            .write_all(&encode_masked_frame(true, Opcode::Pong, b"", mask))
            .await
            .unwrap();
        // Fragment 2 (FIN=1, Continuation): "world"
        client
            .write_all(&encode_masked_frame(
                true,
                Opcode::Continuation,
                b"world",
                mask,
            ))
            .await
            .unwrap();

        let mut state = FragmentState::default();
        let f1 = read_client_frame(&mut server, &mut state, Duration::from_secs(1))
            .await
            .unwrap()
            .expect("ping");
        assert_eq!(f1.opcode, Opcode::Ping);
        assert_eq!(f1.payload, b"keepalive");
        assert!(state.in_progress());
        assert_eq!(state.buffered_len(), 6);

        let f2 = read_client_frame(&mut server, &mut state, Duration::from_secs(1))
            .await
            .unwrap()
            .expect("pong");
        assert_eq!(f2.opcode, Opcode::Pong);
        assert!(state.in_progress());

        let f3 = read_client_frame(&mut server, &mut state, Duration::from_secs(1))
            .await
            .unwrap()
            .expect("reassembled text");
        assert_eq!(f3.opcode, Opcode::Text);
        assert_eq!(f3.payload, b"hello world");
        assert!(!state.in_progress());
    }

    #[tokio::test]
    async fn cumulative_continuation_overflow_rejected_with_close_1009_before_alloc() {
        let (mut client, mut server) = tokio::io::duplex(64 * 1024);
        let mask = [0xaa, 0xbb, 0xcc, 0xdd];
        // Seed FragmentState just below MAX_FRAME_BYTES so we don't have to push 16 MiB over duplex.
        let mut state = FragmentState {
            opcode: Some(Opcode::Text),
            assembled: vec![b'x'; MAX_FRAME_BYTES - 10],
        };
        // Continuation frame header declaring 11 bytes (cumulative = MAX_FRAME_BYTES + 1).
        // We write ONLY the header (not even the payload) to prove rejection happens BEFORE reading/allocating!
        let header_only = [0x80u8, 0x80u8 | 11u8, mask[0], mask[1], mask[2], mask[3]];
        client.write_all(&header_only).await.unwrap();

        let err = read_client_frame(&mut server, &mut state, Duration::from_secs(1))
            .await
            .expect_err("cumulative overflow must fail with 1009");
        match err {
            WsError::Protocol { code, .. } => assert_eq!(code, CLOSE_MESSAGE_TOO_BIG),
            other => panic!("expected Close 1009, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn read_frame_distinguishes_between_frame_idle_from_mid_frame_timeout() {
        // 1. Zero bytes consumed between frames -> IdleTimeout (stream stays aligned).
        let (mut client, mut server) = tokio::io::duplex(1024);
        let mut state = FragmentState::default();
        let err = read_client_frame(&mut server, &mut state, Duration::from_millis(30))
            .await
            .expect_err("idle stream must return IdleTimeout");
        assert!(matches!(err, WsError::IdleTimeout));

        // Subsequent masked frame still decodes cleanly after IdleTimeout.
        let wire = encode_masked_frame(true, Opcode::Ping, b"ok", [1, 2, 3, 4]);
        client.write_all(&wire).await.unwrap();
        let frame = read_client_frame(&mut server, &mut state, Duration::from_secs(1))
            .await
            .unwrap()
            .expect("ping after idle timeout");
        assert_eq!(frame.opcode, Opcode::Ping);
        assert_eq!(frame.payload, b"ok");

        // 2. Partial frame header followed by stall -> mid-frame Timeout.
        client.write_all(&[0x81]).await.unwrap();
        let err = read_client_frame(&mut server, &mut state, Duration::from_millis(30))
            .await
            .expect_err("mid-frame stall must return Timeout");
        assert!(matches!(err, WsError::Timeout));
    }

    #[tokio::test]
    async fn write_close_encodes_status_code_and_reason() {
        let (mut client, mut server) = tokio::io::duplex(1024);
        write_close(&mut server, CLOSE_MESSAGE_TOO_BIG, "too big")
            .await
            .unwrap();
        let mut state = FragmentState::default();
        let frame = read_server_frame(&mut client, &mut state, Duration::from_secs(1))
            .await
            .unwrap()
            .expect("close frame");
        assert_eq!(frame.opcode, Opcode::Close);
        assert_eq!(
            u16::from_be_bytes([frame.payload[0], frame.payload[1]]),
            CLOSE_MESSAGE_TOO_BIG
        );
        assert_eq!(&frame.payload[2..], b"too big");
    }
}
