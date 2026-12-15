//! Pure-Rust RFC 6455 WebSocket handshake and frame transport (no `unsafe`, no
//! external WebSocket crate dependencies).

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use base64::Engine as _;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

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

/// Read the next WebSocket frame from `reader`, assembling fragmented text/binary
/// messages and returning `Ok(None)` on clean EOF.
pub async fn read_frame<R: AsyncReadExt + Unpin>(reader: &mut R) -> std::io::Result<Option<Frame>> {
    let mut assembled = Vec::new();
    let mut message_opcode = None;

    loop {
        let mut head = [0u8; 2];
        if let Err(err) = reader.read_exact(&mut head).await {
            if err.kind() == std::io::ErrorKind::UnexpectedEof && message_opcode.is_none() {
                return Ok(None);
            }
            return Err(err);
        }

        let fin = (head[0] & 0x80) != 0;
        let opcode = Opcode::from_u8(head[0]).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid WebSocket opcode")
        })?;
        let masked = (head[1] & 0x80) != 0;
        let len7 = (head[1] & 0x7f) as usize;
        let payload_len = match len7 {
            0..=125 => len7,
            126 => {
                let mut ext = [0u8; 2];
                reader.read_exact(&mut ext).await?;
                u16::from_be_bytes(ext) as usize
            }
            _ => {
                let mut ext = [0u8; 8];
                reader.read_exact(&mut ext).await?;
                usize::try_from(u64::from_be_bytes(ext)).map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "frame too large")
                })?
            }
        };
        if payload_len > MAX_FRAME_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "WebSocket frame exceeds 16 MiB cap",
            ));
        }

        let mask = if masked {
            let mut m = [0u8; 4];
            reader.read_exact(&mut m).await?;
            Some(m)
        } else {
            None
        };

        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload).await?;
        if let Some(m) = mask {
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= m[i % 4];
            }
        }

        match opcode {
            Opcode::Close | Opcode::Ping | Opcode::Pong => {
                return Ok(Some(Frame { opcode, payload }));
            }
            Opcode::Continuation => {
                assembled.extend_from_slice(&payload);
                if fin {
                    let op = message_opcode.unwrap_or(Opcode::Text);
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
                message_opcode = Some(opcode);
                assembled.extend_from_slice(&payload);
            }
        }
    }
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

    #[test]
    fn rfc_6455_handshake_accept_vector() {
        // Normative test vector from RFC 6455 Section 1.3.
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[tokio::test]
    async fn frame_roundtrip_masked_and_unmasked() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        write_text(&mut server, r#"{"type":"response.created"}"#)
            .await
            .unwrap();
        let frame = read_frame(&mut client).await.unwrap().expect("frame");
        assert_eq!(frame.opcode, Opcode::Text);
        assert_eq!(
            String::from_utf8(frame.payload).unwrap(),
            r#"{"type":"response.created"}"#
        );

        // Simulated masked client frame.
        let payload = b"{\"type\":\"response.create\"}";
        let mask = [0x37u8, 0xfa, 0x21, 0x3d];
        let mut wire = vec![0x81u8, 0x80u8 | (payload.len() as u8)];
        wire.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            wire.push(b ^ mask[i % 4]);
        }
        client.write_all(&wire).await.unwrap();
        let decoded = read_frame(&mut server).await.unwrap().expect("masked");
        assert_eq!(decoded.opcode, Opcode::Text);
        assert_eq!(decoded.payload, payload);
    }
}
