//! Activation transport for pipeline-parallel inference.
//!
//! Transfers intermediate hidden states between pipeline shards using
//! length-prefixed messages over the existing TCP transport layer.

use crate::error::{DistributedError, DistributedResult};
use crate::transport::{TransportReceiver, TransportSender};

/// Wire format for activation tensors sent between pipeline stages.
///
/// Layout:
/// - 8 bytes: nonce (u64 hash of request ID for routing)
/// - 4 bytes: layer_id (u32, the layer index that produced this activation)
/// - 4 bytes: ndim (u32, number of shape dimensions)
/// - ndim * 4 bytes: shape dimensions (u32 each)
/// - 1 byte: dtype tag (0=f16, 1=f32, 2=bf16, 3=u32)
/// - N bytes: tensor data
#[derive(Debug, Clone)]
pub struct ActivationMessage {
    /// Request nonce for routing multi-request pipelines.
    pub nonce: u64,
    /// The layer index that produced this activation.
    pub layer_id: u32,
    /// Tensor shape.
    pub shape: Vec<u32>,
    /// Data type tag.
    pub dtype: DtypeTag,
    /// Raw tensor data bytes.
    pub data: Vec<u8>,
}

/// Data type tag for wire format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum DtypeTag {
    Float16 = 0,
    Float32 = 1,
    BFloat16 = 2,
    Uint32 = 3,
}

impl DtypeTag {
    /// Bytes per element for this dtype.
    pub fn element_size(self) -> usize {
        match self {
            Self::Float16 | Self::BFloat16 => 2,
            Self::Float32 | Self::Uint32 => 4,
        }
    }

    pub fn from_u8(v: u8) -> DistributedResult<Self> {
        match v {
            0 => Ok(Self::Float16),
            1 => Ok(Self::Float32),
            2 => Ok(Self::BFloat16),
            3 => Ok(Self::Uint32),
            _ => Err(DistributedError::Protocol(format!(
                "unknown dtype tag: {v}"
            ))),
        }
    }
}

impl ActivationMessage {
    /// Total number of elements in the tensor.
    pub fn num_elements(&self) -> usize {
        self.checked_num_elements().unwrap_or(usize::MAX)
    }

    fn checked_num_elements(&self) -> DistributedResult<usize> {
        self.shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d as usize).ok_or_else(|| {
                DistributedError::Protocol("activation tensor element count overflow".into())
            })
        })
    }

    fn expected_data_len(&self) -> DistributedResult<usize> {
        self.checked_num_elements()?
            .checked_mul(self.dtype.element_size())
            .ok_or_else(|| {
                DistributedError::Protocol("activation tensor byte length overflow".into())
            })
    }

    /// The payload converted to dtype `to` (exact when widening), for a stage
    /// that computes in a different dtype from the one on the wire.
    pub fn into_dtype(self, to: DtypeTag) -> DistributedResult<Vec<u8>> {
        crate::activation_codec::decode(&self.data, self.dtype, to)
    }

    /// Validate that tensor metadata agrees with the payload length.
    pub fn validate_payload(&self) -> DistributedResult<()> {
        // `u32::MAX` is the pipeline result sentinel. The current result
        // channel can carry a sampled token (`u32`) rather than a tensor in
        // `dtype`, so keep this legacy control message exempt.
        if self.layer_id == u32::MAX {
            return Ok(());
        }

        let expected = self.expected_data_len()?;
        if self.data.len() != expected {
            return Err(DistributedError::Protocol(format!(
                "activation payload length mismatch for shape {:?} {:?}: expected {} bytes, got {}",
                self.shape,
                self.dtype,
                expected,
                self.data.len()
            )));
        }
        Ok(())
    }

    /// Serialize to wire format (without length prefix — transport layer adds its own).
    pub fn serialize(&self) -> Vec<u8> {
        let header_size = 8 + 4 + 4 + self.shape.len() * 4 + 1;
        let total = header_size + self.data.len();
        let mut buf = Vec::with_capacity(total);

        // Nonce
        buf.extend_from_slice(&self.nonce.to_le_bytes());
        // Layer ID
        buf.extend_from_slice(&self.layer_id.to_le_bytes());
        // Ndim
        let ndim = self.shape.len() as u32;
        buf.extend_from_slice(&ndim.to_le_bytes());
        // Shape
        for &d in &self.shape {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        // Dtype tag
        buf.push(self.dtype as u8);
        // Data
        buf.extend_from_slice(&self.data);

        buf
    }

    /// Deserialize from wire format (excluding the 4-byte length prefix).
    pub fn deserialize(buf: &[u8]) -> DistributedResult<Self> {
        if buf.len() < 17 {
            return Err(DistributedError::Protocol(
                "activation message too short".into(),
            ));
        }

        let mut offset = 0;

        let nonce = u64::from_le_bytes(
            buf.get(offset..offset + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    DistributedError::Protocol("activation message truncated at nonce".into())
                })?,
        );
        offset += 8;

        let layer_id = u32::from_le_bytes(
            buf.get(offset..offset + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    DistributedError::Protocol("activation message truncated at layer_id".into())
                })?,
        );
        offset += 4;

        let ndim = u32::from_le_bytes(
            buf.get(offset..offset + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    DistributedError::Protocol("activation message truncated at ndim".into())
                })?,
        ) as usize;
        offset += 4;

        if buf.len() < offset + ndim * 4 + 1 {
            return Err(DistributedError::Protocol(
                "activation message truncated at shape".into(),
            ));
        }

        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(u32::from_le_bytes(
                buf.get(offset..offset + 4)
                    .and_then(|s| s.try_into().ok())
                    .ok_or_else(|| {
                        DistributedError::Protocol("activation message truncated at shape".into())
                    })?,
            ));
            offset += 4;
        }

        let dtype = DtypeTag::from_u8(buf[offset])?;
        offset += 1;

        let data = buf[offset..].to_vec();

        let msg = Self {
            nonce,
            layer_id,
            shape,
            dtype,
            data,
        };
        msg.validate_payload()?;
        Ok(msg)
    }
}

/// Send an activation message over the transport.
pub async fn send_activation(
    sender: &mut TransportSender,
    msg: &ActivationMessage,
) -> DistributedResult<()> {
    msg.validate_payload()?;
    let bytes = msg.serialize();
    sender
        .send(&bytes)
        .await
        .map_err(|e| DistributedError::Protocol(format!("send activation failed: {e}")))?;
    Ok(())
}

/// Receive an activation message from the transport.
///
/// Uses `recv_vec` which reads the length-prefixed framing and allocates
/// the buffer dynamically (activation messages have variable size).
pub async fn recv_activation(
    receiver: &mut TransportReceiver,
) -> DistributedResult<ActivationMessage> {
    let body = receiver
        .recv_vec()
        .await
        .map_err(|e| DistributedError::Protocol(format!("recv activation failed: {e}")))?;

    ActivationMessage::deserialize(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_serialization() {
        let msg = ActivationMessage {
            nonce: 0xDEAD_BEEF_CAFE_BABE,
            layer_id: 15,
            shape: vec![1, 512, 4096],
            dtype: DtypeTag::Float16,
            data: vec![0u8; 512 * 4096 * 2],
        };

        let bytes = msg.serialize();
        // No length prefix — transport layer handles framing
        let deserialized = ActivationMessage::deserialize(&bytes).unwrap();

        assert_eq!(deserialized.nonce, msg.nonce);
        assert_eq!(deserialized.layer_id, msg.layer_id);
        assert_eq!(deserialized.shape, msg.shape);
        assert_eq!(deserialized.dtype, msg.dtype);
        assert_eq!(deserialized.data.len(), msg.data.len());
    }

    #[test]
    fn rejects_shape_data_len_mismatch() {
        let msg = ActivationMessage {
            nonce: 1,
            layer_id: 0,
            shape: vec![2, 2],
            dtype: DtypeTag::Float32,
            data: vec![0u8; 4],
        };

        let bytes = msg.serialize();
        let err = ActivationMessage::deserialize(&bytes).unwrap_err();
        assert!(matches!(err, DistributedError::Protocol(_)));
    }

    #[test]
    fn result_sentinel_allows_token_payload() {
        let msg = ActivationMessage {
            nonce: 1,
            layer_id: u32::MAX,
            shape: vec![1],
            dtype: DtypeTag::Float16,
            data: 17u32.to_le_bytes().to_vec(),
        };

        ActivationMessage::deserialize(&msg.serialize()).unwrap();
    }

    #[test]
    fn uint32_dtype_tag_roundtrip_and_byte_size() {
        assert_eq!(DtypeTag::Uint32 as u8, 3);
        assert_eq!(DtypeTag::from_u8(3).unwrap(), DtypeTag::Uint32);
        assert_eq!(DtypeTag::Uint32.element_size(), 4);

        let tokens: [u32; 3] = [1, 42, 128_256];
        let data: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let msg = ActivationMessage {
            nonce: 7,
            layer_id: 0,
            shape: vec![1, 3],
            dtype: DtypeTag::Uint32,
            data: data.clone(),
        };

        let bytes = msg.serialize();
        let roundtripped = ActivationMessage::deserialize(&bytes).unwrap();
        assert_eq!(roundtripped.dtype, DtypeTag::Uint32);
        assert_eq!(roundtripped.shape, vec![1, 3]);
        assert_eq!(roundtripped.data, data);

        // Wrong byte length for Uint32 must be rejected.
        let bad = ActivationMessage {
            nonce: 7,
            layer_id: 0,
            shape: vec![1, 3],
            dtype: DtypeTag::Uint32,
            data: vec![0u8; 6],
        };
        assert!(matches!(
            ActivationMessage::deserialize(&bad.serialize()).unwrap_err(),
            DistributedError::Protocol(_)
        ));
    }
}
