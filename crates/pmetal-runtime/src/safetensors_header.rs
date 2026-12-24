//! Header-only checkpoint I/O for disk-backed tensors and layer streaming.

use safetensors::tensor::Metadata;
use std::fs::File;
use std::io::{self, Read, Seek};

/// Read and validate a shard header without mapping or reading tensor data.
/// Returns the data section's starting offset and the metadata whose offsets
/// are relative to it. Leaves the file positioned at the first payload byte.
pub fn read(file: &mut File) -> io::Result<(u64, Metadata)> {
    let file_len = file.metadata()?.len();
    file.rewind()?;
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let len = u64::from_le_bytes(prefix);
    if len == 0 || len > 100_000_000 || len > file_len.saturating_sub(8) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid safetensors header length {len}"),
        ));
    }
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    // Metadata::deserialize validates contiguous extents, shape products, and
    // dtype sizes. As with SafeTensors::read_metadata, check the file length too.
    let metadata: Metadata = serde_json::from_slice(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let start = 8 + len;
    if file_len - start != metadata.data_len() as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "safetensors payload length does not match header",
        ));
    }
    Ok((start, metadata))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn rejects_wrong_shape_and_truncated_or_trailing_data() {
        for (end, actual) in [(4, 4), (8, 7), (8, 9)] {
            let json =
                serde_json::json!({"w":{"dtype":"F32","shape":[1,2],"data_offsets":[0,end]}})
                    .to_string();
            let mut file = tempfile::tempfile().unwrap();
            file.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
            file.write_all(json.as_bytes()).unwrap();
            file.write_all(&vec![0; actual]).unwrap();
            assert_eq!(
                read(&mut file).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }
}
