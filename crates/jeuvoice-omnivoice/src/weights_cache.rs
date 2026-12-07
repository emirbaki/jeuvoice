//! The weight cache file format: the header, the size checks and the temp-file cleanup.
//!
//! The cache is app-owned, but a damaged file must never make the reader allocate more than
//! the file holds. [`read_meta`] checks every tensor against the file length and its own
//! shape before the caller allocates. [`CacheWriter`] removes its temp file unless `finish`
//! renamed it.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The first four bytes of a cache file.
pub(crate) const MAGIC: &[u8; 4] = b"JVW2";
/// The cache format this build writes and reads.
pub(crate) const VERSION: u32 = 1;

/// The most tensors one cache file may name. The model has about 400.
const MAX_TENSORS: usize = 4096;
/// The longest tensor name or key the format accepts.
const MAX_NAME: usize = 1024;
/// The most dimensions one tensor may have.
const MAX_DIMS: usize = 8;

/// The element type of one cached tensor. The file stores it as one byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CacheDtype {
    F16,
    F32,
    I8,
}

impl CacheDtype {
    pub(crate) fn bytes(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::I8 => 1,
            Self::F32 => 4,
        }
    }

    fn from_byte(b: u8) -> Self {
        match b {
            1 => Self::F16,
            2 => Self::I8,
            _ => Self::F32,
        }
    }

    fn to_byte(self) -> u8 {
        match self {
            Self::F16 => 1,
            Self::I8 => 2,
            Self::F32 => 0,
        }
    }
}

/// One tensor in a cache file.
#[derive(Debug)]
#[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
pub(crate) struct CacheMeta {
    pub name: String,
    pub dtype: CacheDtype,
    pub shape: Vec<usize>,
    pub bytes: u64,
    /// Where the tensor data starts in the file.
    pub data_pos: u64,
}

fn cache_error(why: impl std::fmt::Display) -> String {
    format!("the weight cache does not read: {why}")
}

/// Read the header and every tensor's metadata, checking each size against the file.
///
/// On return the reader sits after the last tensor's metadata; the caller seeks to each
/// `data_pos` to read the data. A bad header, a count over [`MAX_TENSORS`], a shape that does
/// not match its byte count, or a tensor that runs past the file is refused before any
/// allocation sized by the header.
pub(crate) fn read_meta(reader: &mut (impl Read + Seek), file_len: u64, key: &str) -> Result<Vec<CacheMeta>, String> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).map_err(cache_error)?;
    if &magic != MAGIC {
        return Err("the weight cache has no known magic".into());
    }
    if read_u32(reader)? != VERSION {
        return Err("the weight cache has another version".into());
    }
    let key_len = read_u32(reader)? as usize;
    if key_len > MAX_NAME {
        return Err("the weight cache has an impossible key length".into());
    }
    let mut got_key = vec![0u8; key_len];
    reader.read_exact(&mut got_key).map_err(cache_error)?;
    if got_key != key.as_bytes() {
        return Err("the weight cache belongs to another model".into());
    }
    let count = read_u32(reader)? as usize;
    if count > MAX_TENSORS {
        return Err(format!("the weight cache names {count} tensors, more than {MAX_TENSORS}"));
    }
    let mut meta = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = read_u32(reader)? as usize;
        if name_len > MAX_NAME {
            return Err("the weight cache has an impossible tensor name".into());
        }
        let mut name = vec![0u8; name_len];
        reader.read_exact(&mut name).map_err(cache_error)?;
        let mut head = [0u8; 2];
        reader.read_exact(&mut head).map_err(cache_error)?;
        let dtype = CacheDtype::from_byte(head[0]);
        let ndim = head[1] as usize;
        if ndim > MAX_DIMS {
            return Err("the weight cache has an impossible tensor rank".into());
        }
        let mut shape = Vec::with_capacity(ndim);
        let mut elems: u64 = 1;
        for _ in 0..ndim {
            let d = read_u32(reader)? as usize;
            shape.push(d);
            elems = elems.checked_mul(d as u64).ok_or("the weight cache has an impossible tensor shape")?;
        }
        let bytes = read_u64(reader)?;
        let data_pos = reader.stream_position().map_err(cache_error)?;
        if bytes % dtype.bytes() != 0 {
            return Err("the weight cache has a tensor that is not whole elements".into());
        }
        if elems.checked_mul(dtype.bytes()) != Some(bytes) {
            return Err("the weight cache tensor size does not match its shape".into());
        }
        let end = data_pos.checked_add(bytes).ok_or("the weight cache tensor runs past the file")?;
        if end > file_len {
            return Err("the weight cache tensor runs past the file".into());
        }
        meta.push(CacheMeta { name: String::from_utf8_lossy(&name).into_owned(), dtype, shape, bytes, data_pos });
        reader.seek(SeekFrom::Start(end)).map_err(cache_error)?;
    }
    Ok(meta)
}

/// Write the prepared weights into a cache file while the load uploads them.
pub(crate) struct CacheWriter {
    file: Option<BufWriter<File>>,
    tmp: PathBuf,
    final_path: PathBuf,
    done: bool,
}

impl CacheWriter {
    pub(crate) fn create(dir: &Path, key: &str, count: usize) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(cache_error)?;
        let final_path = dir.join(format!("merged-{key}.f16"));
        let tmp = dir.join(format!("merged-{key}.tmp"));
        let file = File::create(&tmp).map_err(cache_error)?;
        let mut writer = Self { file: Some(BufWriter::new(file)), tmp, final_path, done: false };
        let file = writer.file.as_mut().expect("the cache file is open");
        file.write_all(MAGIC).map_err(cache_error)?;
        write_u32(file, VERSION)?;
        write_u32(file, key.len() as u32)?;
        file.write_all(key.as_bytes()).map_err(cache_error)?;
        write_u32(file, count as u32)?;
        Ok(writer)
    }

    pub(crate) fn entry(&mut self, name: &str, dtype: CacheDtype, shape: &[usize], bytes: &[u8]) -> Result<(), String> {
        let file = self.file.as_mut().expect("the cache file is open");
        write_u32(file, name.len() as u32)?;
        file.write_all(name.as_bytes()).map_err(cache_error)?;
        file.write_all(&[dtype.to_byte(), shape.len() as u8]).map_err(cache_error)?;
        for &d in shape {
            write_u32(file, d as u32)?;
        }
        write_u64(file, bytes.len() as u64)?;
        file.write_all(bytes).map_err(cache_error)?;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<PathBuf, String> {
        let mut file = self.file.take().expect("the cache file is open");
        file.flush().map_err(cache_error)?;
        file.get_ref().sync_all().map_err(cache_error)?;
        drop(file);
        std::fs::rename(&self.tmp, &self.final_path).map_err(cache_error)?;
        self.done = true;
        Ok(self.final_path.clone())
    }
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        // A failed write must not leave a partial temp file on disk. After `finish` renamed
        // it, the temp name is gone and this remove does nothing.
        if !self.done {
            drop(self.file.take());
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(cache_error)
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(cache_error)
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(cache_error)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(cache_error)?;
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A header that names one huge tensor in a file far too small for it.
    fn corrupt_cache() -> Vec<u8> {
        let key = "abc";
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(key.len() as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // one tensor
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"main");
        out.extend_from_slice(&[1, 2]); // f16, two dimensions
        out.extend_from_slice(&1_000_000u32.to_le_bytes());
        out.extend_from_slice(&1_000_000u32.to_le_bytes());
        out.extend_from_slice(&4_000_000_000_000u64.to_le_bytes());
        out
    }

    #[test]
    fn a_corrupt_header_is_refused_before_it_allocates() {
        let bytes = corrupt_cache();
        let len = bytes.len() as u64;
        let err = read_meta(&mut Cursor::new(bytes), len, "abc").unwrap_err();
        assert!(err.contains("does not match its shape") || err.contains("past the file"), "{err}");
    }

    #[test]
    fn a_tensor_count_over_the_cap_is_refused() {
        let key = "abc";
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(key.len() as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(&(MAX_TENSORS as u32 + 1).to_le_bytes());
        let len = out.len() as u64;
        let err = read_meta(&mut Cursor::new(out), len, "abc").unwrap_err();
        assert!(err.contains("more than"), "{err}");
    }

    #[test]
    fn a_failed_write_removes_the_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let tmp = dir.path().join("merged-key.tmp");
        {
            let mut writer = CacheWriter::create(dir.path(), "key", 1).unwrap();
            writer.entry("main", CacheDtype::F16, &[2], &[0u8; 4]).unwrap();
            assert!(tmp.is_file(), "the temp file exists while the writer lives");
            // No `finish`: the writer drops as after a failed upload.
        }
        assert!(!tmp.is_file(), "the temp file is removed");
        assert!(!dir.path().join("merged-key.f16").exists(), "no final file was written");
    }

    #[test]
    fn a_finished_write_keeps_only_the_final_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = CacheWriter::create(dir.path(), "key", 1).unwrap();
        writer.entry("main", CacheDtype::F16, &[2], &[0u8; 4]).unwrap();
        let path = writer.finish().unwrap();
        assert!(path.is_file());
        assert!(!dir.path().join("merged-key.tmp").exists());
        let bytes = std::fs::read(&path).unwrap();
        let len = bytes.len() as u64;
        let meta = read_meta(&mut Cursor::new(bytes), len, "key").unwrap();
        assert_eq!(meta.len(), 1);
        assert_eq!(meta[0].name, "main");
        assert_eq!(meta[0].bytes, 4);
    }
}
