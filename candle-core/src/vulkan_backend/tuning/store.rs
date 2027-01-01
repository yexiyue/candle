//! Content-addressed operator plans. Only the coordinator supplies plan keys
//! and implementation identifiers. There is no active-plan pointer here.
use crate::Result;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;

const DIRECTORY: &str = "vulkan-tuning-v1";
const MAX_BYTES: usize = 256 * 1024;

// Stable FNV-1a 128, as in the Vulkan shader cache. This detects stale or
// damaged cache contents, not malicious substitution by a local writer.
fn digest(bytes: &[u8]) -> String {
    let mut hash = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128;
    for &byte in bytes {
        hash = (hash ^ u128::from(byte)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }
    format!("{hash:032x}")
}

fn header(profile: &str) -> Result<String> {
    if profile.trim().is_empty() {
        crate::bail!("vulkan: missing tuning profile")
    }
    Ok(format!("{DIRECTORY}\t{}\n", digest(profile.as_bytes())))
}

// Persist compact identifiers only. No free-form labels, paths or multiline data.
fn valid_field(field: &str) -> bool {
    !field.is_empty()
        && field.len() <= 512
        && field
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:=".contains(&b))
}

fn encode(profile: &str, entries: &BTreeMap<String, String>) -> Result<String> {
    let mut data = header(profile)?;
    for (key, value) in entries {
        if !valid_field(key) || !valid_field(value) {
            crate::bail!("vulkan: invalid tuning plan metadata")
        }
        if data.len() + key.len() + value.len() + 2 > MAX_BYTES {
            crate::bail!("vulkan: tuning snapshot too large")
        }
        data.push_str(key);
        data.push('\t');
        data.push_str(value);
        data.push('\n');
    }
    Ok(data)
}

fn read(path: &Path) -> Result<String> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.len() > MAX_BYTES as u64 {
        crate::bail!("vulkan: invalid tuning snapshot file")
    }
    let mut data = String::new();
    File::open(path)?
        .take(MAX_BYTES as u64 + 1)
        .read_to_string(&mut data)?;
    if data.len() > MAX_BYTES {
        crate::bail!("vulkan: tuning snapshot too large")
    }
    Ok(data)
}

pub(super) fn load(root: &Path, profile: &str, id: &str) -> Result<BTreeMap<String, String>> {
    if id.len() != 32
        || !id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        crate::bail!("vulkan: invalid tuning snapshot id")
    }
    let dir = root.join(DIRECTORY);
    if !fs::symlink_metadata(&dir)?.is_dir() {
        crate::bail!("vulkan: invalid tuning directory")
    }
    let data = read(&dir.join(id))?;
    if digest(data.as_bytes()) != id || !data.ends_with('\n') {
        crate::bail!("vulkan: damaged tuning snapshot")
    }
    let Some(body) = data.strip_prefix(&header(profile)?) else {
        crate::bail!("vulkan: incompatible tuning profile or version")
    };
    let mut entries = BTreeMap::<String, String>::new();
    for line in body.split_terminator('\n') {
        let Some((key, value)) = line.split_once('\t') else {
            crate::bail!("vulkan: incomplete tuning entry")
        };
        if !valid_field(key)
            || !valid_field(value)
            || entries
                .last_key_value()
                .is_some_and(|(prev, _)| prev.as_str() >= key)
        {
            crate::bail!("vulkan: invalid or unordered tuning entry")
        }
        entries.insert(key.to_owned(), value.to_owned());
    }
    Ok(entries)
}

pub(super) fn save(
    root: &Path,
    profile: &str,
    entries: &BTreeMap<String, String>,
) -> Result<String> {
    let data = encode(profile, entries)?;
    let id = digest(data.as_bytes());
    let dir = root.join(DIRECTORY);
    fs::create_dir_all(&dir)?;
    let metadata = fs::symlink_metadata(&dir)?;
    if !metadata.is_dir() || metadata.permissions().readonly() {
        crate::bail!("vulkan: tuning directory unavailable for writing")
    }
    let path = dir.join(&id);
    // Keep calibration independent of the caller's thread-local sampling RNG.
    use rand::TryRngCore;
    let nonce = rand::rngs::OsRng
        .try_next_u64()
        .map_err(crate::Error::wrap)?;
    let temp = dir.join(format!(".{nonce:016x}.tmp"));
    let mut file = File::create_new(&temp)?;
    let result = (|| -> Result<()> {
        file.write_all(data.as_bytes())?;
        file.sync_all()?;
        drop(file);
        if read(&temp)? != data {
            crate::bail!("vulkan: tuning snapshot write verification failed")
        }
        // Atomic create-if-absent across processes. A rename could replace an
        // unknown file on Unix. Fail closed if the filesystem lacks hard links.
        match fs::hard_link(&temp, &path) {
            Ok(()) => (),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                if read(&path)? != data {
                    crate::bail!("vulkan: conflicting tuning snapshot")
                }
            }
            Err(e) => return Err(e.into()),
        }
        #[cfg(unix)]
        File::open(&dir)?.sync_all()?;
        Ok(())
    })();
    let _ = fs::remove_file(temp);
    result?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct Cache(PathBuf);

    impl Cache {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("candle-tuning-{:032x}", rand::random::<u128>()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Cache {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn plan(kernel: &str) -> BTreeMap<String, String> {
        BTreeMap::from([
            ("gemm:bf16:rows=8".into(), kernel.into()),
            ("gemv:q8:rows=1".into(), "shuffle".into()),
        ])
    }

    const PROFILE: &str = "device-uuid:driver-1:features-v2:memory-v1:ops-v3";

    #[test]
    fn identity_binds_profile_and_canonical_plan_only() -> Result<()> {
        let cache = Cache::new();
        let root = &cache.0;
        let entries = plan("tiled");
        let id = save(root, PROFILE, &entries)?;
        assert_eq!(load(root, PROFILE, &id)?, entries);
        assert_eq!(save(root, PROFILE, &entries)?, id);
        assert_ne!(save(root, PROFILE, &plan("cooperative"))?, id);
        let upgraded = PROFILE.replace("driver-1", "driver-2");
        assert!(load(root, &upgraded, &id).is_err());
        assert_ne!(save(root, &upgraded, &entries)?, id);
        let data = read(&root.join(DIRECTORY).join(&id))?;
        assert!(!data.contains("device-uuid"));
        assert_eq!(
            data,
            format!(
                "{}gemm:bf16:rows=8\ttiled\ngemv:q8:rows=1\tshuffle\n",
                header(PROFILE)?
            )
        );
        Ok(())
    }

    #[test]
    fn a_miss_is_read_only_and_an_empty_plan_is_profile_bound() -> Result<()> {
        let cache = Cache::new();
        let root = &cache.0;
        let entries = BTreeMap::new();
        let id = digest(encode(PROFILE, &entries)?.as_bytes());
        assert!(load(root, PROFILE, &id).is_err());
        assert!(!root.join(DIRECTORY).exists());
        assert_eq!(save(root, PROFILE, &entries)?, id);
        assert_eq!(load(root, PROFILE, &id)?, entries);
        assert!(load(root, "other-device", &id).is_err());
        Ok(())
    }

    #[test]
    fn incomplete_or_damaged_files_cannot_replace_a_valid_plan() -> Result<()> {
        let cache = Cache::new();
        let root = &cache.0;
        let old = plan("tiled");
        let old_id = save(root, PROFILE, &old)?;
        let dir = root.join(DIRECTORY);
        let new = plan("cooperative");
        let data = encode(PROFILE, &new)?;
        let id = digest(data.as_bytes());
        fs::write(dir.join(".abandoned.tmp"), &data[..20])?;
        fs::write(root.join("pipeline.bin"), &data)?;
        assert!(load(root, PROFILE, &id).is_err());
        let target = dir.join(&id);
        fs::write(&target, encode(PROFILE, &old)?)?;
        assert!(load(root, PROFILE, &id).is_err());
        fs::write(&target, "unknown format\n")?;
        assert!(load(root, PROFILE, &id).is_err());
        assert!(save(root, PROFILE, &new).is_err());
        assert_eq!(read(&target)?, "unknown format\n");
        assert_eq!(load(root, PROFILE, &old_id)?, old);
        Ok(())
    }

    #[test]
    fn malformed_records_fail_even_with_matching_digests() -> Result<()> {
        let cache = Cache::new();
        let root = &cache.0;
        let dir = root.join(DIRECTORY);
        fs::create_dir(&dir)?;
        let h = header(PROFILE)?;
        for data in [
            h.replace("v1", "v0"),
            format!("{h}a\tb"),
            format!("{h}a\tb\na\tc\n"),
            format!("{h}b\tc\na\tb\n"),
            format!("{h}a\t\n"),
            format!("{h}a\tb\tc\n"),
            format!("{h}a\t{}\n", "x".repeat(MAX_BYTES)),
        ] {
            let id = digest(data.as_bytes());
            fs::write(dir.join(&id), data)?;
            assert!(load(root, PROFILE, &id).is_err());
        }
        assert!(save(root, "", &plan("tiled")).is_err());
        assert!(save(root, PROFILE, &plan("tiled\nextra\trow")).is_err());
        assert!(save(root, PROFILE, &plan("private text")).is_err());
        assert!(save(root, PROFILE, &plan("/tmp/audio.wav")).is_err());
        assert!(load(root, PROFILE, "../pipeline.bin").is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn read_only_cache_still_loads_existing_snapshots() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let cache = Cache::new();
        let root = &cache.0;
        let entries = plan("tiled");
        let id = save(root, PROFILE, &entries)?;
        let dir = root.join(DIRECTORY);
        let original = fs::metadata(&dir)?.permissions();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555))?;
        let loaded = load(root, PROFILE, &id);
        let saved = save(root, PROFILE, &plan("cooperative"));
        fs::set_permissions(&dir, original)?;
        assert_eq!(loaded?, entries);
        assert!(saved.is_err());
        Ok(())
    }

    #[test]
    fn concurrent_writers_publish_only_complete_distinct_generations() -> Result<()> {
        let cache = Cache::new();
        let root = &cache.0;
        let start = std::sync::Barrier::new(4);
        let ids = std::thread::scope(|scope| {
            let writers = ["a", "b", "a", "b"].map(|kernel| {
                let start = &start;
                scope.spawn(move || {
                    let entries = plan(kernel);
                    start.wait();
                    let id = save(root, PROFILE, &entries).unwrap();
                    assert_eq!(load(root, PROFILE, &id).unwrap(), entries);
                    id
                })
            });
            writers.map(|t| t.join().unwrap())
        });
        assert_eq!(ids[0], ids[2]);
        assert_eq!(ids[1], ids[3]);
        assert_ne!(ids[0], ids[1]);
        assert_eq!(fs::read_dir(root.join(DIRECTORY))?.count(), 2);
        Ok(())
    }
}
