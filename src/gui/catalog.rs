//! A lossless edit of the daemon's text file. Keep disabled entries as
//! comments so their position and original path survive a round trip.
use std::collections::HashMap;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use tempfile::NamedTempFile;
use walkdir::WalkDir;

use crate::playlist::Source;

const OFF: &str = "# prism-bg disabled: ";

pub struct Item {
    pub source: Source,
    pub enabled: bool,
    pub saved: bool,
    pub missing: bool,
}

pub struct Catalog {
    pub list: PathBuf,
    pub items: Vec<Item>,
    original: Option<String>,
    // Index of the corresponding item for every input line, including
    // repeated entries. None means a blank line or an ordinary comment.
    lines: Vec<Option<usize>>,
}

fn read(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

fn supported(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "avif" | "jxl" | "jxr" | "wdp" | "hdp" | "exr" | "hdr"
    ) || Source::from_path(path.to_owned()).is_shader()
}

impl Catalog {
    pub fn load(list: PathBuf, folders: &[PathBuf], stock: &Path) -> Result<Self> {
        let original = read(&list)?;
        let dir = list.parent().context("playlist needs a filename")?;
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let mut files = HashMap::new();
        let mut lines = Vec::new();
        for line in original.as_deref().unwrap_or_default().lines() {
            let raw = line.strip_prefix(OFF).unwrap_or(line);
            let source = Source::from_line(raw, dir, home.as_deref());
            lines.push(source.map(|source| {
                let key = source
                    .path()
                    .canonicalize()
                    .unwrap_or_else(|_| source.path().to_owned());
                let item = files.entry(key.clone()).or_insert(Item {
                    missing: !source.path().is_file(),
                    source,
                    enabled: false,
                    saved: false,
                });
                item.enabled |= raw == line;
                item.saved = item.enabled;
                key
            }));
        }

        // The stock collection is flat. Nested feature demos are opt-in.
        let stock = stock.is_dir().then(|| WalkDir::new(stock).max_depth(1));
        for walk in folders.iter().map(WalkDir::new).chain(stock) {
            for entry in walk.into_iter().filter_entry(|e| {
                e.depth() == 0 || !e.file_name().as_encoded_bytes().starts_with(b".")
            }) {
                let entry = match entry {
                    Ok(e) => e,
                    Err(e) => {
                        tracing::warn!("scanning wallpapers: {e}");
                        continue;
                    }
                };
                let path = entry.path();
                if !supported(path)
                    || !path.is_file()
                    || !path
                        .to_str()
                        .is_some_and(|s| s.trim() == s && !s.contains(['\r', '\n']))
                {
                    continue;
                }
                let key = path.canonicalize().unwrap_or_else(|_| path.to_owned());
                files.entry(key).or_insert_with(|| Item {
                    source: Source::from_path(path.to_owned()),
                    enabled: false,
                    saved: false,
                    missing: false,
                });
            }
        }
        let mut entries: Vec<_> = files.into_iter().collect();
        entries.sort_by_key(|(_, item)| {
            let path = item.source.path();
            (
                !item.source.is_shader(),
                path.file_name().unwrap_or_default().to_ascii_lowercase(),
                path.to_owned(),
            )
        });
        let mut indices = HashMap::new();
        let items = entries
            .into_iter()
            .enumerate()
            .map(|(i, (path, item))| {
                indices.insert(path, i);
                item
            })
            .collect();
        let lines = lines
            .into_iter()
            .map(|path| path.map(|p| indices[&p]))
            .collect();
        Ok(Self {
            list,
            items,
            original,
            lines,
        })
    }

    pub fn dirty(&self) -> bool {
        self.items.iter().any(|i| i.enabled != i.saved)
    }

    pub fn save(&mut self) -> Result<()> {
        ensure!(
            self.items
                .iter()
                .any(|i| i.enabled && !i.missing && i.source.path().is_file()),
            "Keep at least one available wallpaper enabled."
        );
        for item in self.items.iter().filter(|i| i.enabled && !i.saved) {
            ensure!(
                item.source.path().is_file(),
                "{} has disappeared",
                item.source.path().display()
            );
        }
        let dir = self.list.parent().unwrap();
        let mut output = String::new();
        let mut lines = self.lines.clone();
        let mut present = vec![false; self.items.len()];
        let old = self.original.as_deref().unwrap_or_default();
        for (line, index) in old.split_inclusive('\n').zip(&self.lines) {
            let Some(i) = *index else {
                output.push_str(line);
                continue;
            };
            present[i] = true;
            let item = &self.items[i];
            if item.enabled == item.saved {
                output.push_str(line);
            } else {
                if !item.enabled {
                    output.push_str(OFF);
                }
                output.push_str(line.strip_prefix(OFF).unwrap_or(line));
            }
        }
        let eol = if old.contains("\r\n") { "\r\n" } else { "\n" };
        for (i, item) in self.items.iter().enumerate() {
            if !item.enabled || present[i] {
                continue;
            }
            if !output.is_empty() && !output.ends_with('\n') {
                output.push_str(eol);
            }
            let path = item.source.path();
            let relative = path
                .strip_prefix(dir)
                .ok()
                .and_then(Path::to_str)
                .filter(|s| s.trim_start() == *s && !s.starts_with('#') && !s.starts_with("~/"));
            output.push_str(relative.unwrap_or(path.to_str().context("expected a UTF-8 path")?));
            output.push_str(eol);
            lines.push(Some(i));
        }

        fs::create_dir_all(dir)?;
        let mut temp = NamedTempFile::new_in(dir)?;
        temp.write_all(output.as_bytes())?;
        if let Ok(meta) = self.list.symlink_metadata() {
            ensure!(meta.is_file(), "Choose a regular playlist file.");
            temp.as_file().set_permissions(meta.permissions())?;
        }
        temp.as_file().sync_all()?;
        if read(&self.list)? != self.original {
            bail!("Playlist changed on disk. Reopen the editor before saving.");
        }
        temp.persist(&self.list)?;
        self.original = Some(output);
        self.lines = lines;
        for item in &mut self.items {
            item.saved = item.enabled;
        }
        Ok(())
    }
}
