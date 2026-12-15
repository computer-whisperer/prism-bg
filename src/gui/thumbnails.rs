use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;

use anyhow::{Context, Result};
use damascene_core::image::Image;
use damascene_winit_wgpu::Wakeup;
use half::f16;
use image::{Rgba, RgbaImage};

use crate::{color::Tf, decode, gpu::preview::Previews, playlist::Source, shader::PreparedSource};

const WIDTH: u32 = 384;
const HEIGHT: u32 = 216;
pub type Reply = (usize, Result<Image, String>);

// One decoder at a time bounds peak memory even with a folder of 4K JXRs.
pub fn load(sources: &[Source], tx: &Sender<Reply>, wakeup: Option<Wakeup>) {
    let mut previews = None;
    for (i, source) in sources.iter().enumerate() {
        let result = match source {
            Source::Shader(path) => live(path, &mut previews),
            Source::Image(path) => still(path),
        };
        let result = result
            .map(|pixels| Image::from_rgba8(WIDTH, HEIGHT, pixels.into_raw()))
            .map_err(|e| format!("{e:#}"));
        if tx.send((i, result)).is_err() {
            break;
        }
        if let Some(w) = &wakeup {
            w.wake();
        }
    }
}

fn rgba(px: &[f16]) -> Rgba<u8> {
    let encode = |c: f16| (Tf::Srgb.oetf(c.to_f32().clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
    Rgba([encode(px[0]), encode(px[1]), encode(px[2]), 255])
}

fn live(path: &Path, previews: &mut Option<Previews>) -> Result<RgbaImage> {
    let text = std::fs::read_to_string(path)?;
    let source = PreparedSource::shader(&text, path.parent().unwrap(), None)?;
    if previews.is_none() {
        *previews = Some(Previews::new()?);
    }
    let pixels = previews.as_mut().unwrap().render(&source, WIDTH, HEIGHT)?;
    Ok(RgbaImage::from_fn(WIDTH, HEIGHT, |x, y| {
        rgba(&pixels[((y * WIDTH + x) * 4) as usize..])
    }))
}

fn cache_path(path: &Path) -> Option<PathBuf> {
    let root = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))?;
    let meta = path.metadata().ok()?;
    let mut hash = DefaultHasher::new();
    (path, meta.len(), meta.modified().ok()?, WIDTH, HEIGHT).hash(&mut hash);
    Some(
        root.join("prism-bg")
            .join(format!("{:016x}.png", hash.finish())),
    )
}

fn still(path: &Path) -> Result<RgbaImage> {
    let cache = cache_path(path);
    if let Some(img) = cache.as_ref().and_then(|p| image::open(p).ok()) {
        if (img.width(), img.height()) == (WIDTH, HEIGHT) {
            return Ok(img.into_rgba8());
        }
    }
    let img = decode::load(path)?;
    let (w, h) = (img.width, img.height);
    let (pixels, _) = img.to_working_space();
    // Center crop to match the tile. Downsample in linear light before
    // clipping highlights to the editor's SDR preview.
    let step = (w as f32 / WIDTH as f32).min(h as f32 / HEIGHT as f32);
    let thumbnail = RgbaImage::from_fn(WIDTH, HEIGHT, |x, y| {
        let mut sum = [0.0; 3];
        for j in 0..3 {
            for i in 0..3 {
                let sample = |v: u32, n: u32, size: u32, k: u32| {
                    let u = v as f32 + (k as f32 + 0.5) / 3.0 - n as f32 / 2.0;
                    ((size as f32 * 0.5 + u * step) as u32).min(size - 1)
                };
                let sx = sample(x, WIDTH, w, i);
                let sy = sample(y, HEIGHT, h, j);
                let idx = (sy as usize * w as usize + sx as usize) * 4;
                for c in 0..3 {
                    sum[c] += pixels[idx + c].to_f32();
                }
            }
        }
        rgba(&sum.map(|x| f16::from_f32(x / 9.0)))
    });
    if let Some(file) = cache {
        if let Err(e) = cache_image(&file, &thumbnail) {
            tracing::debug!("skipping thumbnail cache: {e:#}");
        }
    }
    Ok(thumbnail)
}

fn cache_image(file: &Path, thumbnail: &RgbaImage) -> Result<()> {
    let dir = file.parent().context("no cache directory")?;
    std::fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    thumbnail.write_to(&mut temp, image::ImageFormat::Png)?;
    temp.persist(file)?;
    Ok(())
}
