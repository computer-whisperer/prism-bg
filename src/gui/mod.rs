//! Native playlist editor. The only communication with a running wallpaper
//! client is an atomic replacement of its watched list.
mod catalog;
mod thumbnails;

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};

use anyhow::{bail, ensure, Context, Result};
use damascene_core::prelude::*;
use damascene_winit_wgpu::{run_with_config, HostConfig};

use catalog::{Catalog, Item};

const ACCENT: Color = Color::srgb_u8(115, 222, 195);
const FILL: Size = Size::Fill(1.0);
const WINDOW: (f32, f32) = (980.0, 750.0);

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut list = None;
    let mut folders = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list" if list.is_none() => {
                list = Some(PathBuf::from(
                    args.next().context("--list needs a filename")?,
                ))
            }
            "--folder" => {
                let dir = PathBuf::from(args.next().context("--folder needs a directory")?);
                ensure!(dir.is_dir(), "{} is not a directory", dir.display());
                folders.push(std::path::absolute(dir)?);
            }
            _ => bail!("Usage: prism-bg --configure [--list FILE] [--folder DIR ...]"),
        }
    }
    let default_dir = std::env::var_os("HOME").map(|h| PathBuf::from(h).join("wallpapers"));
    let list = match list {
        Some(path) => std::path::absolute(path)?,
        None => default_dir
            .as_ref()
            .context("specify --list or set HOME")?
            .join("wallpaper_list.txt"),
    };
    // Scanning a directory executes shaders. Never infer a recursive scan
    // from a custom playlist's parent (which might be e.g. /tmp).
    if folders.is_empty() {
        if let Some(dir) = default_dir.filter(|d| d.is_dir() && list.parent() == Some(d)) {
            folders.push(dir);
        }
    }
    let exe = std::env::current_exe()?;
    let stock = exe
        .ancestors()
        .nth(3)
        .filter(|root| root.join("Cargo.toml").is_file())
        .map(|root| root.join("examples/shaders"))
        .filter(|dir| dir.is_dir())
        .unwrap_or_else(|| PathBuf::from("/usr/share/prism-bg/shaders"));
    let catalog = Catalog::load(list, &folders, &stock)?;
    let sources: Vec<_> = catalog
        .items
        .iter()
        .map(|item| item.source.clone())
        .collect();
    let (tx, rx) = mpsc::channel();
    let editor = Editor::new(catalog, rx);
    let mut config = HostConfig::default().with_app_id("prism-bg-playlist");
    if std::env::var_os("DAMASCENE_HEADLESS_SHOT").is_some() {
        thumbnails::load(&sources, &tx, None);
    } else {
        config = config.with_external_wakeup(move |wake| {
            let (sources, tx) = (sources.clone(), tx.clone());
            std::thread::spawn(move || thumbnails::load(&sources, &tx, Some(wake)));
        });
    }
    run_with_config(
        "Wallpaper playlist",
        Rect::new(0.0, 0.0, WINDOW.0, WINDOW.1),
        editor,
        config,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

struct Editor {
    catalog: Catalog,
    previews: Vec<Option<Result<Image, String>>>,
    rx: Receiver<thumbnails::Reply>,
    filter: String,
    query: String,
    selection: Selection,
    message: String,
}

impl Editor {
    fn new(catalog: Catalog, rx: Receiver<thumbnails::Reply>) -> Self {
        Self {
            previews: vec![None; catalog.items.len()],
            catalog,
            rx,
            filter: "all".into(),
            query: String::new(),
            selection: Selection::default(),
            message: String::new(),
        }
    }

    fn visible(&self) -> Vec<usize> {
        let query = self.query.trim().to_lowercase();
        self.catalog
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                let category = match self.filter.as_str() {
                    "live" => item.source.is_shader(),
                    "static" => !item.source.is_shader(),
                    "off" => !item.enabled,
                    _ => true,
                };
                category
                    && (query.is_empty()
                        || title(item).to_lowercase().contains(&query)
                        || item
                            .source
                            .path()
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_lowercase()
                            .contains(&query))
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn tile(&self, i: usize, height: f32) -> El {
        let item = &self.catalog.items[i];
        let path = item.source.path();
        let title = title(item);
        let mut tooltip = path.display().to_string();
        let preview = match &self.previews[i] {
            Some(Ok(img)) => image(img.clone()).image_fit(ImageFit::Cover),
            other => {
                let label = match other {
                    _ if item.missing => "File missing",
                    Some(Err(e)) => {
                        tooltip.push_str(&format!("\n{e}"));
                        "Preview unavailable"
                    }
                    _ => "Loading…",
                };
                column([text(label).muted().caption()])
                    .align(Align::Center)
                    .justify(Justify::Center)
                    .fill(tokens::MUTED)
            }
        }
        .width(FILL)
        .height(Size::Fixed(height))
        .radius(7.0)
        .clip();
        let check = if item.enabled {
            icon("check")
                .icon_size(14.0)
                .icon_stroke_width(2.8)
                .color(Color::srgb_u8(12, 40, 33))
        } else {
            spacer()
        };
        let indicator = stack([check])
            .width(Size::Fixed(18.0))
            .height(Size::Fixed(18.0))
            .align(Align::Center)
            .justify(Justify::Center)
            .radius(5.0)
            .fill(if item.enabled { ACCENT } else { tokens::MUTED })
            .stroke(if item.enabled {
                ACCENT
            } else {
                tokens::MUTED_FOREGROUND
            });
        let kind = if item.source.is_shader() {
            "Live".to_string()
        } else {
            path.extension()
                .unwrap_or_default()
                .to_string_lossy()
                .to_ascii_uppercase()
        };
        let caption = row([
            indicator,
            text(&title).label().ellipsis().width(FILL),
            text(kind).caption().muted(),
        ])
        .align(Align::Center)
        .gap(8.0)
        .padding(Sides::xy(6.0, 6.0))
        .width(FILL);
        column([preview, caption])
            .width(FILL)
            .gap(3.0)
            .padding(4.0)
            .fill(tokens::CARD)
            .radius(11.0)
            .stroke(if item.enabled {
                Color::srgb_u8(57, 104, 95)
            } else {
                tokens::BORDER
            })
            .dim_fill(tokens::MUTED)
            .key(format!("wall:{i}"))
            .focusable()
            .role(Role::Checkbox)
            .aria_label(title)
            .aria_checked(item.enabled)
            .cursor(Cursor::Pointer)
            .tooltip(tooltip)
    }

    fn save_problem(&self) -> Option<&'static str> {
        let mut ready = false;
        let mut pending = false;
        for (item, preview) in self.catalog.items.iter().zip(&self.previews) {
            if !item.enabled {
                continue;
            }
            match preview {
                Some(Ok(_)) => ready = true,
                Some(Err(_)) if !item.saved => {
                    return Some("Remove unavailable selections before saving")
                }
                None if !item.saved => return Some("Checking selected wallpapers…"),
                None => pending = true,
                _ => (),
            }
        }
        if ready {
            None
        } else if pending {
            Some("Checking selected wallpapers…")
        } else {
            Some("Keep one available wallpaper enabled")
        }
    }

    fn apply(&mut self, event: &UiEvent) {
        if text_input::apply_event(&mut self.query, &mut self.selection, event, "search")
            || toggle::apply_event_single(&mut self.filter, event, "show", |s| Some(s.to_owned()))
        {
            return;
        }
        if event.is_click_or_activate("save")
            && self.catalog.dirty()
            && self.save_problem().is_none()
        {
            self.message = match self.catalog.save() {
                Ok(()) => "Playlist saved".into(),
                Err(e) => format!("{e:#}"),
            };
        } else if event.is_click_or_activate("revert") {
            for item in &mut self.catalog.items {
                item.enabled = item.saved;
            }
            self.message.clear();
        } else if matches!(event.kind, UiEventKind::Click | UiEventKind::Activate) {
            if let Some(item) = event
                .route_index::<usize>("wall")
                .and_then(|i| self.catalog.items.get_mut(i))
            {
                if !item.missing || item.enabled || item.saved {
                    item.enabled = !item.enabled;
                    self.message.clear();
                } else {
                    self.message = "Restore the missing file before enabling it.".into();
                }
            }
        }
    }
}

fn title(item: &Item) -> String {
    let path = item.source.path();
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    if !item.source.is_shader() {
        return stem.trim_end_matches('.').to_owned();
    }
    stem.split(['-', '_'])
        .map(|part| {
            let mut chars = part.chars();
            chars.next().map_or(String::new(), |c| {
                c.to_uppercase().to_string() + chars.as_str()
            })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

impl App for Editor {
    fn before_build(&mut self) {
        for (i, result) in self.rx.try_iter() {
            if let Err(e) = &result {
                tracing::warn!(path = %self.catalog.items[i].source.path().display(), "preview: {e}");
            }
            self.previews[i] = Some(result);
        }
    }

    fn selection(&self) -> Selection {
        self.selection.clone()
    }

    fn on_event(&mut self, event: UiEvent, _: &EventCx) {
        self.apply(&event);
    }

    fn build(&self, cx: &BuildCx) -> El {
        let (width, _) = cx.viewport().unwrap_or(WINDOW);
        let items = &self.catalog.items;
        let count = items.iter().filter(|i| i.enabled).count();
        let enabled = format!("{count} of {} enabled", items.len());
        let path = self.catalog.list.display().to_string();
        let heading = row([
            icon("layers").icon_size(25.0).color(ACCENT),
            column([
                h2("Wallpaper playlist"),
                text(&path).caption().muted().ellipsis().width(FILL),
            ])
            .gap(3.0)
            .width(FILL),
        ])
        .align(Align::Center)
        .gap(12.0)
        .width(FILL);
        let search = text_input_with(
            "search",
            &self.query,
            &self.selection,
            TextInputOpts::default().placeholder("Search wallpapers"),
        )
        .aria_label("Search wallpapers");
        let filters = toggle_group(
            "show",
            &self.filter,
            [
                ("all", "All"),
                ("live", "Live"),
                ("static", "Static"),
                ("off", "Disabled"),
            ],
        );
        let header = if width < 660.0 {
            column([heading, search.width(FILL), filters])
                .gap(10.0)
                .width(FILL)
        } else {
            column([
                heading,
                row([filters, spacer(), search.width(Size::Fixed(246.0))])
                    .width(FILL)
                    .align(Align::Center),
            ])
            .gap(18.0)
            .width(FILL)
        };

        let visible = self.visible();
        let columns = ((width - 32.0) / 222.0).floor().max(1.0) as usize;
        let height = ((width - 44.0) / columns as f32 - 19.0).max(100.0) * 9.0 / 16.0;
        let grid = if visible.is_empty() {
            let message = if items.is_empty() {
                "No wallpapers found. Open a wallpaper directory with --folder."
            } else {
                "No matching wallpapers"
            };
            column([text(message).muted()])
                .fill_size()
                .align(Align::Center)
                .justify(Justify::Center)
        } else {
            scroll(visible.chunks(columns).map(|chunk| {
                let tiles = chunk
                    .iter()
                    .map(|&i| self.tile(i, height))
                    .chain((chunk.len()..columns).map(|_| spacer().width(FILL)));
                row(tiles).gap(12.0).width(FILL)
            }))
            .gap(12.0)
            .key(format!("grid-{}-{}", self.filter, self.query))
        };

        let dirty = self.catalog.dirty();
        let problem = self.save_problem();
        let save = button_with_icon("check", "Save playlist")
            .primary()
            .key("save");
        let revert = button("Revert").ghost().key("revert");
        let message = if !self.message.is_empty() {
            self.message.as_str()
        } else if dirty {
            problem.unwrap_or("Unsaved changes")
        } else {
            ""
        };
        let mut status = vec![text(enabled).label().color(ACCENT)];
        if !message.is_empty() {
            status.push(text(message).caption().muted().wrap_text().width(FILL));
        }
        let footer = row([
            column(status).width(FILL).gap(3.0),
            if dirty { revert } else { revert.disabled() },
            if dirty && problem.is_none() {
                save
            } else {
                save.disabled()
            },
        ])
        .width(FILL)
        .align(Align::Center)
        .gap(10.0);
        page([header, grid, separator(), footer])
    }
}

#[cfg(test)]
mod tests;
