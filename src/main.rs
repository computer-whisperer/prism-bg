//! prism-bg — swaybg, in Rust, color-managed.
//!
//! Images and live wallpapers share the extended-linear Vulkan renderer.
//! The optional playlist editor uses the same decoder and shader graphs.

mod app;
mod audio;
mod cli;
mod cms;
mod color;
mod colormgmt;
mod decode;
mod gpu;
#[cfg(feature = "gui")]
mod gui;
mod playlist;
mod shader;
mod shadergraph;
mod visibility;
mod watch;

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use smithay_client_toolkit::reexports::{
    calloop::{
        channel::Event as ChannelEvent,
        timer::{TimeoutAction, Timer},
        EventLoop,
    },
    calloop_wayland_source::WaylandSource,
};
use wayland_client::{globals::registry_queue_init, Connection};

use app::App;

/// Decode `path` into the raw-image cache (no-op if already present),
/// logging the source characteristics.
fn load_raw(
    raw_images: &mut HashMap<std::path::PathBuf, Arc<decode::DecodedImage>>,
    path: &std::path::Path,
) -> Result<()> {
    if raw_images.contains_key(path) {
        return Ok(());
    }
    let img = Arc::new(decode::load(path)?);
    tracing::info!(
        path = %path.display(),
        width = img.width,
        height = img.height,
        tf = ?img.encoding.tf,
        primaries = ?img.encoding.primaries,
        luminances = ?img.encoding.luminances,
        fp16 = matches!(img.pixels, decode::Pixels::RgbaF16(_)),
        "image loaded"
    );
    raw_images.insert(path.to_path_buf(), img);
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "prism_bg=info".into()),
        )
        .init();

    let mut argv = std::env::args().skip(1).peekable();
    if argv.peek().is_some_and(|arg| arg == "--configure") {
        #[cfg(feature = "gui")]
        return gui::run(argv.skip(1));
        #[cfg(not(feature = "gui"))]
        bail!("--configure needs the gui feature. Build with cargo build --release --features gui");
    }
    let mut args = cli::parse(argv)?;

    // Load playlists (--list): one rotation state per spec group.
    // Entries decode lazily at rotation time (App::rotate skips broken
    // files); only the initial entry is decoded fail-fast below.
    let mut playlists: Vec<playlist::Playlist> = Vec::new();
    for spec in &mut args.specs {
        let Some(list) = &spec.image_list else {
            continue;
        };
        let pl = playlist::Playlist::load(
            list,
            spec.rotate_every.unwrap_or(cli::DEFAULT_ROTATE_EVERY),
            spec.randomize,
        )?;
        tracing::info!(
            list = %list.display(),
            entries = pl.len(),
            period = ?pl.period,
            randomize = spec.randomize,
            "playlist loaded"
        );
        spec.playlist = Some(playlists.len());
        playlists.push(pl);
    }

    // Decode every initially-referenced image up front, before touching
    // the display — a bad `-i` file should fail fast. Luminance treatment
    // and capability adaptation happen lazily per output (App::service):
    // `--tone-map auto` targets only resolve once the compositor tells us
    // about each output, and the same file may need different pixels per
    // output.
    let mut raw_images: HashMap<std::path::PathBuf, Arc<decode::DecodedImage>> = HashMap::new();
    for path in args.specs.iter().filter_map(|s| s.image.clone()) {
        load_raw(&mut raw_images, &path)?;
    }
    // With --dark-hours, start each list on an entry that suits the current
    // time of day (the decodable-seek below proceeds from there); rotation
    // keeps it adapted as the clock advances.
    let desired = args
        .dark_hours
        .map(|dh| dh.preference(shader::local_minute_of_day()));
    for pl in &mut playlists {
        pl.seek_eligible(desired);
    }

    // Playlists tolerate broken entries (a deleted file must not kill the
    // daemon — rotation skips them too): seek each list to its first
    // decodable entry, failing only if none decodes.
    for (i, pl) in playlists.iter_mut().enumerate() {
        let loaded = (0..pl.len()).any(|_| {
            let is_shader = pl.current().is_shader();
            let path = pl.current().path().to_path_buf();
            // Shaders are validated (parse only — textures load at display
            // time); images are pre-decoded into the cache. A broken entry is
            // skipped so the list seeks to its first usable source.
            let result = if is_shader {
                crate::shader::validate_shader_file(&path)
            } else {
                load_raw(&mut raw_images, &path)
            };
            match result {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!(path = %path.display(), "skipping playlist entry: {e:#}");
                    pl.advance();
                    false
                }
            }
        });
        if !loaded {
            let list = args.specs.iter().find(|s| s.playlist == Some(i));
            bail!(
                "image list {} has no loadable entries",
                list.and_then(|s| s.image_list.as_deref())
                    .unwrap_or(std::path::Path::new("?"))
                    .display()
            );
        }
    }

    let conn = Connection::connect_to_env().context("connecting to Wayland display")?;
    let (globals, mut queue) = registry_queue_init::<App>(&conn)?;
    let qh = queue.handle();

    let mut event_loop: EventLoop<App> = EventLoop::try_new().context("creating event loop")?;

    // Background image-prep worker: decode + colour-space conversion of rotation
    // images happens off the event-loop thread; finished preps wake the loop via
    // `prep_results` and drive `App::on_image_prepared`.
    let (prep_jobs, prep_results) = app::spawn_prep_worker();
    let mut app = App::new(&globals, &qh, &args, raw_images, playlists, prep_jobs)?;

    // Setup roundtrips: output enumeration, wl_shm formats, and the color
    // manager's supported_* events (terminated by done). Image treatment
    // waits on these (capability adaptation needs the caps).
    queue.roundtrip(&mut app).context("initial roundtrip")?;
    if app.color.as_ref().is_some_and(|c| !c.done) {
        queue
            .roundtrip(&mut app)
            .context("waiting for color manager caps")?;
    }

    // Wallpapers for the outputs we already know about (hotplug arrives
    // via new_output). Images attach via service() as their tone targets
    // and descriptions resolve.
    for output in app.output_state.outputs().collect::<Vec<_>>() {
        app.add_output(&qh, output);
    }
    app.service(&qh);

    // Event loop: the wayland socket plus one rotation timer per playlist
    // (crossfades advance via frame callbacks, not a timer). service() runs
    // after every wake-up (cheap when nothing is pending), same as the old
    // dispatch loop.
    WaylandSource::new(conn, queue)
        .insert(event_loop.handle())
        .map_err(|e| anyhow!("inserting wayland source: {e}"))?;
    // Finished background image preps: cache the result and re-service so the
    // waiting outputs swap (dissolving) to it.
    {
        let qh = qh.clone();
        event_loop
            .handle()
            .insert_source(prep_results, move |event, _, app: &mut App| {
                if let ChannelEvent::Msg(res) = event {
                    app.on_image_prepared(res, &qh);
                }
            })
            .map_err(|e| anyhow!("inserting image-prep result channel: {e}"))?;
    }
    for idx in 0..app.playlists.len() {
        let period = app.playlists[idx].period;
        let qh = qh.clone();
        event_loop
            .handle()
            .insert_source(Timer::from_duration(period), move |_, _, app: &mut App| {
                app.rotate(&qh, idx);
                TimeoutAction::ToDuration(period)
            })
            .map_err(|e| anyhow!("inserting rotation timer: {e}"))?;
    }
    // Hot-reload: watch each distinct --list file; a debounced edit reloads the
    // playlist and re-rolls. Best-effort — if the watch can't be set up the
    // daemon still runs, just without live reload. The debouncer must outlive
    // the loop, so it's bound here.
    let mut list_paths: Vec<std::path::PathBuf> = Vec::new();
    for spec in &args.specs {
        if let Some(list) = &spec.image_list {
            if !list_paths.contains(list) {
                list_paths.push(list.clone());
            }
        }
    }
    let _list_watcher = if list_paths.is_empty() {
        None
    } else {
        match watch::watch_lists(&list_paths) {
            Ok((debouncer, watch_rx)) => {
                let qh = qh.clone();
                event_loop
                    .handle()
                    .insert_source(watch_rx, move |event, _, app: &mut App| {
                        if let ChannelEvent::Msg(list) = event {
                            app.reload_list(&list, &qh);
                        }
                    })
                    .map_err(|e| anyhow!("inserting list-watch channel: {e}"))?;
                Some(debouncer)
            }
            Err(e) => {
                tracing::warn!("list hot-reload disabled: {e:#}");
                None
            }
        }
    };

    event_loop
        .run(None, &mut app, |app| app.service(&qh))
        .context("event loop")?;
    bail!("event loop exited unexpectedly");
}
