use super::*;
use crate::playlist::Playlist;
use std::{fs, time::Duration};

fn editor(dir: &std::path::Path, initial: &str) -> Editor {
    let list = dir.join("playlist.txt");
    fs::write(&list, initial).unwrap();
    let catalog = Catalog::load(list, &[dir.to_owned()], &dir.join("absent")).unwrap();
    let mut app = Editor::new(catalog, mpsc::channel().1);
    for preview in &mut app.previews {
        *preview = Some(Ok(Image::from_rgba8(1, 1, vec![255; 4])));
    }
    app
}

#[test]
fn clicking_thumbnail_then_save_updates_the_list() {
    use damascene_core::runtime::{PrepareTimings, RunnerCore};
    let tmp = tempfile::tempdir().unwrap();
    for name in ["a.frag", "b.png"] {
        fs::write(tmp.path().join(name), "").unwrap();
    }
    let mut app = editor(tmp.path(), "b.png\n");
    let mut core = RunnerCore::new();
    for key in ["wall:0", "save"] {
        let mut tree = app.build(&BuildCx::new(core.theme()).with_viewport(WINDOW.0, WINDOW.1));
        let mut timings = PrepareTimings::default();
        core.prepare_layout(
            &mut tree,
            Rect::new(0., 0., WINDOW.0, WINDOW.1),
            1.,
            &mut timings,
            RunnerCore::no_time_shaders,
        );
        core.snapshot(&tree, &mut timings);
        let rect = core.rect_of_key(key).unwrap();
        let pointer = Pointer::mouse(
            rect.x + rect.w * 0.5,
            rect.y + rect.h * 0.5,
            PointerButton::Primary,
        );
        for event in core
            .pointer_down(pointer)
            .into_iter()
            .chain(core.pointer_up(pointer))
        {
            app.on_event(event, &EventCx::new());
        }
    }
    assert_eq!(
        fs::read_to_string(&app.catalog.list).unwrap(),
        "b.png\na.frag\n"
    );
}

#[test]
fn filtered_toggle_and_save_round_trip_with_playback() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir(dir.join("HDR")).unwrap();
    for file in [
        "HDR/still.jxr",
        "lake-scene.frag",
        "other.GLSL",
        "ignore.zip",
    ] {
        fs::write(dir.join(file), "").unwrap();
    }
    let orig = "# playlist\r\n\r\n  lake-scene.frag  \r\nHDR/still.jxr\r\n./lake-scene.frag";
    let mut app = editor(dir, orig);
    assert_eq!(app.visible(), [0, 1, 2]);
    app.apply(&UiEvent::synthetic_click("show:toggle:static"));
    assert_eq!(app.visible(), [2]);
    app.apply(&UiEvent::synthetic_click("show:toggle:live"));
    app.apply(&UiEvent::synthetic_text_input("search", "Lake s"));
    assert_eq!(app.visible(), [0]);
    app.apply(&UiEvent::synthetic_activate("wall:0"));
    assert!(app.catalog.dirty());
    assert_eq!(fs::read_to_string(&app.catalog.list).unwrap(), orig);
    app.apply(&UiEvent::synthetic_click("revert"));
    assert!(!app.catalog.dirty());
    app.apply(&UiEvent::synthetic_click("wall:0"));
    app.apply(&UiEvent::synthetic_click("save"));
    let list = app.catalog.list.clone();
    let pl = Playlist::load(&list, Duration::from_secs(1), false).unwrap();
    assert_eq!(pl.len(), 1);
    assert_eq!(pl.current().path(), dir.join("HDR/still.jxr"));
    let mut app = Editor::new(
        Catalog::load(list.clone(), &[], dir).unwrap(),
        mpsc::channel().1,
    );
    assert!(!app.catalog.items[0].enabled);
    app.catalog.items[0].enabled = true;
    app.catalog.save().unwrap();
    assert_eq!(fs::read_to_string(&list).unwrap(), orig);
    app.catalog.items[1].enabled = true;
    app.catalog.save().unwrap();
    app.catalog.items[1].enabled = false;
    app.catalog.save().unwrap();
    assert_eq!(
        Playlist::load(&list, Duration::from_secs(1), false)
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn rejects_empty_broken_vanished_and_concurrently_changed_selections() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("a.png"), "").unwrap();
    let mut app = editor(dir, "a.png\n");
    app.apply(&UiEvent::synthetic_click("wall:0"));
    assert!(app.save_problem().is_some());
    assert!(app.catalog.save().is_err());
    app.apply(&UiEvent::synthetic_click("wall:0"));
    app.previews[0] = Some(Err("bad image".into()));
    assert!(app.save_problem().is_some());
    fs::remove_file(dir.join("a.png")).unwrap();
    assert!(app.catalog.save().is_err());
    fs::write(dir.join("a.png"), "").unwrap();
    fs::write(&app.catalog.list, "different.jxl").unwrap();
    assert!(app.catalog.save().is_err());
    assert_eq!(
        fs::read_to_string(&app.catalog.list).unwrap(),
        "different.jxl"
    );
}

#[test]
fn new_list_discovers_stock_but_excludes_demos_and_round_trips_special_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::create_dir(dir.join("feature_demos")).unwrap();
    for file in ["#fog.frag", "feature_demos/demo.frag"] {
        fs::write(dir.join(file), "").unwrap();
    }
    let mut cat = Catalog::load(dir.join("new.txt"), &[], dir).unwrap();
    assert_eq!(cat.items.len(), 1);
    assert!(!cat.items[0].enabled);
    cat.items[0].enabled = true;
    cat.save().unwrap();
    let pl = Playlist::load(&cat.list, Duration::from_secs(1), false).unwrap();
    assert_eq!(pl.current().path(), dir.join("#fog.frag"));
}

#[test]
#[ignore = "uses inotify and debounce timing"]
fn editor_save_reaches_the_running_playlist_watcher() {
    let dir = tempfile::tempdir().unwrap();
    let list = dir.path().join("playlist.txt");
    let sample = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/shaders");
    let old = sample.join("aurora.frag");
    let new = sample.join("opal.frag");
    fs::write(&list, format!("{}\n", old.display())).unwrap();
    let mut catalog = Catalog::load(list.clone(), &[], &sample).unwrap();
    for item in &mut catalog.items {
        item.enabled = item.source.path() == new;
    }
    let (_watcher, rx) = crate::watch::watch_lists(std::slice::from_ref(&list)).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    catalog.save().unwrap();
    for _ in 0..30 {
        if let Ok(changed) = rx.try_recv() {
            assert_eq!(changed, list);
            let pl = Playlist::load(&changed, Duration::from_secs(5), false).unwrap();
            assert_eq!(pl.len(), 1);
            assert_eq!(pl.current().path(), new);
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("watcher did not report the save");
}

#[test]
#[ignore = "requires a Vulkan graphics queue"]
fn thumbnail_renderer_reads_back_the_right_pixels() {
    let source = crate::shader::PreparedSource::shader(
        r#"#version 450
        layout(location=0) in vec2 fragCoord;
        layout(location=0) out vec4 outColor;
        void main() { outColor = vec4(fragCoord / vec2(32,16), 0.5, 1.0); }
    "#,
        std::path::Path::new("."),
        None,
    )
    .unwrap();
    let pixels = crate::gpu::preview::Previews::new()
        .unwrap()
        .render(&source, 32, 16)
        .unwrap();
    for (i, p) in pixels.chunks_exact(4).enumerate() {
        let x = (i % 32) as f32 + 0.5;
        let y = (i / 32) as f32 + 0.5;
        assert_eq!(
            [p[0], p[1], p[2], p[3]].map(half::f16::to_f32),
            [x / 32.0, 1.0 - y / 16.0, 0.5, 1.0]
        );
    }
}

#[test]
#[ignore = "requires a Vulkan graphics queue"]
fn failed_recording_does_not_leave_a_fence_waiting_for_submission() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/shaders");
    let mut source = crate::shader::PreparedSource::shader(
        include_str!("../../examples/shaders/clouds.frag"),
        &dir,
        None,
    )
    .unwrap();
    // Exercise an error during command recording, before vkQueueSubmit.
    let textures = std::mem::take(&mut source.textures);
    let mut previews = crate::gpu::preview::Previews::new().unwrap();
    let err = previews.render(&source, 32, 16).unwrap_err();
    assert!(err.to_string().contains("texture channel index"), "{err:#}");
    source.textures = textures;
    previews.render(&source, 32, 16).unwrap();
}
