//! Partial-occlusion culling: `prism_surface_visibility_v1`.
//!
//! The compositor tells us which parts of a wallpaper surface are not hidden
//! behind opaque windows; an animated shader then shades only those parts.
//! A fragment-shader wallpaper costs per pixel, and on a tiled desktop most of
//! its pixels sit under windows, so this is where the GPU time goes.
//!
//! The contract (see `protocols/prism-surface-visibility-v1.xml`):
//!
//! - `region` events carry non-overlapping surface-local rectangles. An empty
//!   list means the surface is completely hidden; until the first event the
//!   whole surface counts as visible.
//! - Outside the region we keep whatever we last drew, never clear: on a
//!   sudden reveal the compositor shows those pixels until we catch up.
//! - `ack_region` before a commit declares that the committed buffer is current
//!   inside that region. The compositor uses it only to measure stale pixels.
//!
//! The protocol is prism's; on any other compositor the global is absent and
//! every surface stays fully visible, which is the behaviour without it.

use std::cell::Cell;

use wayland_client::{Connection, Dispatch, QueueHandle};

use crate::app::App;

/// Scanner-generated client bindings.
#[allow(clippy::all, dead_code, non_camel_case_types, non_upper_case_globals)]
pub mod protocol {
    use wayland_client;
    use wayland_client::protocol::*;

    pub mod __interfaces {
        use wayland_client::protocol::__interfaces::*;
        wayland_scanner::generate_interfaces!("protocols/prism-surface-visibility-v1.xml");
    }
    use self::__interfaces::*;

    wayland_scanner::generate_client_code!("protocols/prism-surface-visibility-v1.xml");
}

pub use protocol::prism_surface_visibility_manager_v1::PrismSurfaceVisibilityManagerV1;
use protocol::prism_surface_visibility_v1::{self, PrismSurfaceVisibilityV1};

/// Set `PRISM_BG_NO_VISIBILITY=1` to leave the global unbound: every surface
/// renders in full, for an A/B against `--profile-gpu`.
pub const DISABLE_ENV: &str = "PRISM_BG_NO_VISIBILITY";

/// A rectangle in surface-local logical pixels, as the wire carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// A rectangle in buffer (device) pixels, inside the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// What the compositor last said is visible of a surface.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum VisibleRegion {
    /// Everything (also the state before the first event).
    #[default]
    All,
    /// Only these rectangles. Empty: the surface is completely hidden.
    Rects(Vec<Rect>),
}

impl VisibleRegion {
    /// Decode a `region` event's array: native-endian `int32` quadruples.
    /// Degenerate rectangles are dropped; a trailing partial quadruple is
    /// ignored.
    pub fn from_wire(bytes: &[u8]) -> VisibleRegion {
        let rects = bytes
            .chunks_exact(16)
            .filter_map(|c| {
                let v = |i: usize| i32::from_ne_bytes(c[i * 4..i * 4 + 4].try_into().unwrap());
                let r = Rect {
                    x: v(0),
                    y: v(1),
                    w: v(2),
                    h: v(3),
                };
                (r.w > 0 && r.h > 0).then_some(r)
            })
            .collect();
        VisibleRegion::Rects(rects)
    }

    /// The compositor reported the surface completely hidden.
    pub fn is_hidden(&self) -> bool {
        matches!(self, VisibleRegion::Rects(r) if r.is_empty())
    }

    /// The rectangles to draw in a `size` (device px) buffer presented at
    /// `logical` size: each clipped to the surface, scaled, and rounded
    /// *outward* so no visible pixel is left out.
    ///
    /// `None` means draw the whole buffer: the region is [`VisibleRegion::All`], one
    /// rectangle covers everything, or nothing survives clipping. That last
    /// case is a region that names only area outside the surface. It is not
    /// the hidden signal (an empty list is), so the safe reading is to draw.
    pub fn to_buffer(&self, logical: (u32, u32), size: (u32, u32)) -> Option<Vec<BufferRect>> {
        let VisibleRegion::Rects(rects) = self else {
            return None;
        };
        let (lw, lh) = (logical.0 as u64, logical.1 as u64);
        let (sw, sh) = (size.0 as u64, size.1 as u64);
        if lw == 0 || lh == 0 {
            return None;
        }
        // Clip one axis to the surface. i64 for the sum: the "fully visible"
        // rectangle is (0, 0, INT32_MAX, INT32_MAX).
        let clip = |pos: i32, len: i32, max: u64| {
            let lo = (pos as i64).clamp(0, max as i64) as u64;
            let hi = (pos as i64 + len as i64).clamp(0, max as i64) as u64;
            (lo, hi)
        };
        let mut out = Vec::with_capacity(rects.len());
        for r in rects {
            let (x0, x1) = clip(r.x, r.w, lw);
            let (y0, y1) = clip(r.y, r.h, lh);
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let bx0 = x0 * sw / lw;
            let by0 = y0 * sh / lh;
            let bx1 = (x1 * sw).div_ceil(lw).min(sw);
            let by1 = (y1 * sh).div_ceil(lh).min(sh);
            if bx0 == 0 && by0 == 0 && bx1 == sw && by1 == sh {
                return None;
            }
            out.push(BufferRect {
                x: bx0 as u32,
                y: by0 as u32,
                w: (bx1 - bx0) as u32,
                h: (by1 - by0) as u32,
            });
        }
        (!out.is_empty()).then_some(out)
    }
}

/// One surface's visibility subscription and the state its events build.
pub struct SurfaceVisibility {
    proxy: PrismSurfaceVisibilityV1,
    region: VisibleRegion,
    /// Serial of the event that carried `region`; `None` before the first.
    serial: Option<u32>,
    /// The serial last acknowledged, so each is sent once.
    acked: Cell<Option<u32>>,
    /// A region arrived that no render has honoured yet. The next render
    /// ignores the `--fps` cap: newly exposed area holds arbitrarily old
    /// pixels, and waiting out the cap would leave them on screen.
    fresh: Cell<bool>,
}

impl SurfaceVisibility {
    pub fn new(
        manager: &PrismSurfaceVisibilityManagerV1,
        surface: &wayland_client::protocol::wl_surface::WlSurface,
        qh: &QueueHandle<App>,
    ) -> SurfaceVisibility {
        SurfaceVisibility {
            proxy: manager.get_surface_visibility(surface, qh, ()),
            region: VisibleRegion::All,
            serial: None,
            acked: Cell::new(None),
            fresh: Cell::new(false),
        }
    }

    pub fn region(&self) -> &VisibleRegion {
        &self.region
    }

    pub fn is(&self, proxy: &PrismSurfaceVisibilityV1) -> bool {
        &self.proxy == proxy
    }

    /// Record a `region` event.
    pub fn update(&mut self, serial: u32, region: VisibleRegion) {
        self.region = region;
        self.serial = Some(serial);
        self.fresh.set(true);
    }

    /// Whether a region is waiting for its first render.
    pub fn fresh(&self) -> bool {
        self.fresh.get()
    }

    /// Call right before committing a buffer that is current inside the
    /// latest region (a full render qualifies): acknowledges its serial. Only
    /// ever the newest serial, so never an older one after a newer.
    pub fn rendered(&self) {
        self.fresh.set(false);
        if let Some(serial) = self.serial {
            if self.acked.get() != Some(serial) {
                self.proxy.ack_region(serial);
                self.acked.set(Some(serial));
            }
        }
    }
}

impl Drop for SurfaceVisibility {
    fn drop(&mut self) {
        // The surface's valid region reverts to "everything" on its next commit.
        self.proxy.destroy();
    }
}

impl Dispatch<PrismSurfaceVisibilityManagerV1, ()> for App {
    fn event(
        _: &mut Self,
        _: &PrismSurfaceVisibilityManagerV1,
        _: <PrismSurfaceVisibilityManagerV1 as wayland_client::Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        // The manager has no events.
    }
}

impl Dispatch<PrismSurfaceVisibilityV1, ()> for App {
    fn event(
        app: &mut Self,
        proxy: &PrismSurfaceVisibilityV1,
        event: prism_surface_visibility_v1::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let prism_surface_visibility_v1::Event::Region { serial, rects } = event;
        app.on_visible_region(qh, proxy, serial, VisibleRegion::from_wire(&rects));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire(rects: &[[i32; 4]]) -> Vec<u8> {
        rects
            .iter()
            .flat_map(|r| r.iter().flat_map(|v| v.to_ne_bytes()))
            .collect()
    }

    #[test]
    fn empty_array_is_hidden_and_unset_is_not() {
        assert!(VisibleRegion::from_wire(&[]).is_hidden());
        assert!(!VisibleRegion::All.is_hidden());
        assert!(!VisibleRegion::from_wire(&wire(&[[0, 0, 10, 10]])).is_hidden());
    }

    #[test]
    fn degenerate_and_truncated_rects_are_dropped() {
        let mut bytes = wire(&[[0, 0, 0, 10], [5, 5, 10, -1], [1, 2, 3, 4]]);
        bytes.extend_from_slice(&[0xff; 7]); // partial quadruple
        assert_eq!(
            VisibleRegion::from_wire(&bytes),
            VisibleRegion::Rects(vec![Rect {
                x: 1,
                y: 2,
                w: 3,
                h: 4
            }])
        );
    }

    #[test]
    fn fully_visible_rect_draws_everything() {
        // The compositor's "fully visible" encoding must not overflow.
        let r = VisibleRegion::from_wire(&wire(&[[0, 0, i32::MAX, i32::MAX]]));
        assert_eq!(r.to_buffer((1920, 1080), (3840, 2160)), None);
        assert_eq!(
            VisibleRegion::All.to_buffer((1920, 1080), (3840, 2160)),
            None
        );
    }

    #[test]
    fn rects_scale_and_clip_to_the_buffer() {
        let r = VisibleRegion::from_wire(&wire(&[[-10, 0, 30, 1080], [1900, 1000, 100, 200]]));
        assert_eq!(
            r.to_buffer((1920, 1080), (3840, 2160)),
            Some(vec![
                BufferRect {
                    x: 0,
                    y: 0,
                    w: 40,
                    h: 2160
                },
                BufferRect {
                    x: 3800,
                    y: 2000,
                    w: 40,
                    h: 160
                },
            ])
        );
    }

    #[test]
    fn fractional_ratios_round_outward() {
        // 1.5x: logical [1, 4) covers device [1.5, 6.0) -> [1, 6).
        let r = VisibleRegion::from_wire(&wire(&[[1, 1, 3, 3]]));
        assert_eq!(
            r.to_buffer((100, 100), (150, 150)),
            Some(vec![BufferRect {
                x: 1,
                y: 1,
                w: 5,
                h: 5
            }])
        );
    }

    #[test]
    fn rects_wholly_outside_the_surface_draw_everything() {
        // Not the hidden signal, so the safe reading is a full draw.
        let r = VisibleRegion::from_wire(&wire(&[[5000, 5000, 10, 10]]));
        assert!(!r.is_hidden());
        assert_eq!(r.to_buffer((1920, 1080), (1920, 1080)), None);
    }
}
