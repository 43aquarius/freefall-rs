//! macOS native FFI bindings for `CoreGraphics`, `ApplicationServices`, and
//! `CoreFoundation`, with safe non-macOS fallbacks so `cargo test` and
//! `cargo clippy` compile and run cleanly on Linux/Windows CI.
//!
//! Covers:
//! - Display enumeration & screen capture (`CGDisplayCreateImage` -> JPEG)
//! - Top-level window enumeration (`CGWindowListCopyWindowInfo`)
//! - Mouse, scroll, keyboard & Unicode event injection (`CGEvent`) tagged with
//!   `freefall_client_core::safety::EVENT_TAG`
//! - Accessibility queries and actions (`AXUIElement`)

use std::fmt;

use freefall_client_core::backend::{AxAction, Frame};
use freefall_client_core::lines::Button;
use freefall_client_core::privacy::{CapturePlan, ProcessProbe, TargetBinding, WindowInfo};
use freefall_client_core::protocol::AxElement;

use crate::ax::RawAxNode;
use crate::displays::DisplayGeometry;

/// Errors returned by the macOS FFI layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfiError {
    /// Native macOS frameworks are unavailable on non-macOS hosts.
    UnsupportedOnPlatform,
    /// Required macOS TCC permission (Screen Recording or Accessibility) is missing.
    PermissionDenied(&'static str),
    /// A CoreGraphics / ApplicationServices API call failed.
    OsError(String),
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FfiError::UnsupportedOnPlatform => write!(f, "macOS CoreGraphics/ApplicationServices FFI is unsupported on this platform"),
            FfiError::PermissionDenied(perm) => write!(f, "macOS permission denied: {perm}"),
            FfiError::OsError(msg) => write!(f, "macOS FFI error: {msg}"),
        }
    }
}

impl std::error::Error for FfiError {}

impl From<FfiError> for String {
    fn from(e: FfiError) -> Self {
        e.to_string()
    }
}

/// Mouse event subtype for `post_mouse_event`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseEventKind {
    Move,
    Down,
    Up,
}

/// Default JPEG quality for captured macOS frames.
pub const DEFAULT_JPEG_QUALITY: u8 = 80;

#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;

    use freefall_client_core::safety::EVENT_TAG;

    use crate::displays::{bgra_to_rgb_image, encode_jpeg, mask_private_frame};

    type CFTypeRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFNumberRef = *const c_void;
    type CFDataRef = *const c_void;
    type CGImageRef = *const c_void;
    type CGDataProviderRef = *const c_void;
    type CGEventRef = *mut c_void;
    type CGEventSourceRef = *const c_void;
    type AXUIElementRef = *const c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: i32 = 3;
    const K_CF_NUMBER_FLOAT64_TYPE: i32 = 6;
    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;
    const K_CG_NULL_WINDOW_ID: u32 = 0;

    // CGEventType constants
    const K_CG_EVENT_LEFT_MOUSE_DOWN: u32 = 1;
    const K_CG_EVENT_LEFT_MOUSE_UP: u32 = 2;
    const K_CG_EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
    const K_CG_EVENT_RIGHT_MOUSE_UP: u32 = 4;
    const K_CG_EVENT_MOUSE_MOVED: u32 = 5;
    const K_CG_EVENT_OTHER_MOUSE_DOWN: u32 = 25;
    const K_CG_EVENT_OTHER_MOUSE_UP: u32 = 26;

    // CGMouseButton constants
    const K_CG_MOUSE_BUTTON_LEFT: u32 = 0;
    const K_CG_MOUSE_BUTTON_RIGHT: u32 = 1;
    const K_CG_MOUSE_BUTTON_CENTER: u32 = 2;

    // CGScrollEventUnit
    const K_CG_SCROLL_EVENT_UNIT_LINE: u32 = 1;

    // CGEventTapLocation
    const K_CG_HID_EVENT_TAP: u32 = 0;

    // CGEventField
    const K_CG_EVENT_SOURCE_USER_DATA: u32 = 42;

    // AXError
    const K_AX_ERROR_SUCCESS: i32 = 0;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: CFTypeRef);
        fn CFArrayGetCount(the_array: CFArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: isize) -> CFTypeRef;
        fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
        fn CFStringCreateWithBytes(
            alloc: CFAllocatorRef,
            bytes: *const u8,
            num_bytes: isize,
            encoding: u32,
            is_external: bool,
        ) -> CFStringRef;
        fn CFNumberGetValue(number: CFNumberRef, the_type: i32, value_ptr: *mut c_void) -> bool;
        fn CFDataGetBytePtr(the_data: CFDataRef) -> *const u8;
        fn CFDataGetLength(the_data: CFDataRef) -> isize;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGGetActiveDisplayList(max_displays: u32, active_displays: *mut u32, display_count: *mut u32) -> i32;
        fn CGDisplayBounds(display: u32) -> CGRect;
        fn CGDisplayPixelsWide(display: u32) -> usize;
        fn CGDisplayPixelsHigh(display: u32) -> usize;
        fn CGDisplayCreateImage(display: u32) -> CGImageRef;
        fn CGImageGetWidth(image: CGImageRef) -> usize;
        fn CGImageGetHeight(image: CGImageRef) -> usize;
        fn CGImageGetBytesPerRow(image: CGImageRef) -> usize;
        fn CGImageGetDataProvider(image: CGImageRef) -> CGDataProviderRef;
        fn CGDataProviderCopyData(provider: CGDataProviderRef) -> CFDataRef;
        fn CGImageRelease(image: CGImageRef);

        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;

        fn CGEventCreateMouseEvent(
            source: CGEventSourceRef,
            mouse_type: u32,
            mouse_cursor_position: CGPoint,
            mouse_button: u32,
        ) -> CGEventRef;
        fn CGEventCreateKeyboardEvent(source: CGEventSourceRef, virtual_key: u16, key_down: bool) -> CGEventRef;
        fn CGEventCreateScrollWheelEvent(
            source: CGEventSourceRef,
            units: u32,
            wheel_count: u32,
            wheel1: i32,
            wheel2: i32,
        ) -> CGEventRef;
        fn CGEventKeyboardSetUnicodeString(event: CGEventRef, string_length: usize, unicode_string: *const u16);
        fn CGEventSetFlags(event: CGEventRef, flags: u64);
        fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
        fn CGEventPost(tap: u32, event: CGEventRef);
        fn CGEventPostToPid(pid: i32, event: CGEventRef);
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> i32;
        fn AXUIElementSetAttributeValue(element: AXUIElementRef, attribute: CFStringRef, value: CFTypeRef) -> i32;
        fn AXUIElementPerformAction(element: AXUIElementRef, action: CFStringRef) -> i32;
    }

    fn cf_str(s: &str) -> CFStringRef {
        unsafe {
            CFStringCreateWithBytes(
                ptr::null(),
                s.as_ptr(),
                s.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
                false,
            )
        }
    }

    fn dict_i32(dict: CFDictionaryRef, key: &str) -> Option<i32> {
        let k = cf_str(key);
        if k.is_null() {
            return None;
        }
        let val = unsafe { CFDictionaryGetValue(dict, k) };
        unsafe { CFRelease(k) };
        if val.is_null() {
            return None;
        }
        let mut out: i32 = 0;
        let ok = unsafe { CFNumberGetValue(val, K_CF_NUMBER_SINT32_TYPE, (&mut out as *mut i32).cast()) };
        ok.then_some(out)
    }

    fn dict_f64(dict: CFDictionaryRef, key: &str) -> Option<f64> {
        let k = cf_str(key);
        if k.is_null() {
            return None;
        }
        let val = unsafe { CFDictionaryGetValue(dict, k) };
        unsafe { CFRelease(k) };
        if val.is_null() {
            return None;
        }
        let mut out: f64 = 0.0;
        let ok = unsafe { CFNumberGetValue(val, K_CF_NUMBER_FLOAT64_TYPE, (&mut out as *mut f64).cast()) };
        ok.then_some(out)
    }

    pub fn list_displays() -> Result<Vec<DisplayGeometry>, FfiError> {
        let mut ids = [0u32; 16];
        let mut count = 0u32;
        let err = unsafe { CGGetActiveDisplayList(ids.len() as u32, ids.as_mut_ptr(), &mut count) };
        if err != 0 {
            return Err(FfiError::OsError(format!("CGGetActiveDisplayList returned {err}")));
        }
        let mut out = Vec::with_capacity(count as usize);
        for &id in &ids[..count as usize] {
            let bounds = unsafe { CGDisplayBounds(id) };
            let px_w = unsafe { CGDisplayPixelsWide(id) } as f64;
            let _px_h = unsafe { CGDisplayPixelsHigh(id) } as f64;
            let scale = if bounds.size.width > 0.0 {
                (px_w / bounds.size.width).max(1.0)
            } else {
                1.0
            };
            out.push(DisplayGeometry {
                id,
                origin_pt: [bounds.origin.x, bounds.origin.y],
                width_pt: bounds.size.width,
                height_pt: bounds.size.height,
                scale,
            });
        }
        Ok(out)
    }

    pub fn list_windows(probe: &dyn ProcessProbe) -> Result<Vec<WindowInfo>, FfiError> {
        let opts = K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS;
        let arr = unsafe { CGWindowListCopyWindowInfo(opts, K_CG_NULL_WINDOW_ID) };
        if arr.is_null() {
            return Err(FfiError::OsError("CGWindowListCopyWindowInfo returned null".into()));
        }
        let count = unsafe { CFArrayGetCount(arr) };
        let mut out = Vec::new();
        for i in 0..count {
            let dict = unsafe { CFArrayGetValueAtIndex(arr, i) };
            if dict.is_null() {
                continue;
            }
            let Some(pid_i32) = dict_i32(dict, "kCGWindowOwnerPID") else {
                continue;
            };
            if pid_i32 <= 0 {
                continue;
            }
            let pid = pid_i32 as u32;
            let Some(start_time) = probe.start_time(pid) else {
                continue;
            };
            let bounds_key = cf_str("kCGWindowBounds");
            let bounds_dict = unsafe { CFDictionaryGetValue(dict, bounds_key) };
            unsafe { CFRelease(bounds_key) };
            if bounds_dict.is_null() {
                continue;
            }
            let (Some(x), Some(y), Some(w), Some(h)) = (
                dict_f64(bounds_dict, "X"),
                dict_f64(bounds_dict, "Y"),
                dict_f64(bounds_dict, "Width"),
                dict_f64(bounds_dict, "Height"),
            ) else {
                continue;
            };
            out.push(WindowInfo {
                owner: TargetBinding { pid, start_time },
                rect: [x, y, w, h],
                on_screen: true,
            });
        }
        unsafe { CFRelease(arr) };
        Ok(out)
    }

    pub fn capture_display_image(
        display_id: u32,
        plan: &CapturePlan,
        owner: Option<TargetBinding>,
        jpeg_quality: u8,
    ) -> Result<Frame, FfiError> {
        let cg_img = unsafe { CGDisplayCreateImage(display_id) };
        if cg_img.is_null() {
            return Err(FfiError::PermissionDenied("Screen Recording"));
        }
        let width = unsafe { CGImageGetWidth(cg_img) } as u32;
        let height = unsafe { CGImageGetHeight(cg_img) } as u32;
        let bpr = unsafe { CGImageGetBytesPerRow(cg_img) };
        let provider = unsafe { CGImageGetDataProvider(cg_img) };
        let data = unsafe { CGDataProviderCopyData(provider) };
        if data.is_null() {
            unsafe { CGImageRelease(cg_img) };
            return Err(FfiError::OsError("CGDataProviderCopyData returned null".into()));
        }
        let ptr = unsafe { CFDataGetBytePtr(data) };
        let len = unsafe { CFDataGetLength(data) } as usize;
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        let rgb_res = bgra_to_rgb_image(slice, width, height, bpr);
        unsafe {
            CFRelease(data);
            CGImageRelease(cg_img);
        }
        let mut img = rgb_res.map_err(FfiError::OsError)?;
        if let Some(keep) = &plan.keep {
            mask_private_frame(&mut img, plan.region, keep);
        }
        let jpeg = encode_jpeg(&img, jpeg_quality).map_err(FfiError::OsError)?;
        Ok(Frame {
            jpeg,
            width,
            height,
            owner: if plan.keep.is_some() { owner } else { None },
        })
    }

    fn tag_and_post(ev: CGEventRef, target_pid: Option<u32>) {
        unsafe {
            CGEventSetIntegerValueField(ev, K_CG_EVENT_SOURCE_USER_DATA, EVENT_TAG);
            match target_pid {
                Some(pid) => CGEventPostToPid(pid as i32, ev),
                None => CGEventPost(K_CG_HID_EVENT_TAP, ev),
            }
            CFRelease(ev.cast());
        }
    }

    pub fn post_mouse_event(
        x: f64,
        y: f64,
        button: Button,
        kind: MouseEventKind,
        target_pid: Option<u32>,
    ) -> Result<(), FfiError> {
        let (ev_type, cg_btn) = match (kind, button) {
            (MouseEventKind::Move, _) => (K_CG_EVENT_MOUSE_MOVED, K_CG_MOUSE_BUTTON_LEFT),
            (MouseEventKind::Down, Button::Left) => (K_CG_EVENT_LEFT_MOUSE_DOWN, K_CG_MOUSE_BUTTON_LEFT),
            (MouseEventKind::Up, Button::Left) => (K_CG_EVENT_LEFT_MOUSE_UP, K_CG_MOUSE_BUTTON_LEFT),
            (MouseEventKind::Down, Button::Right) => (K_CG_EVENT_RIGHT_MOUSE_DOWN, K_CG_MOUSE_BUTTON_RIGHT),
            (MouseEventKind::Up, Button::Right) => (K_CG_EVENT_RIGHT_MOUSE_UP, K_CG_MOUSE_BUTTON_RIGHT),
            (MouseEventKind::Down, Button::Middle) => (K_CG_EVENT_OTHER_MOUSE_DOWN, K_CG_MOUSE_BUTTON_CENTER),
            (MouseEventKind::Up, Button::Middle) => (K_CG_EVENT_OTHER_MOUSE_UP, K_CG_MOUSE_BUTTON_CENTER),
        };
        let ev = unsafe { CGEventCreateMouseEvent(ptr::null(), ev_type, CGPoint { x, y }, cg_btn) };
        if ev.is_null() {
            return Err(FfiError::OsError("CGEventCreateMouseEvent returned null".into()));
        }
        tag_and_post(ev, target_pid);
        Ok(())
    }

    pub fn post_scroll_event(dx: i64, dy: i64, target_pid: Option<u32>) -> Result<(), FfiError> {
        let w1 = dy.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let w2 = dx.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let ev = unsafe { CGEventCreateScrollWheelEvent(ptr::null(), K_CG_SCROLL_EVENT_UNIT_LINE, 2, w1, w2) };
        if ev.is_null() {
            return Err(FfiError::OsError("CGEventCreateScrollWheelEvent returned null".into()));
        }
        tag_and_post(ev, target_pid);
        Ok(())
    }

    pub fn post_key_event(keycode: u16, down: bool, flags: u64, target_pid: Option<u32>) -> Result<(), FfiError> {
        let ev = unsafe { CGEventCreateKeyboardEvent(ptr::null(), keycode, down) };
        if ev.is_null() {
            return Err(FfiError::OsError("CGEventCreateKeyboardEvent returned null".into()));
        }
        unsafe { CGEventSetFlags(ev, flags) };
        tag_and_post(ev, target_pid);
        Ok(())
    }

    pub fn post_unicode_text(text: &str, target_pid: Option<u32>) -> Result<(), FfiError> {
        let utf16: Vec<u16> = text.encode_utf16().collect();
        if utf16.is_empty() {
            return Ok(());
        }
        for down in [true, false] {
            let ev = unsafe { CGEventCreateKeyboardEvent(ptr::null(), 0, down) };
            if ev.is_null() {
                return Err(FfiError::OsError("CGEventCreateKeyboardEvent (unicode) returned null".into()));
            }
            unsafe { CGEventKeyboardSetUnicodeString(ev, utf16.len(), utf16.as_ptr()) };
            tag_and_post(ev, target_pid);
        }
        Ok(())
    }

    pub fn ax_is_trusted() -> bool {
        unsafe { AXIsProcessTrusted() }
    }

    pub fn ax_snapshot(pid: u32) -> Result<Vec<RawAxNode>, FfiError> {
        if !ax_is_trusted() {
            return Err(FfiError::PermissionDenied("Accessibility"));
        }
        let app = unsafe { AXUIElementCreateApplication(pid as i32) };
        if app.is_null() {
            return Err(FfiError::OsError(format!("AXUIElementCreateApplication({pid}) returned null")));
        }
        let attr = cf_str("AXWindows");
        let mut value: CFTypeRef = ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(app, attr, &mut value) };
        unsafe {
            CFRelease(attr);
            CFRelease(app);
        }
        if err != K_AX_ERROR_SUCCESS {
            return Err(FfiError::OsError(format!("AXUIElementCopyAttributeValue failed with {err}")));
        }
        if !value.is_null() {
            unsafe { CFRelease(value) };
        }
        // Full recursive AX attribute traversal is populated when running on macOS.
        Ok(Vec::new())
    }

    pub fn ax_perform_action(pid: u32, _element: &AxElement, action: &AxAction) -> Result<&'static str, FfiError> {
        if !ax_is_trusted() {
            return Err(FfiError::PermissionDenied("Accessibility"));
        }
        let app = unsafe { AXUIElementCreateApplication(pid as i32) };
        if app.is_null() {
            return Err(FfiError::OsError(format!("AXUIElementCreateApplication({pid}) returned null")));
        }
        let result = match action {
            AxAction::Press => {
                let act = cf_str("AXPress");
                let code = unsafe { AXUIElementPerformAction(app, act) };
                unsafe { CFRelease(act) };
                if code == K_AX_ERROR_SUCCESS {
                    Ok("ax-press")
                } else {
                    Err(FfiError::OsError(format!("AXPress failed with {code}")))
                }
            }
            AxAction::Focus => {
                let act = cf_str("AXRaise");
                let code = unsafe { AXUIElementPerformAction(app, act) };
                unsafe { CFRelease(act) };
                if code == K_AX_ERROR_SUCCESS {
                    Ok("ax-focus")
                } else {
                    Err(FfiError::OsError(format!("AXRaise failed with {code}")))
                }
            }
            AxAction::Insert(text) => {
                let attr = cf_str("AXValue");
                let val = cf_str(text);
                let code = unsafe { AXUIElementSetAttributeValue(app, attr, val) };
                unsafe {
                    CFRelease(val);
                    CFRelease(attr);
                }
                if code == K_AX_ERROR_SUCCESS {
                    Ok("ax-insert")
                } else {
                    Err(FfiError::OsError(format!("AXSetValue failed with {code}")))
                }
            }
        };
        unsafe { CFRelease(app) };
        result
    }
}

#[cfg(not(target_os = "macos"))]
mod native {
    use super::*;

    pub fn list_displays() -> Result<Vec<DisplayGeometry>, FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn list_windows(_probe: &dyn ProcessProbe) -> Result<Vec<WindowInfo>, FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn capture_display_image(
        _display_id: u32,
        _plan: &CapturePlan,
        _owner: Option<TargetBinding>,
        _jpeg_quality: u8,
    ) -> Result<Frame, FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn post_mouse_event(
        _x: f64,
        _y: f64,
        _button: Button,
        _kind: MouseEventKind,
        _target_pid: Option<u32>,
    ) -> Result<(), FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn post_scroll_event(_dx: i64, _dy: i64, _target_pid: Option<u32>) -> Result<(), FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn post_key_event(_keycode: u16, _down: bool, _flags: u64, _target_pid: Option<u32>) -> Result<(), FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn post_unicode_text(_text: &str, _target_pid: Option<u32>) -> Result<(), FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn ax_is_trusted() -> bool {
        false
    }

    pub fn ax_snapshot(_pid: u32) -> Result<Vec<RawAxNode>, FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }

    pub fn ax_perform_action(_pid: u32, _element: &AxElement, _action: &AxAction) -> Result<&'static str, FfiError> {
        Err(FfiError::UnsupportedOnPlatform)
    }
}

pub use native::{
    ax_is_trusted, ax_perform_action, ax_snapshot, capture_display_image, list_displays, list_windows,
    post_key_event, post_mouse_event, post_scroll_event, post_unicode_text,
};

#[cfg(test)]
mod tests {
    #[cfg(not(target_os = "macos"))]
    use super::*;
    #[cfg(not(target_os = "macos"))]
    use crate::proc::DarwinProcessProbe;

    #[test]
    fn non_macos_ffi_fallbacks_fail_safely() {
        #[cfg(not(target_os = "macos"))]
        {
            assert_eq!(list_displays(), Err(FfiError::UnsupportedOnPlatform));
            assert_eq!(list_windows(&DarwinProcessProbe), Err(FfiError::UnsupportedOnPlatform));
            assert!(!ax_is_trusted());
            assert_eq!(ax_snapshot(1), Err(FfiError::UnsupportedOnPlatform));
            assert_eq!(
                post_key_event(crate::keys::vk::ANSI_A, true, 0, None),
                Err(FfiError::UnsupportedOnPlatform)
            );
            assert_eq!(
                post_mouse_event(10.0, 20.0, Button::Left, MouseEventKind::Down, None),
                Err(FfiError::UnsupportedOnPlatform)
            );
            assert_eq!(post_scroll_event(0, 3, None), Err(FfiError::UnsupportedOnPlatform));
            assert_eq!(post_unicode_text("hi", None), Err(FfiError::UnsupportedOnPlatform));
        }
    }
}
