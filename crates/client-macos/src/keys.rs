//! macOS virtual keycodes (Carbon `HIToolbox/Events.h` `kVK_*`) and chord planner.
//!
//! Pure Rust and testable on any OS. Maps Freefall's canonical key names
//! (letters, digits, punctuation, navigation, F1-F12, and modifiers) to macOS
//! virtual keycodes and `CGEventFlags` bitmasks, and expands chord expressions
//! such as `"press cmd+t"` or `"cmd+shift+s"` into ordered key-down / key-up
//! actions.

use serde::{Deserialize, Serialize};

/// Carbon `CGEventFlags` bitmask constants (`CGEventTypes.h`).
pub mod flags {
    pub const NONE: u64 = 0;
    pub const ALPHA_SHIFT: u64 = 0x0001_0000;
    pub const SHIFT: u64 = 0x0002_0000;
    pub const CONTROL: u64 = 0x0004_0000;
    pub const ALTERNATE: u64 = 0x0008_0000;
    pub const COMMAND: u64 = 0x0010_0000;
    pub const SECONDARY_FN: u64 = 0x0080_0000;
}

/// Carbon virtual keycode constants (`HIToolbox/Events.h`).
pub mod vk {
    // ANSI letters
    pub const ANSI_A: u16 = 0x00;
    pub const ANSI_S: u16 = 0x01;
    pub const ANSI_D: u16 = 0x02;
    pub const ANSI_F: u16 = 0x03;
    pub const ANSI_H: u16 = 0x04;
    pub const ANSI_G: u16 = 0x05;
    pub const ANSI_Z: u16 = 0x06;
    pub const ANSI_X: u16 = 0x07;
    pub const ANSI_C: u16 = 0x08;
    pub const ANSI_V: u16 = 0x09;
    pub const ANSI_B: u16 = 0x0B;
    pub const ANSI_Q: u16 = 0x0C;
    pub const ANSI_W: u16 = 0x0D;
    pub const ANSI_E: u16 = 0x0E;
    pub const ANSI_R: u16 = 0x0F;
    pub const ANSI_Y: u16 = 0x10;
    pub const ANSI_T: u16 = 0x11;
    pub const ANSI_O: u16 = 0x1F;
    pub const ANSI_U: u16 = 0x20;
    pub const ANSI_I: u16 = 0x22;
    pub const ANSI_P: u16 = 0x23;
    pub const ANSI_L: u16 = 0x25;
    pub const ANSI_J: u16 = 0x26;
    pub const ANSI_K: u16 = 0x28;
    pub const ANSI_N: u16 = 0x2D;
    pub const ANSI_M: u16 = 0x2E;

    // ANSI digits
    pub const ANSI_1: u16 = 0x12;
    pub const ANSI_2: u16 = 0x13;
    pub const ANSI_3: u16 = 0x14;
    pub const ANSI_4: u16 = 0x15;
    pub const ANSI_6: u16 = 0x16;
    pub const ANSI_5: u16 = 0x17;
    pub const ANSI_9: u16 = 0x19;
    pub const ANSI_7: u16 = 0x1A;
    pub const ANSI_8: u16 = 0x1C;
    pub const ANSI_0: u16 = 0x1D;

    // ANSI punctuation
    pub const ANSI_EQUAL: u16 = 0x18;
    pub const ANSI_MINUS: u16 = 0x1B;
    pub const ANSI_RIGHT_BRACKET: u16 = 0x1E;
    pub const ANSI_LEFT_BRACKET: u16 = 0x21;
    pub const ANSI_QUOTE: u16 = 0x27;
    pub const ANSI_SEMICOLON: u16 = 0x29;
    pub const ANSI_BACKSLASH: u16 = 0x2A;
    pub const ANSI_COMMA: u16 = 0x2B;
    pub const ANSI_SLASH: u16 = 0x2C;
    pub const ANSI_PERIOD: u16 = 0x2F;
    pub const ANSI_GRAVE: u16 = 0x32;

    // Layout-independent special & editing keys
    pub const RETURN: u16 = 0x24;
    pub const TAB: u16 = 0x30;
    pub const SPACE: u16 = 0x31;
    pub const DELETE: u16 = 0x33;
    pub const ESCAPE: u16 = 0x35;
    pub const RIGHT_COMMAND: u16 = 0x36;
    pub const COMMAND: u16 = 0x37;
    pub const SHIFT: u16 = 0x38;
    pub const CAPS_LOCK: u16 = 0x39;
    pub const OPTION: u16 = 0x3A;
    pub const CONTROL: u16 = 0x3B;
    pub const RIGHT_SHIFT: u16 = 0x3C;
    pub const RIGHT_OPTION: u16 = 0x3D;
    pub const RIGHT_CONTROL: u16 = 0x3E;
    pub const FUNCTION: u16 = 0x3F;

    // Media & volume
    pub const VOLUME_UP: u16 = 0x48;
    pub const VOLUME_DOWN: u16 = 0x49;
    pub const MUTE: u16 = 0x4A;

    // Function keys F1-F12
    pub const F1: u16 = 0x7A;
    pub const F2: u16 = 0x78;
    pub const F3: u16 = 0x63;
    pub const F4: u16 = 0x76;
    pub const F5: u16 = 0x60;
    pub const F6: u16 = 0x61;
    pub const F7: u16 = 0x62;
    pub const F8: u16 = 0x64;
    pub const F9: u16 = 0x65;
    pub const F10: u16 = 0x6D;
    pub const F11: u16 = 0x67;
    pub const F12: u16 = 0x6F;

    // Navigation & arrows
    pub const HELP: u16 = 0x72;
    pub const HOME: u16 = 0x73;
    pub const PAGE_UP: u16 = 0x74;
    pub const FORWARD_DELETE: u16 = 0x75;
    pub const END: u16 = 0x77;
    pub const PAGE_DOWN: u16 = 0x79;
    pub const LEFT_ARROW: u16 = 0x7B;
    pub const RIGHT_ARROW: u16 = 0x7C;
    pub const DOWN_ARROW: u16 = 0x7D;
    pub const UP_ARROW: u16 = 0x7E;
}

/// Look up the macOS virtual keycode for a canonical or aliased key name.
pub fn keycode(key: &str) -> Result<u16, String> {
    let k = key.trim().to_ascii_lowercase();
    let code = match k.as_str() {
        // Letters
        "a" => vk::ANSI_A,
        "b" => vk::ANSI_B,
        "c" => vk::ANSI_C,
        "d" => vk::ANSI_D,
        "e" => vk::ANSI_E,
        "f" => vk::ANSI_F,
        "g" => vk::ANSI_G,
        "h" => vk::ANSI_H,
        "i" => vk::ANSI_I,
        "j" => vk::ANSI_J,
        "k" => vk::ANSI_K,
        "l" => vk::ANSI_L,
        "m" => vk::ANSI_M,
        "n" => vk::ANSI_N,
        "o" => vk::ANSI_O,
        "p" => vk::ANSI_P,
        "q" => vk::ANSI_Q,
        "r" => vk::ANSI_R,
        "s" => vk::ANSI_S,
        "t" => vk::ANSI_T,
        "u" => vk::ANSI_U,
        "v" => vk::ANSI_V,
        "w" => vk::ANSI_W,
        "x" => vk::ANSI_X,
        "y" => vk::ANSI_Y,
        "z" => vk::ANSI_Z,

        // Digits
        "0" => vk::ANSI_0,
        "1" => vk::ANSI_1,
        "2" => vk::ANSI_2,
        "3" => vk::ANSI_3,
        "4" => vk::ANSI_4,
        "5" => vk::ANSI_5,
        "6" => vk::ANSI_6,
        "7" => vk::ANSI_7,
        "8" => vk::ANSI_8,
        "9" => vk::ANSI_9,

        // Punctuation
        "=" | "equal" | "equals" | "plus" => vk::ANSI_EQUAL,
        "-" | "minus" | "hyphen" => vk::ANSI_MINUS,
        "]" | "rightbracket" => vk::ANSI_RIGHT_BRACKET,
        "[" | "leftbracket" => vk::ANSI_LEFT_BRACKET,
        "'" | "quote" | "apostrophe" => vk::ANSI_QUOTE,
        ";" | "semicolon" => vk::ANSI_SEMICOLON,
        "\\" | "backslash" => vk::ANSI_BACKSLASH,
        "," | "comma" => vk::ANSI_COMMA,
        "/" | "slash" => vk::ANSI_SLASH,
        "." | "period" | "dot" => vk::ANSI_PERIOD,
        "`" | "grave" | "backtick" => vk::ANSI_GRAVE,

        // Special & editing keys
        "return" | "enter" => vk::RETURN,
        "tab" => vk::TAB,
        "space" | " " => vk::SPACE,
        "delete" | "backspace" | "del" => vk::DELETE,
        "escape" | "esc" => vk::ESCAPE,
        "forwarddelete" | "fwddelete" => vk::FORWARD_DELETE,
        "help" | "insert" => vk::HELP,
        "home" => vk::HOME,
        "end" => vk::END,
        "pageup" | "pgup" => vk::PAGE_UP,
        "pagedown" | "pgdn" | "pgdown" => vk::PAGE_DOWN,

        // Arrows
        "left" | "leftarrow" => vk::LEFT_ARROW,
        "right" | "rightarrow" => vk::RIGHT_ARROW,
        "down" | "downarrow" => vk::DOWN_ARROW,
        "up" | "uparrow" => vk::UP_ARROW,

        // Function keys F1-F12
        "f1" => vk::F1,
        "f2" => vk::F2,
        "f3" => vk::F3,
        "f4" => vk::F4,
        "f5" => vk::F5,
        "f6" => vk::F6,
        "f7" => vk::F7,
        "f8" => vk::F8,
        "f9" => vk::F9,
        "f10" => vk::F10,
        "f11" => vk::F11,
        "f12" => vk::F12,

        // Modifiers
        "cmd" | "command" | "super" | "meta" | "win" => vk::COMMAND,
        "rightcmd" | "rightcommand" => vk::RIGHT_COMMAND,
        "shift" | "leftshift" => vk::SHIFT,
        "rightshift" => vk::RIGHT_SHIFT,
        "capslock" | "caps" => vk::CAPS_LOCK,
        "option" | "opt" | "alt" | "leftoption" | "leftalt" => vk::OPTION,
        "rightoption" | "rightopt" | "rightalt" => vk::RIGHT_OPTION,
        "control" | "ctrl" | "leftcontrol" | "leftctrl" => vk::CONTROL,
        "rightcontrol" | "rightctrl" => vk::RIGHT_CONTROL,
        "fn" | "function" => vk::FUNCTION,

        // Volume
        "volumeup" => vk::VOLUME_UP,
        "volumedown" => vk::VOLUME_DOWN,
        "mute" => vk::MUTE,

        _ => return Err(format!("unsupported macOS key: {key}")),
    };
    Ok(code)
}

/// Return the `CGEventFlags` mask corresponding to a modifier virtual keycode,
/// or `0` for non-modifier keys.
pub fn modifier_flag_for_code(code: u16) -> u64 {
    match code {
        vk::COMMAND | vk::RIGHT_COMMAND => flags::COMMAND,
        vk::SHIFT | vk::RIGHT_SHIFT => flags::SHIFT,
        vk::OPTION | vk::RIGHT_OPTION => flags::ALTERNATE,
        vk::CONTROL | vk::RIGHT_CONTROL => flags::CONTROL,
        vk::CAPS_LOCK => flags::ALPHA_SHIFT,
        vk::FUNCTION => flags::SECONDARY_FN,
        _ => flags::NONE,
    }
}

/// Return the `CGEventFlags` mask for a key name, or `0` if not a modifier.
pub fn modifier_flag(key: &str) -> u64 {
    keycode(key).map(modifier_flag_for_code).unwrap_or(flags::NONE)
}

/// True if `code` is a macOS modifier virtual keycode.
pub fn is_modifier(code: u16) -> bool {
    modifier_flag_for_code(code) != flags::NONE
}

/// True if `code` is the macOS Escape key (`kVK_Escape`).
pub fn is_escape(code: u16) -> bool {
    code == vk::ESCAPE
}

/// One low-level keyboard action planned for `CGEventCreateKeyboardEvent`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyAction {
    pub key: String,
    pub keycode: u16,
    pub down: bool,
    pub flags: u64,
}

/// Expand a slice of key names (e.g. `["cmd", "shift", "s"]`) into an ordered
/// sequence of key-down and key-up actions with cumulative modifier flags.
///
/// Modifiers are pressed before non-modifier keys and released in reverse order
/// after non-modifier keys.
pub fn plan_keys(keys: &[String]) -> Result<Vec<KeyAction>, String> {
    if keys.is_empty() {
        return Err("empty key chord".into());
    }
    let mut mods = Vec::new();
    let mut normals = Vec::new();
    for raw in keys {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("empty key in chord".into());
        }
        let code = keycode(trimmed)?;
        let normalized = trimmed.to_ascii_lowercase();
        if is_modifier(code) {
            if !mods.iter().any(|(_, c)| *c == code) {
                mods.push((normalized, code));
            }
        } else {
            normals.push((normalized, code));
        }
    }

    let ordered: Vec<(String, u16)> = mods.into_iter().chain(normals).collect();
    let mut actions = Vec::with_capacity(ordered.len() * 2);
    let mut active_flags = flags::NONE;

    // Key-downs in order: modifiers accumulate flags before primary keys fire.
    for (name, code) in &ordered {
        active_flags |= modifier_flag_for_code(*code);
        actions.push(KeyAction {
            key: name.clone(),
            keycode: *code,
            down: true,
            flags: active_flags,
        });
    }

    // Key-ups in reverse order: primary keys release while modifiers are still held.
    for (name, code) in ordered.iter().rev() {
        active_flags &= !modifier_flag_for_code(*code);
        actions.push(KeyAction {
            key: name.clone(),
            keycode: *code,
            down: false,
            flags: active_flags,
        });
    }

    Ok(actions)
}

/// Parse and plan a chord string such as `"press cmd+t"`, `"cmd+shift+s"`,
/// `"escape"`, or `"ctrl+option+left"`.
pub fn plan_chord(expr: &str) -> Result<Vec<KeyAction>, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err("empty chord expression".into());
    }
    let body = trimmed
        .strip_prefix("press ")
        .or_else(|| trimmed.strip_prefix("PRESS "))
        .or_else(|| trimmed.strip_prefix("hotkey "))
        .unwrap_or(trimmed)
        .trim();
    if body.is_empty() {
        return Err("empty chord expression".into());
    }
    let parts: Vec<String> = body.split('+').map(|s| s.trim().to_string()).collect();
    plan_keys(&parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_all_ansi_letters_and_digits() {
        assert_eq!(keycode("a"), Ok(vk::ANSI_A));
        assert_eq!(keycode("A"), Ok(vk::ANSI_A));
        assert_eq!(keycode("z"), Ok(vk::ANSI_Z));
        assert_eq!(keycode("t"), Ok(vk::ANSI_T));
        assert_eq!(keycode("s"), Ok(vk::ANSI_S));
        assert_eq!(keycode("0"), Ok(vk::ANSI_0));
        assert_eq!(keycode("1"), Ok(vk::ANSI_1));
        assert_eq!(keycode("9"), Ok(vk::ANSI_9));
        for ch in 'a'..='z' {
            assert!(keycode(&ch.to_string()).is_ok(), "missing letter {ch}");
        }
        for d in '0'..='9' {
            assert!(keycode(&d.to_string()).is_ok(), "missing digit {d}");
        }
    }

    #[test]
    fn maps_special_arrows_function_and_modifier_keys() {
        assert_eq!(keycode("return"), Ok(vk::RETURN));
        assert_eq!(keycode("enter"), Ok(vk::RETURN));
        assert_eq!(keycode("tab"), Ok(vk::TAB));
        assert_eq!(keycode("space"), Ok(vk::SPACE));
        assert_eq!(keycode("escape"), Ok(vk::ESCAPE));
        assert_eq!(keycode("esc"), Ok(vk::ESCAPE));
        assert_eq!(keycode("delete"), Ok(vk::DELETE));
        assert_eq!(keycode("backspace"), Ok(vk::DELETE));
        assert_eq!(keycode("forwarddelete"), Ok(vk::FORWARD_DELETE));

        assert_eq!(keycode("left"), Ok(vk::LEFT_ARROW));
        assert_eq!(keycode("right"), Ok(vk::RIGHT_ARROW));
        assert_eq!(keycode("up"), Ok(vk::UP_ARROW));
        assert_eq!(keycode("down"), Ok(vk::DOWN_ARROW));

        for n in 1..=12 {
            assert!(keycode(&format!("f{n}")).is_ok(), "missing f{n}");
        }
        assert!(keycode("f13").is_err());

        assert_eq!(keycode("cmd"), Ok(vk::COMMAND));
        assert_eq!(keycode("command"), Ok(vk::COMMAND));
        assert_eq!(keycode("shift"), Ok(vk::SHIFT));
        assert_eq!(keycode("option"), Ok(vk::OPTION));
        assert_eq!(keycode("alt"), Ok(vk::OPTION));
        assert_eq!(keycode("control"), Ok(vk::CONTROL));
        assert_eq!(keycode("ctrl"), Ok(vk::CONTROL));
        assert!(is_modifier(vk::COMMAND));
        assert!(is_modifier(vk::SHIFT));
        assert!(is_modifier(vk::OPTION));
        assert!(is_modifier(vk::CONTROL));
        assert!(!is_modifier(vk::ANSI_A));
        assert!(is_escape(vk::ESCAPE));
        assert!(!is_escape(vk::RETURN));
    }

    #[test]
    fn plans_cmd_t_chord_with_flags() {
        let actions = plan_chord("press cmd+t").unwrap();
        assert_eq!(
            actions,
            vec![
                KeyAction {
                    key: "cmd".into(),
                    keycode: vk::COMMAND,
                    down: true,
                    flags: flags::COMMAND,
                },
                KeyAction {
                    key: "t".into(),
                    keycode: vk::ANSI_T,
                    down: true,
                    flags: flags::COMMAND,
                },
                KeyAction {
                    key: "t".into(),
                    keycode: vk::ANSI_T,
                    down: false,
                    flags: flags::COMMAND,
                },
                KeyAction {
                    key: "cmd".into(),
                    keycode: vk::COMMAND,
                    down: false,
                    flags: flags::NONE,
                },
            ]
        );
    }

    #[test]
    fn plans_cmd_shift_s_chord_and_reorders_modifiers_first() {
        let actions = plan_chord("cmd+shift+s").unwrap();
        assert_eq!(actions.len(), 6);
        assert_eq!(actions[0].keycode, vk::COMMAND);
        assert!(actions[0].down);
        assert_eq!(actions[0].flags, flags::COMMAND);

        assert_eq!(actions[1].keycode, vk::SHIFT);
        assert!(actions[1].down);
        assert_eq!(actions[1].flags, flags::COMMAND | flags::SHIFT);

        assert_eq!(actions[2].keycode, vk::ANSI_S);
        assert!(actions[2].down);
        assert_eq!(actions[2].flags, flags::COMMAND | flags::SHIFT);

        assert_eq!(actions[3].keycode, vk::ANSI_S);
        assert!(!actions[3].down);
        assert_eq!(actions[3].flags, flags::COMMAND | flags::SHIFT);

        assert_eq!(actions[4].keycode, vk::SHIFT);
        assert!(!actions[4].down);
        assert_eq!(actions[4].flags, flags::COMMAND);

        assert_eq!(actions[5].keycode, vk::COMMAND);
        assert!(!actions[5].down);
        assert_eq!(actions[5].flags, flags::NONE);

        // Even if written as "s+cmd", modifier goes down first.
        let reordered = plan_chord("s+cmd").unwrap();
        assert_eq!(reordered[0].keycode, vk::COMMAND);
        assert_eq!(reordered[1].keycode, vk::ANSI_S);
    }

    #[test]
    fn rejects_empty_or_unknown_chords() {
        assert!(plan_chord("").is_err());
        assert!(plan_chord("press ").is_err());
        assert!(plan_chord("cmd+").is_err());
        assert!(plan_chord("cmd+hyperkey").is_err());
        assert!(plan_keys(&[]).is_err());
    }
}
