//! Terminal display-width, truncation, padding, and wrapped report formatting.
//!
//! Port of `freefall/console.py` and the report-wrapping helpers from
//! `freefall/cli.py`.

/// Minimum terminal width used when wrapping report lines.
pub const REPORT_MIN_WIDTH: usize = 24;

/// Alignment mode for [`pad`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
    Center,
}

/// True when `ch` is a zero-width combining mark or format character (`Mn`, `Me`, `Cf`).
fn is_zero_width(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        // Combining Diacritical Marks & extensions
        0x0300..=0x036F
        | 0x0483..=0x0489
        | 0x0591..=0x05BD
        | 0x05BF
        | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5
        | 0x05C7
        | 0x0610..=0x061A
        | 0x064B..=0x065F
        | 0x0670
        | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4
        | 0x06E7..=0x06E8
        | 0x06EA..=0x06ED
        | 0x0711
        | 0x0730..=0x074A
        | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF
        | 0x20D0..=0x20FF
        | 0xFE00..=0xFE0F
        | 0xFE20..=0xFE2F
        // Format characters (Cf): ZWSP, ZWNJ, ZWJ, directional marks, BOM, etc.
        | 0x00AD
        | 0x200B..=0x200F
        | 0x202A..=0x202E
        | 0x2060..=0x206F
        | 0xFEFF
        | 0xE0100..=0xE01EF
    )
}

/// True when `ch` occupies 2 columns on a terminal (East Asian Wide / Fullwidth / common emoji).
fn is_wide(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1100..=0x115F
        | 0x231A..=0x231B
        | 0x2329..=0x232A
        | 0x23E9..=0x23EC
        | 0x23F0
        | 0x23F3
        | 0x25FD..=0x25FE
        | 0x2614..=0x2615
        | 0x2648..=0x2653
        | 0x267F
        | 0x2693
        | 0x26A1
        | 0x26AA..=0x26AB
        | 0x26BD..=0x26BE
        | 0x26C4..=0x26C5
        | 0x26CE
        | 0x26D4
        | 0x26EA
        | 0x26F2..=0x26F3
        | 0x26F5
        | 0x26FA
        | 0x26FD
        | 0x2705
        | 0x270A..=0x270B
        | 0x2728
        | 0x274C
        | 0x274E
        | 0x2753..=0x2755
        | 0x2757
        | 0x2795..=0x2797
        | 0x27B0
        | 0x27BF
        | 0x2B1B..=0x2B1C
        | 0x2B50
        | 0x2B55
        | 0x2E80..=0x303E
        | 0x3041..=0x33FF
        | 0x3400..=0x4DBF
        | 0x4E00..=0xA4CF
        | 0xA960..=0xA97C
        | 0xAC00..=0xD7A3
        | 0xF900..=0xFAFF
        | 0xFE10..=0xFE19
        | 0xFE30..=0xFE6F
        | 0xFF01..=0xFF60
        | 0xFFE0..=0xFFE6
        | 0x1F300..=0x1F64F
        | 0x1F680..=0x1F6FF
        | 0x1F900..=0x1F9FF
        | 0x1FA70..=0x1FAFF
        | 0x20000..=0x2FFFD
        | 0x30000..=0x3FFFD
    )
}

/// Terminal column width of a single Unicode scalar value.
pub fn char_width(ch: char) -> usize {
    if is_zero_width(ch) {
        0
    } else if is_wide(ch) {
        2
    } else {
        1
    }
}

/// Number of columns `text` occupies on a terminal.
pub fn display_width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

/// Truncate `text` to at most `width` terminal columns, appending `ellipsis` when cut.
pub fn truncate(text: &str, width: usize, ellipsis: &str) -> String {
    if display_width(text) <= width {
        return text.to_string();
    }
    let ell_w = display_width(ellipsis);
    if width <= ell_w {
        return ellipsis.chars().take(width).collect();
    }
    let keep = width - ell_w;
    let mut kept = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let step = char_width(ch);
        if used + step > keep {
            break;
        }
        kept.push(ch);
        used += step;
    }
    kept.push_str(ellipsis);
    kept
}

/// Pad `text` with spaces to `width` terminal columns.
pub fn pad(text: &str, width: usize, align: Align) -> String {
    let fill = width.saturating_sub(display_width(text));
    if fill == 0 {
        return text.to_string();
    }
    match align {
        Align::Left => format!("{text}{}", " ".repeat(fill)),
        Align::Right => format!("{}{text}", " ".repeat(fill)),
        Align::Center => {
            let left = fill / 2;
            let right = fill - left;
            format!("{}{text}{}", " ".repeat(left), " ".repeat(right))
        }
    }
}

/// Determine terminal report width from `COLUMNS` (falling back to 80, min [`REPORT_MIN_WIDTH`]).
pub fn report_width() -> usize {
    let cols = std::env::var("COLUMNS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(80);
    cols.max(REPORT_MIN_WIDTH)
}

/// Word-wrap `text` into lines fitting `width` columns without breaking long words
/// or splitting on hyphens, indenting the first line with `initial_indent` and
/// subsequent lines with `subsequent_indent`.
fn wrap_words(
    text: &str,
    width: usize,
    initial_indent: &str,
    subsequent_indent: &str,
) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut current_indent = initial_indent;
    let mut current = String::from(current_indent);
    let mut current_w = display_width(current_indent);
    let mut has_word = false;

    for word in words {
        let w = display_width(word);
        if !has_word {
            current.push_str(word);
            current_w += w;
            has_word = true;
        } else if current_w + 1 + w <= width {
            current.push(' ');
            current.push_str(word);
            current_w += 1 + w;
        } else {
            lines.push(current);
            current_indent = subsequent_indent;
            current = String::from(current_indent);
            current.push_str(word);
            current_w = display_width(current_indent) + w;
            has_word = true;
        }
    }
    if has_word {
        lines.push(current);
    }
    lines
}

/// Wrap `text` into lines fitting `width` columns with a hanging indent under `first`.
pub fn report_lines_with_width(
    text: &str,
    width: usize,
    first: &str,
    rest: Option<&str>,
) -> Vec<String> {
    let width = width.max(REPORT_MIN_WIDTH);
    let first_w = display_width(first);
    if !first.trim().is_empty() && first_w > width.saturating_sub(8) {
        let indent = "    ";
        let mut out = vec![first.trim_end().to_string()];
        out.extend(wrap_words(text, width, indent, indent));
        return out;
    }
    let default_rest = " ".repeat(first_w);
    let subsequent = rest.unwrap_or(&default_rest);
    let out = wrap_words(text, width, first, subsequent);
    if out.is_empty() {
        vec![first.to_string()]
    } else {
        out
    }
}

/// Wrap `text` to the current terminal width using [`report_width`].
pub fn report_lines(text: &str, first: &str, rest: Option<&str>) -> Vec<String> {
    report_lines_with_width(text, report_width(), first, rest)
}

/// Print wrapped report lines to stdout.
pub fn print_report(text: &str, first: &str, rest: Option<&str>) {
    for line in report_lines(text, first, rest) {
        println!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_cjk_and_combining_width() {
        assert_eq!(display_width("hello"), 5);
        assert_eq!(display_width("日本語"), 6);
        assert_eq!(display_width("a日b"), 4);
        // 'e' + combining acute accent U+0301 -> 1 column
        assert_eq!(display_width("e\u{0301}"), 1);
        // Zero-width space -> 0 columns
        assert_eq!(display_width("a\u{200B}b"), 2);
    }

    #[test]
    fn truncate_ascii_and_cjk() {
        assert_eq!(truncate("short", 10, "..."), "short");
        assert_eq!(truncate("abcdefghij", 7, "..."), "abcd...");
        // Each CJK char is 2 cols; width 7 -> keep 4 cols (2 chars) + "..." (3 cols) = 7
        assert_eq!(truncate("日本語テスト", 7, "..."), "日本...");
        // width 6 -> keep 3 cols -> only 1 CJK char fits (2 cols) + "..." = 5 <= 6
        assert_eq!(truncate("日本語テスト", 6, "..."), "日...");
    }

    #[test]
    fn pad_alignments() {
        assert_eq!(pad("hi", 5, Align::Left), "hi   ");
        assert_eq!(pad("hi", 5, Align::Right), "   hi");
        assert_eq!(pad("hi", 5, Align::Center), " hi  ");
        assert_eq!(pad("日本", 6, Align::Right), "  日本");
        assert_eq!(pad("toolong", 4, Align::Left), "toolong");
    }

    #[test]
    fn report_lines_wraps_with_hanging_indent() {
        let lines = report_lines_with_width(
            "one two three four five six seven",
            28,
            "  1. ",
            None,
        );
        assert!(lines.len() >= 2);
        assert!(lines[0].starts_with("  1. one"));
        for line in &lines[1..] {
            assert!(line.starts_with("     "));
            assert!(display_width(line) <= 28);
        }
    }

    #[test]
    fn report_lines_drops_below_wide_prefix() {
        let lines = report_lines_with_width(
            "explanation text here",
            26,
            "  VeryLongPrefixLabel: ",
            None,
        );
        assert_eq!(lines[0], "  VeryLongPrefixLabel:");
        assert!(lines[1].starts_with("    explanation"));
    }
}
