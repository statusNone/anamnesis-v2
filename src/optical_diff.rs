// SPDX-License-Identifier: MIT
//! Bounded Myers shortest edit script for a pair of verified revisions.

use std::{fmt::Write, time::Instant};

#[derive(Clone, Copy, Debug)]
pub struct DiffConfig {
    pub max_units: usize,
    pub max_edit_distance: usize,
    pub context_units: usize,
}
impl Default for DiffConfig {
    fn default() -> Self {
        Self {
            max_units: 512,
            max_edit_distance: 64,
            context_units: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OpticalDiff {
    pub text: String,
    /// Edit counts are for the rendered comparison. Summary mode makes no edit claims.
    pub added_units: usize,
    pub removed_units: usize,
    pub unchanged_units: usize,
    pub similarity: f32,
    pub fell_back_to_summary: bool,
    pub diff_us: u64,
}

fn prefix(s: &str, cap: usize) -> &str {
    &s[..s.floor_char_boundary(s.len().min(cap))]
}

fn units(text: &str, lines: bool, limit: usize) -> Vec<&str> {
    if lines {
        return text.lines().take(limit + 1).collect();
    }
    let mut start = 0;
    let mut result = Vec::new();
    for (i, c) in text.char_indices() {
        let end = i + c.len_utf8();
        if matches!(c, '。' | '！' | '？')
            || (matches!(c, '.' | '?' | '!')
                && text[end..].chars().next().is_none_or(char::is_whitespace))
        {
            result.push(text[start..end].trim());
            start = end;
            if result.len() > limit {
                return result;
            }
        }
    }
    if !text[start..].trim().is_empty() {
        result.push(text[start..].trim());
    }
    result
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Keep,
    Add,
    Remove,
}

// k = x - y. Each frontier records the furthest x reachable at edit depth d.
fn script(a: &[&str], b: &[&str], cap: usize) -> Option<Vec<Op>> {
    if a.len().abs_diff(b.len()) > cap {
        return None;
    }
    let offset = cap + 1;
    let mut frontier = vec![0usize; 2 * cap + 3];
    let mut history = Vec::new();
    for d in 0..=cap {
        for k in (offset - d..=offset + d).step_by(2) {
            let down = k == offset - d || (k != offset + d && frontier[k - 1] < frontier[k + 1]);
            let mut x = if down {
                frontier[k + 1]
            } else {
                frontier[k - 1] + 1
            };
            let mut y = x + offset - k;
            while x < a.len() && y < b.len() && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            frontier[k] = x;
            if x == a.len() && y == b.len() {
                let mut ops = Vec::with_capacity(x + y);
                for depth in (1..=d).rev() {
                    let prev: &Vec<usize> = &history[depth - 1];
                    let diag = x + offset - y;
                    let down = diag == offset - depth
                        || (diag != offset + depth && prev[diag - 1] < prev[diag + 1]);
                    let px = if down { prev[diag + 1] } else { prev[diag - 1] };
                    let snake = x - px - usize::from(!down);
                    ops.extend(std::iter::repeat_n(Op::Keep, snake));
                    ops.push(if down { Op::Add } else { Op::Remove });
                    x = px;
                    y -= snake + usize::from(down);
                }
                ops.extend(std::iter::repeat_n(Op::Keep, x));
                ops.reverse();
                return Some(ops);
            }
        }
        history.push(frontier.clone());
    }
    None
}

pub fn optical_diff(
    earlier_name: &str,
    earlier: &str,
    updated_name: &str,
    updated: &str,
    cfg: DiffConfig,
) -> OpticalDiff {
    render(earlier_name, earlier, updated_name, updated, cfg, true)
}

pub(crate) fn render(
    earlier_name: &str,
    earlier: &str,
    updated_name: &str,
    updated: &str,
    cfg: DiffConfig,
    ordered: bool,
) -> OpticalDiff {
    let now = Instant::now();
    let (before, after) = if ordered {
        ("Earlier", "Updated")
    } else {
        ("First", "Second")
    };
    let mut out = OpticalDiff {
        text: if ordered {
            format!(
                "The updated version from {} supersedes the earlier version from {}.\n",
                prefix(updated_name, 256),
                prefix(earlier_name, 256)
            )
        } else {
            format!(
                "Comparing the first passage from {} with the second passage from {}.\n",
                prefix(earlier_name, 256),
                prefix(updated_name, 256)
            )
        },
        added_units: 0,
        removed_units: 0,
        unchanged_units: 0,
        similarity: 0.,
        fell_back_to_summary: true,
        diff_us: 0,
    };
    let limit = cfg.max_units.min(2048);
    if earlier.len().max(updated.len()) <= 64 * 1024 {
        let lines = earlier.trim_end().contains('\n') || updated.trim_end().contains('\n');
        let a = units(earlier, lines, limit);
        let b = units(updated, lines, limit);
        if a.len().max(b.len()) <= limit {
            if let Some(ops) = script(&a, &b, cfg.max_edit_distance.min(128)) {
                out.fell_back_to_summary = false;
                let (mut x, mut y) = (0, 0);
                let mut shown_until = 0;
                let mut changes = ops
                    .iter()
                    .enumerate()
                    .filter(|(_, op)| **op != Op::Keep)
                    .map(|(i, _)| i)
                    .peekable();
                let mut omitted = false;
                for (i, op) in ops.iter().enumerate() {
                    if changes.peek() == Some(&i) {
                        changes.next();
                        shown_until = i.saturating_add(cfg.context_units).saturating_add(1);
                    }
                    let visible = i < shown_until
                        || changes.peek().is_some_and(|j| j - i <= cfg.context_units);
                    if omitted && visible {
                        out.text.push('\n');
                    }
                    omitted = !visible;
                    match op {
                        Op::Keep => {
                            if visible {
                                let _ = writeln!(out.text, "Context  {}", a[x]);
                            }
                            x += 1;
                            y += 1;
                            out.unchanged_units += 1;
                        }
                        Op::Remove => {
                            let _ = writeln!(out.text, "{before}  {}", a[x]);
                            x += 1;
                            out.removed_units += 1;
                        }
                        Op::Add => {
                            let _ = writeln!(out.text, "{after}  {}", b[y]);
                            y += 1;
                            out.added_units += 1;
                        }
                    }
                }
                if out.added_units + out.removed_units == 0 {
                    out.text.push_str("The versions are identical.\n");
                }
                out.similarity = if x + y == 0 {
                    1.
                } else {
                    (2 * out.unchanged_units) as f32 / (x + y) as f32
                };
            }
        }
    }
    if out.fell_back_to_summary {
        let _ = writeln!(
            out.text,
            "Comparison limit reached. {before} opening  {}\n{after} opening  {}",
            prefix(earlier, 256),
            prefix(updated, 256)
        );
    }
    out.diff_us = now.elapsed().as_micros() as u64;
    out
}
