// SPDX-License-Identifier: MIT
//! Bounded deterministic decomposition of independently answerable questions.

use crate::semantic::is_stopword;
use std::collections::HashSet;

pub(crate) const MAX_PARTS: usize = 4;

/// Split a numbered list, several questions, or distinct substantial semicolon
/// clauses. Returns the trimmed original when there is no compound query.
pub fn split_compound_query(query: &str) -> Vec<String> {
    compound_parts(query).unwrap_or_else(|| vec![query.trim().to_owned()])
}

// Keep the ordinary engine path allocation-free until a split is confirmed.
pub(crate) fn compound_parts(query: &str) -> Option<Vec<String>> {
    let q = query.trim();
    let mut markers = [(0, 0); MAX_PARTS + 1];
    let mut count = 0;
    let mut style = b' ';
    let mut questions = 0;
    let mut semicolon = false;
    for (i, ch) in q.char_indices() {
        match ch {
            '?' => questions += 1,
            ';' => semicolon = true,
            '(' | '1'..='5' => {
                if i != 0 && !q[..i].ends_with(|c: char| c.is_whitespace() || c == ':') {
                    continue;
                }
                let (kind, digit, len) = match &q.as_bytes()[i..] {
                    [b'(', d, b')', ..] => (b'(', *d, 3),
                    [d, b')', ..] => (b')', *d, 2),
                    [d, b'.', ..] if q[i + 2..].starts_with(char::is_whitespace) => (b'.', *d, 2),
                    _ => continue,
                };
                if digit != b'1' + count as u8 || (count > 0 && style != kind) {
                    continue;
                }
                style = kind;
                markers[count] = (i, i + len);
                count += 1;
                if count == markers.len() {
                    break;
                }
            }
            _ => {}
        }
    }

    if count >= 2 {
        let preamble = q[..markers[0].0].trim();
        let boilerplate = preamble.split(|c: char| !c.is_alphanumeric()).all(|word| {
            let w = word.to_ascii_lowercase();
            w.is_empty()
                || is_stopword(&w)
                || matches!(
                    w.as_str(),
                    "across"
                        | "two"
                        | "three"
                        | "four"
                        | "both"
                        | "books"
                        | "book"
                        | "library"
                        | "answer"
                        | "following"
                        | "questions"
                        | "please"
                        | "texts"
                        | "sources"
                        | "documents"
                        | "parts"
                )
        });
        let mut parts = Vec::new();
        for i in 0..count.min(MAX_PARTS) {
            let end = if i + 1 < count {
                markers[i + 1].0
            } else {
                q.len()
            };
            let part = q[markers[i].1..end].trim().trim_end_matches(';').trim_end();
            if part.is_empty() {
                return None;
            }
            parts.push(if boilerplate {
                part.to_owned()
            } else {
                format!("{preamble} {part}")
            });
        }
        return Some(parts);
    }

    if questions >= 2 {
        let parts: Vec<_> = q
            .split_inclusive('?')
            .map(str::trim)
            .filter(|s| s.ends_with('?') && s.chars().any(char::is_alphanumeric))
            .take(MAX_PARTS)
            .map(str::to_owned)
            .collect();
        if parts.len() >= 2 {
            return Some(parts);
        }
    }

    if semicolon {
        let mut parts = Vec::new();
        let mut previous: Option<HashSet<String>> = None;
        for part in q.split(';').map(str::trim).take(MAX_PARTS) {
            if part.chars().count() < 20 {
                return None;
            }
            let tokens: HashSet<_> = part
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_lowercase)
                .filter(|w| !is_stopword(w))
                .collect();
            if tokens.is_empty()
                || previous
                    .as_ref()
                    .is_some_and(|prev| prev.is_subset(&tokens) || tokens.is_subset(prev))
            {
                return None;
            }
            parts.push(part.to_owned());
            previous = Some(tokens);
        }
        return Some(parts);
    }
    None
}
