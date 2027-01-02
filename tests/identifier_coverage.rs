// SPDX-License-Identifier: MIT
use anamnesis_v2::{Bm25Index, EpistemicVoidSignal};

#[test]
fn identifier_coverage_ignores_english_question_words() {
    let passage = "pub fn render_packet_wire_row(row: &str) -> String { row.into() }";
    let q = "Which file defines render_packet_wire_row?";
    let cov = Bm25Index::standalone_identifier_coverage(q, passage);
    assert_eq!(cov, 1.0, "defines must not penalize matching definition");

    let base = EpistemicVoidSignal::from_scores(3.0, 0.5, 0.0, 0.0, false).unwrap();
    let checked = base.with_identifier_text(q, passage);
    assert!((checked.void_score - base.void_score).abs() < 1e-6);

    // Missing real identifier still receives full penalty.
    let miss = base.with_identifier_text(q, "pub fn unrelated_helper() {}");
    assert!((miss.void_score - (base.void_score + 2.0)).abs() < 1e-6);

    // camelCase, :: paths, quoted symbols, and alphanumeric codes are mandatory.
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "Where does WidgetState live?",
            "struct WidgetState { x: u32 }"
        ),
        1.0
    );
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "Where does WidgetState live?",
            "struct OtherType { x: u32 }"
        ),
        0.0
    );
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "Which module calls std::fs::read?",
            "let _ = std::fs::read(p);"
        ),
        1.0
    );
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "Which module calls std::fs::read?",
            "let _ = other::call(p);"
        ),
        0.0
    );
    // Backticked symbol is checked literally even when short lowercase.
    assert_eq!(
        Bm25Index::standalone_identifier_coverage("Where is `ctx` defined?", "let other = 1;"),
        0.0
    );
    assert_eq!(
        Bm25Index::standalone_identifier_coverage("Where is `ctx` defined?", "let ctx = 1;"),
        1.0
    );
}

#[test]
fn identifier_coverage_is_symmetric_across_unrelated_domains() {
    let station_doc = "Outpost Orion transfer sheet. The Outpost Orion signal lamp code is AMBER-4102.";
    let reactor_doc = "Reactor Orion coolant sheet. The Reactor Orion coolant valve code is AMBER-4102.";

    // Exact match on both domains -> 1.0
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "What is the Outpost Orion signal lamp code?",
            station_doc
        ),
        1.0
    );
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "What is the Reactor Orion coolant valve code?",
            reactor_doc
        ),
        1.0
    );

    // Format instructions do not penalize either domain.
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "What is the Outpost Orion signal lamp code? Reply with just the code.",
            station_doc
        ),
        1.0
    );
    assert_eq!(
        Bm25Index::standalone_identifier_coverage(
            "What is the Reactor Orion coolant valve code? Reply with just the code.",
            reactor_doc
        ),
        1.0
    );

    // Swapped proper noun receives the exact same partial penalty on both domains.
    let station_miss = Bm25Index::standalone_identifier_coverage(
        "What is the Outpost Zephyr signal lamp code?",
        station_doc,
    );
    let reactor_miss = Bm25Index::standalone_identifier_coverage(
        "What is the Reactor Zephyr coolant valve code?",
        reactor_doc,
    );
    assert!((station_miss - reactor_miss).abs() < 1e-6);
    assert!(station_miss < 0.999);
    assert!(reactor_miss < 0.999);

    // Generic 5+ character lowercase nouns in a single-document check never trigger df <= 1.
    let generic_match = Bm25Index::standalone_identifier_coverage(
        "What is the coolant valve turbine code?",
        "The coolant valve code is AMBER-4102.",
    );
    let relay_match = Bm25Index::standalone_identifier_coverage(
        "What is the docking beacon antenna code?",
        "The docking beacon code is AMBER-4102.",
    );
    assert_eq!(generic_match, 1.0);
    assert_eq!(relay_match, 1.0);
}
