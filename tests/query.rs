// SPDX-License-Identifier: MIT
use anamnesis_v2::{is_abstention_response, split_compound_query};

#[test]
fn abstention_covers_evidence_gaps_and_contractions() {
    for text in [
        "UNKNOWN.",
        "Not mentioned",
        "Not found.",
        "Not provided",
        "Cannot determine",
        "Unable to find",
        "No record",
        "I don't know",
        "I do not know.",
        "The provided text does not explicitly name the author.",
        "The text doesn't clearly identify a cause.",
        "They do not directly specify it.",
        "The books don’t actually mention this.",
        "There is no mention of a date.",
        "Not explicitly.",
        "It is not stated.",
        "The title is not specified.",
        "The identity is unknown.",
        "The letters do not explicitly identify the writer.",
    ] {
        assert!(is_abstention_response(text), "{text}");
    }
    for verb in [
        "mention", "name", "state", "specify", "identify", "indicate", "provide", "contain",
        "include", "answer", "say", "describe", "give", "record", "appear",
    ] {
        for neg in ["does not", "doesn't", "do not", "don't"] {
            let text = format!("The excerpts {neg} clearly specifically {verb} the name.");
            assert!(is_abstention_response(&text), "{text}");
        }
    }
}

#[test]
fn grounded_answers_and_near_matches_are_not_abstentions() {
    for text in [
        "",
        "The wedding cost 3,000 roubles.",
        "Chekhov explicitly names Kovrin.",
        "They do not travel until June.",
        "He doesn't leave home until dawn.",
        "<think>I don't know yet.</think>The cost was 3,000 roubles.",
        "The novel is The Unknown Soldier.",
        "The author was previously unknown to Anna.",
        "The text does not clearly directly actually say so.",
        "No recorder was used.",
        "The manuscript was not founded on a diary.",
        "I don't knowingly exaggerate.",
        "The air does not containership.",
        "The price is five, not fifty.",
    ] {
        assert!(!is_abstention_response(text), "{text}");
    }
}

#[test]
fn numbered_queries_keep_entities_and_bound_fanout() {
    let a = "Who wrote The Black Monk?";
    let b = "Where is Emma set?";
    for q in [
        format!("Across two books in the library: (1) {a} (2) {b}"),
        format!("1) {a}\n2) {b}"),
        format!("1. {a} 2. {b}"),
        format!("(1){a} (2){b}"),
    ] {
        assert_eq!(split_compound_query(&q), [a, b]);
    }
    assert_eq!(
        split_compound_query("In Emma: (1) Who marries? (2) Who moves?"),
        ["In Emma: Who marries?", "In Emma: Who moves?"]
    );
    assert_eq!(
        split_compound_query("1. A 2. B 3. C 4. D 5. E"),
        ["A", "B", "C", "D"]
    );
}

#[test]
fn questions_and_substantial_distinct_clauses() {
    assert_eq!(
        split_compound_query("What is X? And what is Y?"),
        ["What is X?", "And what is Y?"]
    );
    assert_eq!(
        split_compound_query("A? B? C? D? E?"),
        ["A?", "B?", "C?", "D?"]
    );
    assert_eq!(
        split_compound_query("Describe the first wedding; Identify the final voyage"),
        ["Describe the first wedding", "Identify the final voyage"]
    );
}

#[test]
fn ordinary_queries_are_unchanged() {
    for q in [
        "  In Chekhov's The Black Monk, how many roubles' worth of food and drink were consumed during the wedding festivities?  ",
        "Find the date and the author.", "What did they pay??", "(1) Only one question?",
        "What differs between versions 1.3 and 2.4?", "Chapter 1. Who speaks?",
        "Compare the dates; briefly", "What is the price? Please be precise.",
        "What was the house price; what was the house price?", "", "π (λ) ①?",
    ] {
        assert_eq!(split_compound_query(q), [q.trim()]);
    }
}
