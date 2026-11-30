use resin_recipe::{Recipe, deepseek::DeepSeekV41Recipe};
mod common;
use common::SemanticParser;

use resin_recipe::{
    AttributedText, Decoder, DeepSeekV41Parser, DeepSeekV41Tokens, Error, Event, FinishReason,
    ResponseParser,
};
use serde_json::{Value, json};

const TOKENS: DeepSeekV41Tokens = DeepSeekV41Tokens {
    bos: 1000,
    eos: 1001,
    thinking_start: 1002,
    thinking_end: 1003,
    dsml: 1004,
};

#[derive(Default)]
struct ByteDecoder(Vec<u8>);

impl Decoder for ByteDecoder {
    fn push(&mut self, ids: &[u32], _token_start: u32) -> Result<AttributedText, Error> {
        for &id in ids {
            self.0
                .push(u8::try_from(id).map_err(|_| Error::new("invalid byte token"))?);
        }
        let length = match std::str::from_utf8(&self.0) {
            Ok(_) => self.0.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err(Error::new("invalid UTF-8")),
        };
        Ok(AttributedText::plain(
            String::from_utf8(self.0.drain(..length).collect()).unwrap(),
        ))
    }
    fn finish(&mut self) -> Result<AttributedText, Error> {
        Ok(AttributedText::plain(
            String::from_utf8_lossy(&std::mem::take(&mut self.0)).into_owned(),
        ))
    }
    fn reset(&mut self) {
        self.0.clear();
    }
}

fn ids(text: &str) -> Vec<u32> {
    // Only this fixture's explicit delimiter spellings become control IDs.
    let mut ids = Vec::new();
    for (index, text) in text.split("｜DSML｜").enumerate() {
        if index > 0 {
            ids.push(TOKENS.dsml);
        }
        ids.extend(text.bytes().map(u32::from));
    }
    ids
}

/// Delimiter spellings as ordinary bytes, which is what a model writes when it
/// copies the spelling instead of the control token.
fn spelled(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn parser(thinking: bool) -> DeepSeekV41Parser {
    DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], thinking).unwrap()
}

fn semantic(events: &[Event]) -> (String, String, Vec<(String, Value)>) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tools = Vec::<(String, String)>::new();
    for event in events {
        match event {
            Event::TextDelta { delta } => content.push_str(delta),
            Event::ReasoningDelta { delta } => reasoning.push_str(delta),
            Event::ToolCallStart { index, id, name } => {
                assert_eq!(*index, tools.len());
                assert_eq!(*id, format!("call_{index}"));
                tools.push((name.clone(), String::new()));
            }
            Event::ToolCallArgumentsDelta { index, delta } => tools[*index].1.push_str(delta),
        }
    }
    (
        reasoning,
        content,
        tools
            .into_iter()
            .map(|(name, args)| (name, serde_json::from_str(&args).unwrap()))
            .collect(),
    )
}

#[test]
fn streaming_reasoning_and_dsml_are_chunk_invariant() {
    let mut response = ids("  thinking\n🦀");
    response.push(TOKENS.thinking_end);
    response.extend(ids("\nAnswer.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">東京\n\"SF\"</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">[1, true, null]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"clock\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
    response.push(TOKENS.eos);
    for size in [1, 2, 3, 7, 25, response.len()] {
        let mut parser = parser(true);
        let mut events = Vec::new();
        for chunk in response.chunks(size) {
            events.extend(parser.semantic_feed(chunk).unwrap());
        }
        events.extend(parser.semantic_finish(FinishReason::Stop).unwrap());
        assert_eq!(
            semantic(&events),
            (
                "  thinking\n🦀".into(),
                "\nAnswer.".into(),
                vec![
                    (
                        "weather".into(),
                        json!({"location": "東京\n\"SF\"", "days": [1, true, null]})
                    ),
                    ("clock".into(), json!({}))
                ]
            )
        );
        assert!(
            parser
                .semantic_finish(FinishReason::Stop)
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn literal_control_spellings_remain_content() {
    let text = "literal </think> and \n\n<｜DSML｜ calls>";
    let ordinary: Vec<u32> = text.bytes().map(u32::from).collect();
    let mut parser = parser(false);
    let mut events = Vec::new();
    for id in ordinary {
        events.extend(parser.semantic_feed(&[id]).unwrap());
    }
    events.extend(parser.semantic_feed(&[TOKENS.eos]).unwrap());
    assert_eq!(semantic(&events).1, text);
}

#[test]
fn partial_marker_and_unicode_flush_when_generation_is_truncated() {
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&ids("answer\n\n<")).unwrap();
    assert_eq!(semantic(&events).1, "answer");
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    assert_eq!(semantic(&events).1, "answer\n\n<");

    let mut parser = self::parser(false);
    let mut events = parser.semantic_feed(&[0xf0, 0x9f]).unwrap();
    assert!(events.is_empty());
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    assert_eq!(semantic(&events).1, "�");
}

#[test]
fn spelled_delimiters_parse_inside_a_tool_block() {
    // A real control token opens the block. Every later delimiter is spelled out,
    // which the printed format allows but the parser used to refuse.
    let mut response = ids("\n\n<｜DSML｜ calls>\n");
    response.extend(spelled(
        "<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">東京</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("weather".to_owned(), json!({"location": "東京"}))]
    );
}

#[test]
fn tag_names_need_no_space_after_a_delimiter() {
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜invoke name=\"clock\">\n<｜DSML｜parameter name=\"q\" string=\"true\">x</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜calls>",
    );
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("clock".to_owned(), json!({"q": "x"}))]
    );
}

#[test]
fn string_attribute_accepts_any_capitalisation() {
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"True\">x</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"FALSE\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("f".to_owned(), json!({"q": "x", "n": 2}))]
    );
}

#[test]
fn parameter_tag_allows_space_before_its_close() {
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\" >x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("f".to_owned(), json!({"q": "x"}))]
    );
}

#[test]
fn abandoned_markup_names_the_pending_text() {
    let mut parser = parser(false);
    let mut response = ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n");
    response.extend(spelled("<｜DSML｜ bogus"));
    assert!(!parser.semantic_feed(&response).unwrap().is_empty());
    let warning = parser.take_warning().expect("a degraded parse warns");
    assert!(warning.contains("malformed tool block"), "{warning}");
    assert!(warning.contains("bogus"), "{warning}");
}

#[test]
fn impossible_tool_name_is_not_announced() {
    // The model merged the parameter tag into the invoke tag. The name it produced
    // cannot be a function name, so no call reaches the client and the turn ends.
    let mut response =
        ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"command\" string=\"true\">");
    response.extend(spelled("cd /tmp"));
    response.extend(ids("\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(semantic(&events), (String::new(), String::new(), vec![]));
    let warning = parser.take_warning().expect("a degraded parse warns");
    assert!(warning.contains("command"), "{warning}");
}

#[test]
fn namespaced_tool_names_are_announced() {
    let response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"repo::read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("repo::read".to_owned(), json!({"path": "a.rs"}))]
    );
}

#[test]
fn rendered_tool_calls_cannot_break_a_tag() {
    // A name or key that holds a quote would end the attribute early, so the prompt
    // would teach the model a broken tag. Both are written with `_` instead.
    let prompt = DeepSeekV41Recipe::default()
        .render(&json!({
            "messages": [
                {"role": "user", "content": "run it"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_0",
                    "function": {
                        "name": "command\" string=\"true",
                        "arguments": {"a\"b": "x"}
                    }
                }]},
                {"role": "tool", "tool_call_id": "call_0", "content": "no"},
                {"role": "user", "content": "again"}
            ]
        }))
        .unwrap();
    let text = prompt.rendered_text();
    assert!(
        text.contains("<｜DSML｜ invoke name=\"command__string__true\">"),
        "{text}"
    );
    assert!(
        text.contains("<｜DSML｜ parameter name=\"a_b\" string=\"true\">x"),
        "{text}"
    );
}

#[test]
fn tool_events_arrive_before_eos() {
    let mut parser = parser(false);
    let events = parser.semantic_feed(&ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">value")).unwrap();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { name, .. } if name == "f"))
    );
    assert!(events.iter().any(
        |event| matches!(event, Event::ToolCallArgumentsDelta { delta, .. } if delta == "value")
    ));
    assert!(
        parser
            .semantic_finish(FinishReason::Length)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn missing_parameter_tag_finishes_with_an_empty_call() {
    // The model wrote the command where the parameter tag belongs. The call keeps
    // the parameters it had (none), so its arguments stay valid JSON, and the
    // response ends instead of failing.
    let mut response = ids("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n");
    response.extend(spelled("bd blocked 2>&1"));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(semantic(&events).2, vec![("bash".to_owned(), json!({}))]);
    let warning = parser.take_warning().expect("a degraded parse warns");
    assert!(warning.contains("bd blocked"), "{warning}");
    assert!(
        parser
            .semantic_finish(FinishReason::Stop)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn unparseable_block_before_a_call_ends_quietly() {
    let mut response = ids("\n\n<｜DSML｜ calls>\n");
    response.extend(spelled("bd blocked 2>&1"));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(semantic(&events), (String::new(), String::new(), vec![]));
    assert!(parser.take_warning().is_some());
}

#[test]
fn truncated_tool_block_closes_its_arguments() {
    // End of turn inside a string value: close the string and the object, so the
    // client reads valid JSON rather than the official parser's broken `{"command": "x`.
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">",
    );
    response.extend(spelled("bd blocked 2>&1"));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("bash".to_owned(), json!({"command": "bd blocked 2>&1"}))]
    );
    assert!(parser.take_warning().is_some());
}

#[test]
fn unvalued_non_string_parameter_becomes_null() {
    // The model opened a non-string parameter and ended the turn before any value.
    // The key exists, so the value is `null` and the arguments still parse.
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n<｜DSML｜ parameter name=\"command\" string=\"false\">",
    );
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("bash".to_owned(), json!({"command": null}))]
    );
    assert!(parser.take_warning().is_some());
}

#[test]
fn partial_non_string_value_is_held_until_its_tag_closes() {
    // A non-string value reaches the client when its tag closes, so an interrupted
    // value cannot leave the arguments half-written.
    let open = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"days\" string=\"false\">",
    );
    let mut parser = parser(false);
    let mut events = parser.semantic_feed(&open).unwrap();
    let args: String = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallArgumentsDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(args, "{\"days\": ");
    assert!(parser.semantic_feed(&spelled("[1, 2]")).unwrap().is_empty());
    events.extend(
        parser
            .semantic_feed(&ids(
                "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            ))
            .unwrap(),
    );
    assert_eq!(
        semantic(&events).2,
        vec![("weather".to_owned(), json!({"days": [1, 2]}))]
    );
}

#[test]
fn partial_non_string_value_that_ends_the_turn_becomes_null() {
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"days\" string=\"false\">",
    );
    response.extend(spelled("[1, 2"));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("weather".to_owned(), json!({"days": null}))]
    );
    assert!(parser.take_warning().is_some());
}

#[test]
fn empty_string_value_is_quoted() {
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">",
    );
    response.extend(ids(
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events).2,
        vec![("f".to_owned(), json!({"q": ""}))]
    );
}

#[test]
fn text_after_the_calls_block_is_dropped() {
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    );
    response.extend(spelled(" trailing words"));
    response.push(TOKENS.eos);
    let mut parser = parser(false);
    let events = parser.semantic_feed(&response).unwrap();
    assert_eq!(
        semantic(&events),
        (
            String::new(),
            String::new(),
            vec![("f".to_owned(), json!({"q": "x"}))]
        )
    );
    assert!(parser.take_warning().is_some());
}

#[test]
fn malformed_tool_arguments_and_control_tokens_are_rejected() {
    let mut parser = parser(false);
    let mut response = ids(
        "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">x</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"q\" string=\"false\">1</｜DSML｜ parameter>",
    );
    assert!(
        parser
            .semantic_feed(&response)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let mut parser = self::parser(true);
    assert!(parser.semantic_feed(&[TOKENS.eos]).is_err());
    let mut parser = self::parser(false);
    response = vec![TOKENS.thinking_start];
    assert!(parser.semantic_feed(&response).is_err());
    let mut duplicate = TOKENS;
    duplicate.dsml = duplicate.eos;
    assert!(DeepSeekV41Parser::new(duplicate, Box::<ByteDecoder>::default(), &[], false).is_err());
}

#[test]
fn prompt_parser_initial_stage_and_generation_suffix_agree() {
    let mut parser = DeepSeekV41Parser::new(
        TOKENS,
        Box::<ByteDecoder>::default(),
        &[TOKENS.thinking_end, TOKENS.thinking_start],
        false,
    )
    .unwrap();
    assert_eq!(
        semantic(&parser.semantic_feed(&ids("reason")).unwrap()).0,
        "reason"
    );
    let prompt = DeepSeekV41Recipe::default().render(&json!({"messages": [{"role": "user", "content": "hello"}], "add_generation_prompt": false})).unwrap();
    assert_eq!(
        prompt.rendered_text(),
        "<｜begin▁of▁sentence｜><｜User｜>hello"
    );
}

#[test]
fn v41_pinned_prompt_fixtures_and_numeric_effort() {
    for line in include_str!("fixtures/deepseek_v41_prompts.jsonl").lines() {
        let fixture: Value = serde_json::from_str(line).unwrap();
        let prompt = DeepSeekV41Recipe::default()
            .render(&fixture["request"])
            .unwrap();
        assert_eq!(
            prompt.rendered_text(),
            fixture["expected"].as_str().unwrap(),
            "{}",
            fixture["request"]
        );
    }
    for effort in [
        json!(0),
        json!(101),
        json!(true),
        json!(1.5),
        json!("medium"),
    ] {
        assert!(
            DeepSeekV41Recipe::default()
                .render(
                    &json!({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":effort})
                )
                .is_err()
        );
    }
}

#[test]
fn v41_image_slots_keep_literal_markers_in_ordinary_text() {
    use resin_recipe::{PromptSpan, deepseek::IMAGE};
    let request = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": format!("literal {IMAGE}")},
        {"type": "image"},
        {"type": "text", "text": "then"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
    ]}]});
    let prompt = DeepSeekV41Recipe::default().render(&request).unwrap();
    assert_eq!(
        prompt.rendered_text(),
        format!(
            "<｜begin▁of▁sentence｜><｜User｜>literal {IMAGE}\n\n{IMAGE}\n\nthen\n\n{IMAGE}<｜Assistant｜></think>"
        )
    );
    assert_eq!(
        prompt
            .spans
            .iter()
            .filter(|span| matches!(span, PromptSpan::Special(value) if value == IMAGE))
            .count(),
        2
    );
    assert!(prompt.spans.iter().any(
        |span| matches!(span, PromptSpan::Text(value) if value.contains(&format!("literal {IMAGE}")))
    ));
}

#[test]
fn v41_tool_tags_share_incremental_grammar_without_accepting_old_delimiters() {
    let mut response = ids("reason");
    response.push(TOKENS.thinking_end);
    response.extend(ids("answer\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ns::f\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">café 🦀</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
    response.push(TOKENS.eos);
    for size in [1, 2, 7, response.len()] {
        let mut parser =
            DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], true).unwrap();
        let mut events = Vec::new();
        for chunk in response.chunks(size) {
            events.extend(parser.semantic_feed(chunk).unwrap());
        }
        events.extend(parser.semantic_finish(FinishReason::Stop).unwrap());
        assert_eq!(
            semantic(&events),
            (
                "reason".into(),
                "answer".into(),
                vec![("ns::f".into(), json!({"q":"café 🦀"}))]
            )
        );
    }
    let mut parser =
        DeepSeekV41Parser::new(TOKENS, Box::<ByteDecoder>::default(), &[], false).unwrap();
    let mut events = parser
        .semantic_feed(&ids("\n\n<｜DSML｜tool_calls>"))
        .unwrap();
    events.extend(parser.semantic_finish(FinishReason::Length).unwrap());
    assert_eq!(semantic(&events).1, "\n\n<｜DSML｜tool_calls>");
}

#[test]
fn v41_namespaces_and_double_encoded_arguments_preserve_control_provenance() {
    use resin_recipe::PromptSpan;
    let prompt = DeepSeekV41Recipe::default().render(&json!({"messages":[{"role":"system","content":"literal <｜System｜>"},{"role":"user","content":"go"},{"role":"assistant","tool_calls":[{"function":{"name":"f","namespace":"ns","arguments":"\"{\\\"n\\\":1}\""}}]}]})).unwrap();
    let text = prompt.rendered_text();
    assert!(text.contains("<｜DSML｜ invoke name=\"ns::f\">"));
    assert!(text.contains("<｜DSML｜ parameter name=\"n\" string=\"false\">1"));
    assert_eq!(
        prompt
            .spans
            .iter()
            .filter(|span| matches!(span,PromptSpan::Special(s) if s == "<｜System｜>"))
            .count(),
        1
    );
}
