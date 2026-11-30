use super::{BOS, DSML, EOS, TAGS, THINKING_END, THINKING_START, writable_name};
use crate::parser::{EventSink, Grammar, Parser, tokens};
use crate::{AttributedText, Decoder, Error, Event, FinishReason};
use std::collections::HashSet;

tokens! { DeepSeekV41Tokens {
    bos => [BOS], eos => [EOS], thinking_start => [THINKING_START],
    thinking_end => [THINKING_END], dsml => [DSML],
}}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Stage {
    Reasoning,
    Content,
    Calls,
    Name,
    Arguments,
    ParameterName,
    ParameterAttribute,
    ParameterTagClose {
        string: bool,
    },
    /// A string value, streamed as it arrives.
    ParameterValue,
    /// A non-string value, held until its tag closes so it cannot be cut in half.
    ParameterLiteral,
    Done,
    /// A tool block could not be parsed. The rest of the turn is dropped.
    Discard,
}

/// A marker in the decoded text. The block opener must come from a real control
/// token; every marker inside a block is matched by its spelling, because a model
/// may write the delimiter as text and the official DeepSeek parser accepts that.
struct Marker {
    text: String,
    /// Bytes that must come from a control token, when this marker needs them.
    special: Option<Vec<bool>>,
}

impl Marker {
    fn plain(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            special: None,
        }
    }

    fn control(before: &str, after: &str) -> Self {
        let text = format!("{before}{DSML}{after}");
        let mut special = vec![false; text.len()];
        special[before.len()..before.len() + DSML.len()].fill(true);
        Self {
            text,
            special: Some(special),
        }
    }
}

/// The pending suffix is bounded by a marker's length, except for a tool name
/// or parameter key that must be complete before it can be JSON escaped.
#[derive(Default)]
struct Buffer {
    text: AttributedText,
    special: Vec<bool>,
}

impl Buffer {
    fn push(&mut self, text: AttributedText, special: bool) {
        self.special
            .extend(std::iter::repeat_n(special, text.len()));
        self.text.push(text);
    }

    fn take(&mut self, length: usize) -> AttributedText {
        self.special.drain(..length);
        self.text.take(length)
    }

    fn clear(&mut self) {
        self.text.clear();
        self.special.clear();
    }

    fn matches(&self, at: usize, marker: &Marker, length: usize) -> bool {
        if self.text.as_bytes().get(at..at + length) != Some(&marker.text.as_bytes()[..length]) {
            return false;
        }
        match &marker.special {
            None => true,
            Some(special) => self.special.get(at..at + length) == Some(&special[..length]),
        }
    }

    /// Return stable text before the earliest marker, consuming it if found.
    fn until_any(&mut self, markers: &[Marker]) -> (AttributedText, bool) {
        let whole = markers
            .iter()
            .map(|marker| marker.text.len())
            .max()
            .unwrap_or(0);
        let mut earliest: Option<usize> = None;
        for marker in markers {
            let mut offset = 0;
            while let Some(at) = self.text[offset..].find(&marker.text) {
                let at = offset + at;
                if self.matches(at, marker, marker.text.len()) {
                    earliest = Some(earliest.map_or(at, |best| best.min(at)));
                    break;
                }
                offset = at + self.text[at..].chars().next().unwrap().len_utf8();
            }
        }
        if let Some(at) = earliest {
            let text = self.take(at);
            let length = markers
                .iter()
                .filter(|marker| self.matches(0, marker, marker.text.len()))
                .map(|marker| marker.text.len())
                .max()
                .unwrap_or(0);
            self.take(length);
            return (text, true);
        }
        let held = (1..=self.text.len().min(whole.saturating_sub(1)))
            .rev()
            .find(|&length| {
                let start = self.text.len() - length;
                self.text.is_char_boundary(start)
                    && markers.iter().any(|marker| {
                        length < marker.text.len() && self.matches(start, marker, length)
                    })
            })
            .unwrap_or(0);
        (self.take(self.text.len() - held), false)
    }

    fn until(&mut self, marker: &Marker) -> (AttributedText, bool) {
        self.until_any(std::slice::from_ref(marker))
    }

    fn skip_whitespace(&mut self) {
        let length = self
            .text
            .bytes()
            .zip(&self.special)
            .take_while(|(byte, special)| !**special && byte.is_ascii_whitespace())
            .count();
        self.take(length);
    }

    /// Consume one of the expected markers, or wait for more bytes.
    fn expect(&mut self, markers: &[Marker]) -> Result<Option<usize>, Error> {
        for (index, marker) in markers.iter().enumerate() {
            if self.text.len() >= marker.text.len() && self.matches(0, marker, marker.text.len()) {
                self.take(marker.text.len());
                return Ok(Some(index));
            }
        }
        if markers.iter().any(|marker| {
            self.text.len() < marker.text.len() && self.matches(0, marker, self.text.len())
        }) {
            return Ok(None);
        }
        Err(Error::new(format!(
            "DeepSeek emitted malformed DSML tool markup near {:?}",
            self.preview()
        )))
    }

    /// The pending bytes, cut and escaped, for an error message.
    fn preview(&self) -> String {
        let mut text: String = self.text.chars().take(48).collect();
        if text.len() < self.text.len() {
            text.push('…');
        }
        text
    }
}

/// Incremental DSML parsing. Only actual control IDs introduce DSML markers.
pub type DeepSeekV41Parser = Parser<DeepSeekV41Grammar>;
pub struct DeepSeekV41Grammar {
    tokens: DeepSeekV41Tokens,
    stage: Stage,
    buffer: Buffer,
    name: String,
    parameter_name: String,
    parameter_names: HashSet<String>,
    attribute: String,
    value: String,
    warning: Option<String>,
    tool_index: usize,
    first_parameter: bool,
    ended: bool,
}

impl DeepSeekV41Parser {
    pub fn new(
        tokens: DeepSeekV41Tokens,
        decoder: Box<dyn Decoder>,
        prompt_ids: &[u32],
        thinking: bool,
    ) -> Result<Self, Error> {
        tokens.validate()?;
        let thinking = prompt_ids
            .iter()
            .rev()
            .find_map(|&id| {
                if id == tokens.thinking_start {
                    Some(true)
                } else if id == tokens.thinking_end {
                    Some(false)
                } else {
                    None
                }
            })
            .unwrap_or(thinking);
        Ok(Self::with_grammar(
            DeepSeekV41Grammar {
                tokens,
                stage: if thinking {
                    Stage::Reasoning
                } else {
                    Stage::Content
                },
                buffer: Buffer::default(),
                name: String::new(),
                parameter_name: String::new(),
                parameter_names: HashSet::new(),
                attribute: String::new(),
                value: String::new(),
                warning: None,
                tool_index: 0,
                first_parameter: true,
                ended: false,
            },
            decoder,
        ))
    }
}

impl DeepSeekV41Grammar {
    fn argument(&self, text: String, events: &mut EventSink) {
        if !text.is_empty() {
            events.push(Event::ToolCallArgumentsDelta {
                index: self.tool_index,
                delta: text,
            });
        }
    }

    /// Whether the arguments of a started call are open, so they need closing.
    fn call_open(&self) -> bool {
        matches!(
            self.stage,
            Stage::Arguments
                | Stage::ParameterName
                | Stage::ParameterAttribute
                | Stage::ParameterTagClose { .. }
                | Stage::ParameterValue
                | Stage::ParameterLiteral
        )
    }

    /// End a tool block the model made unparseable. Keep the parameters already
    /// parsed, close the open call so its arguments stay valid JSON, drop the bytes
    /// that could not be read, and wait for the turn to end. This is what the
    /// official DeepSeek parser does: it never fails a response on bad tool markup.
    fn abandon(&mut self, events: &mut EventSink) {
        match self.stage {
            Stage::ParameterValue => self.argument("\"".into(), events),
            Stage::ParameterLiteral => {
                // The key is already written, so its value must be JSON.
                let value = std::mem::take(&mut self.value);
                let valid = serde_json::from_str::<serde_json::Value>(&value).is_ok();
                self.argument(if valid { value } else { "null".to_owned() }, events);
            }
            _ => {}
        }
        if self.call_open() {
            self.argument("}".into(), events);
        }
        let pending = self.buffer.preview();
        self.warning.get_or_insert_with(|| {
            if pending.is_empty() {
                "DeepSeek ended a tool block it could not finish; the response ends there".to_owned()
            } else {
                format!(
                    "DeepSeek abandoned a malformed tool block near {pending:?}; the response ends there"
                )
            }
        });
        self.buffer.clear();
        self.name.clear();
        self.parameter_name.clear();
        self.attribute.clear();
        self.value.clear();
        self.stage = Stage::Discard;
    }

    fn push(
        &mut self,
        text: AttributedText,
        special: bool,
        events: &mut EventSink,
    ) -> Result<(), Error> {
        let (calls, invoke, parameter) = TAGS;
        self.buffer.push(text, special);
        loop {
            match self.stage {
                Stage::Reasoning => {
                    let text = self.buffer.take(self.buffer.text.len());
                    if !text.is_empty() {
                        events.text(text, true);
                    }
                    break;
                }
                Stage::Content => {
                    let (text, found) = self
                        .buffer
                        .until(&Marker::control("\n\n<", &format!("{calls}>")));
                    if !text.is_empty() {
                        events.text(text, false);
                    }
                    if !found {
                        break;
                    }
                    self.stage = Stage::Calls;
                }
                Stage::Calls => {
                    self.buffer.skip_whitespace();
                    let bare = invoke.trim_start();
                    let marker = self.buffer.expect(&[
                        Marker::plain(&format!("<{DSML}{invoke} name=\"")),
                        Marker::plain(&format!("<{DSML}{bare} name=\"")),
                        Marker::plain(&format!("</{DSML}{calls}>")),
                        Marker::plain(&format!("</{DSML}{}>", calls.trim_start())),
                    ]);
                    match marker {
                        Err(_) => {
                            self.abandon(events);
                            break;
                        }
                        Ok(None) => break,
                        Ok(Some(0 | 1)) => {
                            self.stage = Stage::Name;
                        }
                        Ok(Some(_)) => {
                            self.stage = Stage::Done;
                        }
                    }
                }
                Stage::Name => {
                    let (text, found) = self.buffer.until(&Marker::plain("\">"));
                    self.name.push_str(&text);
                    if !found {
                        break;
                    }
                    if !writable_name(&self.name) {
                        // A name that cannot be one means the model wrote something else
                        // where a name belongs. Announce nothing: a nonsense name would
                        // reach the client and come back in the next prompt.
                        self.warning = Some(format!(
                            "DeepSeek wrote a tool name that cannot be one, {:?}; the response ends there",
                            std::mem::take(&mut self.name)
                        ));
                        self.abandon(events);
                        break;
                    }
                    events.push(Event::ToolCallStart {
                        index: self.tool_index,
                        id: format!("call_{}", self.tool_index),
                        name: std::mem::take(&mut self.name),
                    });
                    self.argument("{".into(), events);
                    self.parameter_names.clear();
                    self.first_parameter = true;
                    self.stage = Stage::Arguments;
                }
                Stage::Arguments => {
                    self.buffer.skip_whitespace();
                    let bare = parameter.trim_start();
                    let marker = self.buffer.expect(&[
                        Marker::plain(&format!("<{DSML}{parameter} name=\"")),
                        Marker::plain(&format!("<{DSML}{bare} name=\"")),
                        Marker::plain(&format!("</{DSML}{invoke}>")),
                        Marker::plain(&format!("</{DSML}{}>", invoke.trim_start())),
                    ]);
                    match marker {
                        Err(_) => {
                            self.abandon(events);
                            break;
                        }
                        Ok(None) => break,
                        Ok(Some(0 | 1)) => {
                            self.stage = Stage::ParameterName;
                        }
                        Ok(Some(_)) => {
                            self.argument("}".into(), events);
                            self.tool_index += 1;
                            self.stage = Stage::Calls;
                        }
                    }
                }
                Stage::ParameterName => {
                    let (text, found) = self.buffer.until(&Marker::plain("\" string=\""));
                    self.parameter_name.push_str(&text);
                    if !found {
                        break;
                    }
                    if !self.parameter_names.insert(self.parameter_name.clone()) {
                        return Err(Error::new("DeepSeek emitted a duplicate tool parameter"));
                    }
                    // The key is written with its value, once the value's tag closes,
                    // so a member that is still open when the block ends never reaches
                    // the client and the arguments always parse.
                    self.stage = Stage::ParameterAttribute;
                }
                Stage::ParameterAttribute => {
                    let (text, found) = self.buffer.until(&Marker::plain("\""));
                    self.attribute.push_str(&text);
                    if !found {
                        break;
                    }
                    let string = match self.attribute.to_ascii_lowercase().as_str() {
                        "true" => true,
                        "false" => false,
                        _ => {
                            self.abandon(events);
                            break;
                        }
                    };
                    self.attribute.clear();
                    self.stage = Stage::ParameterTagClose { string };
                }
                Stage::ParameterTagClose { string } => {
                    self.buffer.skip_whitespace();
                    let marker = self.buffer.expect(&[Marker::plain(">")]);
                    match marker {
                        Err(_) => {
                            self.abandon(events);
                            break;
                        }
                        Ok(None) => break,
                        Ok(Some(_)) => {
                            let separator = if self.first_parameter { "" } else { ", " };
                            self.first_parameter = false;
                            self.argument(
                                format!(
                                    "{separator}{}: ",
                                    serde_json::to_string(&self.parameter_name).unwrap()
                                ),
                                events,
                            );
                            self.parameter_name.clear();
                            if string {
                                self.argument("\"".into(), events);
                                self.stage = Stage::ParameterValue;
                            } else {
                                self.value.clear();
                                self.stage = Stage::ParameterLiteral;
                            }
                        }
                    }
                }
                Stage::ParameterValue => {
                    let (text, found) = self.buffer.until_any(&[
                        Marker::plain(&format!("</{DSML}{parameter}>")),
                        Marker::plain(&format!("</{DSML}{}>", parameter.trim_start())),
                    ]);
                    let quoted = serde_json::to_string(&text.text).unwrap();
                    self.argument(quoted[1..quoted.len() - 1].to_owned(), events);
                    if !found {
                        break;
                    }
                    self.argument("\"".into(), events);
                    self.stage = Stage::Arguments;
                }
                Stage::ParameterLiteral => {
                    let (text, found) = self.buffer.until_any(&[
                        Marker::plain(&format!("</{DSML}{parameter}>")),
                        Marker::plain(&format!("</{DSML}{}>", parameter.trim_start())),
                    ]);
                    self.value.push_str(&text.text);
                    if !found {
                        break;
                    }
                    let value = std::mem::take(&mut self.value);
                    // Only JSON reaches the client. A value the model broke, or never
                    // wrote, becomes `null`, so the arguments still parse.
                    let valid = serde_json::from_str::<serde_json::Value>(&value).is_ok();
                    self.argument(if valid { value } else { "null".to_owned() }, events);
                    self.stage = Stage::Arguments;
                }
                Stage::Done => {
                    if !self.buffer.text.is_empty() {
                        // The official parser drops what follows the calls block.
                        self.abandon(events);
                        break;
                    }
                    break;
                }
                Stage::Discard => {
                    self.buffer.clear();
                    break;
                }
            }
        }
        Ok(())
    }
}

impl Grammar for DeepSeekV41Grammar {
    const STRICT_END: bool = true;
    fn channel(&self) -> Option<&'static str> {
        (!matches!(self.stage, Stage::Content | Stage::Reasoning)).then_some("tool")
    }
    fn is_control(&self, id: u32) -> bool {
        self.tokens.ids().contains(&id)
    }
    fn ended(&self) -> bool {
        self.ended
    }
    fn take_warning(&mut self) -> Option<String> {
        self.warning.take()
    }
    fn text(&mut self, text: AttributedText, events: &mut EventSink) -> Result<(), Error> {
        self.push(text, false, events)
    }
    fn control(&mut self, id: u32, events: &mut EventSink) -> Result<(), Error> {
        if id == self.tokens.eos {
            match self.stage {
                Stage::Content => {
                    let delta = self.buffer.take(self.buffer.text.len());
                    if !delta.is_empty() {
                        events.text(delta, false);
                    }
                }
                Stage::Done | Stage::Discard => {}
                Stage::Reasoning => {
                    return Err(Error::new("DeepSeek ended an incomplete reasoning block"));
                }
                _ => {
                    // A turn that ends inside a tool block keeps what it parsed.
                    self.abandon(events);
                }
            }
            self.ended = true;
        } else if self.stage == Stage::Discard {
            // The turn is already over for this client; drop the rest of it.
        } else if id == self.tokens.thinking_end {
            if self.stage != Stage::Reasoning {
                return Err(Error::new(
                    "DeepSeek emitted an unexpected thinking-end marker",
                ));
            }
            self.stage = Stage::Content;
        } else if id == self.tokens.dsml {
            self.push(AttributedText::plain(DSML), true, events)?;
        } else {
            return Err(Error::new(
                "DeepSeek emitted an unexpected response control token",
            ));
        }
        Ok(())
    }
    fn finish(&mut self, _reason: FinishReason, events: &mut EventSink) -> Result<(), Error> {
        if !self.ended {
            let delta = self.buffer.take(self.buffer.text.len());
            match self.stage {
                Stage::Reasoning if !delta.is_empty() => events.text(delta, true),
                Stage::Content if !delta.is_empty() => events.text(delta, false),
                _ => {}
            }
        }
        self.buffer.clear();
        Ok(())
    }
}
