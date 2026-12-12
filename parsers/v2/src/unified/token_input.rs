// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use super::{UnifiedParserEvent, UnifiedParserOutput};
use anyhow::Result;

pub(super) const GUIDED_LITERAL_ESCAPE: char = '\u{e000}';

// Distinct suffixes keep adjacent triggers and literal escapes reversible.
pub(super) fn shield_guided_literals(text: &str, trigger: char) -> String {
    let mut shielded = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch == GUIDED_LITERAL_ESCAPE {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('e');
        } else if ch == trigger {
            shielded.push(GUIDED_LITERAL_ESCAPE);
            shielded.push('l');
        } else {
            shielded.push(ch);
        }
    }
    shielded
}

pub(super) fn restore_guided_literals(text: &str, trigger: char) -> String {
    let mut restored = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == GUIDED_LITERAL_ESCAPE {
            match chars.peek() {
                Some('e') => {
                    chars.next();
                    restored.push(GUIDED_LITERAL_ESCAPE);
                }
                Some('l') => {
                    chars.next();
                    restored.push(trigger);
                }
                _ => restored.push(ch),
            }
        } else {
            restored.push(ch);
        }
    }
    restored
}

pub(super) fn restore_events(output: &mut UnifiedParserOutput, trigger: char) {
    for event in &mut output.events {
        match event {
            UnifiedParserEvent::Text(text) | UnifiedParserEvent::Reasoning(text) => {
                if text.contains(GUIDED_LITERAL_ESCAPE) {
                    *text = restore_guided_literals(text, trigger);
                }
            }
            UnifiedParserEvent::ToolCall(call) => {
                if call.arguments.contains(GUIDED_LITERAL_ESCAPE) {
                    call.arguments = restore_guided_literals(&call.arguments, trigger);
                }
            }
            UnifiedParserEvent::MessageStart(_)
            | UnifiedParserEvent::MessageEnd
            | UnifiedParserEvent::ToolCallAbandoned { .. } => {}
        }
    }
}

/// Events committed before token finalization failed. Recover them with
/// `error.downcast_ref::<TokenFinishOutput>()` alongside the original error.
#[derive(Debug)]
pub struct TokenFinishOutput(pub UnifiedParserOutput);

impl std::fmt::Display for TokenFinishOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "token finalization failed after {} events", self.0.len())
    }
}

/// Request-local decoder for a contiguous run of ordinary IDs. Append only
/// stable UTF-8. A control ID or EOF ends the run and resets its context.
pub trait OrdinaryDecoder: Send {
    fn push(&mut self, id: u32, text: &mut String) -> Result<()>;
    fn finish_span(&mut self, text: &mut String) -> Result<()>;
}

/// Binds a family's dedicated IDs to the request's ordinary decoder.
pub struct TokenDecoder {
    controls: HashMap<u32, &'static str>,
    ordinary: Box<dyn OrdinaryDecoder>,
    trigger: char,
    cut: bool,
}

impl TokenDecoder {
    /// All control markers must share a nonempty prefix distinct from the escape.
    pub fn new(
        controls: impl IntoIterator<Item = (u32, &'static str)>,
        ordinary: impl OrdinaryDecoder + 'static,
    ) -> Result<Self> {
        let controls: HashMap<_, _> = controls.into_iter().collect();
        let trigger = controls
            .values()
            .next()
            .and_then(|marker| marker.chars().next())
            .ok_or_else(|| anyhow::anyhow!("expected a nonempty control marker"))?;
        anyhow::ensure!(
            trigger != GUIDED_LITERAL_ESCAPE && controls.values().all(|s| s.starts_with(trigger)),
            "control markers must share a non-escape initial character"
        );
        Ok(Self {
            controls,
            ordinary: Box::new(ordinary),
            trigger,
            cut: false,
        })
    }

    /// The lookup appends a rank's original bytes, including partial scalars.
    pub fn byte_bpe(
        controls: impl IntoIterator<Item = (u32, &'static str)>,
        lookup: impl Fn(u32, &mut Vec<u8>) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        Self::new(
            controls,
            ByteBpe {
                lookup,
                pending: Vec::new(),
            },
        )
    }

    pub fn control(&self, id: u32) -> Option<&'static str> {
        self.controls.get(&id).copied()
    }

    pub(super) fn trigger(&self) -> char {
        self.trigger
    }

    pub(super) fn restore_events(&self, output: &mut UnifiedParserOutput) {
        restore_events(output, self.trigger());
    }

    pub(super) fn restore_text(&self, text: &str) -> String {
        restore_guided_literals(text, self.trigger())
    }

    pub(super) fn reset(&mut self) -> String {
        let mut pending = String::new();
        if let Err(error) = self.ordinary.finish_span(&mut pending) {
            tracing::warn!(%error, "failed to flush ordinary tokens on reset");
        }
        if std::mem::take(&mut self.cut) {
            pending.clear();
        }
        pending
    }

    /// Append stable ordinary text, returning a control separately. A host
    /// can drive a second decoder with the same configuration for stop matching.
    pub fn step(&mut self, id: u32, text: &mut String) -> Result<Option<&'static str>> {
        if let Some(marker) = self.control(id) {
            self.ordinary.finish_span(text)?;
            Ok(Some(marker))
        } else {
            self.ordinary.push(id, text)?;
            Ok(None)
        }
    }

    pub(super) fn project(&mut self, ids: &[u32], limit: Option<usize>) -> Result<String> {
        anyhow::ensure!(!self.cut, "token input already ended at a visible stop");
        let mut projected = String::new();
        let mut text = String::new();
        for &id in ids {
            if let Some(marker) = self.step(id, &mut text)? {
                anyhow::ensure!(limit.is_none(), "a control ID must be consumed whole");
                projected.push_str(&shield_guided_literals(&text, self.trigger()));
                text.clear();
                projected.push_str(marker);
            }
        }
        if let Some(end) = limit {
            anyhow::ensure!(text.is_char_boundary(end), "invalid decoded token prefix");
            self.cut = true;
            text.truncate(end);
        }
        if projected.is_empty() && !text.contains([self.trigger(), GUIDED_LITERAL_ESCAPE]) {
            return Ok(text);
        }
        projected.push_str(&shield_guided_literals(&text, self.trigger()));
        Ok(projected)
    }

    pub(super) fn finish(&mut self) -> Result<String> {
        let mut tail = String::new();
        self.ordinary.finish_span(&mut tail)?;
        if self.cut {
            tail.clear();
        }
        Ok(shield_guided_literals(&tail, self.trigger()))
    }
}

struct ByteBpe<F> {
    lookup: F,
    pending: Vec<u8>,
}

impl<F: Fn(u32, &mut Vec<u8>) -> Result<()> + Send> OrdinaryDecoder for ByteBpe<F> {
    fn push(&mut self, id: u32, text: &mut String) -> Result<()> {
        (self.lookup)(id, &mut self.pending)?;
        let mut rest = self.pending.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    return Ok(());
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    text.push_str(std::str::from_utf8(valid).unwrap());
                    rest = tail;
                    let Some(len) = error.error_len() else { break };
                    text.push(char::REPLACEMENT_CHARACTER);
                    rest = &rest[len..];
                }
            }
        }
        self.pending.drain(..self.pending.len() - rest.len());
        Ok(())
    }

    fn finish_span(&mut self, text: &mut String) -> Result<()> {
        if !self.pending.is_empty() {
            text.push(char::REPLACEMENT_CHARACTER);
            self.pending.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_calling::gemma4::gemma4_scanner;
    use crate::unified::{
        GuidedRouted, MalformedToolCall, MalformedToolCallPolicy, ScannerUnified, ToolCallPolicy,
        UnifiedParser, gemma4,
    };

    #[test]
    fn token_input_respects_native_policy_support() {
        let decoder = TokenDecoder::byte_bpe([(1, "<|tool_call>")], |_, _| Ok(())).unwrap();
        let mut parser =
            GuidedRouted::new(ScannerUnified::new(gemma4_scanner(&[]))).with_decoder(decoder);
        parser
            .set_tool_call_policy(ToolCallPolicy::default())
            .unwrap();
        assert!(
            parser
                .set_tool_call_policy(ToolCallPolicy {
                    malformed: MalformedToolCallPolicy::Reject,
                    ..Default::default()
                })
                .is_err()
        );
    }

    #[test]
    fn rejected_call_preserves_decoder_tail() {
        let decoder = TokenDecoder::byte_bpe([(1, "<|tool_call>"), (2, "<|\"|>")], |id, bytes| {
            bytes.extend_from_slice(if id == 3 { b"call:run{cmd:" } else { b"\xe4" });
            Ok(())
        })
        .unwrap();
        let mut parser = gemma4::with_token_decoder(&[], decoder);
        parser
            .set_tool_call_policy(ToolCallPolicy {
                malformed: MalformedToolCallPolicy::Reject,
                ..Default::default()
            })
            .unwrap();
        let mut out = UnifiedParserOutput::default();
        parser
            .parse_token_ids_into(&[1, 3, 2, 4], &mut out)
            .unwrap();
        let error = parser.finish().unwrap_err();
        assert!(error.is::<MalformedToolCall>());
        let tail = &error.downcast_ref::<TokenFinishOutput>().unwrap().0;
        assert!(matches!(
            tail.events.first(), Some(UnifiedParserEvent::ToolCall(call)) if call.arguments == "�"
        ));
    }

    #[test]
    fn utf8_tail_ends_at_controls_and_eof() {
        let mut decoder = TokenDecoder::byte_bpe([(256, "<|close|>")], |id, bytes| {
            bytes.push(u8::try_from(id)?);
            Ok(())
        })
        .unwrap();
        assert_eq!(decoder.project(&[0xff, 0xe4], None).unwrap(), "�");
        assert_eq!(decoder.project(&[256, 0xe4], None).unwrap(), "�<|close|>");
        assert_eq!(decoder.finish().unwrap(), "�");
        assert_eq!(decoder.finish().unwrap(), "");
        assert_eq!(decoder.project(&[0xe4], None).unwrap(), "");
        assert_eq!(decoder.reset(), "�");
    }

    #[test]
    fn ordinary_bracket_markers_round_trip_beside_controls() {
        assert!(TokenDecoder::byte_bpe([(1, "[A]"), (2, "{B}")], |_, _| Ok(())).is_err());
        let literal = "[TOOL_CALLS]\u{e000}l[";
        let mut decoder = TokenDecoder::byte_bpe([(1, "[TOOL_CALLS]")], move |_, bytes| {
            bytes.extend_from_slice(literal.as_bytes());
            Ok(())
        })
        .unwrap();
        let projected = decoder.project(&[0, 1, 0], None).unwrap();
        assert_eq!(projected.matches('[').count(), 1);
        let mut output = UnifiedParserOutput::default();
        output.push_text(projected);
        decoder.restore_events(&mut output);
        assert_eq!(
            output.events,
            [UnifiedParserEvent::Text(format!(
                "{literal}[TOOL_CALLS]{literal}"
            ))]
        );
    }
}
