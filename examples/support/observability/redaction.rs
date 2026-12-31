// SPDX-License-Identifier: Apache-2.0 OR MIT

/// Replace absolute filesystem paths with a non-identifying stand-in.
///
/// Installed as a `before_send` hook, so it runs over every event Sentry
/// sends: `capture_error`, `capture_message`, panic payloads from the default
/// panic integration, and string values in scope extras. Several of those
/// carry absolute paths — `HybridError::ModelLoad` and `MissingTensor` bake
/// `{path}` into their `Display`, and `GpuError::ModuleLoadFailed` can embed a
/// `.ptx`/fatbin path that `src/gpu/wrappers/sentry_capture.rs` sends as an
/// extra.
///
/// A path becomes `<path:stem>`, keeping the event correlatable to a
/// checkpoint without publishing the machine's directory layout.
///
/// Known limit: a path containing spaces is only redacted up to the first
/// space. Scanning past whitespace would swallow arbitrary surrounding message
/// text, which is worse than the partial redaction — the leading directories,
/// which are the identifying part, are still removed.
fn redact_absolute_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while let Some(ch) = text[index..].chars().next() {
        let previous = text[..index].chars().next_back();
        if let Some(path) = absolute_path_at_boundary(&text[index..], previous) {
            out.push_str("<path:");
            out.push_str(path_stem(path));
            out.push('>');
            index += path.len();
        } else {
            out.push(ch);
            index += ch.len_utf8();
        }
    }
    out
}

const DELIMITERS: [char; 18] = [
    ' ', '\t', '\n', '\r', '"', '\'', '(', ')', '[', ']', ':', ',', '=', ';', '<', '>', '{', '}',
];

fn absolute_path_at_boundary(rest: &str, previous: Option<char>) -> Option<&str> {
    if previous.is_some_and(|ch| !DELIMITERS.contains(&ch)) {
        return None;
    }
    // Drive-letter and UNC paths may contain a colon.
    if starts_windows_path(rest) {
        let end = rest.find(|ch| ch != ':' && DELIMITERS.contains(&ch));
        return Some(&rest[..end.unwrap_or(rest.len())]);
    }
    // Keep URL schemes intact, including when a port follows the host.
    if !rest.starts_with('/') || (previous == Some(':') && rest.starts_with("//")) {
        return None;
    }
    let end = rest
        .find(|ch| DELIMITERS.contains(&ch))
        .unwrap_or(rest.len());
    let path = &rest[..end];
    // Leave "/" and single-component paths such as "/tmp" alone.
    (path.matches('/').count() >= 2).then_some(path)
}

fn starts_windows_path(rest: &str) -> bool {
    match rest.as_bytes() {
        [b'\\', b'\\', _, ..] => true,
        [drive, b':', b'\\', _, ..] => drive.is_ascii_alphabetic(),
        _ => false,
    }
}

fn path_stem(path: &str) -> &str {
    // Recognize both separators regardless of the host OS.
    let last_segment = path
        .rsplit(['/', '\\'])
        .find(|segment| !segment.is_empty())
        .unwrap_or(path);
    last_segment
        .rsplit_once('.')
        .map(|(stem, _)| stem)
        .filter(|stem| !stem.is_empty())
        .unwrap_or(last_segment)
}

/// Redact every string reachable inside a scope-extra value.
fn redact_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(text) => *text = redact_absolute_paths(text),
        serde_json::Value::Array(items) => items.iter_mut().for_each(redact_value),
        serde_json::Value::Object(map) => map.values_mut().for_each(redact_value),
        _ => {}
    }
}

/// Strip absolute build-machine paths from stack frames.
///
/// The panic integration attaches a stacktrace whose frames carry `abs_path`
/// — the absolute source path of the machine that built the binary. That is
/// not covered by redacting the exception value, and it is the single richest
/// source of absolute paths in a panic event. `filename` is kept: it is the
/// module-relative path and is what makes a frame readable.
fn redact_stacktrace(stacktrace: &mut Option<sentry::protocol::Stacktrace>) {
    if let Some(stacktrace) = stacktrace {
        for frame in &mut stacktrace.frames {
            redact_optional_text(&mut frame.abs_path);
            redact_optional_text(&mut frame.filename);
        }
    }
}

fn redact_optional_text(text: &mut Option<String>) {
    if let Some(text) = text {
        *text = redact_absolute_paths(text);
    }
}

/// Redact paths before Sentry sends the event.
pub(super) fn redact_event(
    mut event: sentry::protocol::Event<'static>,
) -> sentry::protocol::Event<'static> {
    for exception in &mut event.exception.values {
        redact_optional_text(&mut exception.value);
        redact_stacktrace(&mut exception.stacktrace);
    }
    redact_stacktrace(&mut event.stacktrace);
    for thread in &mut event.threads.values {
        redact_stacktrace(&mut thread.stacktrace);
    }
    redact_optional_text(&mut event.message);
    if let Some(logentry) = &mut event.logentry {
        logentry.message = redact_absolute_paths(&logentry.message);
    }
    event.extra.values_mut().for_each(redact_value);
    event
}

#[cfg(test)]
mod redaction_tests {
    use super::{redact_absolute_paths, redact_event};
    use sentry::protocol::{Event, Exception, Frame, LogEntry, Stacktrace, Thread};
    use serde_json::json;

    #[test]
    fn preserves_unicode_text_and_uses_utf8_path_boundaries() {
        let text = "警告 {/home/合成/模型.gguf} → フォルダ/入力/相対.txt";
        assert_eq!(
            redact_absolute_paths(text),
            "警告 {<path:模型>} → フォルダ/入力/相対.txt"
        );
    }

    #[test]
    fn redacts_event_messages_stacks_and_nested_extras() {
        let path = "/synthetic/build/model.gguf";
        let placeholder = "<path:model>";
        let stacktrace = Stacktrace {
            frames: vec![Frame {
                abs_path: Some(path.into()),
                filename: Some(r"C:\synthetic\src\weights.rs".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let event = redact_event(Event {
            message: Some(path.into()),
            logentry: Some(LogEntry {
                message: path.into(),
                ..Default::default()
            }),
            exception: vec![Exception {
                value: Some(path.into()),
                stacktrace: Some(stacktrace.clone()),
                ..Default::default()
            }]
            .into(),
            stacktrace: Some(stacktrace.clone()),
            threads: vec![Thread {
                stacktrace: Some(stacktrace),
                ..Default::default()
            }]
            .into(),
            extra: [("details".into(), json!([{"path": path, "count": 12}]))].into(),
            ..Default::default()
        });

        assert_eq!(event.message.as_deref(), Some(placeholder));
        assert_eq!(event.logentry.unwrap().message, placeholder);
        let exception = &event.exception.values[0];
        assert_eq!(exception.value.as_deref(), Some(placeholder));
        for stacktrace in [
            event.stacktrace.as_ref(),
            exception.stacktrace.as_ref(),
            event.threads.values[0].stacktrace.as_ref(),
        ] {
            let frame = &stacktrace.unwrap().frames[0];
            assert_eq!(frame.abs_path.as_deref(), Some(placeholder));
            assert_eq!(frame.filename.as_deref(), Some("<path:weights>"));
        }
        let details = json!([{"path": placeholder, "count": 12}]);
        assert_eq!(event.extra["details"], details);
    }

    #[test]
    fn strips_absolute_checkpoint_paths_but_keeps_the_stem() {
        let message =
            "model load failed for '/home/alice/.models/gguf/Foo/Bar-Q8_0.gguf': bad magic";
        let redacted = redact_absolute_paths(message);
        assert!(!redacted.contains("/home/alice"), "leaked: {redacted}");
        assert!(!redacted.contains(".models"), "leaked: {redacted}");
        assert!(
            redacted.contains("<path:Bar-Q8_0>"),
            "lost the stem: {redacted}"
        );
        assert!(
            redacted.contains("bad magic"),
            "lost the reason: {redacted}"
        );
    }

    #[test]
    fn redacts_every_path_in_a_multi_path_message() {
        let message = "copy /home/bob/a/model.gguf -> /var/lib/out/result.json failed";
        let redacted = redact_absolute_paths(message);
        assert!(!redacted.contains("/home/bob"), "leaked: {redacted}");
        assert!(!redacted.contains("/var/lib"), "leaked: {redacted}");
        assert!(redacted.contains("<path:model>"));
        assert!(redacted.contains("<path:result>"));
    }

    #[test]
    fn leaves_non_path_text_untouched() {
        for text in [
            "missing tensor 'blk.0.attn_q.weight'",
            "ratio 3/4 exceeded",
            "input length mismatch: expected 2048, got 12",
        ] {
            assert_eq!(redact_absolute_paths(text), text, "mangled: {text}");
        }
    }

    #[test]
    fn terminates_the_scan_at_colon_comma_and_equals() {
        // The terminator set must match the token-start set, or a trailing
        // colon is swallowed into the stem and comma-adjacent paths merge.
        let redacted = redact_absolute_paths("failed for /home/a/model.gguf: bad magic");
        assert!(redacted.contains("<path:model>"), "{redacted}");
        assert!(
            redacted.contains(": bad magic"),
            "colon swallowed: {redacted}"
        );

        let pair = redact_absolute_paths("/a/first.gguf,/b/second.gguf");
        assert!(pair.contains("<path:first>"), "first path lost: {pair}");
        assert!(pair.contains("<path:second>"), "second path lost: {pair}");

        let kv = redact_absolute_paths("path=/var/lib/out/result.json");
        assert!(kv.starts_with("path="), "{kv}");
        assert!(kv.contains("<path:result>"), "{kv}");
    }

    #[test]
    fn does_not_mangle_url_schemes() {
        for url in [
            "https://sentry.example.com/api/1/store/",
            "http://localhost:11434/api/embed",
        ] {
            let redacted = redact_absolute_paths(url);
            assert!(
                redacted.starts_with("http"),
                "scheme mangled: {url} -> {redacted}"
            );
            assert!(!redacted.contains("<path:"), "url redacted: {redacted}");
        }
    }

    #[test]
    fn redacts_windows_drive_paths() {
        let redacted = redact_absolute_paths(r"load failed for C:\models\gguf\Foo-Q8.gguf");
        assert!(!redacted.contains("models"), "leaked: {redacted}");
        assert!(redacted.contains("<path:Foo-Q8>"), "{redacted}");
    }

    #[test]
    fn redacts_paths_wrapped_in_braces() {
        // `{` and `}` were documented as delimiters but missing from the array,
        // so a brace-wrapped path was never scanned at all.
        let redacted = redact_absolute_paths("ctx={/home/a/model.gguf}");
        assert!(!redacted.contains("/home/a"), "leaked: {redacted}");
        assert!(redacted.contains("<path:model>"), "{redacted}");
        assert!(redacted.ends_with('}'), "closing brace dropped: {redacted}");
    }

    #[test]
    fn redacts_a_path_written_tight_against_a_colon() {
        // Excluding every post-colon '/' to protect URL schemes also skipped
        // real paths written with no space after the colon.
        let redacted = redact_absolute_paths("error:/var/lib/out/model.gguf");
        assert!(!redacted.contains("/var/lib"), "leaked: {redacted}");
        assert!(redacted.contains("<path:model>"), "{redacted}");
    }

    #[test]
    fn redacts_unc_paths() {
        let redacted = redact_absolute_paths(r"load failed for \\server\share\m\a.gguf");
        assert!(!redacted.contains("server"), "leaked: {redacted}");
        assert!(redacted.contains("<path:a>"), "{redacted}");
    }

    #[test]
    fn survives_a_message_with_no_paths_and_no_delimiters() {
        assert_eq!(redact_absolute_paths(""), "");
        assert_eq!(redact_absolute_paths("/"), "/");
    }
}
