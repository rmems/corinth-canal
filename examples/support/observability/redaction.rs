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
    // A token ends at any of these. `:` `,` `=` `;` `<` `>` `{` `}` are
    // included so the terminator set matches the token-start set: without them
    // a trailing colon was swallowed into the stem (`<path:model.gguf:>`) and
    // comma-adjacent paths merged into one candidate, losing the first
    // checkpoint's identity.
    const DELIMITERS: [char; 18] = [
        ' ', '\t', '\n', '\r', '"', '\'', '(', ')', '[', ']', ':', ',', '=', ';', '<', '>', '{',
        '}',
    ];

    fn stem_of(candidate: &str) -> String {
        // Split on both separators explicitly: `Path::file_stem` uses the
        // host separator, so on Linux it does not split a Windows path.
        let last_segment = candidate
            .rsplit(['/', '\\'])
            .find(|segment| !segment.is_empty())
            .unwrap_or(candidate);
        let stem = last_segment
            .rsplit_once('.')
            .map(|(before, _)| before)
            .filter(|before| !before.is_empty())
            .unwrap_or(last_segment);
        format!("<path:{stem}>")
    }

    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;

    while idx < text.len() {
        if !text.is_char_boundary(idx) {
            idx += 1;
            continue;
        }
        let rest = &text[idx..];
        let ch = rest.chars().next().unwrap_or(' ');

        // Windows drive-letter paths (C:\Users\...). Handled before the POSIX
        // scan because ':' is a delimiter and would otherwise split them.
        // The separator must be a backslash and the letter must sit at a token
        // start: otherwise `https://host/p` matches, reading "s" as the drive
        // letter. A Windows path written with forward slashes is left alone
        // rather than risk mangling every URL.
        let prev_is_boundary = idx == 0
            || text[..idx]
                .chars()
                .next_back()
                .is_some_and(|prev| DELIMITERS.contains(&prev));
        // UNC shares (\\\\server\\share\\a.gguf) start with a backslash, so they
        // match neither the drive-letter test below nor the POSIX one.
        let unc_path = prev_is_boundary && rest.starts_with("\\\\") && rest.len() > 2;
        let windows_path = prev_is_boundary
            && ch.is_ascii_alphabetic()
            && rest.len() > 3
            && bytes.get(idx + 1) == Some(&b':')
            && bytes.get(idx + 2) == Some(&b'\\');
        if windows_path || unc_path {
            let end = rest
                .find(|c| DELIMITERS.contains(&c) && c != ':')
                .map(|offset| idx + offset)
                .unwrap_or(text.len());
            out.push_str(&stem_of(&text[idx..end]));
            idx = end;
            continue;
        }

        // POSIX absolute paths. A '/' only starts a candidate at a token
        // boundary, and never directly after ':' — that is a URL scheme
        // ("https://host/path"), not a filesystem path.
        // A ':' is a token boundary like any other, except immediately before
        // "//" — that is a URL scheme ("https://host/p"), not a path. Excluding
        // every post-colon '/' also skipped real paths written tight against a
        // colon, e.g. "error:/var/lib/x/model.gguf".
        let previous = text[..idx].chars().next_back();
        let scheme_separator = previous == Some(':') && rest.starts_with("//");
        let at_token_start = idx == 0
            || (previous.is_some_and(|prev| DELIMITERS.contains(&prev)) && !scheme_separator);
        if ch == '/' && at_token_start {
            let end = rest
                .find(|c| DELIMITERS.contains(&c))
                .map(|offset| idx + offset)
                .unwrap_or(text.len());
            let candidate = &text[idx..end];
            // Two separators minimum, so a bare "/" or "/tmp" is left alone.
            if candidate.matches('/').count() >= 2 {
                out.push_str(&stem_of(candidate));
                idx = end;
                continue;
            }
        }

        out.push(ch);
        idx += ch.len_utf8();
    }

    out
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
fn redact_stacktrace(stacktrace: &mut sentry::protocol::Stacktrace) {
    for frame in &mut stacktrace.frames {
        if let Some(abs_path) = frame.abs_path.as_mut() {
            *abs_path = redact_absolute_paths(abs_path);
        }
        if let Some(filename) = frame.filename.as_mut() {
            *filename = redact_absolute_paths(filename);
        }
    }
}

/// `before_send` hook: strip absolute paths from everything leaving the process.
pub(super) fn redact_event(
    mut event: sentry::protocol::Event<'static>,
) -> sentry::protocol::Event<'static> {
    for exception in &mut event.exception.values {
        if let Some(value) = exception.value.as_mut() {
            *value = redact_absolute_paths(value);
        }
        if let Some(stacktrace) = exception.stacktrace.as_mut() {
            redact_stacktrace(stacktrace);
        }
    }
    if let Some(stacktrace) = event.stacktrace.as_mut() {
        redact_stacktrace(stacktrace);
    }
    for thread in &mut event.threads.values {
        if let Some(stacktrace) = thread.stacktrace.as_mut() {
            redact_stacktrace(stacktrace);
        }
    }
    if let Some(message) = event.message.as_mut() {
        *message = redact_absolute_paths(message);
    }
    if let Some(logentry) = event.logentry.as_mut() {
        logentry.message = redact_absolute_paths(&logentry.message);
    }
    for value in event.extra.values_mut() {
        redact_value(value);
    }
    event
}

#[cfg(test)]
mod redaction_tests {
    use super::redact_absolute_paths;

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
