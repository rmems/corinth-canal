// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Consume Engram's public component view and record a replayable mapping.
//!
//! Usage:
//!
//! ```text
//! cargo run --example topology_probe --no-default-features -- <checkpoint> <output.json>
//! ```
//!
//! The probe reads tensor inventory and metadata only. It does not run
//! inference, and a placement record is not a behavioral or performance result.

use engram_parser::analysis::transformer::{ComponentKind, discover_topology};
use engram_parser::open_checkpoint;
use std::env;
use std::fs;
use std::path::PathBuf;

const ENGRAM_REV: &str = "5228247eb5edd017349d2461eafd2a0b9ced06d6";
const USAGE: &str = "usage: topology_probe <checkpoint> <output.json>";

fn placement(kind: ComponentKind, conditional: bool) -> &'static str {
    if conditional
        || matches!(
            kind,
            ComponentKind::MoeRouter | ComponentKind::RoutedExpert | ComponentKind::StackedExperts
        )
    {
        "conditional"
    } else {
        "ann"
    }
}

fn json_escape(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

fn render(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let ckpt = open_checkpoint(path)?;
    let topo = discover_topology(&ckpt);
    let components = topo.components();
    let replay = discover_topology(&ckpt).components();
    let replay_match = components == replay;

    let mut layers = components.layers.len();
    let mut ann = 0usize;
    let mut conditional = 0usize;
    let mut routers = 0usize;
    let mut rows = Vec::new();

    let mut push = |scope: &str,
                    kind: ComponentKind,
                    conditional_flag: bool,
                    is_router: bool,
                    members: usize| {
        let place = placement(kind, conditional_flag);
        if place == "ann" {
            ann += 1;
        } else {
            conditional += 1;
        }
        if is_router {
            routers += 1;
        }
        rows.push(format!(
            "{{\"scope\":\"{}\",\"kind\":\"{}\",\"placement\":\"{}\",\"conditional\":{},\"is_router\":{},\"members\":{}}}",
            json_escape(scope),
            kind.as_str(),
            place,
            conditional_flag,
            is_router,
            members
        ));
    };

    for component in &components.global {
        push(
            "global",
            component.kind,
            component.conditional,
            component.is_router,
            component.members.len(),
        );
    }
    for layer in &components.layers {
        let scope = format!("{}:{}", layer.stack, layer.index);
        for component in &layer.components {
            push(
                &scope,
                component.kind,
                component.conditional,
                component.is_router,
                component.members.len(),
            );
        }
    }
    let _ = &mut layers;

    let unclassified = components
        .unclassified
        .iter()
        .map(|tensor| format!("\"{}\"", json_escape(&tensor.name)))
        .collect::<Vec<_>>()
        .join(",");

    let body = format!(
        "{{\n  \"checkpoint\": \"{}\",\n  \"engram_revision\": \"{}\",\n  \"architecture_hint\": {},\n  \"declared_layer_count\": {},\n  \"declared_expert_count\": {},\n  \"discovered_layers\": {},\n  \"component_json_replay_match\": {},\n  \"selection_rule\": \"dense and always-on components map to ann; routers and routed experts stay conditional; unknown and ambiguous tensors stay unassigned\",\n  \"ann_components\": {},\n  \"conditional_components\": {},\n  \"router_components\": {},\n  \"unassigned_tensors\": {},\n  \"placements\": [\n    {}\n  ],\n  \"unclassified\": [{}],\n  \"evidence_type\": \"static inspection\"\n}}\n",
        json_escape(path),
        ENGRAM_REV,
        topo.architecture_hint
            .as_ref()
            .map(|value| format!("\"{}\"", json_escape(value)))
            .unwrap_or_else(|| "null".to_string()),
        topo.declared_layer_count
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_string()),
        topo.declared_expert_count
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_string()),
        components.layers.len(),
        replay_match,
        ann,
        conditional,
        routers,
        components.unclassified.len(),
        rows.join(",\n    "),
        unclassified
    );
    Ok(body)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let checkpoint = args.next().ok_or(USAGE)?;
    let output = PathBuf::from(args.next().ok_or(USAGE)?);
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    let body = render(&checkpoint)?;
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&output, body)?;
    println!("wrote {}", output.display());
    Ok(())
}
