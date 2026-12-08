//! Discovery and formatting for AGENTS.md, Agent Skills (SKILL.md), and mcp.json.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct SkillInfo {
    pub name: String,
    pub description: String,
    pub host_dir: PathBuf,
    pub rel_skill_file: String,
}

#[derive(Debug, Clone)]
pub struct MCPServerConfig {
    pub name: String,
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: Option<String>,
    pub headers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default)]
pub struct TeachingBundle {
    pub agents_md: String,
    pub agents_sources: Vec<String>,
    pub skills: Vec<SkillInfo>,
    pub mcp_servers: Vec<MCPServerConfig>,
}

pub fn expand_env(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'{' {
            if let Some(end_rel) = input[i + 2..].find('}') {
                let var = &input[i + 2..i + 2 + end_rel];
                if !var.is_empty() && var.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    if let Ok(val) = std::env::var(var) {
                        out.push_str(&val);
                    }
                    i = i + 2 + end_rel + 1;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn parse_skill_frontmatter(skill_md: &Path) -> (String, String) {
    let text = fs::read_to_string(skill_md).unwrap_or_default();
    let mut name = skill_md
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("skill")
        .to_string();
    let mut description = String::new();

    let lines: Vec<&str> = text.lines().collect();
    let has_fm = lines.first().map(|l| l.trim() == "---").unwrap_or(false);
    if has_fm {
        let mut fm_lines = Vec::new();
        for line in &lines[1..] {
            if line.trim() == "---" {
                break;
            }
            fm_lines.push(*line);
        }
        let mut i = 0;
        while i < fm_lines.len() {
            let raw = fm_lines[i];
            if !raw.starts_with(' ') && !raw.starts_with('\t') {
                if let Some((k, v)) = raw.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val_raw = v.trim();
                    let val = if matches!(val_raw, ">" | "|" | ">-" | "|-") {
                        let mut parts = Vec::new();
                        i += 1;
                        while i < fm_lines.len()
                            && (fm_lines[i].starts_with(' ')
                                || fm_lines[i].starts_with('\t')
                                || fm_lines[i].trim().is_empty())
                        {
                            let t = fm_lines[i].trim();
                            if !t.is_empty() {
                                parts.push(t);
                            }
                            i += 1;
                        }
                        let joined = parts.join(" ");
                        if key == "name" && !joined.is_empty() {
                            name = joined;
                        } else if key == "description" && !joined.is_empty() {
                            description = joined;
                        }
                        continue;
                    } else {
                        val_raw.trim_matches('"').trim_matches('\'').to_string()
                    };
                    if key == "name" && !val.is_empty() {
                        name = val;
                    } else if key == "description" && !val.is_empty() {
                        description = val;
                    }
                }
            }
            i += 1;
        }
    }

    if description.is_empty() {
        let mut passed_fm = !has_fm;
        for line in if has_fm { &lines[1..] } else { &lines[..] } {
            if !passed_fm {
                if line.trim() == "---" {
                    passed_fm = true;
                }
                continue;
            }
            let t = line.trim();
            if !t.is_empty() && !t.starts_with('#') {
                description = t.chars().take(160).collect();
                break;
            }
        }
    }

    (name, description)
}

pub fn load_teaching_bundle(
    project_dir: &Path,
    inputs_dir: &Path,
    extra_agents_file: Option<&Path>,
    extra_skills_dirs: &[PathBuf],
    mcp_config_path: Option<&Path>,
) -> Result<TeachingBundle> {
    // 1. AGENTS.md
    let mut candidates = vec![
        inputs_dir.join("AGENTS.md"),
        inputs_dir.join("CLAUDE.md"),
        project_dir.join("AGENTS.md"),
    ];
    if let Some(p) = extra_agents_file {
        candidates.push(p.to_path_buf());
    }
    let mut seen = HashSet::new();
    let mut chunks = Vec::new();
    let mut agents_sources = Vec::new();
    for c in candidates {
        if c.is_file() {
            let canon = fs::canonicalize(&c).unwrap_or(c);
            if seen.insert(canon.clone()) {
                if let Ok(txt) = fs::read_to_string(&canon) {
                    let t = txt.trim();
                    if !t.is_empty() {
                        agents_sources.push(canon.display().to_string());
                        chunks.push(t.to_string());
                    }
                }
            }
        }
    }
    let agents_md = chunks.join("\n\n---\n\n");

    // 2. Skills
    let mut roots = vec![inputs_dir.join("skills"), project_dir.join("skills")];
    roots.extend(extra_skills_dirs.iter().cloned());
    let mut found: BTreeMap<String, SkillInfo> = BTreeMap::new();
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let direct = root.join("SKILL.md");
        if direct.is_file() {
            let (name, desc) = parse_skill_frontmatter(&direct);
            let folder_name = root
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&name)
                .to_string();
            found.entry(name.clone()).or_insert(SkillInfo {
                name,
                description: desc,
                host_dir: fs::canonicalize(&root).unwrap_or(root),
                rel_skill_file: format!("skills/{}/SKILL.md", folder_name),
            });
            continue;
        }
        if let Ok(entries) = fs::read_dir(&root) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for child in dirs {
                let fname = child
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                if fname.starts_with('.') {
                    continue;
                }
                let smd = child.join("SKILL.md");
                if smd.is_file() {
                    let (name, desc) = parse_skill_frontmatter(&smd);
                    let rel_skill_file = format!("skills/{}/SKILL.md", fname);
                    found.entry(name.clone()).or_insert(SkillInfo {
                        name,
                        description: desc,
                        host_dir: fs::canonicalize(&child).unwrap_or(child),
                        rel_skill_file,
                    });
                }
            }
        }
    }

    // 3. mcp.json
    let mut mcp_candidates = Vec::new();
    if let Some(p) = mcp_config_path {
        mcp_candidates.push(p.to_path_buf());
    }
    mcp_candidates.push(inputs_dir.join("mcp.json"));
    mcp_candidates.push(project_dir.join("mcp.json"));
    mcp_candidates.push(project_dir.join(".mcp.json"));

    let mut mcp_servers = Vec::new();
    if let Some(cfg_path) = mcp_candidates.into_iter().find(|p| p.is_file()) {
        let raw_txt = fs::read_to_string(&cfg_path)?;
        let raw: Value = serde_json::from_str(&raw_txt)?;
        let map = raw
            .get("mcpServers")
            .or_else(|| raw.get("servers"))
            .and_then(|v| v.as_object());
        if let Some(obj) = map {
            let mut names: Vec<&String> = obj.keys().collect();
            names.sort();
            for name in names {
                let spec = &obj[name];
                if spec.get("disabled").and_then(|b| b.as_bool()).unwrap_or(false) {
                    continue;
                }
                let command = spec
                    .get("command")
                    .and_then(|v| v.as_str())
                    .map(expand_env);
                let args = spec
                    .get("args")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(expand_env))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut env = BTreeMap::new();
                if let Some(eobj) = spec.get("env").and_then(|v| v.as_object()) {
                    for (k, v) in eobj {
                        if let Some(vs) = v.as_str() {
                            env.insert(k.clone(), expand_env(vs));
                        }
                    }
                }
                let url = spec.get("url").and_then(|v| v.as_str()).map(expand_env);
                let mut headers = BTreeMap::new();
                if let Some(hobj) = spec.get("headers").and_then(|v| v.as_object()) {
                    for (k, v) in hobj {
                        if let Some(vs) = v.as_str() {
                            headers.insert(k.clone(), expand_env(vs));
                        }
                    }
                }
                if command.is_some() || url.is_some() {
                    mcp_servers.push(MCPServerConfig {
                        name: name.clone(),
                        command,
                        args,
                        env,
                        url,
                        headers,
                    });
                }
            }
        }
    }

    Ok(TeachingBundle {
        agents_md,
        agents_sources,
        skills: found.into_values().collect(),
        mcp_servers,
    })
}
