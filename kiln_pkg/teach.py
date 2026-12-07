"""Discovery and formatting for AGENTS.md, Agent Skills (SKILL.md), and mcp.json."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SkillInfo:
    name: str
    description: str
    host_dir: Path
    rel_skill_file: str  # e.g. "skills/my-skill/SKILL.md"


@dataclass
class MCPServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class TeachingBundle:
    agents_md: str = ""
    agents_sources: list[str] = field(default_factory=list)
    skills: list[SkillInfo] = field(default_factory=list)
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)


_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: str) -> str:
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)


def parse_skill_frontmatter(skill_md: Path) -> tuple[str, str]:
    """Parse name and description from YAML frontmatter of a SKILL.md (stdlib only)."""
    text = skill_md.read_text(encoding="utf-8", errors="replace")
    name = skill_md.parent.name
    description = ""

    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        fm_lines: list[str] = []
        for line in lines[1:]:
            if line.strip() == "---":
                break
            fm_lines.append(line)
        i = 0
        while i < len(fm_lines):
            raw = fm_lines[i]
            if ":" in raw and not raw.startswith((" ", "\t")):
                key, val = raw.split(":", 1)
                key = key.strip().lower()
                val = val.strip()
                # Handle YAML block scalars (> or |)
                if val in (">", "|", ">-", "|-"):
                    block: list[str] = []
                    i += 1
                    while i < len(fm_lines) and (fm_lines[i].startswith((" ", "\t")) or not fm_lines[i].strip()):
                        if fm_lines[i].strip():
                            block.append(fm_lines[i].strip())
                        i += 1
                    val = " ".join(block)
                    if key == "name" and val:
                        name = val
                    elif key == "description" and val:
                        description = val
                    continue
                val = val.strip('"').strip("'")
                if key == "name" and val:
                    name = val
                elif key == "description" and val:
                    description = val
            i += 1

    if not description:
        # Fallback: first non-empty non-heading line in body
        in_fm = bool(lines and lines[0].strip() == "---")
        passed_fm = not in_fm
        for line in lines[1:] if in_fm else lines:
            if not passed_fm:
                if line.strip() == "---":
                    passed_fm = True
                continue
            s = line.strip()
            if s and not s.startswith("#"):
                description = s[:160]
                break

    return name, description


def load_agents_md(
    project_dir: Path,
    inputs_dir: Path,
    extra_agents_file: Path | None = None,
) -> tuple[str, list[str]]:
    """Load AGENTS.md (or CLAUDE.md) instructions from inputs/, project root, or explicit path."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    for p in (
        inputs_dir / "AGENTS.md",
        inputs_dir / "CLAUDE.md",
        project_dir / "AGENTS.md",
        extra_agents_file,
    ):
        if p and p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(rp)

    chunks: list[str] = []
    sources: list[str] = []
    for p in candidates:
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            sources.append(str(p))
            chunks.append(txt)

    return "\n\n---\n\n".join(chunks), sources


def discover_skills(
    project_dir: Path,
    inputs_dir: Path,
    extra_skills_dirs: list[Path] | None = None,
) -> list[SkillInfo]:
    """Discover Agent Skills (<name>/SKILL.md) from inputs/skills/, project/skills/, and --skills-dir."""
    search_roots: list[Path] = [
        inputs_dir / "skills",
        project_dir / "skills",
    ]
    if extra_skills_dirs:
        search_roots.extend(extra_skills_dirs)

    found: dict[str, SkillInfo] = {}
    for root in search_roots:
        if not root.is_dir():
            continue
        # Support pointing directly at a single skill directory containing SKILL.md
        direct = root / "SKILL.md"
        if direct.is_file():
            name, desc = parse_skill_frontmatter(direct)
            if name not in found:
                found[name] = SkillInfo(
                    name=name,
                    description=desc,
                    host_dir=root.resolve(),
                    rel_skill_file=f"skills/{root.name}/SKILL.md",
                )
            continue

        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            skill_md = child / "SKILL.md"
            if skill_md.is_file():
                name, desc = parse_skill_frontmatter(skill_md)
                if name not in found:
                    found[name] = SkillInfo(
                        name=name,
                        description=desc,
                        host_dir=child.resolve(),
                        rel_skill_file=f"skills/{child.name}/SKILL.md",
                    )

    return list(found.values())


def load_mcp_config(
    project_dir: Path,
    inputs_dir: Path,
    explicit_path: Path | None = None,
) -> list[MCPServerConfig]:
    """Load standard mcp.json (mcpServers) with host-side ${ENV_VAR} expansion."""
    candidates = [
        explicit_path,
        inputs_dir / "mcp.json",
        project_dir / "mcp.json",
        project_dir / ".mcp.json",
    ]
    cfg_path = next((p for p in candidates if p and p.is_file()), None)
    if not cfg_path:
        return []

    raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    servers_map = raw.get("mcpServers") or raw.get("servers") or {}
    servers: list[MCPServerConfig] = []

    for name, spec in sorted(servers_map.items()):
        if not isinstance(spec, dict) or spec.get("disabled"):
            continue
        cmd = spec.get("command")
        args = [_expand_env(str(a)) for a in (spec.get("args") or [])]
        env = {str(k): _expand_env(str(v)) for k, v in (spec.get("env") or {}).items()}
        url = _expand_env(str(spec["url"])) if spec.get("url") else None
        headers = {str(k): _expand_env(str(v)) for k, v in (spec.get("headers") or {}).items()}
        if cmd or url:
            servers.append(
                MCPServerConfig(
                    name=str(name),
                    command=_expand_env(str(cmd)) if cmd else None,
                    args=args,
                    env=env,
                    url=url,
                    headers=headers,
                )
            )
    return servers


def load_teaching_bundle(
    project_dir: Path,
    inputs_dir: Path,
    extra_agents_file: Path | None = None,
    extra_skills_dirs: list[Path] | None = None,
    mcp_config_path: Path | None = None,
) -> TeachingBundle:
    agents_md, sources = load_agents_md(project_dir, inputs_dir, extra_agents_file)
    skills = discover_skills(project_dir, inputs_dir, extra_skills_dirs)
    mcp_servers = load_mcp_config(project_dir, inputs_dir, mcp_config_path)
    return TeachingBundle(
        agents_md=agents_md,
        agents_sources=sources,
        skills=skills,
        mcp_servers=mcp_servers,
    )
