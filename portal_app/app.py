from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_COUNT = 8
PLACEHOLDER_TOKENS = ("placeholder.example.com", "your-username", "your-org", "your-repo")


def default_project(index: int) -> dict[str, Any]:
    number = index + 1
    return {
        "id": f"A{number}",
        "title": f"NLP 项目 A{number}",
        "description": "请在 projects.json 中补充项目介绍、技术栈和访问链接。",
        "emoji": "NLP",
        "nlp_type": "NLP 应用",
        "category": "NLP 应用",
        "tech_stack": ["Streamlit", "Python", "NLP"],
        "demo_url": "",
        "github_url": "",
    }


def default_projects(count: int = DEFAULT_PROJECT_COUNT) -> list[dict[str, Any]]:
    return [default_project(index) for index in range(count)]


def first_text(item: dict[str, Any], keys: list[str], default: str = "") -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default


def normalize_stack(value: Any) -> list[str]:
    if isinstance(value, list):
        stack = [str(item).strip() for item in value if str(item).strip()]
    elif isinstance(value, str):
        stack = []
        for separator in [",", "|", ";"]:
            if separator in value:
                stack = [part.strip() for part in value.split(separator) if part.strip()]
                break
        if not stack and value.strip():
            stack = [value.strip()]
    else:
        stack = []
    return stack[:6] or ["Streamlit", "Python", "NLP"]


def extract_projects(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("projects"), list):
        return [item for item in raw["projects"] if isinstance(item, dict)]
    if isinstance(raw, dict) and all(isinstance(value, dict) for value in raw.values()):
        projects = []
        for key, value in raw.items():
            project = dict(value)
            project.setdefault("id", key)
            projects.append(project)
        return projects
    return []


def normalize_project(item: dict[str, Any], index: int) -> dict[str, Any]:
    project_id = str(item.get("id") or item.get("project_id") or f"A{index + 1}")
    category = first_text(item, ["category", "nlp_type", "type", "task"], "NLP 应用")
    return {
        "id": project_id,
        "title": first_text(item, ["title", "name", "project_name"], f"项目 {project_id}"),
        "emoji": first_text(item, ["emoji", "icon"], "NLP"),
        "description": first_text(
            item,
            ["description", "summary", "intro", "overview"],
            "一个独立部署的 NLP Streamlit 项目。",
        ),
        "nlp_type": category,
        "category": category,
        "tech_stack": normalize_stack(item.get("tech") or item.get("tech_stack") or item.get("stack") or item.get("technologies")),
        "demo_url": first_text(item, ["demo_url", "demo", "demo_link", "app_url", "streamlit_url"]),
        "github_url": first_text(item, ["github_url", "github", "repo_url", "source_url"]),
    }


def normalize_projects(projects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [normalize_project(item, idx) for idx, item in enumerate(projects)]


def read_projects_json() -> tuple[list[dict[str, Any]], Path | None, str | None]:
    candidates = [APP_DIR / "projects.json", APP_DIR / "data" / "projects.json", APP_DIR.parent / "projects.json"]
    for path in candidates:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            return default_projects(), path, f"无法读取 {path.name}: {exc}"
        projects = extract_projects(raw)
        if not projects:
            return default_projects(), path, f"{path.name} 中没有可用项目。"
        return normalize_projects(projects), path, None
    return default_projects(), None, "请在 portal_app/ 中添加 projects.json 以替换占位卡片。"


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def safe_link(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return esc(url)
    return esc(url) if url.startswith(("/", "./", "../", "#")) else ""


def usable_link(url: Any) -> str:
    value = str(url or "").strip()
    if not value or any(token in value for token in PLACEHOLDER_TOKENS):
        return ""
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return value
    return value if value.startswith(("/", "./", "../", "#")) else ""


def render_button(label: str, url: str, variant: str) -> str:
    href = safe_link(url)
    if not href:
        return f'<span class="portal-btn disabled">{esc(label)}</span>'
    return f'<a class="portal-btn {variant}" href="{href}" target="_blank" rel="noopener noreferrer">{esc(label)}</a>'


def render_card(project: dict[str, Any], index: int) -> str:
    chips = "".join(f'<span class="chip">{esc(item)}</span>' for item in project.get("tech_stack", []))
    category = esc(project.get("category") or project.get("nlp_type") or "NLP 应用")
    emoji = esc(project.get("emoji") or "NLP")
    return f"""
    <article class="project-card">
      <div class="card-top"><span class="index">A{index + 1:02d}</span><span class="type">{category}</span></div>
      <h3><span class="emoji">{emoji}</span>{esc(project["title"])}</h3>
      <p>{esc(project["description"])}</p>
      <div class="chips">{chips}</div>
    </article>
    """


def render_project_columns(projects: list[dict[str, Any]], per_row: int = 3) -> None:
    for row_start in range(0, len(projects), per_row):
        columns = st.columns(per_row)
        for offset, column in enumerate(columns):
            index = row_start + offset
            if index < len(projects):
                with column:
                    st.markdown(render_card(projects[index], index), unsafe_allow_html=True)
                    demo_url = usable_link(projects[index].get("demo_url"))
                    github_url = usable_link(projects[index].get("github_url"))
                    left, right = st.columns(2)
                    left.link_button(
                        "在线演示",
                        demo_url or "#",
                        type="primary",
                        disabled=not demo_url,
                        use_container_width=True,
                        key=f"demo-{index}",
                    )
                    right.link_button(
                        "代码仓库",
                        github_url or "#",
                        disabled=not github_url,
                        use_container_width=True,
                        key=f"github-{index}",
                    )
                    if not demo_url or not github_url:
                        st.caption("链接待配置：请在 projects.json 填入真实部署地址。")


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root{--bg:#050807;--panel:rgba(16,24,22,.84);--panel2:rgba(22,33,30,.96);--line:rgba(181,246,222,.16);--text:#eef8f3;--muted:#9fb8ad;--mint:#20d6a7;--amber:#f6c76a;--ink:#06100d}
        [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 15% 10%,rgba(32,214,167,.17),transparent 30rem),radial-gradient(circle at 85% 8%,rgba(246,199,106,.11),transparent 28rem),linear-gradient(135deg,#050807 0%,#08110f 48%,#0d1411 100%);color:var(--text)}
        [data-testid="stHeader"],[data-testid="stToolbar"],footer{display:none}.block-container{max-width:1180px;padding:3.2rem 1.3rem 4rem}
        .hero{border-bottom:1px solid var(--line);margin-bottom:1.35rem;padding-bottom:1.25rem}.eyebrow{color:var(--amber);font-size:.78rem;font-weight:700;letter-spacing:0;margin-bottom:.45rem;text-transform:uppercase}
        .hero h1{color:var(--text);font-size:clamp(2.1rem,5vw,4.7rem);font-weight:800;letter-spacing:0;line-height:.96;margin:0}.hero p{color:var(--muted);font-size:1.02rem;line-height:1.7;margin:1rem 0 0;max-width:780px}
        .notice{background:rgba(246,199,106,.08);border:1px solid rgba(246,199,106,.28);border-radius:8px;color:#ffe4a1;margin:0 0 1rem;padding:.8rem .95rem}
        .metrics{display:grid;gap:.75rem;grid-template-columns:repeat(3,minmax(0,1fr));margin:1.35rem 0 1.6rem}.metric{background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:8px;padding:.95rem 1rem}.value{color:var(--text);font-size:1.55rem;font-weight:800;line-height:1}.label{color:var(--muted);font-size:.82rem;margin-top:.35rem}
        .grid{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(270px,1fr))}.project-card{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:8px;box-shadow:0 18px 50px rgba(0,0,0,.28);display:flex;flex-direction:column;min-height:292px;overflow:hidden;padding:1.05rem;position:relative}.project-card:before{background:linear-gradient(90deg,var(--mint),var(--amber));content:"";height:2px;inset:0 0 auto 0;opacity:.82;position:absolute}
        .card-top{align-items:center;display:flex;gap:.65rem;justify-content:space-between;margin-bottom:.95rem}.index{color:var(--amber);font-size:.78rem;font-weight:800}.type{background:rgba(32,214,167,.1);border:1px solid rgba(32,214,167,.26);border-radius:999px;color:#c8ffee;font-size:.74rem;font-weight:700;max-width:62%;overflow:hidden;padding:.28rem .55rem;text-overflow:ellipsis;white-space:nowrap}
        .project-card h3{align-items:center;color:var(--text);display:flex;font-size:1.2rem;font-weight:800;gap:.5rem;letter-spacing:0;line-height:1.25;margin:0 0 .65rem}.emoji{flex:0 0 auto}.project-card p{color:var(--muted);flex:1;font-size:.92rem;line-height:1.62;margin:0 0 1rem}.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-bottom:1rem}.chip{background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.08);border-radius:999px;color:#dcebe5;font-size:.74rem;font-weight:650;padding:.31rem .55rem}
        .buttons{display:grid;gap:.55rem;grid-template-columns:repeat(2,minmax(0,1fr))}.portal-btn{align-items:center;border-radius:7px;display:inline-flex;font-size:.86rem;font-weight:800;justify-content:center;min-height:2.55rem;text-decoration:none;transition:transform 160ms ease;width:100%}.portal-btn:hover{transform:translateY(-1px)}.primary{background:var(--mint);border:1px solid var(--mint);color:var(--ink)!important}.secondary{background:rgba(255,255,255,.035);border:1px solid rgba(246,199,106,.36);color:#ffe6a8!important}.disabled{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.08);color:rgba(238,248,243,.36);cursor:not-allowed}
        [data-testid="stLinkButton"] a{border-radius:7px;font-size:.86rem;font-weight:800;min-height:2.55rem;transition:transform 160ms ease;width:100%}[data-testid="stLinkButton"] a:hover{transform:translateY(-1px)}
        @media(max-width:720px){.block-container{padding:2rem .9rem 3rem}.metrics,.grid{grid-template-columns:1fr}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="AI NLP 项目展示门户", layout="wide", initial_sidebar_state="collapsed")
    apply_styles()
    projects, source_path, notice = read_projects_json()
    stack_total = len({item for project in projects for item in project.get("tech_stack", [])})
    type_total = len({project.get("nlp_type", "") for project in projects if project.get("nlp_type")})
    source_label = source_path.name if source_path else "占位数据"

    st.markdown(
        """
        <section class="hero">
          <div class="eyebrow">AI NLP 项目展示门户</div>
          <h1>NLP 项目导航</h1>
          <p>一个深色 SaaS 风格的统一导航页，用于展示多个独立部署的 Streamlit NLP 应用。每张卡片都可以跳转到对应的在线演示或代码仓库。</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    if notice:
        st.markdown(f'<div class="notice">{esc(notice)}</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <section class="metrics">
          <div class="metric"><div class="value">{len(projects)}</div><div class="label">项目数量</div></div>
          <div class="metric"><div class="value">{type_total}</div><div class="label">NLP 类型</div></div>
          <div class="metric"><div class="value">{stack_total}</div><div class="label">技术栈标签 · {esc(source_label)}</div></div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    render_project_columns(projects)


if __name__ == "__main__":
    main()
