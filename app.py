"""PharmaGuard KG web app: check a new prescription against a patient's profile."""

from __future__ import annotations

import json
from html import escape

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from src.db import NEO4J_URI
from src.inference_engine import (
    CRITICAL,
    WARNING,
    analyze_prescription,
    get_condition_options,
    get_drug_options,
)

st.set_page_config(page_title="PharmaGuard KG", page_icon="💊", layout="wide")

# One colour per node type, shared by the graph and its legend.
NODE_COLORS = {
    "Patient": ("#3D4852", "Patient"),
    "NewDrug": ("#1F5F5B", "New drug"),
    "CurrentDrug": ("#8A6A2F", "Current drug"),
    "MedicalCondition": ("#6A5687", "Condition"),
    "DrugClass": ("#4F6F8F", "Drug class"),
    "SideEffect": ("#A2552A", "Adverse effect"),
}
EDGE_COLORS = {"critical": "#B3261E", "moderate": "#B7791F", "context": "#B4AFA5"}

EXAMPLES = {
    "Warfarin patient with an ulcer, prescribed ibuprofen": {
        "conditions": ["Diabetes", "Stomach Ulcer"],
        "current": ["warfarin"],
        "new": "ibuprofen",
    },
    "Asthma patient prescribed propranolol": {
        "conditions": ["Asthma"],
        "current": ["metformin"],
        "new": "propranolol",
    },
    "Atorvastatin added to acetaminophen": {
        "conditions": [],
        "current": ["acetaminophen"],
        "new": "atorvastatin",
    },
    "Acetaminophen for a patient with acne": {
        "conditions": ["Acne"],
        "current": [],
        "new": "acetaminophen",
    },
}

INFERENCE_RULES = [
    ("IR-01", "Direct drug-drug interaction", "New drug —INTERACTS_WITH— current drug"),
    ("IR-02", "Direct contraindication", "New drug —CONTRAINDICATED_FOR→ condition"),
    ("IR-03", "Class-inherited contraindication", "New drug —BELONGS_TO→ class —CONTRAINDICATED_FOR→ condition"),
    ("IR-04", "Cumulative toxicity", "New drug —HAS_ADVERSE_EFFECT→ effect ←HAS_ADVERSE_EFFECT— current drug"),
    ("IR-05", "Alternative recommendation", "Another drug —TREATS→ same condition, and passes the exclusion checks"),
]
VERDICT_RULES = [
    ("DR-01", "Critical interaction found", "Critical Contraindication"),
    ("DR-02", "Direct or inherited contraindication found", "Critical Contraindication"),
    ("DR-03", "Only non-critical interactions found", "Moderate Warning"),
    ("DR-04", "Only overlapping adverse effects found", "Moderate Warning"),
    ("DR-05", "Nothing found", "Safe"),
]

VERDICT_COPY = {
    CRITICAL: ("critical", "Do not dispense", "لا يُصرف: يوجد تداخل دوائي حرج أو مانع استعمال."),
    WARNING: ("warning", "Dispense with monitoring", "يُصرف مع المتابعة: يوجد تداخل متوسط أو آثار جانبية مشتركة."),
    "Safe": ("safe", "No issues found", "لم يُعثر على تداخلات أو موانع استعمال في قاعدة المعرفة."),
}

GRAPH_FIT_SCRIPT = """
<script>
  (function () {
    function fit() { if (window.network) { network.fit({ animation: false }); } }
    window.addEventListener("resize", fit);
    setTimeout(fit, 300);
  })();
</script>
"""

CSS = """
<style>
  .block-container { padding-top: 2.2rem; max-width: 1250px; }
  h1, h2, h3 { letter-spacing: -0.01em; }
  .pg-brand { font-family: Georgia, 'Times New Roman', serif; font-size: 2.1rem; font-weight: 700;
              color: #1F5F5B; line-height: 1.1; margin: 0; }
  .pg-brand span { color: #22262A; font-weight: 400; }
  .pg-tagline { color: #5E6369; margin: .25rem 0 1.4rem; font-size: .97rem; }
  .pg-case { border-top: 1px solid #DDD9CF; border-bottom: 1px solid #DDD9CF; padding: .7rem 0;
             margin-bottom: 1.1rem; font-size: .97rem; color: #3A3F45; }
  .pg-case b { color: #22262A; }
  .pg-verdict { border-left: 6px solid; padding: 1rem 1.25rem; margin-bottom: 1.4rem; background: #fff;
                border-radius: 0 6px 6px 0; box-shadow: 0 1px 2px rgba(0,0,0,.05); }
  .pg-verdict.critical { border-color: #B3261E; }
  .pg-verdict.warning  { border-color: #B7791F; }
  .pg-verdict.safe     { border-color: #2E7D4F; }
  .pg-verdict .tag { font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; font-weight: 600; }
  .pg-verdict.critical .tag { color: #B3261E; }
  .pg-verdict.warning .tag  { color: #8F5E12; }
  .pg-verdict.safe .tag     { color: #2E7D4F; }
  .pg-verdict .headline { font-size: 1.55rem; font-weight: 650; margin: .1rem 0 .25rem; color: #22262A; }
  .pg-verdict .why { color: #3A3F45; }
  .pg-verdict .ar { color: #6B7076; font-size: .92rem; margin-top: .45rem; direction: rtl; text-align: left; }
  .pg-finding { background: #fff; border: 1px solid #E4E0D6; border-radius: 6px; padding: .8rem 1rem;
                margin-bottom: .7rem; }
  .pg-finding .top { display: flex; align-items: baseline; gap: .6rem; }
  .pg-finding .title { font-weight: 600; color: #22262A; }
  .pg-finding .body { color: #3A3F45; margin: .3rem 0 .45rem; font-size: .94rem; }
  .pg-finding .path { font-family: ui-monospace, Consolas, monospace; font-size: .78rem; color: #6B7076;
                      border-top: 1px dashed #E4E0D6; padding-top: .4rem; }
  .pg-finding .path .rule { color: #1F5F5B; font-weight: 600; margin-right: .5rem; }
  .pg-pill { font-size: .7rem; font-weight: 600; padding: .1rem .5rem; border-radius: 999px;
             text-transform: uppercase; letter-spacing: .05em; white-space: nowrap; }
  .pg-pill.critical { background: #FBE9E7; color: #B3261E; }
  .pg-pill.moderate { background: #FBF1DC; color: #8F5E12; }
  .pg-legend { display: flex; flex-wrap: wrap; gap: .35rem 1rem; font-size: .8rem; color: #5E6369; }
  .pg-legend i { display: inline-block; width: .7rem; height: .7rem; border-radius: 2px; margin-right: .35rem;
                 vertical-align: -1px; }
  .pg-rules { width: 100%; border-collapse: collapse; font-size: .9rem; margin-bottom: 1rem; }
  .pg-rules th { text-align: left; font-weight: 600; color: #5E6369; font-size: .75rem;
                 text-transform: uppercase; letter-spacing: .06em; padding: .35rem .6rem;
                 border-bottom: 1px solid #DDD9CF; }
  .pg-rules td { padding: .45rem .6rem; border-bottom: 1px solid #ECE9E1; vertical-align: top; }
  .pg-rules tr.off td { color: #A3A6AA; }
  .pg-rules tr.on td:first-child { font-weight: 700; color: #1F5F5B; }
  .pg-rules td.mark { width: 5.5rem; white-space: nowrap; }
  .pg-rules td.path { font-family: ui-monospace, Consolas, monospace; font-size: .78rem; }
  .pg-muted { color: #6B7076; font-size: .9rem; }
  .pg-footer { color: #8A8E93; font-size: .8rem; margin-top: 2.5rem; border-top: 1px solid #DDD9CF;
               padding-top: .8rem; }
</style>
"""


@st.cache_data(ttl=600, show_spinner=False)
def load_options() -> tuple[list[dict[str, str]], list[str]]:
    return get_drug_options(), get_condition_options()


def drug_label(drug: dict[str, str], max_aliases: int = 2) -> str:
    """'Acetaminophen (Paracetamol, Tylenol, ...)' - a few aliases keep the list searchable by brand."""
    aliases = [a.strip() for a in (drug.get("aliases") or "").split(";") if a.strip()]
    if not aliases:
        return drug["name"]
    shown = ", ".join(aliases[:max_aliases]) + (", …" if len(aliases) > max_aliases else "")
    return f"{drug['name']} ({shown})"


def join_names(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def apply_example() -> None:
    """Selectbox callback: copy the chosen example into the input widgets."""
    example = EXAMPLES.get(st.session_state.get("example"))
    if not example:
        return
    known_drugs = st.session_state["_drug_ids"]
    known_conditions = st.session_state["_conditions"]
    st.session_state["conditions"] = [c for c in example["conditions"] if c in known_conditions]
    st.session_state["current"] = [d for d in example["current"] if d in known_drugs]
    if example["new"] in known_drugs:
        st.session_state["new"] = example["new"]


def summarize(res: dict) -> str:
    """One plain sentence explaining why the verdict was reached."""
    name = res["new_drug"]["name"]
    critical = sum(1 for d in res["ddi_alerts"] if d["severity"] == "Critical")
    moderate = len(res["ddi_alerts"]) - critical
    contras = len({c["condition"] for c in res["contraindications"]})
    shared = len({t["side_effect"] for t in res["cumulative_toxicities"]})

    parts = []
    if critical:
        parts.append(plural(critical, "critical interaction"))
    if contras:
        parts.append(plural(contras, "contraindication"))
    if moderate:
        parts.append(plural(moderate, "moderate interaction"))
    if shared:
        parts.append(plural(shared, "shared adverse effect"))
    if not parts:
        return f"The knowledge graph holds no interaction or contraindication for {name} with this patient."
    return f"{name} has {join_names(parts)} for this patient."


def render_verdict(res: dict) -> None:
    css_class, headline, arabic = VERDICT_COPY[res["verdict"]]
    st.markdown(
        f"""
        <div class="pg-verdict {css_class}" data-testid="verdict">
          <div class="tag">{escape(res["verdict"])}</div>
          <div class="headline">{headline}</div>
          <div class="why">{escape(summarize(res))}</div>
          <div class="ar" lang="ar">{arabic}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def finding(title: str, body: str, rule: str, path: str, severity: str) -> str:
    pill = "critical" if severity == "Critical" else "moderate"
    return f"""
    <div class="pg-finding">
      <div class="top"><span class="pg-pill {pill}">{escape(severity)}</span>
        <span class="title">{escape(title)}</span></div>
      <div class="body">{escape(body)}</div>
      <div class="path"><span class="rule">{rule}</span>{escape(path)}</div>
    </div>"""


def render_findings(res: dict) -> None:
    new = res["new_drug"]["name"]
    blocks: list[str] = []

    for ddi in res["ddi_alerts"]:
        blocks.append(finding(
            f"Interaction with {ddi['other_drug_name']}",
            ddi["description"],
            "IR-01",
            f"{new} —INTERACTS_WITH— {ddi['other_drug_name']}",
            ddi["severity"],
        ))

    for c in res["contraindications"]:
        if c["via_class"]:
            title = f"Contraindicated in {c['condition']} (inherited from its class)"
            rule = "IR-03"
            path = f"{new} —BELONGS_TO→ {c['via_class']} —CONTRAINDICATED_FOR→ {c['condition']}"
        else:
            title = f"Contraindicated in {c['condition']}"
            rule = "IR-02"
            path = f"{new} —CONTRAINDICATED_FOR→ {c['condition']}"
        blocks.append(finding(title, c["reason"], rule, path, "Critical"))

    # One card per current drug rather than one line per shared effect.
    by_drug: dict[str, list[dict]] = {}
    for tox in res["cumulative_toxicities"]:
        by_drug.setdefault(tox["other_drug_name"], []).append(tox)
    for other, items in by_drug.items():
        effects = [t["side_effect"] for t in items]
        organs = sorted({t["organ"] for t in items})
        blocks.append(finding(
            f"Overlapping adverse effects with {other}",
            f"Both drugs can cause {join_names(effects)}. Affected systems: {', '.join(organs)}.",
            "IR-04",
            f"{new} —HAS_ADVERSE_EFFECT→ (effect) ←HAS_ADVERSE_EFFECT— {other}",
            "Moderate",
        ))

    if blocks:
        st.markdown("".join(blocks), unsafe_allow_html=True)
    else:
        st.markdown(
            '<p class="pg-muted">Nothing in the graph links this drug to the patient\'s '
            "conditions or current medications.</p>",
            unsafe_allow_html=True,
        )


# Column of each node type in the left-to-right layout of the explanation graph.
GRAPH_COLUMNS = {"Patient": 0, "MedicalCondition": 1, "CurrentDrug": 1,
                 "DrugClass": 2, "SideEffect": 2, "NewDrug": 3}


def layout_positions(nodes: list[dict[str, str]]) -> dict[str, tuple[int, int]]:
    """Place nodes in columns: patient, their conditions and drugs, shared classes/effects, new drug."""
    columns: dict[int, list[str]] = {}
    for node in nodes:
        columns.setdefault(GRAPH_COLUMNS[node["type"]], []).append(node["id"])
    positions = {}
    for col, ids in columns.items():
        for row, node_id in enumerate(ids):
            positions[node_id] = (col * 235, int((row - (len(ids) - 1) / 2) * 84))
    return positions


def render_graph(subgraph: dict[str, list[dict[str, str]]]) -> None:
    """Draw the explanation subgraph: the patient, the drugs and every path behind a finding."""
    # font_color=False: otherwise pyvis overwrites the per-node font set below.
    net = Network(height="400px", width="100%", directed=True, bgcolor="#FFFFFF",
                  font_color=False, cdn_resources="in_line")
    positions = layout_positions(subgraph["nodes"])

    for node in subgraph["nodes"]:
        color, type_label = NODE_COLORS[node["type"]]
        x, y = positions[node["id"]]
        net.add_node(
            node["id"],
            label=node["label"],
            title=f"{type_label}: {node['label']}",
            x=x,
            y=y,
            shape="ellipse" if node["type"] == "Patient" else "box",
            color={"background": color, "border": color,
                   "highlight": {"background": color, "border": "#22262A"}},
            font={"color": "#FFFFFF", "size": 21, "face": "Segoe UI, Helvetica, Arial, sans-serif"},
            widthConstraint={"maximum": 200},
            margin=10,
            borderWidth=1,
        )

    for edge in subgraph["edges"]:
        color = EDGE_COLORS[edge["kind"]]
        net.add_edge(
            edge["source"],
            edge["target"],
            # Adverse-effect edges are unlabelled: there can be many and the colour says enough.
            label="" if edge["label"] == "HAS_ADVERSE_EFFECT" else edge["label"].replace("_", " ").lower(),
            color=color,
            width=1.2 if edge["kind"] == "context" else 2.4,
            arrows="" if edge["label"].startswith("INTERACTS_WITH") else "to",
            font={"size": 15, "color": "#5E6369", "strokeWidth": 5, "strokeColor": "#FFFFFF", "align": "middle"},
        )

    net.set_options(json.dumps({
        "physics": {"enabled": False},
        "edges": {"smooth": {"enabled": True, "type": "curvedCW", "roundness": 0.12}},
        "interaction": {"hover": True, "zoomView": True, "dragNodes": True},
    }))
    html = net.generate_html().replace("border: 1px solid lightgray;", "border: 1px solid #E4E0D6;")
    # Re-centre whenever the iframe is resized.
    html = html.replace("</body>", GRAPH_FIT_SCRIPT + "</body>")
    components.html(html, height=420, scrolling=False)

    used = {n["type"] for n in subgraph["nodes"]}
    legend = "".join(
        f'<span><i style="background:{color}"></i>{label}</span>'
        for key, (color, label) in NODE_COLORS.items() if key in used
    )
    legend += (
        f'<span><i style="background:{EDGE_COLORS["critical"]};height:3px;width:1.1rem;vertical-align:3px"></i>'
        "critical path</span>"
        f'<span><i style="background:{EDGE_COLORS["moderate"]};height:3px;width:1.1rem;vertical-align:3px"></i>'
        "moderate path</span>"
    )
    st.markdown(f'<div class="pg-legend">{legend}</div>', unsafe_allow_html=True)


def render_alternatives(res: dict) -> None:
    alternatives = res["alternatives"]
    if not alternatives:
        st.markdown(
            '<p class="pg-muted">No other drug in the graph treats the same condition and '
            "passes the safety checks for this patient.</p>",
            unsafe_allow_html=True,
        )
        return

    rows = [
        {
            "Drug": a["name"],
            "Also sold as": ", ".join(
                [x.strip() for x in (a["aliases"] or "").split(";") if x.strip()][:3]
            ) or "—",
            "Treats": ", ".join(a["treats"]),
            "Availability": a["rx_otc"] or "—",
            "With current drugs": (
                "No known interaction"
                if a["moderate_interactions"] == 0
                else f"{plural(a['moderate_interactions'], 'moderate interaction')} - monitor"
            ),
        }
        for a in alternatives
    ]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.markdown(
        '<p class="pg-muted">Ranked by: single-ingredient first, drugs covered by both data '
        "sources, over-the-counter availability, then fewest moderate interactions. Candidates with "
        "a critical interaction or a contraindication for this patient are left out.</p>",
        unsafe_allow_html=True,
    )


def render_rules(res: dict) -> None:
    fired = set(res["triggered_rules"])

    def table(headers: tuple[str, str, str], rules: list[tuple[str, str, str]], mono: bool) -> str:
        body = "".join(
            f'<tr class="{"on" if rid in fired else "off"}">'
            f'<td class="mark">{"● " if rid in fired else "○ "}{rid}</td>'
            f"<td>{escape(name)}</td>"
            f'<td class="{"path" if mono else ""}">{escape(detail)}</td></tr>'
            for rid, name, detail in rules
        )
        head = "".join(f"<th>{h}</th>" for h in headers)
        return f'<table class="pg-rules"><tr>{head}</tr>{body}</table>'

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Graph inference rules** (Cypher)")
        st.markdown(table(("Rule", "Finds", "Graph pattern"), INFERENCE_RULES, True), unsafe_allow_html=True)
    with right:
        st.markdown("**Verdict rules** (Python)")
        st.markdown(table(("Rule", "When", "Verdict"), VERDICT_RULES, False), unsafe_allow_html=True)


def render_case_line(res: dict) -> None:
    conditions = join_names([f"<b>{escape(c)}</b>" for c in res["conditions"]]) or "no recorded conditions"
    current = join_names([f"<b>{escape(d['name'])}</b>" for d in res["current_drugs"]]) or "no other medication"
    info = res["new_drug"]
    facts = [x for x in (
        ", ".join(info["classes"][:2]),
        info["rx_otc"],
        f"pregnancy category {info['pregnancy_category']}" if info["pregnancy_category"] else "",
    ) if x]
    extra = f" <span class='pg-muted'>({escape('; '.join(facts))})</span>" if facts else ""
    st.markdown(
        f'<div class="pg-case">Checking <b>{escape(info["name"])}</b>{extra} for a patient with '
        f"{conditions}, taking {current}.</div>",
        unsafe_allow_html=True,
    )


def sidebar_inputs(drugs: list[dict[str, str]], conditions: list[str]) -> tuple[list[str], list[str], str, bool]:
    labels = {d["drug_id"]: drug_label(d) for d in drugs}
    drug_ids = list(labels)
    st.session_state["_drug_ids"] = set(drug_ids)
    st.session_state["_conditions"] = set(conditions)
    if "new" not in st.session_state:
        st.session_state["new"] = "ibuprofen" if "ibuprofen" in labels else drug_ids[0]

    with st.sidebar:
        st.subheader("Patient")
        selected_conditions = st.multiselect(
            "Medical conditions", options=conditions, key="conditions", placeholder="None"
        )
        selected_current = st.multiselect(
            "Current medications", options=drug_ids, format_func=labels.get, key="current",
            placeholder="None",
        )

        st.subheader("Prescription")
        selected_new = st.selectbox(
            "Drug to prescribe", options=drug_ids, format_func=labels.get, key="new"
        )
        if selected_new in selected_current:
            st.caption(f"{labels[selected_new]} is already a current medication, so it is not checked against itself.")

        clicked = st.button("Check prescription", type="primary", width="stretch")

        st.divider()
        st.selectbox(
            "Or load an example case",
            options=list(EXAMPLES),
            index=None,
            placeholder="Choose an example…",
            key="example",
            on_change=apply_example,
        )
        st.caption(f"{len(drug_ids):,} drugs and {len(conditions)} conditions in the graph.")

    return selected_conditions, selected_current, selected_new, clicked


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="pg-brand">PharmaGuard <span>KG</span></div>'
        '<div class="pg-tagline">Checks a new prescription against a patient\'s conditions and current '
        "medications, using a Neo4j knowledge graph and rule-based inference.</div>",
        unsafe_allow_html=True,
    )

    try:
        drugs, conditions = load_options()
    except Exception as exc:  # Neo4j down, wrong password, ...
        st.error(f"Could not read from Neo4j at {NEO4J_URI}.")
        st.markdown(
            "Start Neo4j, check the credentials in `.env`, and load the graph with "
            "`python scripts/02_load_neo4j.py`."
        )
        st.caption(f"{type(exc).__name__}: {exc}")
        st.stop()
    if not drugs:
        st.warning("Neo4j is running but the graph is empty. Run `python scripts/02_load_neo4j.py` first.")
        st.stop()

    selected_conditions, selected_current, selected_new, clicked = sidebar_inputs(drugs, conditions)
    inputs = (tuple(selected_conditions), tuple(selected_current), selected_new)

    if clicked:
        with st.spinner("Querying the knowledge graph…"):
            st.session_state["result"] = analyze_prescription(*inputs)
            st.session_state["result_inputs"] = inputs

    if "result" not in st.session_state:
        st.markdown(
            "Fill in the patient and the drug to prescribe in the sidebar, then press "
            "**Check prescription**. To see how it works, load one of the example cases."
        )
        st.markdown(
            '<p class="pg-muted" lang="ar" style="direction:rtl;text-align:left">'
            "اختر أمراض المريض وأدويته الحالية والدواء الجديد من القائمة الجانبية ثم اضغط زر الفحص.</p>",
            unsafe_allow_html=True,
        )
        return

    res = st.session_state["result"]
    if st.session_state.get("result_inputs") != inputs:
        st.info("The inputs changed since this result was produced. Press **Check prescription** to update it.")

    render_case_line(res)
    render_verdict(res)

    left, right = st.columns([0.85, 1.3], gap="large")
    with left:
        st.subheader("Why")
        render_findings(res)
    with right:
        st.subheader("Reasoning paths in the graph")
        render_graph(res["subgraph"])

    st.subheader("Safer alternatives")
    render_alternatives(res)

    st.subheader("Rules that fired")
    render_rules(res)

    st.markdown(
        '<div class="pg-footer">Coursework prototype built on public Kaggle datasets (DrugBank '
        "interactions, Drugs.com). A “Safe” verdict only means the implemented rules found nothing in "
        "the available data. Not for clinical use.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
