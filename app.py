"""Streamlit web application for PharmaGuard KG Clinical Decision Support System."""

from __future__ import annotations

import json
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from src.inference_engine import (
    analyze_prescription,
    get_condition_options,
    get_drug_options,
)

st.set_page_config(
    page_title="PharmaGuard KG — Clinical Decision Support",
    page_icon=":material/medication:",
    layout="wide",
)

NODE_STYLES = {
    "Patient": {"color": "#3B82F6", "size": 28, "shape": "dot"},
    "NewDrug": {"color": "#EF4444", "size": 28, "shape": "diamond"},
    "CurrentDrug": {"color": "#F59E0B", "size": 24, "shape": "dot"},
    "MedicalCondition": {"color": "#A855F7", "size": 22, "shape": "box"},
    "DrugClass": {"color": "#14B8A6", "size": 22, "shape": "box"},
    "SideEffect": {"color": "#F97316", "size": 20, "shape": "triangle"},
}

LEGEND_ITEMS = [
    ("Patient", "Patient"),
    ("NewDrug", "New Drug"),
    ("CurrentDrug", "Current Drug"),
    ("MedicalCondition", "Condition"),
    ("DrugClass", "Drug Class"),
    ("SideEffect", "Side Effect"),
]

# Inline SVG icons (Lucide-style) used inside the custom HTML banners.
SVG_PATHS = {
    "critical": (
        '<path d="m15 9-6 6"/><path d="m9 9 6 6"/>'
        '<path d="M2.586 16.726A2 2 0 0 1 2 15.312V8.688a2 2 0 0 1 .586-1.414l4.688-4.688'
        'A2 2 0 0 1 8.688 2h6.624a2 2 0 0 1 1.414.586l4.688 4.688A2 2 0 0 1 22 8.688v6.624'
        'a2 2 0 0 1-.586 1.414l-4.688 4.688a2 2 0 0 1-1.414.586H8.688a2 2 0 0 1-1.414-.586z"/>'
    ),
    "warning": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/>'
    ),
    "safe": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
}

KG_RULES = [
    {"Rule ID": "IR-01", "Rule": "Direct Drug-Drug Interaction",
     "IF": "The new drug interacts with one or more current drugs through INTERACTS_WITH.",
     "THEN": "Detect the interaction and retrieve its severity and description."},
    {"Rule ID": "IR-02", "Rule": "Direct Contraindication",
     "IF": "The new drug has a CONTRAINDICATED_FOR relationship with one of the patient's conditions.",
     "THEN": "Detect a direct contraindication."},
    {"Rule ID": "IR-03", "Rule": "Drug Class-Inherited Contraindication",
     "IF": "The new drug belongs to a DrugClass that is contraindicated for one of the patient's conditions.",
     "THEN": "Detect an inherited contraindication through a multi-hop graph path."},
    {"Rule ID": "IR-04", "Rule": "Cumulative Organ Toxicity",
     "IF": "The new drug and a current drug share the same HAS_ADVERSE_EFFECT relationship.",
     "THEN": "Detect overlapping adverse effects and the potentially affected organ."},
    {"Rule ID": "IR-05", "Rule": "Alternative Drug Recommendation",
     "IF": "Another drug treats the same condition and passes the safety exclusion criteria.",
     "THEN": "Recommend the drug as a potential alternative."},
]

VERDICT_RULES = [
    {"Rule ID": "DR-01", "Rule": "Critical DDI",
     "IF": "At least one Critical Drug-Drug Interaction is detected.",
     "THEN": "Critical Contraindication"},
    {"Rule ID": "DR-02", "Rule": "Contraindication",
     "IF": "At least one direct or inherited contraindication is detected.",
     "THEN": "Critical Contraindication"},
    {"Rule ID": "DR-03", "Rule": "Non-critical DDI",
     "IF": "No critical findings, but at least one DDI is detected.",
     "THEN": "Moderate Warning"},
    {"Rule ID": "DR-04", "Rule": "Cumulative toxicity only",
     "IF": "No critical findings or DDIs, but cumulative toxicity is detected.",
     "THEN": "Moderate Warning"},
    {"Rule ID": "DR-05", "Rule": "No findings",
     "IF": "No DDIs, contraindications, or cumulative toxicities are detected.",
     "THEN": "Safe"},
]


@st.cache_data(ttl=600)
def load_options() -> tuple[list[dict[str, str]], list[str]]:
    return get_drug_options(), get_condition_options()


def format_drug_label(d: dict[str, str]) -> str:
    aliases = f" ({d['aliases']})" if d.get("aliases") else ""
    return f"{d['name']}{aliases}"


def svg_icon(name: str, size: int = 24) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex-shrink:0; margin-top:3px;">{SVG_PATHS[name]}</svg>'
    )


def rtl_box(
    html_body: str,
    bg: str,
    border: str,
    text_color: str = "#E2E8F0",
    icon: str | None = None,
) -> None:
    """Render an isolated RTL block with proper BiDi alignment and an optional icon."""
    icon_html = svg_icon(icon) if icon else ""
    st.markdown(
        f"""
        <div dir="rtl" style="
            direction: rtl;
            display: flex;
            align-items: flex-start;
            gap: 12px;
            background-color: {bg};
            border-right: 4px solid {border};
            color: {text_color};
            padding: 14px 18px;
            border-radius: 8px;
            margin-bottom: 14px;
            line-height: 1.75;
            font-size: 15px;
        ">
            {icon_html}
            <div style="flex: 1; text-align: right; unicode-bidi: plaintext;">
                {html_body}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_triggered_rules(res: dict) -> set[str]:
    """Work out which inference/verdict rules fired for this result."""
    fired: set[str] = set()

    ddis = res["ddi_alerts"]
    contras = res["contraindications"]
    tox = res["cumulative_toxicities"]
    critical_ddi = any(d["severity"] == "Critical" for d in ddis)

    if ddis:
        fired.add("IR-01")
    if any(not c.get("via_class") for c in contras):
        fired.add("IR-02")
    if any(c.get("via_class") for c in contras):
        fired.add("IR-03")
    if tox:
        fired.add("IR-04")
    if res["alternatives"]:
        fired.add("IR-05")

    if critical_ddi:
        fired.add("DR-01")
    if contras:
        fired.add("DR-02")
    if ddis and not critical_ddi and not contras:
        fired.add("DR-03")
    if tox and not ddis and not contras:
        fired.add("DR-04")
    if not (ddis or contras or tox):
        fired.add("DR-05")

    return fired


def render_rules_table(res: dict) -> None:
    """Show the reference rule tables, with the rules that fired checked."""
    fired = get_triggered_rules(res)

    def with_status(rules: list[dict[str, str]]) -> list[dict]:
        rows = [{"Triggered": r["Rule ID"] in fired, **r} for r in rules]
        return sorted(rows, key=lambda r: not r["Triggered"])  # triggered first

    column_config = {
        "Triggered": st.column_config.CheckboxColumn("Triggered", width="small"),
        "Rule ID": st.column_config.TextColumn("Rule ID", width="small"),
    }

    st.markdown("#### :material/account_tree: Knowledge Graph Inference Rules")
    st.dataframe(
        with_status(KG_RULES),
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
    )

    st.markdown("#### :material/gavel: Prescription Risk Assessment Rules")
    st.dataframe(
        with_status(VERDICT_RULES),
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
    )

    st.caption(
        "A `Safe` verdict means no risks were detected by the implemented rules "
        "and available knowledge graph data. It does not guarantee clinical safety."
    )


def legend_shape(shape: str, color: str) -> str:
    """CSS shape that mirrors the node shape used in the graph."""
    base = f"display:inline-block; width:12px; height:12px; background:{color};"
    if shape == "diamond":
        return f'<span style="{base} clip-path:polygon(50% 0,100% 50%,50% 100%,0 50%);"></span>'
    if shape == "triangle":
        return f'<span style="{base} clip-path:polygon(50% 0,100% 100%,0 100%);"></span>'
    if shape == "box":
        return f'<span style="{base} border-radius:3px;"></span>'
    return f'<span style="{base} border-radius:50%;"></span>'


def render_legend() -> None:
    items = "".join(
        f'<span style="display:inline-flex; align-items:center; gap:6px;">'
        f'{legend_shape(NODE_STYLES[key]["shape"], NODE_STYLES[key]["color"])}{label}</span>'
        for key, label in LEGEND_ITEMS
    )
    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; gap:16px; font-size:12px;
                    color:#CBD5E1; margin-top:6px;">
            {items}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_subgraph(subgraph: dict[str, list[dict[str, str]]]) -> None:
    """Render a non-overlapping interactive PyVis network graph."""
    net = Network(
        height="540px",
        width="100%",
        directed=True,
        bgcolor="#0E1117",
        font_color="#F8FAFC",
    )

    for n in subgraph["nodes"]:
        style = NODE_STYLES.get(n["type"], {"color": "#64748B", "size": 20, "shape": "dot"})
        net.add_node(
            n["id"],
            label=n["label"],
            title=f"{n['type']}: {n['label']}",
            color=style["color"],
            size=style["size"],
            shape=style["shape"],
            font={
                "size": 14,
                "color": "#F8FAFC",
                "strokeWidth": 4,
                "strokeColor": "#0E1117",
            },
        )

    for e in subgraph["edges"]:
        edge_color = "#EF4444" if "INTERACTS_WITH" in e["label"] or "CONTRAINDICATED" in e["label"] else "#94A3B8"
        net.add_edge(
            e["source"],
            e["target"],
            label=e["label"],
            color=edge_color,
            arrows="to",
            font={
                "size": 11,
                "color": "#CBD5E1",
                "strokeWidth": 4,
                "strokeColor": "#0E1117",
                "align": "top",
            },
        )

    options = {
        "physics": {
            "enabled": True,
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -9000,
                "centralGravity": 0.15,
                "springLength": 210,
                "springConstant": 0.03,
                "damping": 0.25,
                "avoidOverlap": 1.0,
            },
            "stabilization": {"iterations": 250},
        },
        "edges": {
            "smooth": {"enabled": True, "type": "dynamic"},
        },
        "interaction": {
            "hover": True,
            "navigationButtons": True,
            "zoomView": True,
        },
    }
    net.set_options(json.dumps(options))
    html = net.generate_html()
    components.html(html, height=560, scrolling=False)
    render_legend()


def main() -> None:
    st.title(":material/medication: PharmaGuard KG — Clinical Decision Support System")
    st.caption("Neo4j Knowledge Graph + Cypher Multi-hop Inference Engine for Polypharmacy Safety")

    drugs, conditions = load_options()
    drug_map = {d["drug_id"]: format_drug_label(d) for d in drugs}
    drug_ids = list(drug_map.keys())

    with st.sidebar:
        st.header(":material/stethoscope: Patient & Prescription")

        if st.button(
            "Load Warfarin + Ibuprofen Demo",
            icon=":material/bolt:",
            use_container_width=True,
        ):
            st.session_state["selected_conditions"] = [
                c for c in ("Diabetes", "Stomach Ulcer") if c in conditions
            ]
            st.session_state["selected_current"] = (
                ["warfarin"] if "warfarin" in drug_map else []
            )
            st.session_state["selected_new"] = (
                "ibuprofen" if "ibuprofen" in drug_map else drug_ids[0]
            )

        selected_conditions = st.multiselect(
            "Chronic Medical Conditions",
            options=conditions,
            default=st.session_state.get("selected_conditions", []),
            key="selected_conditions",
        )
        selected_current = st.multiselect(
            "Current Medications (Polypharmacy Basket)",
            options=drug_ids,
            format_func=lambda x: drug_map[x],
            default=st.session_state.get("selected_current", []),
            key="selected_current",
        )
        default_new = st.session_state.get(
            "selected_new", "ibuprofen" if "ibuprofen" in drug_map else drug_ids[0]
        )
        selected_new = st.selectbox(
            "New Prescribed Drug",
            options=drug_ids,
            index=drug_ids.index(default_new) if default_new in drug_ids else 0,
            format_func=lambda x: drug_map[x],
            key="selected_new",
        )

        analyze_clicked = st.button(
            "Analyze Prescription",
            icon=":material/search:",
            type="primary",
            use_container_width=True,
        )

    if not analyze_clicked and "last_result" not in st.session_state:
        rtl_box(
            'اختر الأمراض المزمنة والأدوية الحالية والدواء الجديد من القائمة الجانبية، أو اضغط على زر '
            '<bdo dir="ltr"><code>Load Warfarin + Ibuprofen Demo</code></bdo> لتجربة سيناريو الاستدلال مباشرة.',
            bg="#1E293B",
            border="#64748B",
            icon="info",
        )
        return

    if analyze_clicked or "last_result" not in st.session_state:
        st.session_state["last_result"] = analyze_prescription(
            selected_conditions, selected_current, selected_new
        )

    res = st.session_state["last_result"]
    verdict = res["verdict"]

    if verdict == "Critical Contraindication":
        rtl_box(
            '<bdo dir="ltr"><strong>Critical Contraindication</strong></bdo> — حظر الصرف: توجد موانع استعمال أو تداخلات حرجة!',
            bg="#450A0A",
            border="#EF4444",
            text_color="#FECACA",
            icon="critical",
        )
    elif verdict == "Moderate Warning":
        rtl_box(
            '<bdo dir="ltr"><strong>Moderate Warning</strong></bdo> — تحذير: يوجد تداخل متوسط أو تراكم آثار جانبية، يتطلب مراقبة.',
            bg="#451A03",
            border="#F59E0B",
            text_color="#FDE68A",
            icon="warning",
        )
    else:
        rtl_box(
            '<bdo dir="ltr"><strong>Safe</strong></bdo> — آمن نسبياً: لا توجد تداخلات أو موانع مسجلة في القاعدة.',
            bg="#052E16",
            border="#22C55E",
            text_color="#BBF7D0",
            icon="safe",
        )

    col_left, col_right = st.columns([1.05, 1.15])

    with col_left:
        st.subheader(":material/psychology: Explainable Reasoning Chains")

        if res["ddi_alerts"]:
            st.markdown("#### 1. Direct Drug–Drug Interactions (`INTERACTS_WITH`)")
            for ddi in res["ddi_alerts"]:
                badge = ":red[:material/error:]" if ddi["severity"] == "Critical" else ":orange[:material/warning:]"
                st.markdown(
                    f"- {badge} **{ddi['severity']}** with **{ddi['other_drug_name']}**: {ddi['description']}"
                )

        if res["contraindications"]:
            st.markdown("#### 2. Drug–Disease Contraindications (`CONTRAINDICATED_FOR`)")
            for c in res["contraindications"]:
                via = f" (via class `{c['via_class']}`)" if c.get("via_class") else ""
                st.markdown(f"- :red[:material/block:] **{c['condition']}**{via}: {c['reason']}")

        if res["cumulative_toxicities"]:
            st.markdown("#### 3. Cumulative Organ Toxicity (`HAS_ADVERSE_EFFECT`)")
            for t in res["cumulative_toxicities"]:
                st.markdown(
                    f"- :orange[:material/warning:] Shared **{t['side_effect']}** (`{t['organ']}`) with **{t['other_drug_name']}**"
                )

        if not (res["ddi_alerts"] or res["contraindications"] or res["cumulative_toxicities"]):
            st.write("No direct interactions, contraindications, or overlapping toxicities detected.")

        st.subheader(":material/lightbulb: Suggested Safer Alternatives")
        if res["alternatives"]:
            st.dataframe(res["alternatives"], use_container_width=True, hide_index=True)
        else:
            st.write("No alternative drugs found in the graph for the same treated condition.")

    with col_right:
        st.subheader(":material/hub: Explainable Knowledge Graph Subgraph")
        if res["subgraph"]["edges"]:
            render_subgraph(res["subgraph"])
        else:
            st.write("No risk paths to visualize.")

    st.divider()
    st.subheader(":material/rule: Inference Rules Used")
    with st.expander("Show rules (triggered rules are checked)", icon=":material/list_alt:", expanded=True):
        render_rules_table(res)


if __name__ == "__main__":
    main()