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
    page_icon="💊",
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


@st.cache_data(ttl=600)
def load_options() -> tuple[list[dict[str, str]], list[str]]:
    return get_drug_options(), get_condition_options()


def format_drug_label(d: dict[str, str]) -> str:
    aliases = f" ({d['aliases']})" if d.get("aliases") else ""
    return f"{d['name']}{aliases}"


def rtl_box(html_body: str, bg: str, border: str, text_color: str = "#E2E8F0") -> None:
    """Render an isolated RTL block with proper BiDi alignment."""
    st.markdown(
        f"""
        <div dir="rtl" style="
            direction: rtl;
            text-align: right;
            unicode-bidi: plaintext;
            background-color: {bg};
            border-right: 4px solid {border};
            color: {text_color};
            padding: 14px 18px;
            border-radius: 8px;
            margin-bottom: 14px;
            line-height: 1.75;
            font-size: 15px;
        ">
            {html_body}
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

    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:#CBD5E1; margin-top:4px;">
            <span>🔵 Patient</span>
            <span>♦️ New Drug</span>
            <span>🟠 Current Drug</span>
            <span>🟣 Condition</span>
            <span>🟢 Drug Class</span>
            <span>🔺 Side Effect</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.title("💊 PharmaGuard KG — Clinical Decision Support System")
    st.caption("Neo4j Knowledge Graph + Cypher Multi-hop Inference Engine for Polypharmacy Safety")

    drugs, conditions = load_options()
    drug_map = {d["drug_id"]: format_drug_label(d) for d in drugs}
    drug_ids = list(drug_map.keys())

    with st.sidebar:
        st.header("🩺 Patient & Prescription")

        if st.button("⚡ Load Warfarin + Ibuprofen Demo", use_container_width=True):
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

        analyze_clicked = st.button("🔍 Analyze Prescription", type="primary", use_container_width=True)

    if not analyze_clicked and "last_result" not in st.session_state:
        rtl_box(
            'اختر الأمراض المزمنة والأدوية الحالية والدواء الجديد من القائمة الجانبية، أو اضغط على زر '
            '<bdo dir="ltr"><code>Load Warfarin + Ibuprofen Demo</code></bdo> لتجربة سيناريو الاستدلال مباشرة.',
            bg="#1E293B",
            border="#64748B",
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
            '⛔ <bdo dir="ltr"><strong>Critical Contraindication</strong></bdo> — حظر الصرف: توجد موانع استعمال أو تداخلات حرجة!',
            bg="#450A0A",
            border="#EF4444",
            text_color="#FECACA",
        )
    elif verdict == "Moderate Warning":
        rtl_box(
            '⚠️ <bdo dir="ltr"><strong>Moderate Warning</strong></bdo> — تحذير: يوجد تداخل متوسط أو تراكم آثار جانبية، يتطلب مراقبة.',
            bg="#451A03",
            border="#F59E0B",
            text_color="#FDE68A",
        )
    else:
        rtl_box(
            '✅ <bdo dir="ltr"><strong>Safe</strong></bdo> — آمن نسبياً: لا توجد تداخلات أو موانع مسجلة في القاعدة.',
            bg="#052E16",
            border="#22C55E",
            text_color="#BBF7D0",
        )

    col_left, col_right = st.columns([1.05, 1.15])

    with col_left:
        st.subheader("🧠 Explainable Reasoning Chains")

        if res["ddi_alerts"]:
            st.markdown("#### 1. Direct Drug–Drug Interactions (`INTERACTS_WITH`)")
            for ddi in res["ddi_alerts"]:
                badge = "🔴" if ddi["severity"] == "Critical" else "🟠"
                st.markdown(
                    f"- {badge} **{ddi['severity']}** with **{ddi['other_drug_name']}**: {ddi['description']}"
                )

        if res["contraindications"]:
            st.markdown("#### 2. Drug–Disease Contraindications (`CONTRAINDICATED_FOR`)")
            for c in res["contraindications"]:
                via = f" (via class `{c['via_class']}`)" if c.get("via_class") else ""
                st.markdown(f"- ⛔ **{c['condition']}**{via}: {c['reason']}")

        if res["cumulative_toxicities"]:
            st.markdown("#### 3. Cumulative Organ Toxicity (`HAS_ADVERSE_EFFECT`)")
            for t in res["cumulative_toxicities"]:
                st.markdown(
                    f"- ⚠️ Shared **{t['side_effect']}** (`{t['organ']}`) with **{t['other_drug_name']}**"
                )

        if not (res["ddi_alerts"] or res["contraindications"] or res["cumulative_toxicities"]):
            st.write("No direct interactions, contraindications, or overlapping toxicities detected.")

        st.subheader("💡 Suggested Safer Alternatives")
        if res["alternatives"]:
            st.dataframe(res["alternatives"], use_container_width=True, hide_index=True)
        else:
            st.write("No alternative drugs found in the graph for the same treated condition.")

    with col_right:
        st.subheader("🕸️ Explainable Knowledge Graph Subgraph")
        if res["subgraph"]["edges"]:
            render_subgraph(res["subgraph"])
        else:
            st.write("No risk paths to visualize.")


if __name__ == "__main__":
    main()
