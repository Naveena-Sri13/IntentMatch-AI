"""Conversational Streamlit UI for IntentMatch AI."""

import os
from typing import Any, Optional

import httpx
import streamlit as st


def get_api_base_url() -> str:
    env_url = os.getenv("API_BASE_URL")
    if env_url:
        return env_url.rstrip("/")
    try:
        if "API_BASE_URL" in st.secrets:
            return str(st.secrets["API_BASE_URL"]).rstrip("/")
    except Exception:
        pass
    return "http://127.0.0.1:8000"


API_BASE_URL = get_api_base_url()


def fetch_health() -> Optional[dict[str, Any]]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def send_chat_turn(utterance: str, candidate_id: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"utterance": utterance}
    if candidate_id:
        payload["candidate_id"] = candidate_id
    resp = httpx.post(f"{API_BASE_URL}/api/chat", json=payload, timeout=30.0)
    if resp.status_code >= 400:
        detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
        raise RuntimeError(f"API error ({resp.status_code}): {detail}")
    return resp.json()


def fetch_candidate_detail(candidate_id: str) -> Optional[dict[str, Any]]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/api/candidates/{candidate_id}", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def render_job_card(job: dict[str, Any], is_eligible: bool) -> None:
    exp_min = job.get("min_experience_months")
    exp_max = job.get("max_experience_months")
    exp_text = (
        f"{exp_min}–{exp_max} months"
        if exp_min is not None and exp_max is not None
        else (f"{exp_min}+ months" if exp_min is not None else "Unspecified")
    )

    with st.container(border=True):
        top_cols = st.columns([3, 1])
        with top_cols[0]:
            st.markdown(f"### {job['title']} — {job['company']}")
            st.caption(
                f"📍 {job['location']} | 🏢 {job['remote_policy']} | 💼 {job['employment_type']} "
                f"| ⏳ Experience: {exp_text} | 🏷️ Dataset: `{job.get('dataset_label', 'curated_demo')}`"
            )
        with top_cols[1]:
            if is_eligible and job.get("final_score") is not None:
                st.metric("Match Score", f"{job['final_score']:.2f}")
            else:
                st.caption(f"Status: `{job['eligibility_status']}`")

        req_skills = ", ".join(job.get("required_skills", [])) or "None listed"
        pref_skills = ", ".join(job.get("preferred_skills", [])) or "None listed"
        st.markdown(f"**Required skills:** {req_skills}  \n**Preferred skills:** {pref_skills}")

        explanation = job.get("explanation", {})
        st.info(explanation.get("summary", ""))

        if explanation.get("matched_requirements"):
            st.markdown("**Matched requirements:** " + ", ".join(explanation["matched_requirements"]))
        if explanation.get("preference_alignment"):
            st.markdown("**Preference alignment:** " + ", ".join(explanation["preference_alignment"]))
        if explanation.get("missing_mandatory_info"):
            st.warning("**Missing mandatory info:** " + ", ".join(explanation["missing_mandatory_info"]))
        if explanation.get("rejection_reasons"):
            st.error("**Rejection reasons:** " + "; ".join(explanation["rejection_reasons"]))

        if is_eligible and job.get("signals"):
            with st.expander("Score breakdown (multi-signal transparency)"):
                st.json(job["signals"])
                if job.get("retrieval"):
                    st.caption("Retrieval component ranks & RRF score")
                    st.json(job["retrieval"])


def main() -> None:
    st.set_page_config(page_title="IntentMatch AI", page_icon="🎯", layout="wide")
    st.title("🎯 IntentMatch AI")
    st.caption("Conversational Job Discovery & Explainable Recommendation Engine")

    health = fetch_health()
    if health:
        st.success(
            f"Backend connected | Dataset: `{health['dataset_label']}` "
            f"({health['job_count']} curated demo jobs — clearly separated from live verified listings)"
        )
    else:
        st.error(
            f"Cannot reach FastAPI backend at `{API_BASE_URL}`. "
            "Start it with: `.venv\\Scripts\\python.exe -m uvicorn app.main:app --reload`"
        )

    if "candidate_id" not in st.session_state:
        st.session_state.candidate_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "understanding" not in st.session_state:
        st.session_state.understanding = None
    if "recommendations" not in st.session_state:
        st.session_state.recommendations = None

    with st.sidebar:
        st.header("Candidate Profile")
        if st.button("Start New Search", use_container_width=True):
            st.session_state.candidate_id = None
            st.session_state.messages = []
            st.session_state.understanding = None
            st.session_state.recommendations = None
            st.rerun()

        if st.session_state.understanding:
            u = st.session_state.understanding
            st.subheader("Structured Understanding")
            with st.expander("Facts & Skills", expanded=True):
                st.write("**Total Experience (months):**", u["facts"].get("total_experience_months"))
                st.write("**Skills:**", [s["name"] for s in u.get("skills", [])])
            with st.expander("Constraints (Hard / Soft / Alt)", expanded=True):
                st.write("**Hard:**", [(c["field"], c["value"]) for c in u["constraints"].get("hard", [])])
                st.write("**Soft:**", [(c["field"], c["value"]) for c in u["constraints"].get("soft", [])])
                st.write("**Alternative:**", [(c["field"], c["value"]) for c in u["constraints"].get("alternative", [])])
            with st.expander("Unknowns / Gaps"):
                st.write(u.get("gaps", []))

            if st.session_state.candidate_id:
                detail = fetch_candidate_detail(st.session_state.candidate_id)
                if detail and detail.get("recent_events"):
                    with st.expander("Preference Event History (Append-Only)"):
                        for ev in detail["recent_events"]:
                            st.caption(f"#{ev['id']} [{ev['event_type']}] {ev['raw_utterance']}")
        else:
            st.info("Share your job goals in the chat to build your structured profile.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    st.caption(
        "💡 **Example prompts:** "
        "`I want an AI Engineer job.` (guided clarification) · "
        "`I have 3 years of Python and FastAPI backend experience in Austin, TX. "
        "I want a full-time remote backend engineer role, preferably in fintech.`"
    )

    user_input = st.chat_input("Tell me what role you're looking for, your experience, or update a preference...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        try:
            result = send_chat_turn(user_input, st.session_state.candidate_id)
            st.session_state.candidate_id = result["candidate_id"]
            st.session_state.understanding = result["understanding"]
            st.session_state.recommendations = result.get("recommendations")
            st.session_state.messages.append({"role": "assistant", "content": result["assistant_message"]})
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    recs = st.session_state.recommendations
    if recs is not None:
        st.divider()
        st.subheader("Eligible Recommendations")
        eligible = recs.get("eligible_recommendations", [])
        if eligible:
            for job in eligible:
                render_job_card(job, is_eligible=True)
        else:
            st.warning(
                "No curated demo jobs satisfied all of your hard constraints. "
                "Try relaxing a constraint (e.g., remote policy or role) in the chat."
            )

        insufficient = recs.get("insufficient_information_jobs", [])
        if insufficient:
            with st.expander(f"Insufficient Information ({len(insufficient)} jobs)"):
                for job in insufficient:
                    render_job_card(job, is_eligible=False)

        ineligible = recs.get("ineligible_jobs", [])
        if ineligible:
            with st.expander(f"Ineligible Jobs ({len(ineligible)} jobs filtered out by hard constraints)"):
                for job in ineligible:
                    render_job_card(job, is_eligible=False)


if __name__ == "__main__":
    main()
