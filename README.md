import streamlit as st

from search_qa import (
    DEFAULT_MATCH_COUNT,
    DEFAULT_MODEL,
    DEFAULT_RPC_NAME,
    create_model,
    create_supabase_client,
    load_environment,
    search_similar_qa,
)


st.set_page_config(
    page_title="QA Semantic Search",
    page_icon=":mag:",
    layout="wide",
)


@st.cache_resource
def get_model(model_name: str):
    return create_model(model_name)


@st.cache_resource
def get_supabase_client():
    load_environment()
    return create_supabase_client()


def main() -> None:
    load_environment()

    st.title("QA Semantic Search")
    st.caption("Search your Supabase QA knowledge base with multilingual embeddings.")

    with st.sidebar:
        st.subheader("Settings")
        model_name = st.text_input("Embedding model", value=DEFAULT_MODEL)
        match_count = st.slider("Top K", min_value=1, max_value=10, value=DEFAULT_MATCH_COUNT)
        rpc_name = st.text_input("RPC function", value=DEFAULT_RPC_NAME)

    query = st.text_area(
        "Ask a question",
        placeholder="Example: 第一次做醫美，該怎麼挑診所？",
        height=120,
    )

    search_clicked = st.button("Search", type="primary", use_container_width=True)

    if not search_clicked:
        st.info("Enter a question, then click Search.")
        return

    if not query.strip():
        st.warning("Please enter a question first.")
        return

    try:
        with st.spinner("Loading embedding model..."):
            model = get_model(model_name)

        supabase = get_supabase_client()

        with st.spinner("Searching similar QA..."):
            results = search_similar_qa(
                query=query.strip(),
                model=model,
                supabase=supabase,
                match_count=match_count,
                rpc_name=rpc_name,
            )
    except Exception as exc:
        st.error(str(exc))
        return

    if not results:
        st.warning("No similar results found.")
        return

    st.success(f"Found {len(results)} result(s).")

    for index, item in enumerate(results, start=1):
        similarity = item.get("similarity")
        title = f"Top {index}"
        if isinstance(similarity, (int, float)):
            title += f" | similarity {similarity:.4f}"

        with st.expander(title, expanded=(index == 1)):
            st.markdown(f"**Question**\n\n{item.get('question', '')}")
            st.markdown(f"**Answer**\n\n{item.get('answer', '')}")


if __name__ == "__main__":
    main()
