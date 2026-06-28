import streamlit as st

from app.services.llm_service import get_gpt_reply

st.set_page_config(page_title="Customer Support AI", page_icon="💬")
st.title("Customer Support AI")
st.write("Enter a customer message and get a GPT-powered reply.")

message = st.text_area("Your message", height=180)

if st.button("Send"):
    if not message.strip():
        st.warning("Please enter a message before sending.")
    else:
        with st.spinner("Generating response..."):
            reply = get_gpt_reply(message)
        st.success("Response generated")
        st.text_area("GPT Reply", value=reply, height=220)
