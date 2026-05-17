import streamlit as st
import requests

# FastAPI Backend URL
API_URL = "http://localhost:8000/chat"

st.set_page_config(page_title="SHL Recommender", page_icon="🤖", layout="centered")

st.title("SHL Assessment Recommender")
st.markdown("Chat with the AI to find the best SHL assessments for your hiring needs.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display recommendations if they exist in the assistant's message
        if "recommendations" in message and message["recommendations"]:
            st.markdown("### Recommended Assessments:")
            for rec in message["recommendations"]:
                st.markdown(f"- **[{rec['name']}]({rec['url']})** (Type: {rec['test_type']})")

# React to user input
if prompt := st.chat_input("E.g., I need a personality assessment for a Java developer..."):
    
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Prepare payload for API
    # We only send the role and content to the API
    api_messages = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    
    with st.spinner("Thinking..."):
        try:
            response = requests.post(API_URL, json={"messages": api_messages})
            response.raise_for_status()
            data = response.json()
            
            reply = data.get("reply", "")
            recs = data.get("recommendations", [])
            eoc = data.get("end_of_conversation", False)
            
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(reply)
                
                if recs:
                    st.markdown("### Recommended Assessments:")
                    for rec in recs:
                        st.markdown(f"- **[{rec['name']}]({rec['url']})** (Type: {rec['test_type']})")
                
                if eoc:
                    st.success("✅ Shortlist confirmed! The conversation is marked as complete.")
            
            # Add assistant response to chat history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": reply,
                "recommendations": recs,
                "end_of_conversation": eoc
            })
            
        except requests.exceptions.ConnectionError:
            st.error("Error: Could not connect to the backend. Is the FastAPI server running on http://localhost:8000?")
        except Exception as e:
            st.error(f"An error occurred: {e}")
