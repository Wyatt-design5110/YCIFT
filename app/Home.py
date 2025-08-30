import os
import streamlit as st
from dotenv import load_dotenv
import os

import streamlit as st
st.write("👋 Hello YCIFT — Home is rendering.")


load_dotenv()

ibm_token = os.getenv("IBM_QUANTUM_TOKEN")
openai_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="YCIFT • Quantum Fraud Lab", page_icon="🕵️‍♀️", layout="wide")

st.markdown("""
# **YCIFT** — *You Can't Imitate Fraud Tactics*  
Hybrid AI + Quantum fraud analytics starter app.
""")

# Quick environment checks
with st.expander("Environment checks", expanded=False):
    st.write("✅ Streamlit is running")
    st.write(f"Python: {os.sys.version.split()[0]}")
    ibm_token = os.getenv("IBM_QUANTUM_TOKEN")
    st.write("IBM Quantum token set:", "✅" if ibm_token else "❌ (optional for now)")

st.divider()

st.markdown("""
### Where to start
Use the sidebar **Pages**:
1. **Upload & Profile** — Load your CSV and see quick stats  
2. **Train & Compare** — Baseline vs SMOTE/CTGAN/Quantum (coming soon)  
3. **Flagged Transactions** — Review high-risk rows with explanations (coming soon)
""")

st.info("Tip: You can develop each page independently under `app/pages/`.")
