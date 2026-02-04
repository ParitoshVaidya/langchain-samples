import importlib.metadata
import langchain_chroma
import langgraph
import streamlit
import pypdf
import os

from dotenv import load_dotenv
load_dotenv()

def get_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "Not Installed"

print("✅ Environment is healthy!")
print(f"LangGraph version: {get_version('langgraph')}")
print(f"Streamlit version: {get_version('streamlit')}")
print(f"LangChain-Chroma version: {get_version('langchain-chroma')}")

# API Key Check
key = os.getenv("GOOGLE_API_KEY")
if key:
    print(f"✅ API Key found: {key[:5]}...{key[-4:]}")
else:
    print("⚠️  Warning: GOOGLE_API_KEY not found in environment.")