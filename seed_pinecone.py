import asyncio
import os
import time

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from config import get_settings

load_dotenv()
settings = get_settings()

KB_ARTICLES = [
    Document(
        page_content="To install Zoom on your corporate laptop, open the Self Service or Company Portal app, search for 'Zoom', and click 'Install'. It does not require administrator privileges.",
        metadata={"id": "KB001", "title": "How to install Zoom"}
    ),
    Document(
        page_content="If your VPN connection drops frequently, ensure you are connected to the 'Corp-WiFi' network, then open the Cisco AnyConnect client and click 'Reconnect'. If the issue persists, restart your laptop.",
        metadata={"id": "KB002", "title": "VPN connection drops"}
    ),
    Document(
        page_content="To reset your Active Directory password, go to https://password.corp.internal. You will need your employee ID and access to your registered mobile device to receive the OTP verification code.",
        metadata={"id": "KB003", "title": "Password reset guidelines"}
    ),
    Document(
        page_content="Hardware requests for new monitors, keyboards, or laptops must be submitted through the ServiceNow portal under 'Hardware Catalog'. All requests require line-manager approval.",
        metadata={"id": "KB004", "title": "Hardware Request Process"}
    ),
    Document(
        page_content="Approved software catalog includes: Zoom, Slack, VSCode, Chrome, Office365, Teams, Git, Python, and NodeJS. Any software not in this list requires a security review and escalation to Tier 2 support.",
        metadata={"id": "KB005", "title": "Approved Software List"}
    )
]

def main():
    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index_name = settings.pinecone_index_name
    
    existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]
    
    if index_name not in existing_indexes:
        print(f"Index '{index_name}' not found. Creating it now...")
        pc.create_index(
            name=index_name,
            dimension=1536,  # Dimension for text-embedding-3-small
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"  # Defaulting to standard free tier region
            )
        )
        print("Waiting for index to be ready...")
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
            
    print(f"Index '{index_name}' is ready.")
    
    print("Generating embeddings and upserting documents...")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small", 
        api_key=settings.openai_api_key
    )
    
    PineconeVectorStore.from_documents(
        KB_ARTICLES,
        embeddings,
        index_name=index_name,
        pinecone_api_key=settings.pinecone_api_key
    )
    
    print("✅ Successfully seeded the Pinecone Knowledge Base with 5 sample articles!")

if __name__ == "__main__":
    main()
