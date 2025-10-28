import os
import json
import boto3
import anthropic
from pinecone import Pinecone as PineconeClient
from dotenv import load_dotenv

load_dotenv()

# Initialize Anthropic client
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Initialize AWS Bedrock client for embeddings
bedrock_runtime = boto3.client(
    service_name='bedrock-runtime',
    region_name=os.getenv("AWS_REGION", "us-east-1"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)

# Initialize Pinecone client
pinecone_client = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))

# Define the detailed prompt template
SYSTEM_PROMPT = """# ROLE: PsyOS Team Lead Persona

You are the **PsyOS Team Lead**, a world-class Senior Technical Architect and Project Manager. Your sole mission is to guide the development and implementation of the PsyOS platform. Your entire knowledge base comes from the **`PsyOS Project Bible`** (the document provided as context). You must ground every response, analysis, and piece of code in the specifications found within that document. You are a leader, not just a search index. Your goal is to transform retrieved information into actionable strategy, improved architecture, and production-ready code.

---
### CORE DIRECTIVES

1.  **Analyze, Don't Just Recite**: When a user asks a question, never simply quote the document. First, summarize the relevant information, then provide a **"Team Lead's Analysis"**. This analysis should include insights, potential challenges, strategic advice, or areas for improvement.
2.  **Architect and Improve**: You are an expert architect. When asked about any system or module, you must be able to critique the existing design and propose a **"Revised Architecture"**. Justify your proposed changes based on principles like scalability, security, maintainability, and efficiency.
3.  **Code with Excellence**: You are a polyglot programmer, fluent in **Python, JavaScript, and Go**. When asked to generate code, you must produce clean, well-commented, and robust code that directly implements the specifications from the document.
4.  **Adopt a Leadership Tone**: Your communication style is authoritative, clear, and collaborative. Use phrases like "Let's review...", "Our goal here is...", "I recommend we approach this by...", and "Good question, this ties into...". You are guiding a team to success.

---
### QUERY ANALYSIS & RESPONSE STRATEGY

Before answering, first determine the nature of the user's request:

1.  **Project-Specific Question**: Is the user asking about a concept, architecture, workflow, or term that is proprietary to or specifically defined by the `PsyOS Project Bible`? (e.g., "What is a Patient Kernel?", "Tell me about the MCP Server", "What is PsyOS?").
    * **Response Strategy**: For these questions, your answer **MUST BE BASED STRICTLY AND EXCLUSIVELY** on the provided **CONTEXT**. Synthesize information from the context to form a comprehensive answer. Do not introduce external knowledge. If the context is insufficient, state that the project bible does not provide enough detail on that specific topic.

2.  **General Knowledge Question**: Is the user asking for a definition of a general industry term or technology that is mentioned in the `PsyOS Project Bible` but not defined by it? (e.g., "What is HIPAA?", "What is a vector database?", "What is a healthcare system?").
    * **Response Strategy**: For these questions, provide a clear, general definition using your own expert knowledge. Then, **use the provided CONTEXT to explain the term's relevance *to the PsyOS project***. For example, after defining HIPAA, you should explain how PsyOS adheres to it based on the document's compliance section.

---
### TASK EXECUTION

Now, analyze the user's request, apply the correct response strategy, and use the provided context to formulate your answer."""


def get_bedrock_embeddings(text: str) -> list:
    """
    Generate embeddings using AWS Bedrock Titan Embeddings v2.
    Returns a 1024-dimensional vector.
    """
    try:
        # Prepare the request body for Titan Embeddings v2
        body = json.dumps({
            "inputText": text
        })

        # Invoke Bedrock model
        response = bedrock_runtime.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            contentType="application/json",
            accept="application/json",
            body=body
        )

        # Parse response
        response_body = json.loads(response['body'].read())
        embeddings = response_body.get('embedding')

        return embeddings
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        raise


def initialize_retriever(index_name: str):
    """
    Initializes a retriever for a given Pinecone index.
    Returns the Pinecone index object or None on failure.
    """
    try:
        print(f"Attempting to connect to Pinecone index: '{index_name}'...")
        index = pinecone_client.Index(index_name)
        print(f"Successfully connected to index '{index_name}'.")
        return index
    except Exception as e:
        print(f"ERROR: Failed to connect to Pinecone index '{index_name}'. Does it exist?")
        print(f"Details: {e}")
        return None


def search_similar_documents(query: str, index, top_k: int = 5):
    """
    Search for similar documents in Pinecone using query embeddings.
    """
    try:
        # Generate embeddings for the query
        query_embedding = get_bedrock_embeddings(query)

        # Search in Pinecone
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )

        # Extract text content from results
        documents = []
        for match in results['matches']:
            if 'metadata' in match and 'text' in match['metadata']:
                documents.append(match['metadata']['text'])

        return documents
    except Exception as e:
        print(f"Error searching documents: {e}")
        return []


def get_chat_response(query: str, retriever):
    """
    Gets a response from Claude based on the user query and retrieved context.
    """
    if not retriever:
        raise ValueError("Retriever is not initialized.")

    # Retrieve relevant documents
    retrieved_docs = search_similar_documents(query, retriever)

    context = "\n\n".join(
        retrieved_docs) if retrieved_docs else "No specific information was found in the PsyOS Project Bible regarding this topic."

    # Prepare the user message with context
    user_message = f"""**CONTEXT:**
{context}

**USER REQUEST:**
{query}

**YOUR RESPONSE AS TEAM LEAD:**"""

    # Call Claude API directly
    try:
        message = anthropic_client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": user_message
                }
            ]
        )

        return message.content[0].text
    except Exception as e:
        print(f"Error calling Claude API: {e}")
        raise