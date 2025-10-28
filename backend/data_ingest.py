import os
import json
import boto3
import hashlib
from pinecone import Pinecone as PineconeClient
from dotenv import load_dotenv

load_dotenv()

# Initialize AWS Bedrock client for embeddings
bedrock_runtime = boto3.client(
    service_name='bedrock-runtime',
    region_name=os.getenv("AWS_REGION", "us-east-1"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)

# Initialize Pinecone client
pinecone_client = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))


def get_bedrock_embeddings(text: str) -> list:
    """
    Generate embeddings using AWS Bedrock Titan Embeddings v2.
    Returns a 1024-dimensional vector.
    """
    try:
        body = json.dumps({
            "inputText": text
        })

        response = bedrock_runtime.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            contentType="application/json",
            accept="application/json",
            body=body
        )

        response_body = json.loads(response['body'].read())
        embeddings = response_body.get('embedding')

        return embeddings
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        raise


def read_file(file_path: str) -> str:
    """Read file content from .txt or .md files."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading file: {e}")
        raise


def split_text_into_chunks(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list:
    """
    Split text into overlapping chunks for better context preservation.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence or word boundary
        if end < text_length:
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            last_space = chunk.rfind(' ')

            break_point = max(last_period, last_newline, last_space)
            if break_point > chunk_size * 0.5:  # Only break if it's reasonable
                chunk = text[start:start + break_point + 1]
                end = start + break_point + 1

        if chunk.strip():
            chunks.append(chunk.strip())

        start = end - chunk_overlap

    return chunks


def split_markdown_by_headers(text: str) -> list:
    """
    Split markdown text by headers for better semantic chunking.
    """
    lines = text.split('\n')
    chunks = []
    current_chunk = []

    for line in lines:
        if line.startswith('#'):
            if current_chunk:
                chunks.append('\n'.join(current_chunk))
                current_chunk = []
        current_chunk.append(line)

    if current_chunk:
        chunks.append('\n'.join(current_chunk))

    return chunks


def generate_chunk_id(text: str, index: int) -> str:
    """Generate a unique ID for each chunk based on content hash."""
    content_hash = hashlib.md5(text.encode()).hexdigest()
    return f"{content_hash}_{index}"


def process_and_embed_document(file_path: str, index_name: str):
    """
    Loads a document, splits it into chunks, creates embeddings,
    and upserts them into the specified Pinecone index.
    Returns a tuple of (response_dict, status_code).
    """
    logs = []
    logs.append(f"Processing file for index '{index_name}': {os.path.basename(file_path)}")
    print(logs[-1])

    try:
        # Read file content
        content = read_file(file_path)

        if not content.strip():
            error_msg = f"Error: File '{os.path.basename(file_path)}' is empty."
            return {"message": error_msg, "logs": logs}, 400

        # Split into chunks based on file type
        if file_path.endswith('.md'):
            # First split by headers
            header_chunks = split_markdown_by_headers(content)
            chunks = []
            for header_chunk in header_chunks:
                # Then split large header sections
                if len(header_chunk) > 800:
                    chunks.extend(split_text_into_chunks(header_chunk))
                else:
                    chunks.append(header_chunk)
        else:
            chunks = split_text_into_chunks(content)

        if not chunks:
            warning_msg = f"Warning: No text chunks were generated from {os.path.basename(file_path)}."
            logs.append(warning_msg)
            print(warning_msg)
            return {"message": warning_msg, "logs": logs}, 400

        log_msg = f"Generated {len(chunks)} chunks. Creating embeddings and uploading to '{index_name}'..."
        logs.append(log_msg)
        print(log_msg)

        # Get Pinecone index
        index = pinecone_client.Index(index_name)

        # Process chunks in batches
        batch_size = 100
        vectors_to_upsert = []
        batch_count = 0

        for i, chunk in enumerate(chunks):
            # Generate embeddings
            embedding = get_bedrock_embeddings(chunk)

            # Create vector with metadata
            vector_id = generate_chunk_id(chunk, i)
            vectors_to_upsert.append({
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "text": chunk,
                    "source": os.path.basename(file_path),
                    "chunk_index": i
                }
            })

            # Upsert in batches
            if len(vectors_to_upsert) >= batch_size:
                index.upsert(vectors=vectors_to_upsert)
                batch_count += 1
                batch_log = f"Uploaded batch {batch_count} of {len(vectors_to_upsert)} vectors"
                logs.append(batch_log)
                print(batch_log)
                vectors_to_upsert = []

        # Upsert remaining vectors
        if vectors_to_upsert:
            index.upsert(vectors=vectors_to_upsert)
            batch_count += 1
            final_batch_log = f"Uploaded final batch {batch_count} of {len(vectors_to_upsert)} vectors"
            logs.append(final_batch_log)
            print(final_batch_log)

        success_message = f"Successfully ingested {len(chunks)} chunks from '{os.path.basename(file_path)}' into index '{index_name}'."
        logs.append(success_message)
        print(success_message)

        return {
            "message": success_message,
            "logs": logs,
            "chunks_created": len(chunks),
            "batches_uploaded": batch_count
        }, 200

    except Exception as e:
        error_message = f"Error processing file: {str(e)}"
        logs.append(error_message)
        print(error_message)
        return {"message": error_message, "logs": logs}, 500