import weaviate
import logging
import sys
from pathlib import Path
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.weaviate import WeaviateVectorStore
from llama_index.core import VectorStoreIndex, StorageContext

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

PDF_DIRECTORY = "./pdfs"
WEAVIATE_COLLECTION = "FictionalStories"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    try:
        client = weaviate.connect_to_local()
        logging.info("Successfully connected to Weaviate (v4 client).")
    except Exception as e:
        logging.error(f"Failed to connect to Weaviate. Is it running? Error: {e}")
        return

    if client.collections.exists(WEAVIATE_COLLECTION):
        logging.warning(f"Collection '{WEAVIATE_COLLECTION}' already exists. Deleting it.")
        client.collections.delete(WEAVIATE_COLLECTION)

    pdf_path = Path(PDF_DIRECTORY)
    if not pdf_path.exists():
        logging.error(f"PDF directory not found: {PDF_DIRECTORY}")
        client.close()
        return

    reader = SimpleDirectoryReader(
        input_dir=PDF_DIRECTORY,
        required_exts=[".pdf"],
        recursive=True
    )
    
    try:
        docs = reader.load_data()
        logging.info(f"Successfully loaded {len(docs)} document pages from PDFs.")
        if not docs:
            logging.error("No documents were loaded. Check your PDF path.")
            client.close()
            return
    except Exception as e:
        logging.error(f"Error loading PDFs with Unstructured: {e}")
        client.close()
        return

    logging.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)

    logging.info("Starting semantic chunking. This may take a moment...")
    splitter = SemanticSplitterNodeParser(
        buffer_size=1,
        breakpoint_percentile_threshold=95,
        embed_model=embed_model,
    )
    
    nodes = splitter.get_nodes_from_documents(docs)
    logging.info(f"Split {len(docs)} documents into {len(nodes)} semantic nodes.")

    logging.info("Initializing Weaviate vector store...")
    
    vector_store = WeaviateVectorStore(
        weaviate_client=client,
        index_name=WEAVIATE_COLLECTION
    )
    
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    logging.info(f"Ingesting {len(nodes)} nodes into Weaviate. This can take time...")
    index = VectorStoreIndex(
        nodes,
        embed_model=embed_model,
        storage_context=storage_context,
        show_progress=True,
    )
    
    logging.info(f"--- ✅ PHASE 1 COMPLETE ---")
    logging.info(f"Successfully ingested data into Weaviate collection: '{WEAVIATE_COLLECTION}'")
    logging.info(f"Total nodes (chunks) indexed: {len(nodes)}")

    client.close()
    logging.info("Weaviate client connection closed.")

if __name__ == "__main__":
    main()