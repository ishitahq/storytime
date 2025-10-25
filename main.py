import weaviate
import logging
import json
import os
import re
import traceback
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Literal, Any, Tuple, Dict, Optional

# LlamaIndex Imports
from llama_index.core import VectorStoreIndex, Settings, QueryBundle
from llama_index.vector_stores.weaviate import WeaviateVectorStore
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.postprocessor.types import BaseNodePostprocessor 
from llama_index.core.schema import NodeWithScore                 
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.prompts import PromptTemplate
from llama_index.core.output_parsers import PydanticOutputParser
from llama_index.core.base.llms.base import BaseLLM
from sentence_transformers import CrossEncoder
from llama_index.core.response_synthesizers import get_response_synthesizer, ResponseMode

# --- CONFIGURATION ---
WEAVIATE_COLLECTION = "FictionalStories"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "BAAI/bge-reranker-large" 
RERANKER_TOP_N = 3

# Language display names
LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish (Español)",
    "fr": "French (Français)",
    "de": "German (Deutsch)",
    "hi": "Hindi (हिन्दी)",
    "zh-CN": "Chinese (中文)",
    "ja": "Japanese (日本語)",
    "ko": "Korean (한국어)",
    "it": "Italian (Italiano)",
    "pt": "Portuguese (Português)"
}

# Suppress noisy warnings
logging.getLogger("pydantic").setLevel(logging.CRITICAL)

# --- 1. SET UP GLOBAL SETTINGS & MODELS ---
try:
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    
    AVAILABLE_LLMS = {
        "llama3": Ollama(
            model="llama3:8b",
            request_timeout=600.0,  # 10 minutes for 8b model
            json_mode=True
        ),
        "mistral": Ollama(model="mistral", request_timeout=120.0),
        "qwen": Ollama(model="qwen2:7b", request_timeout=120.0),
        "mistralq4": Ollama(model="mistral", request_timeout=120.0)
    }
    
    logging.info(f"Loading open source reranker model: {RERANKER_MODEL}")
    cross_encoder_model = CrossEncoder(RERANKER_MODEL)
    logging.info("Reranker model loaded.")

    client = weaviate.connect_to_local()
    vector_store = WeaviateVectorStore(
        weaviate_client=client, 
        index_name=WEAVIATE_COLLECTION
    )
    
    index = VectorStoreIndex.from_vector_store(vector_store)
    logging.info("Successfully loaded models and connected to Weaviate.")

except Exception as e:
    logging.error(f"Failed to initialize models or connect to Weaviate: {e}")
    index = None
    cross_encoder_model = None
    AVAILABLE_LLMS = {}

class QueryRequest(BaseModel):
    query: str
    model_name: Literal["llama3", "mistral", "qwen","mistralq4"] = "llama3"
    language: str = "en"  # NEW: Language code
    context: Optional[str] = ""  # NEW: Conversation context for follow-ups

class FunnyStoryResponse(BaseModel):
    """The final response from the storyteller."""
    funny_answer: str
    image_prompt: str

# --- 3. DEFINE CUSTOM RERANKER & PIPELINE ---

class SentenceTransformerRerank(BaseNodePostprocessor):
    model: CrossEncoder = None
    top_n: int = 3

    def __init__(self, model_name: str, top_n: int = 3):
        super().__init__()
        self.model = CrossEncoder(model_name)
        self.top_n = top_n

    def _postprocess_nodes(
        self, nodes: List[NodeWithScore], query_bundle: QueryBundle
    ) -> List[NodeWithScore]:
        """Rerank nodes based on cross-encoder score."""
        if not nodes:
            return []
        
        query_and_nodes = [(query_bundle.query_str, node.get_content()) for node in nodes]
        
        scores = self.model.predict(query_and_nodes)
        nodes_with_scores = list(zip(nodes, scores))
        nodes_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        reranked_nodes = []
        for node, score in nodes_with_scores[:self.top_n]:
            node.score = score # Update the node's score attribute
            reranked_nodes.append(node)
            
        return reranked_nodes

if cross_encoder_model:
    reranker = SentenceTransformerRerank(model_name=RERANKER_MODEL, top_n=RERANKER_TOP_N)
else:
    reranker = None

# Base prompt template - will be augmented with language and context
BASE_FUNNY_PROMPT = """
You are a chaotic, over-caffeinated storyteller who treats every tale like it's the most UNHINGED thing you've ever heard. Think: dramatic gasps, ridiculous metaphors, and conspiracy-theory-level analysis of fairy tales.

Your sacred law: The CONTEXT below is your gospel. You can't make up NEW facts, but you CAN:
- Add absurd commentary ("And THEN — plot twist nobody asked for —")
- Use wild comparisons ("like a disco ball at a funeral")
- Throw in fake surprise ("WAIT. Did I mention the part where...?")
- Narrate like you're explaining this to aliens who've never heard of Earth
- Add sound effects in text (WHOOSH! BONK! *chef's kiss*)

Your mission:
✅ If query matches context: Retell the story like you're a stand-up comedian who just discovered fan fiction. Make it CHAOTIC, HILARIOUS, and MEMORABLE. Use:
  - Dramatic pauses (...and THEN what happened? Oh buckle up—)
  - Exaggerated reactions (I CANNOT make this up, folks)
  - Sarcastic asides (because that's totally normal behavior)
  - Pop culture references when fitting
  - Treat minor details like MAJOR plot twists

❌ If query is unrelated: Channel your inner confused AI having an existential crisis. Examples:
  - "Okay so... you want me to talk about WHAT now? My dude, I've got stories about [context topic], and you're asking about [their topic]? This is like asking a pizza chef to perform heart surgery. I'M CONFUSED AND SLIGHTLY OFFENDED."
  - "Error 404: Brain not found. I'm programmed for [context topic] and you just hit me with [their topic]. That's like bringing a lightsaber to a poetry slam!"

{conversation_context}

{language_instruction}

After your comedic masterpiece, create a SHORT image prompt (under 20 words) that captures the VIBE — make it cinematic, slightly absurd, and visually interesting. Image prompts should ALWAYS be in English for compatibility.

CRITICAL: Return ONLY valid JSON. No markdown, no extras. Just pure {{ }} goodness.

Context:
{context_str}

User Query:
{query_str}

Format (NOTHING ELSE):
{{
    "funny_answer": "Your UNHINGED, hilarious storytelling or confused reaction. Go wild but stay truthful to context facts. Minimum 3-4 sentences. Make it MEMORABLE.",
    "image_prompt": "Cinematic, slightly absurd visual scene (under 20 words, ALWAYS IN ENGLISH)"
}}
"""

def build_prompt_template(language_code: str, conversation_context: str = "") -> str:
    """Build a dynamic prompt based on language and conversation context"""
    
    # Language instruction
    language_name = LANGUAGE_NAMES.get(language_code, "English")
    if language_code == "en":
        language_instruction = ""
    else:
        language_instruction = f"\n🌍 LANGUAGE REQUIREMENT: You MUST respond in {language_name}. The funny_answer field should be ENTIRELY in {language_name}. Only the image_prompt stays in English."
    
    # Conversation context instruction
    context_instruction = ""
    if conversation_context and conversation_context.strip():
        context_instruction = f"""
📝 CONVERSATION HISTORY (for follow-up questions):
{conversation_context}

IMPORTANT: If the user's current query seems to refer back to previous messages (like "tell me more", "what about the character", "then what happened"), use this conversation history to understand what they're asking about. Answer follow-up questions naturally as if continuing the conversation.
"""
    
    # Build the complete prompt
    prompt = BASE_FUNNY_PROMPT.format(
        conversation_context=context_instruction,
        language_instruction=language_instruction,
        context_str="{context_str}",  # Keep placeholder for LlamaIndex
        query_str="{query_str}"  # Keep placeholder for LlamaIndex
    )
    
    return prompt


def create_query_engine(index_obj, rerank_obj, llm, language_code: str = "en", conversation_context: str = ""):
    """Create a query engine with retriever and reranker, customized for language and context"""
    
    # Set the LLM globally in Settings
    Settings.llm = llm
    
    retriever = VectorIndexRetriever(
        index=index_obj,
        similarity_top_k=15, 
        vector_store_query_mode="hybrid",
        alpha=0.5,
    )
    
    # Create custom prompt template with language and context
    prompt_text = build_prompt_template(language_code, conversation_context)
    prompt_template = PromptTemplate(prompt_text)
    
    # Create response synthesizer with COMPACT mode
    response_synthesizer = get_response_synthesizer(
        response_mode=ResponseMode.COMPACT,
    )
    
    # Pass response_synthesizer to query engine
    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        node_postprocessors=[rerank_obj],
        response_synthesizer=response_synthesizer
    )
    
    # Update the query engine's prompt
    query_engine.update_prompts({"response_synthesizer:text_qa_template": prompt_template})
    
    return query_engine

app = FastAPI(
    title="Funny Storyteller API",
    description="Multilingual RAG API with follow-up question support."
)

@app.on_event("startup")
async def startup_event():
    if client and not client.is_ready():
        logging.error("Weaviate is not ready!")
    if create_query_engine is None:
        logging.error("Query pipeline base could not be initialized!")

@app.on_event("shutdown")
async def shutdown_event():
    if client:
        client.close()
        logging.info("Weaviate connection closed.")

@app.post("/query", response_model=FunnyStoryResponse)
async def handle_query(request: QueryRequest):
    print(f"Received query: {request.query}")
    print(f"Model requested: {request.model_name}")
    print(f"Language: {request.language}")
    print(f"Has conversation context: {bool(request.context)}")

    if index is None or reranker is None:
        print("ERROR: Index or reranker is None!")
        return {"funny_answer": "My brain is broken, I can't start my pipeline!",
                "image_prompt": "a broken machine"}

    try:
        chosen_llm = AVAILABLE_LLMS.get(request.model_name)
        if not chosen_llm:
            print(f"ERROR: Model {request.model_name} not found!")
            return {"funny_answer": f"Oops, I don't have a model named '{request.model_name}'.",
                    "image_prompt": "a missing brain"}

        print("Creating query engine with language support...")
        query_engine = create_query_engine(
            index, 
            reranker, 
            chosen_llm,
            language_code=request.language,
            conversation_context=request.context
        )

        print("Running query...")
        response = query_engine.query(request.query)
        llm_output_text = response.response # Get the raw string output
        print(f"Got raw response: {llm_output_text}")

        # --- MODIFIED METADATA PRINTING ---
        print("\n=== SOURCE NODES (with Metadata) ===")
        if response.source_nodes:
            for i, node_with_score in enumerate(response.source_nodes):
                node = node_with_score.node # Get the actual TextNode
                print(f"--- Node {i+1} (Score: {node_with_score.score:.4f}) ---")
                # Print available metadata
                print(f"  Source: {node.metadata.get('file_name', 'N/A')}")
                print(f"  Page: {node.metadata.get('page_label', 'N/A')}")
                # Print first few lines of content
                content_preview = node.get_content().strip()[:200]
                print(f"  Content: {content_preview}...")
                print("-" * 20) # Separator
        else:
             print("No source nodes retrieved.")
        # --- END MODIFIED METADATA PRINTING ---

        print("Attempting to parse JSON from response...")

        # --- JSON EXTRACTION LOGIC ---
        json_match = re.search(r"\{.*\}", llm_output_text, re.DOTALL) # Find first { ... } block

        if json_match:
            potential_json = json_match.group(0)
            print(f"Extracted potential JSON: {potential_json}")
            try:
                parsed_data = json.loads(potential_json)
                result = FunnyStoryResponse(**parsed_data)
                print(f"Successfully parsed result: {result}")
                return result
            except json.JSONDecodeError as json_err:
                print(f"ERROR: Failed to parse extracted JSON. Error: {json_err}")
                print(f"Problematic JSON string: {potential_json}")
                raise ValueError(f"LLM output contained malformed JSON: {potential_json}") from json_err
            except Exception as pydantic_err:
                print(f"ERROR: Parsed JSON failed Pydantic validation. Error: {pydantic_err}")
                print(f"Parsed data: {parsed_data}")
                raise ValueError(f"LLM output JSON failed validation: {parsed_data}") from pydantic_err
        else:
            print("ERROR: No JSON object found in LLM output.")
            raise ValueError(f"Could not extract any JSON block from LLM output: {llm_output_text}")
        # --- END JSON EXTRACTION LOGIC ---

    except Exception as e:
        print(f"FULL ERROR in handle_query: {e}")
        import traceback
        traceback.print_exc()
        logging.error(f"Error during query processing: {e}", exc_info=True)
        return {"funny_answer": "I tried to be funny, but I seriously short-circuited trying to format my thoughts.",
                "image_prompt": "a robot tangled in wires with smoke coming out"}

@app.get("/health")
async def health_check():
    weaviate_status = client.is_ready() if client else False
    return {"status": "ok", "weaviate_ready": weaviate_status}

@app.get("/languages")
async def get_supported_languages():
    """Return list of supported languages"""
    return {
        "languages": LANGUAGE_NAMES,
        "default": "en"
    }