# ai/gemini_client.py
import google.generativeai as genai
from typing import List, Dict, Any, Optional
import numpy as np
import logging
import time
from functools import wraps

logger = logging.getLogger(__name__)

def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator to retry function calls on failure"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    logger.warning(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {delay} seconds...")
                    time.sleep(delay * (attempt + 1))  # Exponential backoff
            return None
        return wrapper
    return decorator

class GeminiClient:
    """Gemini AI client for embeddings and text generation"""
    
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("Gemini API key is required")
        
        self.api_key = api_key
        genai.configure(api_key=api_key)
        
        # Initialize models
        self.text_model = genai.GenerativeModel('gemini-1.5-flash')  # For text generation
        self.embedding_model = 'models/embedding-001'  # For embeddings
        
        # Configuration for text generation
        self.generation_config = genai.types.GenerationConfig(
            temperature=0.1,
            top_p=0.8,
            top_k=40,
            max_output_tokens=2048,
        )
        
        logger.info("Gemini client initialized successfully")
    
    @retry_on_failure(max_retries=3)
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for given text using Gemini"""
        try:
            if not text or not text.strip():
                raise ValueError("Text cannot be empty")
            
            # Clean and prepare text
            cleaned_text = text.strip()
            if len(cleaned_text) > 10000:  # Truncate very long texts
                cleaned_text = cleaned_text[:10000]
            
            # Generate embedding
            result = genai.embed_content(
                model=self.embedding_model,
                content=cleaned_text,
                task_type="retrieval_document"
            )
            
            embedding = result['embedding']
            
            # Validate embedding
            if not embedding or len(embedding) == 0:
                raise ValueError("Empty embedding returned")
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    @retry_on_failure(max_retries=3)
    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for query text"""
        try:
            if not query or not query.strip():
                raise ValueError("Query cannot be empty")
            
            result = genai.embed_content(
                model=self.embedding_model,
                content=query.strip(),
                task_type="retrieval_query"
            )
            
            return result['embedding']
            
        except Exception as e:
            logger.error(f"Error generating query embedding: {str(e)}")
            raise
    
# Enhanced version of your generate_response method with better debugging

    @retry_on_failure(max_retries=3)
    def generate_response(self, query: str, relevant_docs: List[Dict[str, Any]]) -> str:
        """Generate response using Gemini with RAG context"""
        try:
            # Log the number of relevant documents
            logger.info(f"Generating response with {len(relevant_docs)} relevant documents")
            
            # Debug: Log details about each document
            for i, doc in enumerate(relevant_docs):
                logger.info(f"Document {i}: {doc.keys()}")
                if 'content' in doc:
                    logger.info(f"Content length: {len(doc.get('content', ''))}")
                if 'similarity_score' in doc:
                    logger.info(f"Similarity score: {doc.get('similarity_score')}")
            
            # Check if we actually have documents
            if not relevant_docs:
                logger.warning("No relevant documents provided to generate_response")
                return "I apologize, but I couldn't find any relevant information in the knowledge base to answer your question. Please ensure the documents are properly indexed."
            
            # Prepare context from relevant documents
            context = self._prepare_context(relevant_docs)
            
            # Log context length and preview
            logger.info(f"Context prepared, length: {len(context)} characters")
            logger.debug(f"Context preview: {context[:200]}...")
            
            # Check if context is meaningful
            if context == "No relevant documents found." or len(context.strip()) < 10:
                logger.warning("Context is empty or too short")
                return "I found some documents but they don't seem to contain relevant information for your question. Could you try rephrasing your query?"
            
            # Create the prompt
            prompt = self._create_rag_prompt(query, context)
            
            # Log prompt length
            logger.info(f"Prompt length: {len(prompt)} characters")
            
            # Generate response
            logger.info("Sending request to Gemini API...")
            response = self.text_model.generate_content(
                prompt,
                generation_config=self.generation_config,
                safety_settings={
                    genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH: genai.types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: genai.types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: genai.types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT: genai.types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                }
            )
            
            if not response or not response.text:
                logger.warning("Gemini returned empty response")
                return "I apologize, but I couldn't generate a proper response. Please try rephrasing your question."
            
            logger.info(f"Generated response of length {len(response.text)}")
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            logger.exception("Detailed error:")
            return f"I encountered an error while processing your request. Please try again. Error: {str(e)}"

    def _prepare_context(self, relevant_docs: List[Dict[str, Any]]) -> str:
        """Prepare context from relevant documents with better error handling"""
        if not relevant_docs:
            logger.warning("No relevant documents provided to _prepare_context")
            return "No relevant documents found."
        
        context_parts = []
        valid_docs = 0
        
        for i, doc in enumerate(relevant_docs[:5]):  # Limit to top 5 documents
            content = doc.get('content', '').strip()
            source = doc.get('source_file', doc.get('source', 'Unknown'))
            similarity = doc.get('similarity_score', doc.get('score', 0))
            
            if content and len(content) > 10:  # Ensure meaningful content
                context_parts.append(f"Document {i+1} (Source: {source}, Relevance: {1-similarity:.3f}):\n{content}")
                valid_docs += 1
            else:
                logger.warning(f"Document {i} has empty or very short content")
        
        logger.info(f"Prepared context from {valid_docs} valid documents out of {len(relevant_docs)}")
        
        if not context_parts:
            return "Documents found but content appears to be empty or invalid."
        
        return "\n\n".join(context_parts)
    
    def _create_rag_prompt(self, query: str, context: str) -> str:
        """Create a structured prompt for RAG"""
        prompt = f"""You are a helpful AI assistant that answers questions based on the provided context documents. 

Context Documents:
{context}

User Question: {query}

Instructions:
1. Answer the question based primarily on the information provided in the context documents
2. If the context doesn't contain enough information to fully answer the question, say so clearly
3. Be specific and cite which document(s) you're referencing when possible
4. If the question cannot be answered from the context, politely explain that and suggest what additional information might be needed
5. Keep your response concise but comprehensive
6. Use a friendly and professional tone

Answer:"""
        
        return prompt
    
    def generate_summary(self, text: str, max_length: int = 200) -> str:
        """Generate a summary of the given text"""
        try:
            prompt = f"""Please provide a concise summary of the following text in approximately {max_length} characters:

Text: {text[:2000]}  # Limit input text length

Summary:"""
            
            response = self.text_model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=max_length // 3  # Rough estimate
                )
            )
            
            return response.text.strip() if response and response.text else "Summary unavailable"
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            return "Summary generation failed"
    
    def health_check(self) -> bool:
        """Check if the Gemini API is accessible"""
        try:
            # Simple test generation
            test_response = self.text_model.generate_content(
                "Say 'OK' if you can hear me.",
                generation_config=genai.types.GenerationConfig(
                    temperature=0,
                    max_output_tokens=10
                )
            )
            
            return test_response and test_response.text and "OK" in test_response.text.upper()
            
        except Exception as e:
            logger.error(f"Gemini health check failed: {str(e)}")
            return False