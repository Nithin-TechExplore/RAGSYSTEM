# database/vector_db.py
import psycopg2
import psycopg2.extras
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import logging
import json
from contextlib import contextmanager
import time

logger = logging.getLogger(__name__)

class VectorDBManager:
    """Complete Vector Database Manager for RAG system"""
    
    def __init__(self, connection_params, embedding_dim: int = 768):
        """
        Initialize VectorDBManager
        
        Args:
            connection_params: Database connection parameters (dict or URL string)
            embedding_dim: Dimension of embeddings (default 768 for Gemini)
        """
        # Handle both dict and string connection parameters
        if isinstance(connection_params, str):
            self.connection_string = connection_params
            self.connection_params = None
        else:
            self.connection_params = connection_params
            self.connection_string = None
            
        self.embedding_dim = embedding_dim
        self.conn = None
        self._connect()
        self._setup_database()
    
    def _connect(self):
        """Establish database connection with retry logic"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                if self.connection_string:
                    # Use connection string
                    self.conn = psycopg2.connect(self.connection_string)
                else:
                    # Use connection parameters dict
                    self.conn = psycopg2.connect(**self.connection_params)
                    
                self.conn.autocommit = False  # Use transactions
                logger.info(f"Connected to PostgreSQL database (attempt {attempt + 1})")
                return
            except Exception as e:
                logger.error(f"Connection attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff
    
    def initialize_db(self):
        """Public method to initialize/reinitialize the database"""
        try:
            self._setup_database()
            logger.info("Database initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def _setup_database(self):
        """Setup database with vector extension and tables"""
        try:
            with self.conn.cursor() as cur:
                # Enable vector extension
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                
                # Create documents table if not exists
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        id SERIAL PRIMARY KEY,
                        content TEXT NOT NULL,
                        source_file VARCHAR(500),
                        chunk_index INTEGER DEFAULT 0,
                        metadata JSONB DEFAULT '{}',
                        embedding vector(%s),
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """, (self.embedding_dim,))
                
                # Create index for faster similarity search
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding 
                    ON document_chunks USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """)
                
                # Create index on source_file for filtering
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_source 
                    ON document_chunks (source_file);
                """)
                
                self.conn.commit()
                logger.info("Database setup completed successfully")
                
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Database setup failed: {e}")
            raise
    
    @contextmanager
    def get_cursor(self):
        """Context manager for database cursors"""
        cursor = self.conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            yield cursor
            self.conn.commit()
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Database operation failed: {e}")
            raise
        finally:
            cursor.close()
    
    def insert_document_chunk(self, content: str, source_file: str, 
                            chunk_index: int, embedding: List[float], 
                            metadata: Optional[Dict] = None) -> int:
        """Insert a document chunk with its embedding"""
        try:
            if len(embedding) != self.embedding_dim:
                raise ValueError(f"Embedding dimension mismatch: expected {self.embedding_dim}, got {len(embedding)}")
            
            # Convert embedding to PostgreSQL array format
            embedding_array = np.array(embedding, dtype=np.float32).tolist()
            
            with self.get_cursor() as cur:
                cur.execute("""
                    INSERT INTO document_chunks (content, source_file, chunk_index, embedding, metadata)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id;
                """, (content, source_file, chunk_index, embedding_array, json.dumps(metadata or {})))
                
                doc_id = cur.fetchone()['id']
                logger.debug(f"Inserted document chunk with ID: {doc_id}")
                return doc_id
                
        except Exception as e:
            logger.error(f"Failed to insert document chunk: {e}")
            raise
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[int]:
        """
        Add multiple documents to the vector database
        
        Args:
            documents: List of document dictionaries containing:
                - content: The text content
                - source_file: Source file name
                - chunk_index: Optional chunk index (default 0)
                - embedding: Optional pre-computed embedding
                - metadata: Optional metadata dict
        
        Returns:
            List of inserted document IDs
        """
        try:
            if not documents:
                logger.warning("No documents provided to add_documents")
                return []
            
            doc_ids = []
            processed_count = 0
            skipped_count = 0
            
            with self.get_cursor() as cur:
                for i, doc in enumerate(documents):
                    try:
                        content = doc.get('content', '').strip()
                        if not content:
                            logger.warning(f"Document {i} has empty content, skipping")
                            skipped_count += 1
                            continue
                        
                        source_file = doc.get('source_file', 'unknown')
                        chunk_index = doc.get('chunk_index', 0)
                        metadata = doc.get('metadata', {})
                        
                        # Check if embedding is provided
                        embedding = doc.get('embedding')
                        if embedding:
                            if len(embedding) != self.embedding_dim:
                                logger.warning(f"Document {i}: embedding dimension mismatch, skipping")
                                skipped_count += 1
                                continue
                        else:
                            logger.warning(f"Document {i}: no embedding provided, skipping")
                            skipped_count += 1
                            continue
                        
                        embedding_array = np.array(embedding, dtype=np.float32).tolist()
                        
                        cur.execute("""
                            INSERT INTO document_chunks (content, source_file, chunk_index, embedding, metadata)
                            VALUES (%s, %s, %s, %s, %s)
                            RETURNING id;
                        """, (content, source_file, chunk_index, embedding_array, json.dumps(metadata)))
                        
                        doc_ids.append(cur.fetchone()['id'])
                        processed_count += 1
                        
                    except Exception as e:
                        logger.error(f"Failed to insert document {i}: {e}")
                        skipped_count += 1
                        continue
                
                logger.info(f"Added {processed_count} documents, skipped {skipped_count}")
                return doc_ids
                
        except Exception as e:
            logger.error(f"add_documents failed: {e}")
            raise

    def batch_insert_chunks(self, chunks: List[Dict[str, Any]]) -> List[int]:
        """Batch insert multiple document chunks"""
        try:
            doc_ids = []
            
            with self.get_cursor() as cur:
                for chunk in chunks:
                    embedding = chunk['embedding']
                    if len(embedding) != self.embedding_dim:
                        logger.warning(f"Skipping chunk with wrong embedding dimension: {len(embedding)}")
                        continue
                    
                    embedding_array = np.array(embedding, dtype=np.float32).tolist()
                    
                    cur.execute("""
                        INSERT INTO document_chunks (content, source_file, chunk_index, embedding, metadata)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING id;
                    """, (
                        chunk['content'],
                        chunk['source_file'],
                        chunk.get('chunk_index', 0),
                        embedding_array,
                        json.dumps(chunk.get('metadata', {}))
                    ))
                    
                    doc_ids.append(cur.fetchone()['id'])
                
                logger.info(f"Batch inserted {len(doc_ids)} document chunks")
                return doc_ids
                
        except Exception as e:
            logger.error(f"Batch insert failed: {e}")
            raise
    
    def similarity_search(self, query_embedding: List[float], 
                         limit: int = 5, 
                         similarity_threshold: float = 0.1,
                         source_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents using cosine similarity
        
        Args:
            query_embedding: Query vector
            limit: Maximum number of results
            similarity_threshold: Minimum similarity score (0-1)
            source_filter: Optional source file filter
        """
        try:
            if not query_embedding:
                raise ValueError("Query embedding cannot be empty")
            
            if len(query_embedding) != self.embedding_dim:
                raise ValueError(f"Query embedding dimension mismatch: expected {self.embedding_dim}, got {len(query_embedding)}")
            
            # Convert to numpy array and normalize
            query_vector = np.array(query_embedding, dtype=np.float32)
            
            # Normalize the vector for cosine similarity
            norm = np.linalg.norm(query_vector)
            if norm > 0:
                query_vector = query_vector / norm
            
            query_list = query_vector.tolist()
            
            # Build SQL query
            base_query = """
                SELECT 
                    id,
                    content,
                    source_file,
                    chunk_index,
                    metadata,
                    1 - (embedding <=> %s::vector) as similarity_score
                FROM document_chunks 
            """
            
            params = [query_list]
            where_conditions = []
            
            # Add source filter if provided
            if source_filter:
                where_conditions.append("source_file = %s")
                params.append(source_filter)
            
            # Add similarity threshold
            where_conditions.append("1 - (embedding <=> %s::vector) >= %s")
            params.extend([query_list, similarity_threshold])
            
            if where_conditions:
                base_query += " WHERE " + " AND ".join(where_conditions)
            
            base_query += " ORDER BY embedding <=> %s::vector LIMIT %s"
            params.extend([query_list, limit])
            
            with self.get_cursor() as cur:
                logger.debug(f"Executing similarity search with {len(query_list)}-dim vector")
                logger.debug(f"Similarity threshold: {similarity_threshold}, Limit: {limit}")
                
                cur.execute(base_query, params)
                results = cur.fetchall()
                
                logger.info(f"Found {len(results)} similar documents")
                
                # Convert to list of dictionaries and ensure proper data types
                documents = []
                for row in results:
                    doc = dict(row)
                    doc['similarity_score'] = float(doc['similarity_score'])
                    
                    # Parse metadata if it's a string
                    if isinstance(doc.get('metadata'), str):
                        try:
                            doc['metadata'] = json.loads(doc['metadata'])
                        except:
                            doc['metadata'] = {}
                    
                    documents.append(doc)
                
                return documents
                
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            logger.exception("Detailed error:")
            return []
    
    def similarity_search_with_fallback(self, query_embedding: List[float], 
                                      limit: int = 5) -> List[Dict[str, Any]]:
        """Similarity search with progressive threshold relaxation"""
        thresholds = [0.5, 0.3, 0.1, 0.0]  # Progressive relaxation
        
        for threshold in thresholds:
            try:
                results = self.similarity_search(
                    query_embedding=query_embedding,
                    limit=limit,
                    similarity_threshold=threshold
                )
                
                if results:
                    logger.info(f"Found {len(results)} results with threshold {threshold}")
                    return results
                    
            except Exception as e:
                logger.warning(f"Search failed with threshold {threshold}: {e}")
                continue
        
        logger.warning("All similarity search attempts failed")
        return []
    
    def get_document_count(self, source_file: Optional[str] = None) -> int:
        """Get total number of document chunks"""
        try:
            with self.get_cursor() as cur:
                if source_file:
                    cur.execute("SELECT COUNT(*) FROM document_chunks WHERE source_file = %s", (source_file,))
                else:
                    cur.execute("SELECT COUNT(*) FROM document_chunks")
                
                return cur.fetchone()[0]
                
        except Exception as e:
            logger.error(f"Failed to get document count: {e}")
            return 0
    
    def get_all_sources(self) -> List[str]:
        """Get list of all source files in the database"""
        try:
            with self.get_cursor() as cur:
                cur.execute("SELECT DISTINCT source_file FROM document_chunks ORDER BY source_file")
                return [row['source_file'] for row in cur.fetchall()]
                
        except Exception as e:
            logger.error(f"Failed to get sources: {e}")
            return []
    
    def delete_by_source(self, source_file: str) -> int:
        """Delete all chunks from a specific source file"""
        try:
            with self.get_cursor() as cur:
                cur.execute("DELETE FROM document_chunks WHERE source_file = %s", (source_file,))
                deleted_count = cur.rowcount
                logger.info(f"Deleted {deleted_count} chunks from {source_file}")
                return deleted_count
                
        except Exception as e:
            logger.error(f"Failed to delete chunks from {source_file}: {e}")
            raise
    
    def clear_all_documents(self) -> int:
        """Clear all documents from the database"""
        try:
            with self.get_cursor() as cur:
                cur.execute("DELETE FROM document_chunks")
                deleted_count = cur.rowcount
                logger.info(f"Cleared all {deleted_count} documents from database")
                return deleted_count
                
        except Exception as e:
            logger.error(f"Failed to clear documents: {e}")
            raise
    
    def test_vector_operations(self) -> bool:
        """Test if vector operations are working properly"""
        try:
            with self.get_cursor() as cur:
                logger.info("Testing vector operations...")
                
                # Test 1: Check if vector extension exists
                cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector'")
                ext_info = cur.fetchone()
                if not ext_info:
                    logger.error("Vector extension not found")
                    return False
                
                logger.info(f"Vector extension: {ext_info['extname']} v{ext_info['extversion']}")
                
                # Test 2: Check table exists and has data
                doc_count = self.get_document_count()
                logger.info(f"Document count: {doc_count}")
                
                if doc_count == 0:
                    logger.warning("No documents in database - cannot test vector operations")
                    return True  # Not an error, just empty
                
                # Test 3: Check embedding dimensions
                cur.execute("SELECT vector_dims(embedding) FROM document_chunks LIMIT 1")
                dims = cur.fetchone()[0]
                logger.info(f"Embedding dimensions: {dims}")
                
                if dims != self.embedding_dim:
                    logger.error(f"Dimension mismatch: expected {self.embedding_dim}, found {dims}")
                    return False
                
                # Test 4: Test vector operations with dummy vector
                test_vector = [0.1] * self.embedding_dim
                cur.execute("SELECT %s::vector <=> embedding FROM document_chunks LIMIT 1", (test_vector,))
                distance = cur.fetchone()[0]
                logger.info(f"Test vector operation successful, distance: {distance}")
                
                return True
                
        except Exception as e:
            logger.error(f"Vector operations test failed: {e}")
            return False
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get comprehensive database statistics"""
        try:
            stats = {}
            
            with self.get_cursor() as cur:
                # Basic counts
                stats['total_chunks'] = self.get_document_count()
                stats['total_sources'] = len(self.get_all_sources())
                
                # Embedding info
                if stats['total_chunks'] > 0:
                    cur.execute("SELECT vector_dims(embedding) FROM document_chunks LIMIT 1")
                    stats['embedding_dimensions'] = cur.fetchone()[0]
                else:
                    stats['embedding_dimensions'] = self.embedding_dim
                
                # Recent activity
                cur.execute("""
                    SELECT COUNT(*) 
                    FROM document_chunks 
                    WHERE created_at > NOW() - INTERVAL '24 hours'
                """)
                stats['chunks_added_24h'] = cur.fetchone()[0]
                
                # Source breakdown
                cur.execute("""
                    SELECT source_file, COUNT(*) as chunk_count
                    FROM document_chunks 
                    GROUP BY source_file 
                    ORDER BY chunk_count DESC
                """)
                stats['source_breakdown'] = [dict(row) for row in cur.fetchall()]
                
                return stats
                
        except Exception as e:
            logger.error(f"Failed to get database stats: {e}")
            return {}
    
    def health_check(self) -> Tuple[bool, str]:
        """Comprehensive health check"""
        try:
            # Test connection
            if not self.conn or self.conn.closed:
                return False, "Database connection is closed"
            
            # Test vector operations
            if not self.test_vector_operations():
                return False, "Vector operations test failed"
            
            # Get basic stats
            stats = self.get_database_stats()
            
            return True, f"Healthy - {stats.get('total_chunks', 0)} chunks, {stats.get('total_sources', 0)} sources"
            
        except Exception as e:
            return False, f"Health check failed: {str(e)}"
    
    def close(self):
        """Close database connection"""
        if self.conn and not self.conn.closed:
            self.conn.close()
            logger.info("Database connection closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()