# utils/file_processor.py
import os
import json
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
import hashlib

# Import libraries for different file types
import PyPDF2
from docx import Document
import pandas as pd
import chardet

logger = logging.getLogger(__name__)

class FileProcessor:
    """Process different types of files and extract text content"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Supported file types and their processors
        self.processors = {
            '.pdf': self._process_pdf,
            '.txt': self._process_text,
            '.md': self._process_text,
            '.docx': self._process_docx,
            '.csv': self._process_csv,
            '.json': self._process_json
        }
    
    def process_file(self, file_path: str, original_filename: str) -> List[Dict[str, Any]]:
        """Process a file and return chunks with metadata"""
        try:
            file_extension = Path(original_filename).suffix.lower()
            
            if file_extension not in self.processors:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            # Extract text content
            text_content = self.processors[file_extension](file_path)
            
            if not text_content or not text_content.strip():
                logger.warning(f"No text content extracted from {original_filename}")
                return []
            
            # Split into chunks
            chunks = self._split_text_into_chunks(text_content)
            
            # Create chunk documents with metadata
            documents = []
            for i, chunk in enumerate(chunks):
                if chunk.strip():  # Only include non-empty chunks
                    doc = {
                        'content': chunk.strip(),
                        'metadata': {
                            'source_file': original_filename,
                            'file_type': file_extension,
                            'chunk_index': i,
                            'total_chunks': len(chunks),
                            'file_size': os.path.getsize(file_path),
                            'processed_at': self._get_current_timestamp()
                        },
                        'source_file': original_filename,
                        'chunk_index': i
                    }
                    documents.append(doc)
            
            logger.info(f"Processed {original_filename}: {len(documents)} chunks extracted")
            return documents
            
        except Exception as e:
            logger.error(f"Error processing file {original_filename}: {str(e)}")
            raise
    
    def _process_pdf(self, file_path: str) -> str:
        """Extract text from PDF files"""
        try:
            text_content = []
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            text_content.append(f"--- Page {page_num + 1} ---\n{text}")
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num + 1}: {str(e)}")
                        continue
            
            return '\n\n'.join(text_content)
            
        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            raise
    
    def _process_text(self, file_path: str) -> str:
        """Process plain text and markdown files"""
        try:
            # Detect encoding
            with open(file_path, 'rb') as file:
                raw_data = file.read()
                encoding_result = chardet.detect(raw_data)
                encoding = encoding_result['encoding'] or 'utf-8'
            
            # Read file with detected encoding
            with open(file_path, 'r', encoding=encoding) as file:
                return file.read()
                
        except Exception as e:
            logger.error(f"Error processing text file: {str(e)}")
            # Fallback to utf-8 with error handling
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                    return file.read()
            except Exception as fallback_error:
                logger.error(f"Fallback encoding also failed: {str(fallback_error)}")
                raise
    
    def _process_docx(self, file_path: str) -> str:
        """Extract text from Word documents"""
        try:
            doc = Document(file_path)
            paragraphs = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    paragraphs.append(paragraph.text)
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        paragraphs.append(' | '.join(row_text))
            
            return '\n\n'.join(paragraphs)
            
        except Exception as e:
            logger.error(f"Error processing DOCX file: {str(e)}")
            raise
    
    def _process_csv(self, file_path: str) -> str:
        """Process CSV files and convert to text"""
        try:
            # Try different encodings and separators
            encodings_to_try = ['utf-8', 'latin-1', 'cp1252']
            separators_to_try = [',', ';', '\t']
            
            df = None
            for encoding in encodings_to_try:
                for sep in separators_to_try:
                    try:
                        df = pd.read_csv(file_path, encoding=encoding, separator=sep)
                        if df.shape[1] > 1:  # If we have multiple columns, we likely found the right separator
                            break
                    except Exception:
                        continue
                if df is not None and df.shape[1] > 1:
                    break
            
            if df is None or df.empty:
                raise ValueError("Could not parse CSV file")
            
            # Convert DataFrame to text representation
            text_parts = []
            
            # Add header information
            text_parts.append(f"CSV Data with {len(df)} rows and {len(df.columns)} columns")
            text_parts.append(f"Columns: {', '.join(df.columns.tolist())}")
            text_parts.append("---")
            
            # Add sample data (first few rows)
            sample_size = min(10, len(df))
            text_parts.append(f"Sample data (first {sample_size} rows):")
            text_parts.append(df.head(sample_size).to_string(index=False))
            
            # Add statistical summary for numeric columns
            numeric_columns = df.select_dtypes(include=['number']).columns
            if len(numeric_columns) > 0:
                text_parts.append("\nNumeric columns summary:")
                text_parts.append(df[numeric_columns].describe().to_string())
            
            return '\n\n'.join(text_parts)
            
        except Exception as e:
            logger.error(f"Error processing CSV file: {str(e)}")
            raise
    
    def _process_json(self, file_path: str) -> str:
        """Process JSON files and convert to text"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            # Convert JSON to readable text format
            text_parts = []
            text_parts.append("JSON Data Structure:")
            text_parts.append("---")
            
            # Pretty print the JSON with some structure analysis
            pretty_json = json.dumps(data, indent=2, ensure_ascii=False)
            text_parts.append(pretty_json)
            
            # Add some metadata about the JSON structure
            text_parts.append("\n--- JSON Structure Analysis ---")
            text_parts.append(f"Type: {type(data).__name__}")
            
            if isinstance(data, dict):
                text_parts.append(f"Keys: {list(data.keys())}")
            elif isinstance(data, list):
                text_parts.append(f"Array length: {len(data)}")
                if data and isinstance(data[0], dict):
                    text_parts.append(f"Sample item keys: {list(data[0].keys())}")
            
            return '\n\n'.join(text_parts)
            
        except Exception as e:
            logger.error(f"Error processing JSON file: {str(e)}")
            raise
    
    def _split_text_into_chunks(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at a sentence or word boundary
            if end < len(text):
                # Look for sentence boundary (. ! ?)
                sentence_break = max(
                    text.rfind('.', start, end),
                    text.rfind('!', start, end),
                    text.rfind('?', start, end)
                )
                
                if sentence_break > start:
                    end = sentence_break + 1
                else:
                    # Look for word boundary
                    word_break = text.rfind(' ', start, end)
                    if word_break > start:
                        end = word_break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position (with overlap)
            start = max(start + 1, end - self.chunk_overlap)
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        return chunks
    
    def _get_current_timestamp(self) -> str:
        """Get current timestamp as string"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def get_file_hash(self, file_path: str) -> str:
        """Generate MD5 hash of a file for deduplication"""
        try:
            hash_md5 = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.error(f"Error generating file hash: {str(e)}")
            return ""
    
    def validate_file(self, file_path: str, max_size_mb: int = 100) -> bool:
        """Validate file before processing"""
        try:
            if not os.path.exists(file_path):
                return False
            
            # Check file size
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            if file_size_mb > max_size_mb:
                logger.warning(f"File too large: {file_size_mb:.2f}MB > {max_size_mb}MB")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating file: {str(e)}")
            return False