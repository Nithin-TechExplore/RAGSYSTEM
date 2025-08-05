import os
from dotenv import load_dotenv
from pathlib import Path

class Config:
    def __init__(self):
        # Load environment variables from .env file
        env_path = Path(__file__).parent.parent / '.env'
        load_dotenv(env_path)
        
        # Required settings
        self.GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
        if not self.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY environment variable is required. Please check your .env file.")
        
        self.DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql://rag_user:pgpassword@localhost:5432/rag_db')
        
        # Admin credentials
        self.ADMIN_USERNAME = os.getenv('ADMIN_USERNAME', 'admin')
        self.ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD', 'admin123')
        
        # Application settings
        self.MAX_UPLOAD_SIZE = int(os.getenv('MAX_UPLOAD_SIZE', 200))
        self.CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', 1000))
        self.CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', 200))
        
        # Directory settings
        self.BASE_DIR = Path(__file__).parent.parent
        self.VERSIONS_DIR = self.BASE_DIR / 'versions'
        self.TEMP_DIR = self.BASE_DIR / 'temp'
        
        # Vector settings
        self.VECTOR_DIMENSION = int(os.getenv('VECTOR_DIMENSION', 768))
        
        # Logging settings
        self.LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
        self.LOG_FILE = os.getenv('LOG_FILE', 'rag_system.log')
        
        # Performance settings
        self.DB_POOL_SIZE = int(os.getenv('DB_POOL_SIZE', 5))
        self.MAX_CONNECTIONS = int(os.getenv('MAX_CONNECTIONS', 20))
        
        # Security settings
        self.SESSION_TIMEOUT_HOURS = int(os.getenv('SESSION_TIMEOUT_HOURS', 2))
        self.ENABLE_HTTPS = os.getenv('ENABLE_HTTPS', 'false').lower() == 'true'