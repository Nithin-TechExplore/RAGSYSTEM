import hashlib
import secrets
import os
from typing import Optional
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class AdminAuth:
    """Simple admin authentication system"""
    
    def __init__(self):
        # In production, these should be stored securely (e.g., environment variables)
        self.admin_credentials = {
            'admin': self._hash_password('admin123'),
            'superadmin': self._hash_password('super123')
        }
        
        # Session management (in production, use proper session management)
        self.active_sessions = {}
        self.session_timeout = timedelta(hours=2)
    
    def authenticate(self, username: str, password: str) -> bool:
        """Authenticate admin user"""
        try:
            if not username or not password:
                return False
            
            stored_hash = self.admin_credentials.get(username)
            if not stored_hash:
                logger.warning(f"Authentication attempt with unknown username: {username}")
                return False
            
            password_hash = self._hash_password(password)
            
            if secrets.compare_digest(stored_hash, password_hash):
                logger.info(f"Successful authentication for user: {username}")
                return True
            else:
                logger.warning(f"Failed authentication attempt for user: {username}")
                return False
                
        except Exception as e:
            logger.error(f"Authentication error: {str(e)}")  # Corrected line
            return False
                
        # except Exception as e:
        #     logger.error(f"Error cleaning up sessions: {str(e)}")
    
    def get_active_sessions(self) -> dict:
        """Get information about active sessions"""
        try:
            session_info = {}
            for session_id, session in self.active_sessions.items():
                session_info[session_id] = {
                    'username': session['username'],
                    'created_at': session['created_at'].isoformat(),
                    'last_activity': session['last_activity'].isoformat(),
                    'duration': str(datetime.now() - session['created_at'])
                }
            return session_info
        except Exception as e:
            logger.error(f"Error getting active sessions: {str(e)}")
            return {}
    
    def change_password(self, username: str, old_password: str, new_password: str) -> bool:
        """Change password for a user"""
        try:
            # Verify old password
            if not self.authenticate(username, old_password):
                return False
            
            # Validate new password
            if not self._validate_password(new_password):
                return False
            
            # Update password
            self.admin_credentials[username] = self._hash_password(new_password)
            logger.info(f"Password changed for user: {username}")
            return True
            
        except Exception as e:
            logger.error(f"Error changing password: {str(e)}")
            return False
    
    def add_admin_user(self, username: str, password: str, created_by: str) -> bool:
        """Add a new admin user"""
        try:
            if username in self.admin_credentials:
                logger.warning(f"Attempt to add existing user: {username}")
                return False
            
            if not self._validate_password(password):
                return False
            
            self.admin_credentials[username] = self._hash_password(password)
            logger.info(f"New admin user '{username}' created by '{created_by}'")
            return True
            
        except Exception as e:
            logger.error(f"Error adding admin user: {str(e)}")
            return False
    
    def remove_admin_user(self, username: str, removed_by: str) -> bool:
        """Remove an admin user"""
        try:
            if username not in self.admin_credentials:
                return False
            
            # Don't allow removing the last admin
            if len(self.admin_credentials) <= 1:
                logger.warning("Cannot remove the last admin user")
                return False
            
            del self.admin_credentials[username]
            
            # Revoke all sessions for this user
            sessions_to_revoke = [
                sid for sid, session in self.active_sessions.items() 
                if session['username'] == username
            ]
            
            for session_id in sessions_to_revoke:
                del self.active_sessions[session_id]
            
            logger.info(f"Admin user '{username}' removed by '{removed_by}'")
            return True
            
        except Exception as e:
            logger.error(f"Error removing admin user: {str(e)}")
            return False
    
    def get_admin_users(self) -> list:
        """Get list of admin users"""
        return list(self.admin_credentials.keys())
    
    def _hash_password(self, password: str) -> str:
        """Hash password using SHA-256 with salt"""
        # In production, use a proper password hashing library like bcrypt or argon2
        salt = "rag_system_salt_2024"  # In production, use a random salt per password
        return hashlib.sha256((password + salt).encode()).hexdigest()
    
    def _validate_password(self, password: str) -> bool:
        """Validate password strength"""
        if len(password) < 6:
            logger.warning("Password too short")
            return False
        
        # Add more password validation rules as needed
        # - Must contain uppercase, lowercase, numbers, special chars
        # - Must not be common passwords
        # etc.
        
        return True
    
    def get_security_config(self) -> dict:
        """Get security configuration settings"""
        return {
            'session_timeout_hours': self.session_timeout.total_seconds() / 3600,
            'active_sessions_count': len(self.active_sessions),
            'admin_users_count': len(self.admin_credentials),
            'password_policy': {
                'min_length': 6,
                'require_uppercase': False,  # Set to True in production
                'require_lowercase': False,  # Set to True in production
                'require_numbers': False,    # Set to True in production
                'require_special_chars': False  # Set to True in production
            }
        }
        # Authentication error: {str(e)}")
        #     return False
    
    def create_session(self, username: str) -> str:
        """Create a new session for authenticated user"""
        try:
            session_id = secrets.token_urlsafe(32)
            self.active_sessions[session_id] = {
                'username': username,
                'created_at': datetime.now(),
                'last_activity': datetime.now()
            }
            
            logger.info(f"Created session for user: {username}")
            return session_id
            
        except Exception as e:
            logger.error(f"Error creating session: {str(e)}")
            return ""
    
    def validate_session(self, session_id: str) -> Optional[str]:
        """Validate session and return username if valid"""
        try:
            if not session_id or session_id not in self.active_sessions:
                return None
            
            session = self.active_sessions[session_id]
            now = datetime.now()
            
            # Check if session has expired
            if now - session['last_activity'] > self.session_timeout:
                del self.active_sessions[session_id]
                logger.info(f"Session expired and removed: {session_id}")
                return None
            
            # Update last activity
            session['last_activity'] = now
            
            return session['username']
            
        except Exception as e:
            logger.error(f"Error validating session: {str(e)}")
            return None
    
    def revoke_session(self, session_id: str) -> bool:
        """Revoke a specific session"""
        try:
            if session_id in self.active_sessions:
                username = self.active_sessions[session_id]['username']
                del self.active_sessions[session_id]
                logger.info(f"Revoked session for user: {username}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Error revoking session: {str(e)}")
            return False
    
    def cleanup_expired_sessions(self):
        """Clean up expired sessions"""
        try:
            now = datetime.now()
            expired_sessions = []
            
            for session_id, session in self.active_sessions.items():
                if now - session['last_activity'] > self.session_timeout:
                    expired_sessions.append(session_id)
            
            for session_id in expired_sessions:
                del self.active_sessions[session_id]
            
            if expired_sessions:
                logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")
                
        except Exception as e:
            logger.error(f"Error cleaning up sessions: {str(e)}")
