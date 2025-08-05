# utils/version_manager.py
import os
import json
import shutil
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class VersionManager:
    """Manage versions and file storage for RAG system"""
    
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Version info file
        self.version_info_file = self.base_dir / "versions.json"
        
        # Initialize version info if it doesn't exist
        if not self.version_info_file.exists():
            self._save_version_info({})
    
    def create_new_version(self) -> str:
        """Create a new version directory"""
        try:
            # Get current version info
            version_info = self._load_version_info()
            
            # Generate new version number
            existing_versions = list(version_info.keys())
            if not existing_versions:
                new_version = "v1.0"
            else:
                # Find the highest version number
                version_numbers = []
                for v in existing_versions:
                    try:
                        # Extract version number (e.g., "v1.2" -> 1.2)
                        version_num = float(v.replace('v', ''))
                        version_numbers.append(version_num)
                    except ValueError:
                        continue
                
                if version_numbers:
                    next_version_num = max(version_numbers) + 0.1
                    new_version = f"v{next_version_num:.1f}"
                else:
                    new_version = "v1.0"
            
            # Create version directory
            version_dir = self.base_dir / new_version
            version_dir.mkdir(exist_ok=True)
            
            # Update version info
            version_info[new_version] = {
                'created_at': datetime.now().isoformat(),
                'files': [],
                'status': 'active',
                'description': f'Version {new_version} created automatically'
            }
            
            self._save_version_info(version_info)
            
            logger.info(f"Created new version: {new_version}")
            return new_version
            
        except Exception as e:
            logger.error(f"Error creating new version: {str(e)}")
            raise
    
    def get_current_version(self) -> Optional[str]:
        """Get the most recent version"""
        try:
            version_info = self._load_version_info()
            
            if not version_info:
                return None
            
            # Sort versions by creation date
            sorted_versions = sorted(
                version_info.items(),
                key=lambda x: x[1].get('created_at', ''),
                reverse=True
            )
            
            return sorted_versions[0][0] if sorted_versions else None
            
        except Exception as e:
            logger.error(f"Error getting current version: {str(e)}")
            return None
    
    def get_all_versions(self) -> List[str]:
        """Get all available versions"""
        try:
            version_info = self._load_version_info()
            return list(version_info.keys())
        except Exception as e:
            logger.error(f"Error getting all versions: {str(e)}")
            return []
    
    def get_version_info(self, version: str) -> Dict[str, Any]:
        """Get information about a specific version"""
        try:
            version_info = self._load_version_info()
            return version_info.get(version, {})
        except Exception as e:
            logger.error(f"Error getting version info for {version}: {str(e)}")
            return {}
    
    def save_file_to_version(self, version: str, uploaded_file) -> str:
        """Save an uploaded file to a specific version directory"""
        try:
            version_dir = self.base_dir / version
            version_dir.mkdir(exist_ok=True)
            
            # Create safe filename
            safe_filename = self._create_safe_filename(uploaded_file.name)
            file_path = version_dir / safe_filename
            
            # Save the file
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            
            # Update version info
            self._add_file_to_version(version, safe_filename, uploaded_file.size)
            
            logger.info(f"Saved file {safe_filename} to version {version}")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"Error saving file to version {version}: {str(e)}")
            raise
    
    def get_version_files(self, version: str) -> List[str]:
        """Get list of files in a specific version"""
        try:
            version_dir = self.base_dir / version
            if not version_dir.exists():
                return []
            
            return [f.name for f in version_dir.iterdir() if f.is_file()]
            
        except Exception as e:
            logger.error(f"Error getting files for version {version}: {str(e)}")
            return []
    
    def delete_version(self, version: str) -> bool:
        """Delete a specific version and its files"""
        try:
            version_dir = self.base_dir / version
            if version_dir.exists():
                shutil.rmtree(version_dir)
            
            # Remove from version info
            version_info = self._load_version_info()
            if version in version_info:
                del version_info[version]
                self._save_version_info(version_info)
            
            logger.info(f"Deleted version: {version}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting version {version}: {str(e)}")
            return False
    
    def get_version_stats(self, version: str) -> Dict[str, Any]:
        """Get statistics for a specific version"""
        try:
            version_dir = self.base_dir / version
            version_info = self.get_version_info(version)
            
            if not version_dir.exists():
                return {'exists': False}
            
            files = list(version_dir.iterdir())
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            
            stats = {
                'exists': True,
                'file_count': len([f for f in files if f.is_file()]),
                'total_size_bytes': total_size,
                'total_size_mb': round(total_size / (1024 * 1024), 2),
                'created_at': version_info.get('created_at'),
                'files': [f.name for f in files if f.is_file()]
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting stats for version {version}: {str(e)}")
            return {'exists': False, 'error': str(e)}
    
    def cleanup_old_versions(self, keep_latest: int = 5) -> List[str]:
        """Clean up old versions, keeping only the latest N versions"""
        try:
            version_info = self._load_version_info()
            
            if len(version_info) <= keep_latest:
                return []
            
            # Sort versions by creation date
            sorted_versions = sorted(
                version_info.items(),
                key=lambda x: x[1].get('created_at', ''),
                reverse=True
            )
            
            # Keep the latest versions, delete the rest
            versions_to_delete = [v[0] for v in sorted_versions[keep_latest:]]
            deleted_versions = []
            
            for version in versions_to_delete:
                if self.delete_version(version):
                    deleted_versions.append(version)
            
            logger.info(f"Cleaned up {len(deleted_versions)} old versions")
            return deleted_versions
            
        except Exception as e:
            logger.error(f"Error during cleanup: {str(e)}")
            return []
    
    def export_version(self, version: str, export_path: str) -> bool:
        """Export a version as a zip file"""
        try:
            version_dir = self.base_dir / version
            if not version_dir.exists():
                return False
            
            shutil.make_archive(export_path, 'zip', version_dir)
            logger.info(f"Exported version {version} to {export_path}.zip")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting version {version}: {str(e)}")
            return False
    
    def _load_version_info(self) -> Dict[str, Any]:
        """Load version information from file"""
        try:
            if self.version_info_file.exists():
                with open(self.version_info_file, 'r') as f:
                    return json.load(f)
            return {}
        except Exception as e:
            logger.error(f"Error loading version info: {str(e)}")
            return {}
    
    def _save_version_info(self, info: Dict[str, Any]):
        """Save version information to file"""
        try:
            with open(self.version_info_file, 'w') as f:
                json.dump(info, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving version info: {str(e)}")
            raise
    
    def _add_file_to_version(self, version: str, filename: str, file_size: int):
        """Add file information to version metadata"""
        try:
            version_info = self._load_version_info()
            
            if version not in version_info:
                version_info[version] = {
                    'created_at': datetime.now().isoformat(),
                    'files': [],
                    'status': 'active'
                }
            
            # Add file info if not already present
            file_info = {
                'filename': filename,
                'size': file_size,
                'added_at': datetime.now().isoformat()
            }
            
            # Check if file already exists in the list
            existing_files = [f['filename'] for f in version_info[version]['files']]
            if filename not in existing_files:
                version_info[version]['files'].append(file_info)
            
            self._save_version_info(version_info)
            
        except Exception as e:
            logger.error(f"Error adding file to version info: {str(e)}")
            raise
    
    def _create_safe_filename(self, filename: str) -> str:
        """Create a safe filename by removing/replacing problematic characters"""
        import re
        
        # Remove path components
        filename = os.path.basename(filename)
        
        # Replace problematic characters
        safe_filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
        
        # Ensure filename is not too long
        if len(safe_filename) > 255:
            name, ext = os.path.splitext(safe_filename)
            safe_filename = name[:255-len(ext)] + ext
        
        return safe_filename
    
    def get_storage_usage(self) -> Dict[str, Any]:
        """Get overall storage usage statistics"""
        try:
            total_size = 0
            total_files = 0
            version_count = 0
            
            for version in self.get_all_versions():
                stats = self.get_version_stats(version)
                if stats['exists']:
                    total_size += stats['total_size_bytes']
                    total_files += stats['file_count']
                    version_count += 1
            
            return {
                'total_size_bytes': total_size,
                'total_size_mb': round(total_size / (1024 * 1024), 2),
                'total_size_gb': round(total_size / (1024 * 1024 * 1024), 2),
                'total_files': total_files,
                'version_count': version_count
            }
            
        except Exception as e:
            logger.error(f"Error getting storage usage: {str(e)}")
            return {}